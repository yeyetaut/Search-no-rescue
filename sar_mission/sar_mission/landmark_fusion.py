"""Landmark fixes (mats, cones, skyline) into the pose EKF, with lost detection and a multi-hypothesis recovery mode.
No ROS (tested alone; tools/mapping/synth_fusion_test.py drives it along a rendered route). 8 Dec 2026.

Tracking (normal): one EKF (pose_ekf.PoseEKF). Each fix is an absolute pose with its own spread (FIX_STD, from the
8 Dec render tests), blended in by the EKF's weights and Mahalanobis-gated, so a wrong fix far off is dropped
instead of resetting the pose. A fix describes the moment its image was taken (the skyline takes ~1.5 s on the
Jetson): it is carried forward by the odometry since then (PoseHistory) before it is used.

Lost: decided from evidence that stops adding up (LostMonitor):
  1. the EKF's position spread is large (no fixes for a while)          -> 'unsure' only: wants fixes, not lost
  2. `reject_n` gated-out fixes in a row that agree with each other      -> lost (the filter is wrong, not them)
  3. the camera doesn't match the map at the EKF pose: fewer than mismatch_frac of the skyline columns match
     in `mismatch_n` skyline frames in a row                             -> lost
  4. an event (ZED tracking jump, bump): the spread is inflated, so the next fixes are taken -> 'unsure'
Recovery: several hypotheses, each its own EKF fed the same odometry. Hypotheses come from the EKF's last pose and
from every candidate a fix offers (a fix can offer several: cone matches that fit the spacing equally well). Each
fix and each skyline mismatch score re-weights them; unlikely ones are dropped, close ones merged. When one holds
`win_w` of the weight after `win_fixes` fixes, it becomes the tracking EKF again.
"""

import copy
import json
import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from sar_mission.pose_ekf import B, N, X, Y, YAW, PoseEKF, wrap

Pose = Tuple[float, float, float]

# spread of each fix type (position m, heading rad), from the 8 Dec render tests (synth_loc_test, synth_skyline_test)
# and the 8 Dec live mat test
FIX_STD = {
    'cones': (0.10, math.radians(2.0)),       # 2+ cones: 8 cm median, 11 cm worst, heading 1-2 deg
    'cone': (0.25, math.radians(15.0)),       # 1 cone: 14 cm median; heading is the prior's
    'skyline': (0.12, math.radians(2.0)),     # 7 cm median, p90 16 cm, worst 31 cm
    'mat': (0.20, math.radians(5.0)),
    'amcl': (0.25, math.radians(8.0)),
}


@dataclass
class Fix:
    t: float                                  # stamp of the image it came from
    kind: str                                 # key of FIX_STD
    poses: List[Pose]                         # 1 = unambiguous; more = candidates, equally good
    pos_std: float = 0.0                      # 0 = FIX_STD[kind]
    yaw_std: float = 0.0

    def stds(self) -> Tuple[float, float]:
        ps, ys = FIX_STD.get(self.kind, (0.2, math.radians(5)))
        return self.pos_std or ps, self.yaw_std or ys


def relative(a: Pose, b: Pose) -> Pose:
    """b in a's frame (a^-1 * b)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2])


def compose(a: Pose, d: Pose) -> Pose:
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * d[0] - s * d[1], a[1] + s * d[0] + c * d[1], wrap(a[2] + d[2])


class PoseHistory:
    """The EKF's pose over the last few seconds, to carry a late fix forward by the motion since its image."""

    def __init__(self, keep: float = 5.0):
        self.keep = keep
        self.q = deque()

    def add(self, t: float, pose: Pose):
        self.q.append((t, tuple(pose)))
        while self.q and self.q[0][0] < t - self.keep:
            self.q.popleft()

    def at(self, t: float) -> Optional[Pose]:
        if not self.q or t < self.q[0][0] - 0.05:
            return None
        if t >= self.q[-1][0]:
            return self.q[-1][1]
        prev = self.q[0]
        for cur in self.q:
            if cur[0] >= t:
                t0, p0 = prev
                t1, p1 = cur
                a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
                return (p0[0] + a * (p1[0] - p0[0]), p0[1] + a * (p1[1] - p0[1]), wrap(p0[2] + a * wrap(p1[2] - p0[2])))
            prev = cur
        return self.q[-1][1]

    def carry(self, fix_pose: Pose, t_img: float) -> Optional[Pose]:
        """Where the fix puts the car NOW: the fix, moved by the odometry's motion from t_img to now."""
        then = self.at(t_img)
        if then is None:
            return None
        return compose(fix_pose, relative(then, self.q[-1][1]))


@dataclass
class LostParams:
    unsure_std: float = 0.35          # m: EKF spread above this = 'unsure' (wants fixes)
    reject_n: int = 3                 # gated-out fixes in a row that agree -> lost
    agree_dist: float = 0.35          # m, and
    agree_yaw: float = math.radians(12.0)   # rad: "agree with each other"
    skyline_lost: bool = True         # False: the skyline match is recorded but never makes the EKF 'lost'. 10 Dec
                                      # tour_123213: at the TRUE start pose (AMCL within 0.2 m), standing still, real
                                      # frames matched 0-9 % (median 0 %, 71 % of the checks under mismatch_frac):
                                      # 5 false 'lost' in 3 min, each blocking the AMCL reset from the EKF
    mismatch_frac: float = 0.05       # skyline columns matching at the EKF pose (skyline.inlier_fraction) below
    mismatch_n: int = 5               # this, in this many skyline frames in a row -> lost. 8 Dec drive renders:
                                      # at the true pose p10 0.12, median 0.40; 1 m off median 0.05. 9 Dec real
                                      # frames (floor-first observe): fused pose median 0.30, p10 0.07; 1 m / 15 deg
                                      # off median 0.16: weak, so only a near-total mismatch for a while counts
    event_pos_std: float = 0.6        # m and
    event_yaw_std: float = math.radians(25.0)   # added spread after a jump / bump
    gate: float = 16.27               # chi^2 3 dof 99.9 %: tracking fixes
    max_hyps: int = 8
    new_hyp_logw: float = math.log(0.3)     # a new hypothesis starts this far below the best (log weight)
    drop_w: float = 1e-3              # weight below which a hypothesis is dropped
    merge_dist: float = 0.2           # m and
    merge_yaw: float = math.radians(8.0)
    win_w: float = 0.9                # recovered when one hypothesis holds this much weight
    win_fixes: int = 2                # ... and at least this many fixes since lost agreed with it (skyline scores
                                      # alone can't confirm: the EKF's own guess would 'win' unopposed)
    sky_gain: float = 8.0             # skyline as a likelihood while lost: log weight += gain * inlier fraction
    max_lost: float = 30.0            # s: give up and keep the best hypothesis
    no_lost_kinds: Tuple[str, ...] = ('amcl',)   # fixes that never count towards 'lost' (AMCL: when it is off,
                                      # it is reset from the EKF instead; when lost, it still offers a hypothesis)
    # AMCL fixes never make the EKF 'lost', so an EKF that ran away gated them out for good (9 Dec goto3 / goto6:
    # 58-125 deg off the raw pose for minutes, 70-90 AMCL fixes gated, never re-accepted). This many gated AMCL
    # fixes in a row over at least amcl_reject_time s, agreeing with each other: widen the EKF and take the fix.
    # (AMCL gave ~0.4 fixes/s while driving: 5 in a row is ~12 s of disagreement.)
    amcl_reject_n: int = 5
    amcl_reject_time: float = 3.0
    # 10 Dec run_120323: AMCL slid 1.5 m while the car stood still, and its fixes 0.3 s apart counted as two
    # independent confirmations: 'recovered' to the wrong place in 1.4 s, then 'ok' for a minute. AMCL agreeing
    # with itself is one source: its fixes count again only after the car has driven indep_dist or after
    # indep_time, and only while AMCL keeps the same offset to the odometry (no slide over agree_dist / agree_yaw).
    indep_dist: float = 0.5           # m driven, or
    indep_time: float = 5.0           # s, between two AMCL fixes that both count
    amcl_reject_travel: float = 0.5   # forced AMCL fix: its run of agreeing fixes spans this much driving, or
    amcl_reject_still_time: float = 10.0   # this long when the car hardly moves
    recover: str = 'hyps'             # 'hyps': multi-hypothesis recovery; 'force': the old way (pose_ekf's
                                      # loc_agree): widen the spread and take the latest fix as it is


@dataclass
class Hypothesis:
    ekf: PoseEKF
    logw: float
    origin: str
    support: int = 0                  # independent fixes that agreed with it since lost
    amcl_ref: Optional[Tuple[float, float, Pose]] = None   # (time, travel, AMCL offset) of the last AMCL fix counted


class LandmarkFusion:
    """Wraps the tracking EKF. Feed: motion(fn) for every odometry/gyro step (applied to every hypothesis too),
    tick(t) after it, fix(Fix), skyline_mismatch(scorer, t) when a skyline observation is ready, event(why)."""

    def __init__(self, ekf: PoseEKF, params: LostParams = None):
        self.ekf = ekf
        self.p = params or LostParams()
        self.hist = PoseHistory()
        self.hyps: List[Hypothesis] = []
        self.lost_since: Optional[float] = None
        self.lost_why = ''
        self.evidence = 0
        self.rejects: List[Pose] = []          # offsets of fixes gated out in a row
        self.amcl_rejects: List[Tuple[float, Pose]] = []   # (time, offset) of AMCL fixes gated out in a row
        self.mismatch_run = 0
        self.travel = 0.0                       # m the EKF has moved (odometry), for 'independent' AMCL fixes
        self._travel_prev: Optional[Pose] = None
        self.log: List[str] = []
        self.stats = dict(fixes=0, accepted=0, gated=0, lost=0, recovered=0, gave_up=0)

    # ------------------------------------------------------------------ state
    @property
    def lost(self) -> bool:
        return self.lost_since is not None

    def state(self) -> str:
        if self.lost:
            return 'lost'
        return 'unsure' if self.ekf.std()[0] > self.p.unsure_std else 'ok'

    def pose(self) -> Pose:
        """Best guess: the tracking EKF, or while lost the heaviest hypothesis."""
        if self.lost and self.hyps:
            return max(self.hyps, key=lambda h: h.logw).ekf.pose
        return self.ekf.pose

    def ekfs(self) -> List[PoseEKF]:
        return [self.ekf] + [h.ekf for h in self.hyps]

    # ------------------------------------------------------------------ inputs
    def motion(self, fn: Callable[[PoseEKF], None]):
        """Apply one odometry / gyro step to every filter (fn(ekf) calls predict, update_gyro, update_odom)."""
        for e in self.ekfs():
            fn(e)

    def tick(self, t: float):
        self.hist.add(t, self.ekf.pose)
        q = self.ekf.pose
        if self._travel_prev is not None:
            d = math.hypot(q[0] - self._travel_prev[0], q[1] - self._travel_prev[1])
            if d < 0.5:                         # a bigger step is a fix / jump, not driving
                self.travel += d
        self._travel_prev = q
        if self.lost and t - self.lost_since > self.p.max_lost and self.hyps:
            self._adopt(max(self.hyps, key=lambda h: h.logw), t, 'gave up waiting: kept the best hypothesis')
            self.stats['gave_up'] += 1

    def event(self, why: str, t: float):
        """ZED tracking jump, bump: the car may have been knocked off its pose. Widen the spread."""
        p = self.p
        for e in self.ekfs():
            e.P[X, X] += p.event_pos_std ** 2
            e.P[Y, Y] += p.event_pos_std ** 2
            e.P[YAW, YAW] += p.event_yaw_std ** 2
        self.log.append(f'{t:.1f} event: {why}')

    def fix(self, f: Fix, now: float) -> str:
        """A landmark fix. Returns what happened: 'accepted', 'gated', 'lost', 'hyp', 'recovered', 'stale'."""
        self.stats['fixes'] += 1
        cands = [self.hist.carry(q, f.t) for q in f.poses]
        cands = [c for c in cands if c is not None]
        if not cands:
            return 'stale'
        ps, ys = f.stds()
        R = self.ekf.turn_inflated(np.diag([ps ** 2, ps ** 2, ys ** 2]))   # 9 Dec: less heading weight while turning
        if self.lost:
            return self._fix_lost(cands, R, f.kind, now)
        # tracking: the candidate closest to the EKF (Mahalanobis), gated
        d2s = [self._d2(self.ekf, c, R) for c in cands]
        k = int(np.argmin(d2s))
        if d2s[k] <= self.p.gate:
            self._apply(self.ekf, cands[k], R)
            self.rejects = []
            if f.kind in self.p.no_lost_kinds:
                self.amcl_rejects = []
            self.stats['accepted'] += 1
            return 'accepted'
        self.stats['gated'] += 1
        if f.kind in self.p.no_lost_kinds:
            return self._amcl_gated(cands[k], R, now)
        off = relative(self.ekf.pose, cands[k])
        if self.rejects and (math.hypot(off[0] - self.rejects[-1][0], off[1] - self.rejects[-1][1]) > self.p.agree_dist
                             or abs(wrap(off[2] - self.rejects[-1][2])) > self.p.agree_yaw):
            self.rejects = []
        self.rejects.append(off)
        if len(self.rejects) >= self.p.reject_n and self.p.recover == 'force':
            self.event('fixes agree with each other, not with the EKF', now)
            self._apply(self.ekf, cands[k], R)
            self.rejects = []
            self.stats['lost'] += 1
            return 'forced'
        if len(self.rejects) >= self.p.reject_n:
            self._go_lost(now, f'{len(self.rejects)} {f.kind} fixes in a row disagree with the EKF but agree '
                               f'with each other')
            return self._fix_lost(cands, R, f.kind, now)
        return 'gated'

    def cone_heading(self, t_img: float, cone: Tuple[float, float], fwd: float, left: float, std: float,
                     max_gap: float, gate: float = 9.0) -> Tuple[str, float]:
        """One cone seen at (fwd, left) in the car frame at t_img, mapped at `cone`: its bearing corrects the heading
        (a one-cone pose fix can't: it takes the heading as given). The sighting is carried to now by the odometry's
        motion since t_img. Returns (what happened, heading change rad): 'accepted', 'gated' (the heading it implies
        is more than max_gap from the EKF's, or Mahalanobis > gate), 'lost' / 'stale' (not used).
        10 Dec r14yellow_161212: the heading 120 single-cone sightings imply was 2.9 deg (median) from the EKF's
        while AMCL agreed, and sided with the EKF in 52 of 52 when AMCL was >= 20 deg off."""
        if self.lost:
            return 'lost', 0.0
        then = self.hist.at(t_img)
        if then is None or not self.hist.q:
            return 'stale', 0.0
        moved = relative(then, self.hist.q[-1][1])           # the car's motion since the image, in its frame then
        c_now = relative(moved, (fwd, left, 0.0))             # the cone in the car frame now
        bearing = math.atan2(c_now[1], c_now[0])
        e = self.ekf
        implied = wrap(math.atan2(cone[1] - e.s[Y], cone[0] - e.s[X]) - bearing)
        if abs(wrap(implied - e.s[YAW])) > max_gap:
            self.stats['cone_heading_gated'] = self.stats.get('cone_heading_gated', 0) + 1
            return 'gated', 0.0
        before = float(e.s[YAW])
        ok, _ = e.bearing_fix(cone[0], cone[1], bearing, std, gate=gate)
        if not ok:
            self.stats['cone_heading_gated'] = self.stats.get('cone_heading_gated', 0) + 1
            return 'gated', 0.0
        self.stats['cone_heading'] = self.stats.get('cone_heading', 0) + 1
        return 'accepted', wrap(float(e.s[YAW]) - before)

    def _amcl_gated(self, z: Pose, R: np.ndarray, now: float) -> str:
        """An AMCL fix gated out: count agreeing ones in a row; enough of them for long enough -> the EKF is the
        one that is wrong: widen it and take the fix ('forced')."""
        off = relative(self.ekf.pose, z)
        rj = self.amcl_rejects
        # agree with the last AND the first of the run: a slow slide passes the first test only
        if rj and any(math.hypot(off[0] - r[1][0], off[1] - r[1][1]) > self.p.agree_dist
                      or abs(wrap(off[2] - r[1][2])) > self.p.agree_yaw for r in (rj[0], rj[-1])):
            rj.clear()
        rj.append((now, off, self.travel))
        span = now - rj[0][0]
        driven = self.travel - rj[0][2]
        if (len(rj) >= self.p.amcl_reject_n and span >= self.p.amcl_reject_time
                and (driven >= self.p.amcl_reject_travel or span >= self.p.amcl_reject_still_time)):
            self.event(f'{len(rj)} AMCL fixes over {now - rj[0][0]:.1f} s agree with each other, not with the EKF '
                       f'({math.hypot(off[0], off[1]):.2f} m, {math.degrees(off[2]):+.0f} deg)', now)
            self._apply(self.ekf, z, R)
            rj.clear()
            self.stats['forced'] = self.stats.get('forced', 0) + 1
            return 'forced'
        return 'gated'

    def skyline_mismatch(self, scorer: Callable[[np.ndarray], np.ndarray], t: float) -> str:
        """scorer(poses (n,3)) -> skyline.inlier_fraction of the latest image at those poses (the caller carries
        them back to the image time). Tracking: a run of poor matches = lost. Lost: re-weights the hypotheses."""
        p = self.p
        if not self.lost:
            s = float(scorer(np.array([self.ekf.pose]))[0])
            self.last_sky_frac = s                # for the session record (loc_report.py)
            if not np.isfinite(s):
                return 'no verdict'               # the view is mostly hidden by things not in the map
            if not p.skyline_lost:
                return 'ok'                       # recorded only (LostParams.skyline_lost)
            self.mismatch_run = self.mismatch_run + 1 if s < p.mismatch_frac else 0
            if self.mismatch_run >= p.mismatch_n and p.recover == 'force':
                self.event(f'skyline: {s:.0%} of columns match', t)
                self.mismatch_run = 0
                return 'widened'
            if self.mismatch_run >= p.mismatch_n:
                self._go_lost(t, f'the camera does not match the map at the EKF pose ({s:.0%} of the columns, '
                                 f'{self.mismatch_run} times in a row)')
                self.mismatch_run = 0
                return 'lost'
            return 'ok'
        if not self.hyps:
            return 'lost'
        s = scorer(np.array([h.ekf.pose for h in self.hyps]))
        if not np.isfinite(s).any():
            return ''
        for h, v in zip(self.hyps, s):
            h.logw += p.sky_gain * (float(v) if np.isfinite(v) else float(np.nanmean(s)))
        self.evidence += 1
        return self._resolve(t)

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _d2(e: PoseEKF, z: Pose, R: np.ndarray) -> float:
        nu = np.array([z[0] - e.s[X], z[1] - e.s[Y], wrap(z[2] - e.s[YAW])])
        S = e.P[np.ix_([X, Y, YAW], [X, Y, YAW])] + R
        return float(nu @ np.linalg.solve(S, nu))

    @staticmethod
    def _apply(e: PoseEKF, z: Pose, R: np.ndarray) -> float:
        _, d2 = e.pose_fix(z, R)          # x, y, heading; not the gyro bias (9 Dec)
        return d2

    def _spawn(self, z: Pose, R: np.ndarray, logw: float, origin: str) -> Hypothesis:
        e = copy.deepcopy(self.ekf)
        e.s[X], e.s[Y], e.s[YAW] = z
        P = e.P.copy()
        P[[X, Y, YAW], :] = 0.0
        P[:, [X, Y, YAW]] = 0.0
        P[X, X], P[Y, Y], P[YAW, YAW] = R[0, 0], R[1, 1], R[2, 2]
        e.P = P
        return Hypothesis(e, logw, origin)

    def go_lost(self, t: float, why: str, keep_ekf: bool = True):
        """Declare the filter lost from outside (mission_node: the EKF pose went into a wall / off the court). Without
        keep_ekf the EKF's own pose is not kept as a hypothesis: it is known to be impossible."""
        if self.lost:
            return
        self._go_lost(t, why)
        if not keep_ekf:
            self.hyps = []

    def _go_lost(self, t: float, why: str):
        self.lost_since, self.lost_why, self.evidence = t, why, 0
        self.stats['lost'] += 1
        self.rejects = []
        # the EKF's own pose stays a hypothesis (it may be right and the fixes wrong), with a wide spread
        e = copy.deepcopy(self.ekf)
        e.P[X, X] += 0.3 ** 2
        e.P[Y, Y] += 0.3 ** 2
        e.P[YAW, YAW] += math.radians(10) ** 2
        self.hyps = [Hypothesis(e, 0.0, 'ekf')]
        self.log.append(f'{t:.1f} LOST: {why}')

    def _independent(self, h: Hypothesis, kind: str, z: Pose, now: float) -> int:
        """1 if this fix is new evidence for hypothesis h, else 0. Mats, cones, skyline fixes: always. AMCL: the first,
        then only after indep_dist of driving or indep_time, and not if AMCL's offset to the odometry has slid."""
        if kind not in self.p.no_lost_kinds:
            return 1
        off = relative(self.ekf.pose, z)        # AMCL vs odometry: constant while AMCL tracks
        ref = h.amcl_ref
        if ref is not None:
            slid = (math.hypot(off[0] - ref[2][0], off[1] - ref[2][1]) > self.p.agree_dist
                    or abs(wrap(off[2] - ref[2][2])) > self.p.agree_yaw)
            if not slid and self.travel - ref[1] < self.p.indep_dist and now - ref[0] < self.p.indep_time:
                return 0                        # the same AMCL saying the same thing again
            h.amcl_ref = (now, self.travel, off)
            return 0 if slid else 1             # slid: AMCL wandered, start counting again from here
        h.amcl_ref = (now, self.travel, off)
        return 1

    def _fix_lost(self, cands: Sequence[Pose], R: np.ndarray, kind: str, t: float) -> str:
        p = self.p
        best = max(h.logw for h in self.hyps) if self.hyps else 0.0
        used = set()
        for h in self.hyps:
            d2s = [self._d2(h.ekf, c, R) for c in cands]
            k = int(np.argmin(d2s))
            if d2s[k] <= p.gate:
                S = h.ekf.P[np.ix_([X, Y, YAW], [X, Y, YAW])] + R
                h.logw += -0.5 * d2s[k] - 0.5 * math.log(np.linalg.det(S))
                self._apply(h.ekf, cands[k], R)
                h.support += self._independent(h, kind, cands[k], t)
                used.add(k)
            else:
                h.logw += -0.5 * p.gate - 0.5 * math.log(np.linalg.det(h.ekf.P[np.ix_([X, Y, YAW], [X, Y, YAW])] + R))
        for k, c in enumerate(cands):           # candidates no hypothesis explains: new hypotheses
            if k not in used:
                S = R + R                        # the new hypothesis' own spread + this fix
                h = self._spawn(c, R, best + p.new_hyp_logw - 0.5 * math.log(np.linalg.det(S)), kind)
                h.support = self._independent(h, kind, c, t)
                self.hyps.append(h)
        self.evidence += 1
        return self._resolve(t) or 'hyp'

    def _resolve(self, t: float) -> str:
        p = self.p
        hs = sorted(self.hyps, key=lambda h: -h.logw)
        kept: List[Hypothesis] = []             # merge close ones (keep the heavier), cap the number
        for h in hs:
            twin = next((k for k in kept if math.dist(k.ekf.pose[:2], h.ekf.pose[:2]) < p.merge_dist
                         and abs(wrap(k.ekf.pose[2] - h.ekf.pose[2])) < p.merge_yaw), None)
            if twin is not None:
                twin.logw = float(np.logaddexp(twin.logw, h.logw))
                twin.support = max(twin.support, h.support)
            elif len(kept) < p.max_hyps:
                kept.append(h)
        lw = np.array([h.logw for h in kept])
        w = np.exp(lw - lw.max())
        w /= w.sum()
        self.hyps = [h for h, wi in zip(kept, w) if wi >= p.drop_w]
        for h, wi in zip(kept, w):
            h.logw = float(math.log(max(wi, 1e-300)))
        top = max(self.hyps, key=lambda h: h.logw)
        if top.support >= p.win_fixes and math.exp(top.logw) >= p.win_w:
            self._adopt(top, t, f'recovered after {t - self.lost_since:.1f} s ({top.origin} hypothesis)')
            self.stats['recovered'] += 1
            return 'recovered'
        return ''

    def _adopt(self, h: Hypothesis, t: float, why: str):
        b = self.ekf.s[B]
        self.ekf.s, self.ekf.P = h.ekf.s.copy(), h.ekf.P.copy()
        if self.ekf.bias_frozen:                     # a hypothesis spawned before the freeze may have learned more
            self.ekf.s[B] = b
        self.hyps, self.lost_since, self.mismatch_run, self.rejects = [], None, 0, []
        self.hist = PoseHistory(self.hist.keep)  # the old history is in the wrong place
        self.hist.add(t, self.ekf.pose)
        self.log.append(f'{t:.1f} {why}')


def amcl_reset_needed(fusion: LandmarkFusion, amcl: Pose, max_std: float = 0.15, max_dist: float = 0.5,
                      max_yaw: float = math.inf) -> Optional[Pose]:
    """The pose to reset AMCL to, or None: only when the EKF is tracking and sure, and AMCL is far from it.
    Heading alone doesn't reset by default (max_yaw inf): in the 9 Dec localisation test all 14 resets were from
    15-25 deg heading gaps, and on the camera frames AMCL's heading was the better one about as often as the EKF's
    (cone positions: AMCL 4, EKF 3, unclear 4), so those resets were coin flips."""
    if fusion.lost or fusion.ekf.std()[0] > max_std:
        return None
    e = fusion.ekf.pose
    if math.dist(e[:2], amcl[:2]) > max_dist or abs(wrap(e[2] - amcl[2])) > max_yaw:
        return e
    return None


def amcl_heading_jump(fusion: LandmarkFusion, amcl: Pose, agreed_t: float, t: float, max_yaw: float,
                      window: float = 5.0, max_std: float = 0.15, max_yaw_std: float = math.radians(8)) -> Optional[Pose]:
    """The pose to reset AMCL to when its heading JUMPED away from a sure EKF: more than max_yaw apart now, though
    they agreed (agreed_t, the caller's) no more than `window` s ago. Over a few seconds the gyro-tracked EKF heading
    is good to ~1 deg, so a gap that opens that fast is AMCL jumping (10 Dec r14yellow_160920: 2 deg apart at 12.8 s,
    AMCL 37 deg off at 15.2 s during a turn, then the car stood still 40 s and AMCL never updated: every poster
    skipped). A gap that grows slowly (the EKF drifting) doesn't reset: those were the 9 Dec coin flips."""
    if fusion.lost or max_yaw <= 0 or t - agreed_t > window:
        return None
    sp, sy = fusion.ekf.std()
    if sp > max_std or sy > max_yaw_std:
        return None
    e = fusion.ekf.pose
    return e if abs(wrap(e[2] - amcl[2])) > max_yaw else None


# ---------------------------------------------------------------------- messages (std_msgs/String, JSON)
# zone_fix -> mission: /sar/landmark_fix (Fix), /sar/skyline_obs (one skyline observation, for the lost check);
# mission -> zone_fix: /sar/fusion_state (pose, spread, lost, hypotheses: where to search the skyline)

def fix_to_json(f: Fix, note: str = '') -> str:
    return json.dumps(dict(t=f.t, kind=f.kind, poses=[[round(float(v), 4) for v in p] for p in f.poses],
                           pos_std=f.pos_std, yaw_std=f.yaw_std, note=note))


def fix_from_json(text: str) -> Tuple[Fix, str]:
    d = json.loads(text)
    return Fix(float(d['t']), str(d['kind']), [tuple(map(float, p)) for p in d['poses']],
               float(d.get('pos_std', 0.0)), float(d.get('yaw_std', 0.0))), str(d.get('note', ''))


def obs_to_json(t: float, obs, K: Sequence[float], floor) -> str:
    """A skyline.SkylineObs with what is needed to score it elsewhere (camera K, floor plane)."""
    nan = lambda a: [None if not np.isfinite(v) else round(float(v), 2) for v in a]  # noqa: E731
    return json.dumps(dict(t=t, u=[float(v) for v in obs.u], bearing=[round(float(v), 5) for v in obs.bearing],
                           up=[bool(v) for v in obs.up], row=nan(obs.row), K=[float(v) for v in K],
                           normal=[float(v) for v in floor.normal], height=float(floor.height)))


def obs_from_json(text: str):
    """-> (t, SkylineObs, K, FloorPlane)"""
    from sar_mission.depth_scan import FloorPlane
    from sar_mission.skyline import SkylineObs
    d = json.loads(text)
    obs = SkylineObs(np.array(d['u'], float), np.array(d['bearing'], float), np.array(d['up'], bool),
                     np.array([np.nan if v is None else v for v in d['row']], float))
    return float(d['t']), obs, list(d['K']), FloorPlane(np.array(d['normal'], float), float(d['height']))


def state_to_json(fu: 'LandmarkFusion', t: float) -> str:
    sp, sy = fu.ekf.std()
    hyps = []
    if fu.lost and fu.hyps:
        lw = np.array([h.logw for h in fu.hyps])
        w = np.exp(lw - lw.max())
        w /= w.sum()
        hyps = [[*map(lambda v: round(float(v), 3), h.ekf.pose), round(float(wi), 3)]
                for h, wi in sorted(zip(fu.hyps, w), key=lambda hw: -hw[1])]
    return json.dumps(dict(t=t, pose=[round(float(v), 3) for v in fu.pose()], std=round(sp, 3),
                           yaw_std=round(sy, 4), state=fu.state(), hyps=hyps))


def scorer_for(hm, obs, K, floor, hist: PoseHistory, t_img: float) -> Optional[Callable[[np.ndarray], np.ndarray]]:
    """A scorer for LandmarkFusion.skyline_mismatch: poses now -> carried back to the image time by the odometry
    -> skyline.inlier_fraction of `obs` there. None if the image is older than the history."""
    from sar_mission.skyline import expected, inlier_fraction
    then = hist.at(t_img)
    if then is None or not hist.q:
        return None
    back = relative(hist.q[-1][1], then)

    def scorer(P: np.ndarray) -> np.ndarray:
        Pt = np.array([compose(tuple(q), back) for q in np.atleast_2d(P)])
        return inlier_fraction(obs, *expected(hm, Pt, obs.bearing, K, floor))
    return scorer
