"""Extended Kalman filter for the car's pose: ZED odometry + ZED gyro + RTAB-Map corrections. No ROS (tested alone).

Why (7 Dec 2026): the car has no wheel encoders, so every motion reading came from the ZED's visual-inertial
odometry, and it fails in three ways we have seen:
  1. heading slip in fast spins (190 deg/s): the map was redrawn ~30 deg rotated after it;
  2. tracking jumps (up to 1 m in one message, 3-4 Dec), which today simply stop the run (pose_jump_stop);
  3. RTAB-Map's map corrections arrive as sudden jumps in the pose, which kick the steering and the route.

State, all in the mission's map frame, for the camera (zed_camera_link):
    s = [x, y, yaw, vx, vy, w, b]      vx, vy: velocity in the car frame; w: yaw rate; b: gyro bias (rad/s)
Prediction: constant velocity, x += R(yaw) (vx, vy) dt, yaw += w dt. Accelerations are the process noise.
Updates:
  - gyro (IMU, averaged per odometry interval): z = w + b. Trusted most for the heading: it doesn't depend on
    the image, so it stays right in a fast spin. Its scale error is allowed for (gyro_scale).
  - ZED odometry, differential: the step between two ZED poses as a velocity (vx, vy, w), never as an absolute
    pose, so a past jump doesn't keep pulling. Its yaw rate w is used only while the car stands still (a zero-rate
    update: that is when the gyro bias is learned). When moving, a ZED heading slip (fast spins, 7 Dec) is a slow,
    correlated error; fed in as w, the filter would explain it as gyro bias (90 readings outvote everything) and
    turn the heading with it. A real ZED2 gyro bias is < 0.5 deg/s, so the gyro alone turns the car, and
    RTAB-Map's fixes correct what it accumulates (scale error over many turns). Mahalanobis gate: a jump (metres in 33 ms) or a heading that runs
    away from the gyro is rejected, and the filter carries on predicting. After `odom_resync` rejections in a row
    it re-syncs the velocities to the ZED (the model was wrong, e.g. a hard stop).
  - absolute pose (RTAB-Map relocalisation / loop closure), H = [I3 0]: with a floor on its noise, so a correction
    is blended in over a few updates instead of in one jump. Gated too; `loc_agree` rejections in a row that agree
    with each other are accepted anyway (the filter was wrong, the map is right).

Caveats: the ZED's odometry already uses this gyro, so the two errors are not independent; R for the ZED's yaw
rate is kept loose for that reason. ZED distance errors on the shiny court are systematic (up to 20 % short), which
an EKF models only as noise: position uncertainty grows with distance driven (pos_drift) so RTAB-Map's
corrections are accepted. Only the map can fix distance: there is no second distance sensor.
"""

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

Pose = Tuple[float, float, float]
X, Y, YAW, VX, VY, W, B = range(7)
N = 7


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class EKFParams:
    # process noise
    accel_std: float = 2.0            # m/s^2: how fast vx, vy can change
    ang_accel_std: float = 8.0        # rad/s^2: spins reached 190 deg/s within a second
    bias_walk: float = 2e-4           # rad/s per sqrt(s): gyro bias drift
    pos_drift: float = 0.15           # m per sqrt(m driven): ZED distance error (shiny court), lets the map pull
    pos_walk: float = 0.03            # m per sqrt(s): keeps it from getting so sure (standing still) that it
                                      # ignores RTAB-Map: each 1 Hz fix then moves it ~1/4 of the way
    yaw_drift: float = 0.03           # rad per sqrt(rad turned): gyro scale error over many turns
    # gyro
    gyro_std: float = 0.02            # rad/s per sample (white noise, averaged over an interval)
    gyro_floor: float = 0.004         # rad/s: never trust an interval's mean more than this
    gyro_scale: float = 0.01          # relative: 1 % scale error
    # ZED odometry, as velocities
    odom_v_std: float = 0.03          # m/s
    odom_v_rel: float = 0.15          # + relative (under-measures by up to 20 % on the court)
    odom_w_std: float = 0.05          # rad/s: loose, it's partly the same gyro (and slips in spins)
    odom_w_rel: float = 0.1
    still_v: float = 0.02             # m/s and
    still_w: float = math.radians(2.0)   # rad/s: below both (ZED) the car stands still, and only then is the ZED's
                                      # yaw rate used: a zero-rate update that calibrates the gyro bias
    odom_gate: float = 16.27          # chi^2, 3 dof, 99.9 %
    odom_resync: int = 15             # rejections in a row (~0.5 s at 30 Hz) -> re-sync velocities to the ZED
    max_dt: float = 0.5               # s: longer gaps are not used as a velocity
    # absolute pose (RTAB-Map)
    loc_pos_std: float = 0.10         # m: floor on its noise: smaller = follows corrections faster
    loc_yaw_std: float = math.radians(3.0)
    loc_gate: float = 16.27           # chi^2, 3 dof, 99.9 %
    loc_agree: int = 3                # rejected fixes in a row that agree -> accept (the filter was wrong)
    loc_agree_dist: float = 0.3       # m
    loc_agree_yaw: float = math.radians(10.0)
    # initial uncertainty: large, so the first RTAB-Map fix is taken as it is
    init_pos_std: float = 1.0
    init_yaw_std: float = math.radians(30.0)
    init_bias_std: float = 0.02
    # heading fixes vs the gyro bias (9 Dec: in the goal drives the bias ran to +1.3..+1.6 deg/s within seconds of
    # starting, at a full-lock reverse, while standing tests learned -0.1; the EKF heading then ran 10-30 deg off)
    max_bias: float = math.radians(0.5)  # rad/s: a real ZED2 gyro bias is below this
    fix_turn_lag: float = 0.3         # s: a pose fix's heading std grows by |yaw rate| x this (AMCL's map -> odom lags
                                      # 6-12 s while turning, so its heading is the ZED's, which slips in tight turns)


@dataclass
class EKFStats:
    odom_ok: int = 0
    odom_rejected: int = 0
    odom_resyncs: int = 0
    loc_ok: int = 0
    loc_rejected: int = 0
    loc_forced: int = 0
    last_odom_ok: Optional[float] = None
    rejected_run: int = 0
    loc_pending: list = field(default_factory=list)


class PoseEKF:
    def __init__(self, params: EKFParams = None):
        self.p = params or EKFParams()
        self.s = np.zeros(N)
        self.P = np.eye(N)
        self.t = None                 # time of the state (odometry stamps)
        self.stats = EKFStats()
        # 10 Dec: the gyro bias is learned only before the run (car parked on the start mat, motors off), then frozen
        # (freeze_bias). While driving, 'the ZED says still' also happens in stalls, at moving off and when the ZED
        # pose freezes; the gyro then sees real rotation and the bias ran from +0.05 to -0.50 deg/s in every run of
        # 10 Dec, turning the EKF heading ~30 deg a minute.
        self.bias_frozen = False

    def freeze_bias(self, on: bool = True):
        """Stop learning the gyro bias: no update changes it and it no longer random-walks."""
        self.bias_frozen = bool(on)

    @property
    def initialised(self) -> bool:
        return self.t is not None

    def init(self, pose: Pose, t: float):
        p = self.p
        self.s = np.array([pose[0], pose[1], wrap(pose[2]), 0.0, 0.0, 0.0, 0.0])
        self.P = np.diag([p.init_pos_std ** 2, p.init_pos_std ** 2, p.init_yaw_std ** 2,
                          0.1 ** 2, 0.1 ** 2, 0.1 ** 2, p.init_bias_std ** 2])
        self.t = t
        self.stats.last_odom_ok = t

    @property
    def pose(self) -> Pose:
        return float(self.s[X]), float(self.s[Y]), float(self.s[YAW])

    def std(self) -> Tuple[float, float]:
        """(position std in m, heading std in rad)"""
        return math.sqrt(max(self.P[X, X], self.P[Y, Y])), math.sqrt(self.P[YAW, YAW])

    # ---------------------------------------------------------------- prediction
    def predict(self, t: float):
        dt = t - self.t
        if dt <= 0:
            return
        dt = min(dt, self.p.max_dt)          # a long gap: don't fly off on the last velocity
        p, s = self.p, self.s
        c, sn = math.cos(s[YAW]), math.sin(s[YAW])
        vx, vy, w = s[VX], s[VY], s[W]
        s[X] += (c * vx - sn * vy) * dt
        s[Y] += (sn * vx + c * vy) * dt
        s[YAW] = wrap(s[YAW] + w * dt)
        F = np.eye(N)
        F[X, YAW] = (-sn * vx - c * vy) * dt
        F[X, VX], F[X, VY] = c * dt, -sn * dt
        F[Y, YAW] = (c * vx - sn * vy) * dt
        F[Y, VX], F[Y, VY] = sn * dt, c * dt
        F[YAW, W] = dt
        Q = np.zeros(N)
        moved = math.hypot(vx, vy) * dt
        Q[X] = Q[Y] = p.pos_drift ** 2 * moved + p.pos_walk ** 2 * dt
        Q[YAW] = p.yaw_drift ** 2 * abs(w) * dt + 1e-8
        Q[VX] = Q[VY] = (p.accel_std * dt) ** 2
        Q[W] = (p.ang_accel_std * dt) ** 2
        Q[B] = 0.0 if self.bias_frozen else p.bias_walk ** 2 * dt
        self.P = F @ self.P @ F.T + np.diag(Q)
        self.t = t

    # ---------------------------------------------------------------- updates
    def _update(self, z, h, H, R, gate: float = None, angle_rows: Sequence[int] = (),
                frozen: Sequence[int] = ()) -> Tuple[bool, float]:
        """Standard EKF update; returns (applied, mahalanobis^2). Rows in angle_rows are wrapped. States in `frozen`
        are left alone (their gain is zeroed; the Joseph form keeps P right for any gain)."""
        nu = np.asarray(z, float) - np.asarray(h, float)
        for i in angle_rows:
            nu[i] = wrap(nu[i])
        S = H @ self.P @ H.T + R
        S_inv = np.array([[1.0 / S[0, 0]]]) if S.shape == (1, 1) else np.linalg.inv(S)   # one inverse (9 Dec)
        d2 = float(nu @ S_inv @ nu)
        if gate is not None and d2 > gate:
            return False, d2
        K = self.P @ H.T @ S_inv
        if self.bias_frozen and B not in frozen:
            frozen = tuple(frozen) + (B,)
        if len(frozen):
            K[list(frozen), :] = 0.0
        self.s = self.s + K @ nu
        self.s[YAW] = wrap(self.s[YAW])
        mb = self.p.max_bias
        if abs(self.s[B]) > mb:
            self.s[B] = math.copysign(mb, self.s[B])
        I_KH = np.eye(N) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T         # Joseph form: stays symmetric, positive
        return True, d2

    def update_gyro(self, rate: float, n: int = 1) -> bool:
        """Mean vertical gyro rate over an interval (n samples). z = w + b."""
        p = self.p
        H = np.zeros((1, N))
        H[0, W] = H[0, B] = 1.0
        var = max(p.gyro_std ** 2 / max(n, 1), p.gyro_floor ** 2) + (p.gyro_scale * rate) ** 2
        # no gate: the gyro is the reference. A gate rejected the start of a 190 deg/s spin (faster than the
        # model's angular acceleration) and the heading then lagged 45 deg behind
        self._update([rate], [self.s[W] + self.s[B]], H, np.array([[var]]))
        return True

    def update_odom(self, vx: float, vy: float, w: float, t: float) -> bool:
        """ZED odometry step as a velocity (car frame). Rejected if it doesn't fit (tracking jump, heading slip).
        The yaw rate only while standing still (bias calibration); when moving the gyro alone turns the car."""
        p, st = self.p, self.stats
        sv = p.odom_v_std + p.odom_v_rel * math.hypot(vx, vy)
        sw = p.odom_w_std + p.odom_w_rel * abs(w)
        use_w = math.hypot(vx, vy) < p.still_v and abs(w) < p.still_w
        rows = [VX, VY, W] if use_w else [VX, VY]
        H = np.zeros((len(rows), N))
        for i, r in enumerate(rows):
            H[i, r] = 1.0
        R = np.diag([sv ** 2, sv ** 2, sw ** 2][:len(rows)])
        gate = p.odom_gate if use_w else 13.82                               # 2 dof 99.9 %
        ok, _ = self._update([vx, vy, w][:len(rows)], self.s[rows], H, R, gate=gate)
        if ok:
            st.odom_ok += 1
            st.rejected_run = 0
            st.last_odom_ok = t
            return True
        st.odom_rejected += 1
        st.rejected_run += 1
        if st.rejected_run >= p.odom_resync and math.hypot(vx, vy) < 3.0:   # 3 m/s: never a real speed here
            # the ZED has disagreed for a while with plausible readings: the model is wrong, not the ZED
            self.s[VX], self.s[VY] = vx, vy
            self.P[VX, :] = self.P[:, VX] = self.P[VY, :] = self.P[:, VY] = 0.0
            self.P[VX, VX] = self.P[VY, VY] = sv ** 2
            st.odom_resyncs += 1
            st.rejected_run = 0
            st.last_odom_ok = t
        return False

    def turn_inflated(self, R: np.ndarray) -> np.ndarray:
        """A pose fix's noise (x, y, yaw) with the heading std grown by |yaw rate| x fix_turn_lag."""
        R = np.array(R, float)
        R[2, 2] += (abs(float(self.s[W])) * self.p.fix_turn_lag) ** 2
        return R

    def pose_fix(self, z: Pose, R: np.ndarray, gate: float = None) -> Tuple[bool, float]:
        """An absolute pose fix (map, landmarks): x, y and heading, never the gyro bias. A heading gap that keeps
        growing between fixes and the gyro would otherwise be explained as bias (9 Dec: +1.6 deg/s in 10 s), and the
        wrong bias then turns the heading. The bias is learned only standing still (update_odom's zero-rate update)."""
        H = np.zeros((3, N))
        H[0, X] = H[1, Y] = H[2, YAW] = 1.0
        return self._update(z, self.s[[X, Y, YAW]], H, R, gate=gate, angle_rows=(2,), frozen=(B,))

    def bearing_fix(self, lx: float, ly: float, bearing: float, std: float, gate: float = None
                    ) -> Tuple[bool, float]:
        """The bearing (car frame, + = left) to a landmark at a known map position (lx, ly): corrects the HEADING only
        (x, y and the gyro bias frozen: the caller's position fix from the same sighting moves x, y). The innovation's
        spread includes the position uncertainty (H has the x, y terms), so a near landmark with an unsure position
        counts for little. std grows with |yaw rate| x fix_turn_lag (image / pose timing while turning)."""
        dx, dy = lx - self.s[X], ly - self.s[Y]
        r2 = dx * dx + dy * dy
        if r2 < 0.25 ** 2:
            return False, math.inf
        H = np.zeros((1, N))
        H[0, X], H[0, Y], H[0, YAW] = dy / r2, -dx / r2, -1.0
        h = math.atan2(dy, dx) - self.s[YAW]
        R = np.array([[std ** 2 + (abs(float(self.s[W])) * self.p.fix_turn_lag) ** 2]])
        return self._update([bearing], [h], H, R, gate=gate, angle_rows=(0,), frozen=(X, Y, B))

    def update_pose(self, pose: Pose, pos_std: float = 0.0, yaw_std: float = 0.0) -> str:
        """Absolute pose (RTAB-Map / AMCL). Returns 'accepted', 'rejected' or 'forced'."""
        p, st = self.p, self.stats
        R = self.turn_inflated(np.diag([max(pos_std, p.loc_pos_std) ** 2] * 2 + [max(yaw_std, p.loc_yaw_std) ** 2]))
        ok, _ = self.pose_fix(pose, R, gate=p.loc_gate)
        if ok:
            st.loc_ok += 1
            st.loc_pending = []
            return 'accepted'
        # remember the offset; several rejected fixes with the same offset mean the filter is the one that's wrong
        off = (pose[0] - self.s[X], pose[1] - self.s[Y], wrap(pose[2] - self.s[YAW]))
        pend = st.loc_pending
        if pend and (math.dist(pend[-1][:2], off[:2]) > p.loc_agree_dist
                     or abs(wrap(pend[-1][2] - off[2])) > p.loc_agree_yaw):
            pend.clear()
        pend.append(off)
        if len(pend) >= p.loc_agree:
            self.P[X, X] += 1.0
            self.P[Y, Y] += 1.0
            self.P[YAW, YAW] += math.radians(30.0) ** 2
            self.pose_fix(pose, R)
            st.loc_forced += 1
            pend.clear()
            return 'forced'
        st.loc_rejected += 1
        return 'rejected'


def odom_step(prev: Pose, cur: Pose, dt: float) -> Tuple[float, float, float]:
    """Velocity (vx, vy in the car frame at `prev`, w) between two poses `dt` apart."""
    dx, dy = cur[0] - prev[0], cur[1] - prev[1]
    c, s = math.cos(prev[2]), math.sin(prev[2])
    return (c * dx + s * dy) / dt, (-s * dx + c * dy) / dt, wrap(cur[2] - prev[2]) / dt


def correction(target: Pose, source: Pose) -> Pose:
    """The 2D transform C with C * source = target (rotation about the origin, then a shift)."""
    th = wrap(target[2] - source[2])
    c, s = math.cos(th), math.sin(th)
    return target[0] - (c * source[0] - s * source[1]), target[1] - (s * source[0] + c * source[1]), th


def compose(C: Pose, pose: Pose) -> Pose:
    """C * pose in 2D: e.g. map -> odom (C) times odom -> camera (pose) = the camera in the map."""
    c, s = math.cos(C[2]), math.sin(C[2])
    return C[0] + c * pose[0] - s * pose[1], C[1] + s * pose[0] + c * pose[1], wrap(C[2] + pose[2])


def apply_correction(C: Pose, R: np.ndarray, t: np.ndarray):
    """Apply C to a 3D transform (R, t) given in the map frame: rotate about z by C's angle, then shift."""
    c, s = math.cos(C[2]), math.sin(C[2])
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ R, Rz @ t + np.array([C[0], C[1], 0.0])


def vertical_rate(gyro: Sequence[float], up: Sequence[float]) -> float:
    """Yaw rate about the vertical: the gyro vector projected on the 'up' direction (accelerometer at rest).
    Handles the camera's ~7 deg upward pitch and 1 deg roll."""
    u = np.asarray(up, float)
    n = np.linalg.norm(u)
    if n < 1e-6:
        return float(gyro[2])
    return float(np.dot(gyro, u / n))


class PoseFusion:
    """Feeds the EKF from the mission's callbacks (stamps in seconds, ROS header time).

    on_imu    every IMU message: gyro and accelerometer (IMU frame)
    on_odom   every ZED odometry message: the ZED pose in its own odom frame, plus the mission's current pose in its
              frame (to start the filter there)
    on_map_correction   every control tick, with TF map->odom and the pose the mission would use (map->camera):
              when RTAB-Map changes map->odom (relocalisation, loop closure), that pose is a fix for the filter
    """

    def __init__(self, params: EKFParams = None, hold_after: float = 1.0):
        self.ekf = PoseEKF(params)
        self.hold_after = hold_after
        self.gyro = []                # (stamp, vertical rate)
        self.acc = []                 # accelerometer at the start, for the 'up' direction
        self.up = None
        self.prev = None              # (stamp, ZED pose)
        self.last_corr = None         # last map->odom seen
        self.last_fix = ''
        self.followers = lambda: []   # more filters fed the same odometry and gyro (landmark_fusion hypotheses)

    def on_imu(self, t: float, gyro: Sequence[float], acc: Sequence[float]):
        if self.up is None:
            self.acc.append(tuple(acc))
            if len(self.acc) >= 50:
                a = np.array(self.acc)
                if a.std(axis=0).max() < 0.3 and 8.8 < np.linalg.norm(a.mean(axis=0)) < 10.8:   # standing still
                    self.up = tuple(a.mean(axis=0))
                self.acc = self.acc[-49:]
        self.gyro.append((t, vertical_rate(gyro, self.up or (0.0, 0.0, 1.0))))
        if len(self.gyro) > 2000:     # no odometry for 10 s: don't grow without end
            self.gyro = self.gyro[-1000:]

    def on_odom(self, t: float, zed_pose: Pose, start_pose: Optional[Pose]):
        ekf = self.ekf
        if not ekf.initialised:
            if start_pose is None:
                return
            ekf.init(start_pose, t)
            self.prev = (t, tuple(zed_pose))
            self.gyro = [g for g in self.gyro if g[0] > t]
            return
        t0, z0 = self.prev
        dt = t - t0
        if dt <= 0:
            return
        rates = [r for s, r in self.gyro if s <= t]
        self.gyro = [g for g in self.gyro if g[0] > t]
        step = odom_step(z0, zed_pose, dt) if dt <= ekf.p.max_dt else None
        for e in [ekf] + [f for f in self.followers() if f.initialised]:
            e.predict(t)
            if rates:
                e.update_gyro(float(np.mean(rates)), len(rates))
            if step is not None:
                e.update_odom(*step, t)
        self.prev = (t, tuple(zed_pose))

    def on_map_correction(self, map_odom: Pose, map_pose: Pose) -> str:
        """Returns '' (no change), or the fix result: 'accepted', 'rejected', 'forced'."""
        if not self.ekf.initialised:
            return ''
        last, self.last_corr = self.last_corr, tuple(map_odom)
        if last is None or (math.dist(last[:2], map_odom[:2]) < 1e-3 and abs(wrap(last[2] - map_odom[2])) < 1e-3):
            return ''
        self.last_fix = self.ekf.update_pose(map_pose)
        return self.last_fix

    def lost(self) -> bool:
        """The ZED has been rejected for longer than hold_after: the filter is guessing."""
        st = self.ekf.stats
        return self.ekf.initialised and st.last_odom_ok is not None and self.ekf.t - st.last_odom_ok > self.hold_after

    def summary(self, raw_pose: Optional[Pose]) -> str:
        e, st = self.ekf, self.ekf.stats
        sp, sy = e.std()
        diff = ''
        if raw_pose is not None:
            diff = (f'differs from the raw pose by {math.dist(e.pose[:2], raw_pose[:2]):.2f} m, '
                    f'{math.degrees(abs(wrap(e.pose[2] - raw_pose[2]))):.1f} deg; ')
        return (f'EKF {diff}std {sp:.2f} m, {math.degrees(sy):.1f} deg; ZED steps ok {st.odom_ok}, rejected '
                f'{st.odom_rejected}, resyncs {st.odom_resyncs}; map fixes ok {st.loc_ok}, rejected {st.loc_rejected}, '
                f'forced {st.loc_forced}; gyro bias {math.degrees(e.s[B]):+.2f} deg/s')
