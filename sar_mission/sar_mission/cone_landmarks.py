"""Red traffic cones as landmarks for localisation (8 Dec 2026).

The arena's 4 red cones stay where the scan has them on run day. A cone is easy to find in the ZED colour image even
where stereo depth fails (plain walls, small objects), and its place in the image gives:
  - its direction: the image column, to a fraction of a degree;
  - its distance, two ways, neither needing stereo depth:
      top:  the cone (0.66 m) is taller than the camera (0.15 m), so its tip is ABOVE the horizon. The ray through
            the tip meets the level plane at the cone's height right above the cone's centre. Per pixel this is ~3x
            more precise than the base, and red floor lines or a red mat under the cone don't affect it.
      base: the ray through the lowest red pixel meets the floor at the front edge of the cone's base plate.
    Both must agree (cone_ok); the fix uses their precision-weighted mean.
Which cone: the mapped cone nearest to where the car's current estimate (AMCL) puts the sighting. Two cones in
view also have to be as far apart as the two mapped ones, which catches a wrong match without trusting the estimate.
Car pose from the matches: two or more cones give position and heading (2D Procrustes); one cone gives position
from the heading prior (AMCL's, or the last good one + odometry).
Red mats and red floor lines are the same red, but they lie flat: only blobs reaching above the horizon count.

Cone positions: measured 8 Dec from the arena scan (courtmap.glb; tools/mapping/render_topdown.py +
scan_obstacles.py), arena frame (origin court centre, +x right, +y towards the front wall). Each is also in the
AMCL map. Pure numpy/OpenCV, no ROS: zone_fix.py runs it on the frames it already gets.
"""

import dataclasses
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sar_mission.depth_scan import FloorPlane
from sar_mission.zone_landmarks import horizon_row, wrap

# Cone red, OpenCV HSV. Scan texture: H 173-9, S 171-193, V 170-182 (top view, lit evenly); the camera sees them
# darker in shadow, hence V from 60.
CONE_HSV = [((0, 110, 60), (9, 255, 255)), ((168, 110, 60), (179, 255, 255))]
CONE_HEIGHT = 0.64        # m, tip; scan: 0.658-0.676 at the very top, p95 0.62 (the thin tip barely shows)
CONE_BASE_R = 0.17        # m, half the base plate (0.34-0.36 square in the scan)

# Arena frame (m), from the 8 Dec scan (obstacles.json: cone0, cone3, cone4, cone8)
DEFAULT_CONES: Dict[str, Tuple[float, float]] = {
    'cone_fl': (-0.78, 2.93),    # front half, left of centre
    'cone_l': (-2.05, 0.92),     # left, just in front of the half-way mark
    'cone_r': (1.49, 0.57),      # right of centre
    'cone_br': (1.71, -2.01),    # back right, in the right service box
}


@dataclass
class ConeSighting:
    fwd: float                  # cone centre ahead of the camera (m, on the floor)
    left: float                 # ... and to its left (m)
    range_top: float            # distance from the tip (nan if the tip isn't in view)
    range_base: float           # distance from the base (nan if the base isn't in view)
    u: float                    # image column of the cone's axis
    v_top: float
    v_base: float
    height_px: float
    complete: bool              # tip and base both in the image, not touching its sides
    depth_range: float = float('nan')   # distance from the ZED's stereo depth (with_depth()), nan if none

    @property
    def range(self) -> float:
        return math.hypot(self.fwd, self.left)

    @property
    def bearing(self) -> float:
        return math.atan2(self.left, self.fwd)


def cone_mask(hsv: np.ndarray, ranges=None) -> np.ndarray:
    import cv2
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in (ranges or CONE_HSV):
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return m


def pixel_to_level_plane(u: float, v: float, K: Sequence[float], floor: FloorPlane, z: float
                         ) -> Optional[Tuple[float, float]]:
    """Where the ray through pixel (u, v) meets the level plane z m above the floor -> (fwd, left), or None if it
    never does in front of the camera. z = 0 is the floor (as zone_landmarks.pixels_to_ground)."""
    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    nd = float(d @ floor.normal)
    if abs(nd) < 1e-9:
        return None
    t = (z - floor.height) / nd               # points on the plane: n . p = z - h
    if t <= 0:
        return None
    p = d * t
    f_ax, r_ax = floor.ground_axes()
    return float(p @ f_ax), float(-(p @ r_ax))


def project(fwd: float, left: float, z: float, K: Sequence[float], floor: FloorPlane) -> Optional[Tuple[float, float]]:
    """A point (fwd, left) on the car's ground frame, z m above the floor -> image (u, v); None if behind."""
    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    f_ax, r_ax = floor.ground_axes()
    p = (z - floor.height) * floor.normal + fwd * f_ax - left * r_ax
    if p[2] <= 1e-3:
        return None
    return fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy


def _row_width(rows: np.ndarray) -> float:
    """Median number of mask pixels per image row (the blob's width there)."""
    counts = np.bincount(rows - rows.min())
    return float(np.median(counts[counts > 0]))


def _base_above_line(blob: np.ndarray, x0: int, y0: int, u_axis: float, hz: float, v_base: float,
                     max_run_px: float, half: float = 1.0) -> float:
    """The cone's base row, walking down from the horizon along the axis: the last row before the red run through
    the axis gets wider than max_run_px (a floor line the cone stands on or in front of) or the blob leaves the
    body's columns (axis +- half px). 10 Dec: red lines under / in front of cones made the base read 0.4-1.5 m nearer than the tip
    (tip 3.22 base 2.29, tip 3.87 base 2.33), so no cone beyond ~2.5 m was ever clean."""
    h, w = blob.shape
    c = int(round(u_axis)) - x0
    if not (0 <= c < w):
        return v_base
    r0 = max(0, int(math.ceil(hz)) - y0)
    k = int(math.ceil(half))
    last = None
    for r in range(r0, h):
        row = blob[r]
        win = np.nonzero(row[max(0, c - k):c + k + 1])[0]
        if win.size == 0:
            break                                          # the blob left the body's columns: base = the row above
        cc = max(0, c - k) + int(win[np.argmin(np.abs(win + max(0, c - k) - c))])   # the set pixel nearest the axis
        lo = cc
        while lo > 0 and row[lo - 1]:
            lo -= 1
        hi = cc
        while hi < w - 1 and row[hi + 1]:
            hi += 1
        if hi - lo + 1 > max_run_px and last is not None:
            break                                          # a floor line: the cone ended above it
        last = r
    return float(y0 + last) if last is not None else v_base


def detect_cones(bgr: np.ndarray, K: Sequence[float], floor: FloorPlane, height: float = CONE_HEIGHT,
                 base_r: float = CONE_BASE_R, min_height_px: int = 12, max_range: float = 6.0,
                 tip_px: float = 2.0, base_px: float = 1.5, body_r_low: float = 0.11, taper: float = 0.75,
                 line_factor: float = 2.5) -> List[ConeSighting]:
    """Red cones standing in view -> sightings, nearest first. tip_px / base_px: how many pixels the tip / base
    row is typically off (the thin tip barely shows), for weighting the two distances. body_r_low: the cone body's
    radius 15-40 % of the way up from the base (for the width check); taper: the upper part must be at most this
    fraction of the lower part's width. line_factor: below the horizon, a row whose red run through the cone's axis
    is wider than line_factor x the base plate's width at the tip's distance is a floor line, not the cone: the base
    is taken above it (_base_above_line; 0 = off)."""
    import cv2
    h_img, w_img = bgr.shape[:2]
    m = cone_mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8))       # bridge a cone's white band
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if h < min_height_px or area < 0.15 * min_height_px ** 2:
            continue
        hz = horizon_row(K, floor, x + w / 2)
        if not (y < hz - 2 and y + h - 1 > hz + 2):       # must stand up through the horizon: not a flat mat/line
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        ys, xs = ys + y, xs + x
        above = ys < hz
        if above.sum() < 6:
            continue
        # the cone's axis: the median column of its part above the horizon (a red line or mat underneath doesn't
        # reach up there); the base = the lowest red pixel within the body's columns
        body_u = xs[above]
        u_axis = float(np.median(body_u))
        half = max(2.0, 0.5 * (np.percentile(body_u, 95) - np.percentile(body_u, 5)))
        top_rows = ys[above] <= ys[above].min() + 2
        u_tip, v_tip = float(np.mean(body_u[top_rows])), float(ys[above].min())
        near_axis = np.abs(xs - u_axis) <= half + 2
        v_base = float(ys[near_axis].max())
        complete = (y > 0) and (y + h < h_img) and (x > 0) and (x + w < w_img)
        # distance from the tip: the ray meets the plane at the cone's height above its centre
        tip = pixel_to_level_plane(u_tip, v_tip, K, floor, height) if y > 0 else None
        if tip is not None and line_factor > 0:
            v_base = _base_above_line(lab[y:y + h, x:x + w] == i, x, y, u_axis, hz, v_base,
                                      line_factor * K[0] * 2 * base_r / max(math.hypot(*tip), 0.3), half + 2)
        # distance from the base: the ray meets the floor at the base plate's front edge -> + base_r to the centre
        base = pixel_to_level_plane(u_axis, v_base + 0.5, K, floor, 0.0) if y + h < h_img else None
        if base is not None:
            r = math.hypot(*base)
            base = (base[0] * (r + base_r) / r, base[1] * (r + base_r) / r) if r > 1e-6 else None
        r_top = math.hypot(*tip) if tip else float('nan')
        r_base = math.hypot(*base) if base else float('nan')
        if tip and base:
            # precision weights: a pixel moves the tip estimate by ~r^2 / (f (H - h)), the base by ~r^2 / (f h)
            wt = ((height - floor.height) / tip_px) ** 2
            wb = (floor.height / base_px) ** 2
            fwd = (wt * tip[0] + wb * base[0]) / (wt + wb)
            left = (wt * tip[1] + wb * base[1]) / (wt + wb)
        elif tip or base:
            fwd, left = tip or base
        else:
            continue
        if math.hypot(fwd, left) > max_range:
            continue
        # shape: a cone tapers (narrow top, wide bottom) and its lower part is about as wide as a cone's body at
        # that distance. A door frame or a red pole is as thin at the bottom as at the top (8 Dec: the red door
        # frame in the session1 photos).
        span = v_base - v_tip
        if span < min_height_px:
            continue
        rows = ys[near_axis]
        cols = xs[near_axis]
        low = (rows >= v_tip + 0.6 * span) & (rows <= v_tip + 0.85 * span)
        high = (rows >= v_tip + 0.1 * span) & (rows <= v_tip + 0.3 * span)
        if low.sum() < 3 or high.sum() < 3:
            continue
        w_low, w_high = _row_width(rows[low]), _row_width(rows[high])
        expected = K[0] * 2 * body_r_low / math.hypot(fwd, left)
        if w_high > taper * w_low or not (0.45 * expected <= w_low <= 2.2 * expected):
            continue
        out.append(ConeSighting(fwd, left, r_top, r_base, u_axis, v_tip, v_base, float(h), complete))
    out.sort(key=lambda s: s.range)
    return out


CONE_BODY_R = 0.13         # m, the cone body's radius just above the base plate (tapers to ~0 at the tip)


def depth_range(s: ConeSighting, depth: np.ndarray, K: Sequence[float], floor: FloorPlane, scale: float = 1.0,
                half_w: int = 2, min_px: int = 8) -> Optional[float]:
    """The cone centre's distance on the floor from stereo depth, or None: the median depth along the cone's axis
    20-60 % of the way up from its base (sharp, wide, above any mat), each point put on the floor plane, plus the
    body's radius at that height (the depth is of the front surface). `scale` = depth width / rgb width."""
    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    span = s.v_base - s.v_top
    v0, v1 = s.v_top + 0.4 * span, s.v_top + 0.8 * span
    r0, r1 = int(round(v0 * scale)), int(round(v1 * scale)) + 1
    c0, c1 = int(round(s.u * scale)) - half_w, int(round(s.u * scale)) + half_w + 1
    h, w = depth.shape[:2]
    if r0 < 0 or c0 < 0 or r1 > h or c1 > w or r1 <= r0:
        return None
    z = depth[r0:r1, c0:c1].astype(float)
    rows = np.broadcast_to(((np.arange(r0, r1) + 0.5) / scale - 0.5)[:, None], z.shape)   # in rgb pixels
    ok = np.isfinite(z) & (z > 0.2)
    if ok.sum() < min_px:
        return None
    z, rows = z[ok], rows[ok]
    pts = np.stack([(s.u - cx) / fx * z, (rows - cy) / fy * z, z], 1)
    n = np.asarray(floor.normal, float)
    up = pts @ n + floor.height                         # each point's height above the floor
    horiz = np.linalg.norm(pts - (pts @ n)[:, None] * n[None, :], axis=1)
    r_body = CONE_BODY_R * np.clip(1.0 - up / CONE_HEIGHT, 0.0, 1.0)
    return float(np.median(horiz + r_body))


def with_depth(s: ConeSighting, r_depth: Optional[float], max_rel: float = 0.35) -> ConeSighting:
    """The sighting moved to the stereo distance (same bearing) if it is within max_rel of the image-row distance
    (further off: the depth hit something else, e.g. a standee in front), else unchanged."""
    r = s.range
    if r_depth is None or not (r > 1e-6) or abs(r_depth - r) > max_rel * r:
        return s
    k = r_depth / r
    return dataclasses.replace(s, fwd=s.fwd * k, left=s.left * k, depth_range=float(r_depth))


def cone_ok(s: ConeSighting, max_range: float = 4.0, max_mismatch: float = 0.2, rel_mismatch: float = 0.12,
            tip_only_range: float = 0.0) -> Tuple[bool, str]:
    """Good enough to locate the car from: whole cone in view, within max_range, and the tip and base distances
    agree (within max_mismatch m or rel_mismatch of the range, whichever is larger).
    tip_only_range > 0: if they don't agree but the tip is in view within this range, the cone is still usable
    from its tip alone ('clean (tip only ...)': use tip_only(s)). With the camera 0.14 m up, one pixel moves the base
    distance ~4x as much as the tip's (r^2 / (f h) vs r^2 / (f (H - h))), and a 0.5 deg pitch error moves the
    base ~0.4 m at 2.5 m; red floor lines under the cone make it worse."""
    if not s.complete:
        return False, 'cone cut off by the image edge'
    if s.range > max_range:
        return False, f'cone {s.range:.1f} m away (> {max_range:.1f})'
    tol = max(max_mismatch, rel_mismatch * s.range)
    if not abs(s.range_top - s.range_base) <= tol and not math.isfinite(s.depth_range):   # (nan fails too)
        if tip_only_range > 0 and math.isfinite(s.range_top) and s.range_top <= tip_only_range:
            return True, f'clean (tip only: tip {s.range_top:.2f} m, base {s.range_base:.2f} m)'
        return False, f'tip says {s.range_top:.2f} m, base {s.range_base:.2f} m (red underneath it?)'
    return True, 'clean'


def tip_only(s: ConeSighting) -> ConeSighting:
    """The sighting moved to its tip distance (same bearing): for a cone_ok 'tip only' verdict."""
    r = s.range
    if not (math.isfinite(s.range_top) and r > 1e-6):
        return s
    k = s.range_top / r
    return dataclasses.replace(s, fwd=s.fwd * k, left=s.left * k)


def to_arena(pose: Tuple[float, float, float], fwd: float, left: float) -> Tuple[float, float]:
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * fwd - s * left, y + s * fwd + c * left


def match_cones(sightings: Sequence[ConeSighting], pose: Tuple[float, float, float], cones: Dict[str, Tuple[float, float]],
                pos_sd: float = 0.3, base_gate: float = 0.5, per_m: float = 0.15
                ) -> List[Tuple[ConeSighting, str, Tuple[float, float]]]:
    """Pair each sighting with the mapped cone nearest to where `pose` puts it, if within base_gate + pos_sd +
    per_m * range (heading errors grow with range), and no other cone is nearly as close. One mapped cone takes at
    most one sighting (the nearest)."""
    out, taken = [], set()
    for s in sorted(sightings, key=lambda q: q.range):
        px, py = to_arena(pose, s.fwd, s.left)
        d = sorted((math.hypot(cx - px, cy - py), name) for name, (cx, cy) in cones.items() if name not in taken)
        if not d:
            break
        gate = base_gate + pos_sd + per_m * s.range
        if d[0][0] > gate or (len(d) > 1 and d[1][0] < 1.5 * d[0][0] + 0.2):
            continue
        taken.add(d[0][1])
        out.append((s, d[0][1], cones[d[0][1]]))
    return out


def pairs_consistent(matches, tol: float = 0.3, rel: float = 0.12) -> bool:
    """Every two matched cones are as far apart in view as on the map: a wrong match shows up here even when the
    pose estimate that made it is wrong."""
    for i in range(len(matches)):
        for j in range(i + 1, len(matches)):
            (a, _, pa), (b, _, pb) = matches[i], matches[j]
            seen = math.hypot(a.fwd - b.fwd, a.left - b.left)
            mapped = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            if abs(seen - mapped) > max(tol, rel * mapped):
                return False
    return True


def pose_from_cones(matches, prior_yaw: float, max_yaw_change: float = math.radians(30)
                    ) -> Optional[Tuple[float, float, float, bool, float]]:
    """Car pose from matched cones -> (x, y, yaw, yaw_from_cones, rms residual m), or None.
    2+ cones: the rigid 2D fit of the car-frame points onto the map (heading too), unless that heading is more than
    max_yaw_change from the prior (then the prior heading is kept). 1 cone: position from the prior heading."""
    if not matches:
        return None
    q = np.array([(s.fwd, s.left) for s, _, _ in matches])
    p = np.array([xy for _, _, xy in matches], float)
    yaw, from_cones = prior_yaw, False
    if len(matches) >= 2:
        qc, pc = q - q.mean(0), p - p.mean(0)
        a = math.atan2(float(np.sum(qc[:, 0] * pc[:, 1] - qc[:, 1] * pc[:, 0])), float(np.sum(qc * pc)))
        if abs(wrap(a - prior_yaw)) <= max_yaw_change:
            yaw, from_cones = a, True
    c, sn = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -sn], [sn, c]])
    t = (p - q @ R.T).mean(0)
    rms = float(np.sqrt(np.mean(np.sum((q @ R.T + t - p) ** 2, axis=1))))
    return float(t[0]), float(t[1]), wrap(yaw), from_cones, rms


def localise_from_cones(sightings: Sequence[ConeSighting], cones: Dict[str, Tuple[float, float]],
                        prior: Tuple[float, float, float], max_cones: int = 3, max_rms: float = 0.25,
                        yaw_weight: float = 1.0) -> Optional[Tuple[float, float, float, float, list]]:
    """Two or more cones in view, no trust in the prior's position: try every assignment of (up to max_cones of)
    the sightings to distinct mapped cones whose spacing matches the map, fit the pose for each (heading from the
    cones), and keep the fits with rms <= max_rms. Of those, the one closest to the prior (m + yaw_weight * rad)
    wins -> (x, y, yaw, rms, matches), or None. The prior only chooses between candidates that all fit (e.g. the
    two mirror poses two cones allow), so AMCL being a metre or two off doesn't matter.
    (8 Dec: with the premap's poses ~0.3-0.9 m and 12 deg off, nearest-cone matching picked wrong cones.)"""
    from itertools import permutations
    seen = sorted(sightings, key=lambda s: s.range)[:max_cones]
    if len(seen) < 2:
        return None
    best = None
    names = list(cones)
    for combo in permutations(names, len(seen)):
        m = [(s, n, cones[n]) for s, n in zip(seen, combo)]
        if not pairs_consistent(m):
            continue
        q = np.array([(s.fwd, s.left) for s in seen])
        p = np.array([cones[n] for n in combo], float)
        qc, pc = q - q.mean(0), p - p.mean(0)
        yaw = math.atan2(float(np.sum(qc[:, 0] * pc[:, 1] - qc[:, 1] * pc[:, 0])), float(np.sum(qc * pc)))
        c, sn = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -sn], [sn, c]])
        t = (p - q @ R.T).mean(0)
        rms = float(np.sqrt(np.mean(np.sum((q @ R.T + t - p) ** 2, axis=1))))
        if rms > max_rms:
            continue
        cost = math.hypot(t[0] - prior[0], t[1] - prior[1]) + yaw_weight * abs(wrap(yaw - prior[2]))
        if best is None or cost < best[0]:
            best = (cost, float(t[0]), float(t[1]), wrap(yaw), rms, m)
    return None if best is None else best[1:]


RANGE_SD_PER_M2 = 0.05     # m of range sd per m^2 of range: a cone's distance comes from its image row, and a
                           # pitch error of ~0.4 deg moves it by ~0.05 r^2 m (9 Dec: cone_l read 0.65 m short at
                           # 3.49 m; that fix pulled the EKF 0.6 m and drive 1 into a standee)


DEPTH_SD_BASE, DEPTH_SD_FRAC = 0.03, 0.03


def cone_fix_std(matches) -> Tuple[float, float]:
    """(position sd m, heading sd rad) of a cone fix from these (sighting, name, map xy) matches, growing with the
    range of the farthest cone: ~0.10 m / 2 deg up close (FIX_STD 'cones'), 0.61 m at 3.5 m. One cone: at least
    0.25 m, heading from the prior (15 deg). Two or more: the heading error is the far cone's range error over the
    cones' spacing."""
    # stereo depth (with_depth()): ~1-2 % at these ranges -> 0.03 m + 3 % instead of the image-row model
    rng = max(DEPTH_SD_BASE + DEPTH_SD_FRAC * s.range if math.isfinite(getattr(s, "depth_range", math.nan))
              else RANGE_SD_PER_M2 * s.range ** 2 for s, _, _ in matches)
    if len(matches) < 2:
        return math.hypot(0.25, rng), math.radians(15.0)
    xy = np.array([m[2] for m in matches], float)
    sep = max(float(np.max(np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1)))), 0.5)
    return math.hypot(0.10, rng), max(math.radians(2.0), math.atan2(rng, sep))


def cone_decision(amcl_xy: Tuple[float, float], amcl_sd: float, fix_xy: Tuple[float, float], n_cones: int,
                  rms: float, max_sd: float = 0.6, max_disagree: float = 0.5, max_lost_sd: float = 1.5,
                  max_rms: float = 0.25) -> Tuple[str, str]:
    """keep / reset / restart from a cone fix (zone_landmarks.reset_decision's rules). A fix whose cones don't fit
    the map together (rms > max_rms) is not used."""
    if n_cones >= 2 and rms > max_rms:
        return 'keep', f'cones fit the map badly (rms {rms:.2f} m)'
    d = math.hypot(fix_xy[0] - amcl_xy[0], fix_xy[1] - amcl_xy[1])
    if amcl_sd > max_lost_sd:
        return 'restart', f'AMCL lost (sd {amcl_sd:.2f} m)'
    if amcl_sd > max_sd:
        return 'reset', f'AMCL unsure (sd {amcl_sd:.2f} m)'
    if d > max_disagree:
        return 'reset', f'AMCL {d:.2f} m from the cone fix'
    return 'keep', f'AMCL agrees ({d:.2f} m)'


def load_cones(path: str) -> Dict[str, Tuple[float, float]]:
    """Cone positions: a JSON {name: [x, y]} (arena frame), or scan_obstacles.py's obstacles.json (its 'cone'
    entries). Missing / empty path -> DEFAULT_CONES."""
    path = os.path.expanduser(path or '')
    if not path or not os.path.exists(path):
        return dict(DEFAULT_CONES)
    d = json.load(open(path))
    if isinstance(d, dict) and 'obstacles' in d:
        return {o['id']: tuple(o['centre_arena']) for o in d['obstacles'] if o.get('kind') == 'cone'}
    return {k: (float(v[0]), float(v[1])) for k, v in d.items()}
