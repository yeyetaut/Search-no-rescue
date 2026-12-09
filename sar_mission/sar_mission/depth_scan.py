"""Turn a ZED depth image into a 2D obstacle "laser scan" (no LiDAR on the car).

Each depth pixel is back-projected to 3D with the camera intrinsics. Its height above the FLOOR PLANE is
measured, and points between min_height and max_height are kept (this removes the floor and anything
above the car). For every image column the nearest kept point becomes one scan beam.

The floor plane comes from fit_floor_plane() (RANSAC on a depth frame taken while the car stands on open
floor), so a camera that is tilted a few degrees no longer sees the far floor as an obstacle: with a
level-camera assumption a 2 deg downward tilt puts the floor 5 cm "high" at only 1.4 m.

The camera mount doesn't move, so a good fit is saved to a file (save_floor) and reused when the start-up
fit fails (load_floor), e.g. when the car starts in a corner with shiny, depth-less floor in front of it.

Textureless surfaces (a plain wall or box) give the ZED no depth at all (+inf = "no match"), so they never
show up as points. The textured floor in front of them does, though: where the floor stops short and
nothing valid comes after it, FloorEndCheck puts an obstacle where the floor ends.
"""

import json
import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class FloorPlane:
    """Floor in the camera optical frame (x right, y down, z forward): height(P) = normal . P + height.

    normal: unit vector pointing UP (from the floor towards the camera). height: camera above floor (m).
    """
    normal: np.ndarray
    height: float

    @staticmethod
    def level(cam_height: float) -> 'FloorPlane':
        return FloorPlane(np.array([0.0, -1.0, 0.0]), float(cam_height))

    @property
    def pitch_down_deg(self) -> float:
        """Camera tilt towards the floor (positive = looking down)."""
        return math.degrees(math.asin(float(np.clip(-self.normal[2], -1.0, 1.0))))

    @property
    def roll_deg(self) -> float:
        return math.degrees(math.atan2(float(self.normal[0]), float(-self.normal[1])))

    def to_dict(self) -> dict:
        return {'normal': [float(v) for v in self.normal], 'height': float(self.height),
                'pitch_down_deg': round(self.pitch_down_deg, 2), 'roll_deg': round(self.roll_deg, 2)}

    @staticmethod
    def from_dict(d: dict) -> 'FloorPlane':
        n = np.asarray(d['normal'], dtype=np.float64)
        return FloorPlane(n / np.linalg.norm(n), float(d['height']))

    def ground_axes(self) -> Tuple[np.ndarray, np.ndarray]:
        """Unit forward and right vectors lying in the floor plane (camera z and x projected onto it)."""
        n = self.normal
        fwd = np.array([0.0, 0.0, 1.0]) - n[2] * n
        fwd /= np.linalg.norm(fwd)
        right = np.array([1.0, 0.0, 0.0]) - n[0] * n
        right -= right.dot(fwd) * fwd
        right /= np.linalg.norm(right)
        return fwd, right


def planes_agree(a: FloorPlane, b: FloorPlane, max_deg: float = 3.0, max_dh: float = 0.03) -> bool:
    """True if two floor fits differ by at most max_deg in tilt and max_dh in camera height."""
    ang = math.degrees(math.acos(float(np.clip(a.normal.dot(b.normal), -1.0, 1.0))))
    return ang <= max_deg and abs(a.height - b.height) <= max_dh


def blend_planes(old: FloorPlane, new: FloorPlane, alpha: float) -> FloorPlane:
    """Move `old` a share `alpha` (0..1) of the way towards `new`."""
    n = (1.0 - alpha) * old.normal + alpha * new.normal
    return FloorPlane(n / np.linalg.norm(n), (1.0 - alpha) * old.height + alpha * new.height)


def median_plane(fits) -> FloorPlane:
    n = np.median([f.normal for f in fits], axis=0)
    return FloorPlane(n / np.linalg.norm(n), float(np.median([f.height for f in fits])))


def save_floor(path: str, plane: FloorPlane, note: str = '') -> None:
    """Write the floor calibration to `path` (JSON), atomically."""
    path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    d = plane.to_dict()
    if note:
        d['note'] = note
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(d, f, indent=2)
    os.replace(tmp, path)


def load_floor(path: str, cam_height: float, max_tilt_deg: float = 15.0,
               height_tolerance: float = 0.15) -> Optional[FloorPlane]:
    """Saved calibration, or None if missing, unreadable or not believable (same limits as the live fit)."""
    try:
        with open(os.path.expanduser(path)) as f:
            plane = FloorPlane.from_dict(json.load(f))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not np.all(np.isfinite(plane.normal)) or not math.isfinite(plane.height):
        return None
    if -plane.normal[1] < math.cos(math.radians(max_tilt_deg)) or abs(plane.height - cam_height) > height_tolerance:
        return None
    return plane


COL_STEP = 8        # depth_to_scan's default column step: one scan beam per 8 image columns


def scan_columns(width: int, col_step: int = COL_STEP) -> np.ndarray:
    """Image columns the scan beams come from (depth_to_scan and anything merged into its ranges)."""
    return np.arange(0, width, col_step, dtype=np.float32)


def uniform_scan(ranges, angles) -> Tuple[np.ndarray, float, float]:
    """(ranges, angle_min, angle_increment): the scan on evenly spaced angles, ascending (right to left), as
    sensor_msgs/LaserScan needs. The scan's beams are evenly spaced in image columns, not in angle; each new
    beam takes the range of the nearest original beam."""
    a = np.asarray(angles, dtype=np.float64)
    r = np.asarray(ranges, dtype=np.float32)
    order = np.argsort(a)
    a, r = a[order], r[order]
    n = len(a)
    if n < 2:
        return r, float(a[0]) if n else 0.0, 0.0
    u = np.linspace(a[0], a[-1], n)
    idx = np.clip(np.searchsorted(a, u), 1, n - 1)
    idx = np.where(u - a[idx - 1] < a[idx] - u, idx - 1, idx)
    return r[idx], float(a[0]), float((a[-1] - a[0]) / (n - 1))


def _to_floor(x: np.ndarray, y: np.ndarray, z: np.ndarray, floor: 'FloorPlane') -> Tuple[np.ndarray, np.ndarray]:
    """(height above the floor, range along the floor) of optical-frame points."""
    n = floor.normal
    fwd_ax, right_ax = floor.ground_axes()
    with np.errstate(invalid='ignore'):
        height = n[0] * x + n[1] * y + n[2] * z + floor.height
        rg = np.hypot(fwd_ax[0] * x + fwd_ax[1] * y + fwd_ax[2] * z,
                      right_ax[0] * x + right_ax[1] * y + right_ax[2] * z)
    return height, rg


def _back_project(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                  row_step: int, col_step: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subsampled X, Y, Z grids in the optical frame (Z = depth; invalid pixels keep their bad value)."""
    z = depth[::row_step, ::col_step].astype(np.float32)
    rows = np.arange(0, depth.shape[0], row_step, dtype=np.float32)[:, None]
    cols = scan_columns(depth.shape[1], col_step)[None, :]
    with np.errstate(invalid='ignore'):
        x = (cols - cx) * z / fx
        y = (rows - cy) * z / fy
    return x, y, z


def fit_floor_plane(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                    cam_height_guess: float, max_tilt_deg: float = 15.0, max_height_error: float = 0.15,
                    max_range: float = 4.0, inlier_tol: float = 0.02, min_inlier_frac: float = 0.3,
                    iters: int = 200, step: int = 8, rng: Optional[np.random.Generator] = None
                    ) -> Optional[FloorPlane]:
    """RANSAC a floor plane from the lower half of one depth frame. None if no believable floor.

    Candidate planes must be within max_tilt_deg of level and put the camera within max_height_error of
    cam_height_guess, so walls and box tops are never mistaken for the floor. The winner is refined by
    least squares on its inliers. min_inlier_frac: share of the valid lower-half pixels that must be floor.
    """
    rng = rng or np.random.default_rng(0)
    pts = _lower_half_points(depth, fx, fy, cx, cy, step, max_range)
    px, py, pz = pts[:, 0], pts[:, 1], pts[:, 2]
    if len(pts) < 30:
        return None

    cos_max_tilt = math.cos(math.radians(max_tilt_deg))
    best_n, best_d, best_count = None, None, 0
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if n[1] > 0:                      # make it point up (optical y is down)
            n = -n
        d = -n.dot(a)                     # plane: n.P + d = 0, d = camera height above it
        if -n[1] < cos_max_tilt or abs(d - cam_height_guess) > max_height_error:
            continue
        count = int((np.abs(px * n[0] + py * n[1] + pz * n[2] + d) < inlier_tol).sum())
        if count > best_count:
            best_n, best_d, best_count = n, d, count
    if best_n is None or best_count < min_inlier_frac * len(pts):
        return None

    return _lsq_plane(pts[np.abs(px * best_n[0] + py * best_n[1] + pz * best_n[2] + best_d) < inlier_tol])


def _lower_half_points(depth, fx, fy, cx, cy, step, max_range) -> np.ndarray:
    h = depth.shape[0]
    x, y, z = _back_project(depth[h // 2:], fx, fy, cx, cy - h // 2, step, step)
    with np.errstate(invalid='ignore'):
        valid = np.isfinite(z) & (z > 0.1) & (z < max_range)
    return np.stack([x[valid], y[valid], z[valid]], axis=1).astype(np.float64)


def _lsq_plane(inl: np.ndarray) -> FloorPlane:
    """Least-squares plane through points (normal pointing up)."""
    centroid = inl.mean(axis=0)
    q = inl - centroid
    n = np.linalg.eigh(q.T.dot(q))[1][:, 0]  # direction of least spread = plane normal
    if n[1] > 0:
        n = -n
    return FloorPlane(n, float(-n.dot(centroid)))


def refine_floor_plane(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float, current: FloorPlane,
                       inlier_tol: float = 0.03, max_range: float = 4.0, step: int = 8,
                       min_points: int = 50) -> Optional[FloorPlane]:
    """Cheap re-fit near a plane we already trust: least squares on the pixels within inlier_tol of it.
    ~1 ms instead of a full RANSAC. None if too few floor pixels are in view (a box or wall fills it)."""
    pts = _lower_half_points(depth, fx, fy, cx, cy, step, max_range)
    if len(pts) < min_points:
        return None
    inl = pts[np.abs(pts.dot(current.normal) + current.height) < inlier_tol]
    return _lsq_plane(inl) if len(inl) >= min_points else None


def floor_from_gravity(up: np.ndarray, cam_height: float, depth: Optional[np.ndarray] = None, fx: float = 0.0,
                       fy: float = 0.0, cx: float = 0.0, cy: float = 0.0, band: float = 0.05,
                       min_points: int = 30, max_tilt_deg: float = 15.0) -> Optional[FloorPlane]:
    """Floor plane from the IMU: `up` = the measured specific force (accelerometer, car standing still) turned
    into the depth optical frame. Its direction is the floor normal, whatever the floor looks like: the court's
    shiny wood gives the ZED depth on only ~20 % of the lower image (4 Dec), so RANSAC fits fail there.

    The camera height comes from the depth that IS there: the median of -n.P over points within `band` of
    cam_height (at least min_points), else cam_height itself. None if `up` isn't believable (tilt > max_tilt).
    """
    n = np.asarray(up, dtype=np.float64)
    norm = float(np.linalg.norm(n))
    if not math.isfinite(norm) or norm < 1e-6:
        return None
    n = n / norm
    if -n[1] < math.cos(math.radians(max_tilt_deg)):     # optical y points down: up must be near -y
        return None
    height = float(cam_height)
    if depth is not None:
        pts = _lower_half_points(depth, fx, fy, cx, cy, 4, 4.0)
        if len(pts):
            h = -pts.dot(n)
            near = h[np.abs(h - cam_height) < band]
            if len(near) >= min_points:
                height = float(np.median(near))
    return FloorPlane(n, height)


class FloorCalibrator:
    """Fits the floor on the first depth frames while the car stands still (median of `frames` fits).

    add() returns True once `plane` is set. After `timeout` s it settles for >= 3 fits; with fewer it uses
    `fallback` (a saved calibration) if given, else a level camera at cam_height. `source` says which:
    'fit', 'saved' or 'level' (fell_back = True for the last two), so a car that starts facing a wall still runs.
    """

    def __init__(self, cam_height: float, frames: int = 10, timeout: float = 10.0, max_tilt_deg: float = 15.0,
                 height_tolerance: float = 0.15, fallback: Optional[FloorPlane] = None):
        self.cam_height, self.frames, self.timeout = cam_height, frames, timeout
        self.max_tilt, self.height_tol = max_tilt_deg, height_tolerance
        self.fallback = fallback
        self.fits = []
        self.plane: Optional[FloorPlane] = None
        self.fell_back = False
        self.source = ''
        self._t0 = None

    def add(self, depth: np.ndarray, fx: float, fy: float, cx: float, cy: float, now: float) -> bool:
        if self.plane is not None:
            return True
        self._t0 = self._t0 if self._t0 is not None else now
        fit = fit_floor_plane(depth, fx, fy, cx, cy, self.cam_height, self.max_tilt, self.height_tol)
        if fit is not None:
            self.fits.append(fit)
        timed_out = now - self._t0 > self.timeout
        if len(self.fits) >= self.frames or (timed_out and len(self.fits) >= 3):
            self.plane, self.source = median_plane(self.fits), 'fit'
        elif timed_out:
            self.fell_back = True
            if self.fallback is not None:
                self.plane, self.source = self.fallback, 'saved'
            else:
                self.plane, self.source = FloorPlane.level(self.cam_height), 'level'
        return self.plane is not None


class FloorRefitter:
    """Keeps improving the floor plane while the car stands still during the run (look pauses, stops).

    With a 'fit' plane, a new fit that agrees with it (planes_agree) nudges it by `alpha`; one that
    disagrees is ignored (a box or wall in view). With a 'saved' or 'level' plane, `needed` fits that agree
    with each other, taken over at least `min_stops` separate stops, replace it outright: fits from one long
    stop see the same view, so they aren't independent. update() returns the new plane, or None.
    """

    def __init__(self, needed: int = 3, alpha: float = 0.2, max_deg: float = 3.0, max_dh: float = 0.03,
                 min_stops: int = 2):
        self.needed, self.alpha, self.max_deg, self.max_dh = needed, alpha, max_deg, max_dh
        self.min_stops = min_stops
        self.pending = []           # (plane, stop id)

    def update(self, current: FloorPlane, source: str, fit: Optional[FloorPlane],
               stop: int = 0) -> Optional[FloorPlane]:
        if fit is None:
            return None
        if source == 'fit':
            if planes_agree(current, fit, self.max_deg, self.max_dh):
                return blend_planes(current, fit, self.alpha)
            return None
        self.pending = [(p, s) for p, s in self.pending if planes_agree(p, fit, self.max_deg, self.max_dh)]
        self.pending.append((fit, stop))
        if len(self.pending) >= self.needed and len({s for _, s in self.pending}) >= self.min_stops:
            plane, self.pending = median_plane([p for p, _ in self.pending]), []
            return plane
        return None


def expected_floor_range(rows: np.ndarray, cols: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                         floor: FloorPlane) -> Tuple[np.ndarray, np.ndarray]:
    """(ground range, depth z) at which each pixel's ray would hit the floor; inf for rays above the horizon."""
    n = floor.normal
    fwd_ax, right_ax = floor.ground_axes()
    dx, dy = (cols - cx) / fx, (rows - cy) / fy                       # ray (dx, dy, 1)
    dot = n[0] * dx + n[1] * dy + n[2]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(dot < -1e-6, floor.height / -dot, np.inf)       # = depth z of the floor hit
        fwd = t * (fwd_ax[0] * dx + fwd_ax[1] * dy + fwd_ax[2])
        lat = t * (right_ax[0] * dx + right_ax[1] * dy + right_ax[2])
        r = np.where(np.isfinite(t), np.hypot(fwd, lat), np.inf)
    return r, t


def floor_end_ranges(z: np.ndarray, height: np.ndarray, r: np.ndarray, exp_r: np.ndarray, exp_z: np.ndarray,
                     end_range: float, floor_tol: float, min_range: float = 0.0, min_rows: int = 3,
                     invalid_frac: float = 0.8) -> np.ndarray:
    """Per column: range where the visible floor stops short of `end_range` with only invalid depth after it.

    Rows are image rows top->bottom (so far->near below the horizon). Only pixels whose ray would meet the
    floor between min_range and end_range are looked at. In each column, L is the farthest such pixel that is
    floor (|height| < floor_tol). If after L there are >= min_rows checked pixels and >= invalid_frac of them
    have no depth (NaN/inf/<= 0), something textureless stands there: the column reports L's range.
    A shiny patch near the car (no depth, then floor again) has floor after it, so it never triggers.
    Columns with no floor at all report inf (that's the blind-view check's job). Returns inf = nothing.
    """
    with np.errstate(invalid='ignore'):
        check = (exp_r < end_range) & (exp_z > min_range + 0.05)
        invalid = ~np.isfinite(z) | (z <= 0)
        is_floor = check & ~invalid & (np.abs(height) < floor_tol)
    R = z.shape[0]
    idx = np.arange(R)[:, None]
    # farthest floor pixel = smallest row index that is floor (rows go far -> near downwards)
    L = np.where(is_floor.any(axis=0), np.argmax(is_floor, axis=0), -1)
    beyond = check & (idx < L[None, :]) & (L[None, :] >= 0)      # checked pixels farther than L
    n_beyond = beyond.sum(axis=0)
    n_inv = (beyond & invalid).sum(axis=0)
    hit = (L >= 0) & (n_beyond >= min_rows) & (n_inv >= invalid_frac * np.maximum(n_beyond, 1))
    cols = np.arange(z.shape[1])
    r_at_L = r[np.clip(L, 0, R - 1), cols]
    return np.where(hit & np.isfinite(r_at_L), r_at_L, np.inf).astype(np.float32)


def depth_to_scan(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                  cam_height: float, min_height: float = 0.05, max_height: float = 1.0,
                  max_range: float = 6.0, row_step: int = 4, col_step: int = COL_STEP, min_points: int = 1,
                  floor: Optional[FloorPlane] = None, min_range: float = 0.0,
                  min_height_slope: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ranges, angles) in the floor plane, one beam per scan_columns() column.

    depth: HxW float array in metres (NaN/inf/<=0 = invalid), optical frame (x right, y down, z forward).
    Angles are positive to the LEFT (ROS convention), 0 = straight ahead. Columns with no obstacle
    get range = inf. floor: fitted floor plane; None = camera level and `cam_height` m above the floor.
    min_points: a column only reports an obstacle if at least this many sampled pixels hit it
    (within 0.3 m of the nearest one) - rejects isolated noisy depth pixels.
    min_range: ignore depth closer than this (ZED2 minimum depth ~0.3 m: closer readings are noise).
    min_height_slope: the obstacle height cut-off grows by this many m per m of range (min_height + slope * r):
    a small tilt error lifts the far floor in proportion to range, so far floor isn't a phantom obstacle while
    low things close by are still seen.
    Plain walls and boxes with no depth at all: merge in FloorEndCheck.ranges().
    """
    floor = floor or FloorPlane.level(cam_height)
    x, y, z = _back_project(depth, fx, fy, cx, cy, row_step, col_step)
    cols = scan_columns(depth.shape[1], col_step)
    height, rg = _to_floor(x, y, z, floor)
    with np.errstate(invalid='ignore'):
        valid = np.isfinite(z) & (z > max(min_range, 0.0)) & (z < max_range)
        keep = valid & (height > min_height + min_height_slope * rg) & (height < max_height)
    r = np.where(keep, rg, np.inf)

    ranges = r.min(axis=0).astype(np.float32)      # nearest obstacle per column
    if min_points > 1:
        support = (r <= ranges[None, :] + 0.3).sum(axis=0)
        ranges = np.where(support >= min_points, ranges, np.inf).astype(np.float32)
    angles = np.arctan2(-(cols - cx), fx)          # fixed per column, left positive
    return ranges, angles.astype(np.float32)


class FloorEndCheck:
    """Plain walls and boxes: the ZED gives them no depth, but the textured floor in front of them stops short.
    ranges() returns, per scan beam, the range where that happens (floor_end_ranges), inf = nothing.

    end_range: only floor up to this ground range is looked at. tol (+ tol_slope * range): how far from the
    plane a pixel may be and still count as floor (use obstacle_min_height_slope). Runs on every row_step-th
    row (default all): near the horizon one row spans tens of cm of floor, so the obstacle scan's coarser rows
    would leave too few to judge a far wall by. The per-pixel floor geometry depends only on the plane,
    intrinsics and image size, so it is cached and only the rows that can see floor within end_range are read.
    """

    def __init__(self, end_range: float = 3.0, tol: float = 0.04, tol_slope: float = 0.0, min_rows: int = 3,
                 invalid_frac: float = 0.8, row_step: int = 1, col_step: int = COL_STEP, min_range: float = 0.0):
        self.end_range, self.tol, self.tol_slope = end_range, tol, tol_slope
        self.min_rows, self.invalid_frac, self.min_range = min_rows, invalid_frac, min_range
        self.row_step, self.col_step = max(1, int(row_step)), col_step
        self._key, self._geo = None, None

    def _geometry(self, shape, fx, fy, cx, cy, floor):
        key = (shape, fx, fy, cx, cy, tuple(float(v) for v in floor.normal), float(floor.height))
        if key != self._key:
            rows = np.arange(0, shape[0], self.row_step, dtype=np.float32)[:, None]
            cols = scan_columns(shape[1], self.col_step)[None, :]
            exp_r, exp_z = expected_floor_range(rows, cols, fx, fy, cx, cy, floor)
            with np.errstate(invalid='ignore'):
                used = ((exp_r < self.end_range) & (exp_z > self.min_range + 0.05)).any(axis=1)
            if used.any():
                i0, i1 = int(np.argmax(used)), len(used) - int(np.argmax(used[::-1]))
            else:
                i0 = i1 = 0
            self._geo = (i0 * self.row_step, i1 * self.row_step, exp_r[i0:i1], exp_z[i0:i1])
            self._key = key
        return self._geo

    def ranges(self, depth: np.ndarray, fx: float, fy: float, cx: float, cy: float,
               floor: FloorPlane) -> np.ndarray:
        r0, r1, exp_r, exp_z = self._geometry(depth.shape, fx, fy, cx, cy, floor)
        n_beams = len(scan_columns(depth.shape[1], self.col_step))
        if r1 <= r0:
            return np.full(n_beams, np.inf, np.float32)
        x, y, z = _back_project(depth[r0:r1], fx, fy, cx, cy - r0, self.row_step, self.col_step)
        height, rg = _to_floor(x, y, z, floor)
        with np.errstate(invalid='ignore'):
            tol = self.tol + self.tol_slope * rg           # NaN where there's no depth: never floor
        return floor_end_ranges(z, height, rg, exp_r, exp_z, self.end_range, tol, self.min_range,
                                self.min_rows, self.invalid_frac)


def blind_fraction(depth: np.ndarray, min_range: float = 0.3) -> float:
    """Share of the central image (rows 25-90 %, columns 25-75 %) with no usable depth.

    A clear scene has 0-4 % (3 Dec, live ZED). Something closer than the ZED's minimum depth fills the view
    with invalid pixels; depth_to_scan then sees *nothing* there, so callers treat a high value as 'blind'.
    The ZED marks 'too far / no match' as +inf: that is open space (e.g. the plain white far wall of the
    court, ~40 % of the view from a corner, 3 Dec), not a blocked view, so +inf is not counted. 'Too close'
    is -inf (or a value below min_range); NaN (occluded / unknown) still counts.
    """
    H, W = depth.shape
    step = 2 if H >= 120 else 1        # every other pixel on real frames: same share, 4x less work (9 Dec)
    c = depth[int(0.25 * H):int(0.9 * H):step, int(0.25 * W):int(0.75 * W):step]
    with np.errstate(invalid='ignore'):
        bad = np.isnan(c) | np.isneginf(c) | (c <= min_range)
    return float(bad.mean())


def horizontal_fov(width: int, fx: float) -> float:
    return 2.0 * math.atan2(width / 2.0, fx)
