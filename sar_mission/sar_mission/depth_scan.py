"""Turn a ZED depth image into a 2D obstacle "laser scan" (no LiDAR on the car).

Each depth pixel is back-projected to 3D with the camera intrinsics. Its height above the FLOOR PLANE is
measured, and points between min_height and max_height are kept (this removes the floor and anything
above the car). For every image column the nearest kept point becomes one scan beam.

The floor plane comes from fit_floor_plane() (RANSAC on a depth frame taken while the car stands on open
floor), so a camera that is tilted a few degrees no longer sees the far floor as an obstacle: with a
level-camera assumption a 2 deg downward tilt puts the floor 5 cm "high" at only 1.4 m.
"""

import math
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

    def ground_axes(self) -> Tuple[np.ndarray, np.ndarray]:
        """Unit forward and right vectors lying in the floor plane (camera z and x projected onto it)."""
        n = self.normal
        fwd = np.array([0.0, 0.0, 1.0]) - n[2] * n
        fwd /= np.linalg.norm(fwd)
        right = np.array([1.0, 0.0, 0.0]) - n[0] * n
        right -= right.dot(fwd) * fwd
        right /= np.linalg.norm(right)
        return fwd, right


def _back_project(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                  row_step: int, col_step: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subsampled X, Y, Z grids in the optical frame (Z = depth; invalid pixels keep their bad value)."""
    z = depth[::row_step, ::col_step].astype(np.float32)
    rows = np.arange(0, depth.shape[0], row_step, dtype=np.float32)[:, None]
    cols = np.arange(0, depth.shape[1], col_step, dtype=np.float32)[None, :]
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
    h = depth.shape[0]
    x, y, z = _back_project(depth[h // 2:], fx, fy, cx, cy - h // 2, step, step)
    with np.errstate(invalid='ignore'):
        valid = np.isfinite(z) & (z > 0.1) & (z < max_range)
    pts = np.stack([x[valid], y[valid], z[valid]], axis=1).astype(np.float64)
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

    inl = pts[np.abs(px * best_n[0] + py * best_n[1] + pz * best_n[2] + best_d) < inlier_tol]
    centroid = inl.mean(axis=0)
    q = inl - centroid
    n = np.linalg.eigh(q.T.dot(q))[1][:, 0]  # direction of least spread = plane normal
    if n[1] > 0:
        n = -n
    return FloorPlane(n, float(-n.dot(centroid)))


class FloorCalibrator:
    """Fits the floor on the first depth frames while the car stands still (median of `frames` fits).

    add() returns True once `plane` is set. After `timeout` s it settles for >= 3 fits, or else a level
    camera at cam_height (fell_back = True), so a car that starts facing a wall still runs.
    """

    def __init__(self, cam_height: float, frames: int = 10, timeout: float = 10.0, max_tilt_deg: float = 15.0,
                 height_tolerance: float = 0.15):
        self.cam_height, self.frames, self.timeout = cam_height, frames, timeout
        self.max_tilt, self.height_tol = max_tilt_deg, height_tolerance
        self.fits = []
        self.plane: Optional[FloorPlane] = None
        self.fell_back = False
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
            n = np.median([f.normal for f in self.fits], axis=0)
            self.plane = FloorPlane(n / np.linalg.norm(n), float(np.median([f.height for f in self.fits])))
        elif timed_out:
            self.plane, self.fell_back = FloorPlane.level(self.cam_height), True
        return self.plane is not None


def depth_to_scan(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                  cam_height: float, min_height: float = 0.05, max_height: float = 1.0,
                  max_range: float = 6.0, row_step: int = 4, col_step: int = 8, min_points: int = 1,
                  floor: Optional[FloorPlane] = None, min_range: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ranges, angles) in the floor plane.

    depth: HxW float array in metres (NaN/inf/<=0 = invalid), optical frame (x right, y down, z forward).
    Angles are positive to the LEFT (ROS convention), 0 = straight ahead. Columns with no obstacle
    get range = inf. floor: fitted floor plane; None = camera level and `cam_height` m above the floor.
    min_points: a column only reports an obstacle if at least this many sampled pixels hit it
    (within 0.3 m of the nearest one) - rejects isolated noisy depth pixels.
    min_range: ignore depth closer than this (ZED2 minimum depth ~0.3 m: closer readings are noise).
    """
    floor = floor or FloorPlane.level(cam_height)
    n = floor.normal
    fwd_ax, right_ax = floor.ground_axes()
    x, y, z = _back_project(depth, fx, fy, cx, cy, row_step, col_step)
    cols = np.arange(0, depth.shape[1], col_step, dtype=np.float32)

    with np.errstate(invalid='ignore'):
        valid = np.isfinite(z) & (z > max(min_range, 0.0)) & (z < max_range)
        height = n[0] * x + n[1] * y + n[2] * z + floor.height
        fwd = fwd_ax[0] * x + fwd_ax[1] * y + fwd_ax[2] * z
        lat = right_ax[0] * x + right_ax[1] * y + right_ax[2] * z
        keep = valid & (height > min_height) & (height < max_height)
        r = np.where(keep, np.hypot(fwd, lat), np.inf)

    ranges = r.min(axis=0).astype(np.float32)      # nearest obstacle per column
    if min_points > 1:
        support = (r <= ranges[None, :] + 0.3).sum(axis=0)
        ranges = np.where(support >= min_points, ranges, np.inf).astype(np.float32)
    angles = np.arctan2(-(cols - cx), fx)          # fixed per column, left positive
    return ranges, angles.astype(np.float32)


def blind_fraction(depth: np.ndarray, min_range: float = 0.3) -> float:
    """Share of the central image (rows 25-90 %, columns 25-75 %) with no usable depth.

    A clear scene has 0-4 % (3 Dec, live ZED). Something closer than the ZED's minimum depth fills the view
    with invalid pixels; depth_to_scan then sees *nothing* there, so callers treat a high value as 'blind'.
    The ZED marks 'too far / no match' as +inf: that is open space (e.g. the plain white far wall of the
    court, ~40 % of the view from a corner, 3 Dec), not a blocked view, so +inf is not counted. 'Too close'
    is -inf (or a value below min_range); NaN (occluded / unknown) still counts.
    """
    H, W = depth.shape
    c = depth[int(0.25 * H):int(0.9 * H), int(0.25 * W):int(0.75 * W)]
    with np.errstate(invalid='ignore'):
        bad = np.isnan(c) | np.isneginf(c) | (c <= min_range)
    return float(bad.mean())


def horizontal_fov(width: int, fx: float) -> float:
    return 2.0 * math.atan2(width / 2.0, fx)
