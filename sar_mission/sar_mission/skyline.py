"""Skyline / wall-base fix: localise from what stands against the white walls (8 Dec 2026).

The court's walls are plain white, so in the colour image anything that isn't wall stands out, whatever its colour.
Per image column, one measurement:
  - something stands up through the horizon (an obstacle taller than the camera: crate, barrier, cone, box): the
    image row of its top edge. Uses each obstacle's real height, tilt, shape and how wide it looks from here.
  - only wall at the horizon: the first non-wall row below it = where the wall meets the floor (or the top of a
    low object in front of it). A distance to the wall without stereo depth, so it works on the blank walls where
    the ZED's depth fails; the wall corners show up as kinks in it.
The expected rows for any car pose come from the arena scan's height map (config/arena_heightmap.npz, built by
tools/mapping/scan_heightmap.py): march along each column's ray to the wall, and project what is there. search()
tries poses around a prior (coarse, then fine) and keeps the one whose expected rows best match the image.
Nothing is identified ("which box"): the whole profile is matched at once.

Pure numpy/OpenCV, no ROS. Frames as zone_landmarks: camera optical; car ground frame (x forward, y left);
arena (origin court centre, +x right, +y towards the front wall).
"""

import math
import os
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

from sar_mission.depth_scan import FloorPlane
from sar_mission.zone_landmarks import horizon_row, pixels_to_ground, wrap

WALL_H = 5.0


@dataclass
class HeightMap:
    H: np.ndarray               # (ny, nx) tallest scan point per cell (m); WALL_H = wall
    res: float
    x0: float                   # arena x of the grid's left edge
    y0: float                   # arena y of the grid's bottom edge
    _pad: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    def heights(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Height at arena points; WALL_H outside the grid. 9 Dec: a WALL_H border and clipped indices instead of
        an 'inside' mask (same values; the skyline search spent ~1/3 of its time here on the Jetson)."""
        ny, nx = self.H.shape
        if self._pad is None or self._pad.shape != (ny + 2, nx + 2):
            self._pad = np.full((ny + 2, nx + 2), WALL_H, np.float32)
            self._pad[1:-1, 1:-1] = self.H
        # flat index into the padded grid, built in floating point (exact: whole numbers far below 2^24) so that
        # only one array is converted to int (astype was the slowest step on the Jetson)
        fx = np.floor((x - self.x0) / self.res)
        np.clip(fx, -1, nx, out=fx)
        fy = np.floor((y - self.y0) / self.res)
        np.clip(fy, -1, ny, out=fy)
        fy += 1
        fy *= nx + 2
        fy += fx
        fy += 1
        return np.take(self._pad.ravel(), fy.astype(np.intp))


def add_boards(hm: HeightMap, boards: Sequence[Sequence[float]], thickness: float = 0.08) -> HeightMap:
    """A copy of the height map with upright boards added: (x, y, facing_yaw, width, height) each, facing_yaw = the
    direction the board's face points (its normal). Used for the standees the mission has recognised posters on:
    they don't move during a run, so once placed they are landmarks instead of clutter (8 Dec). Walls and scanned
    obstacles are kept where taller."""
    H = hm.H.copy()
    ny, nx = H.shape
    for x, y, yaw, w, h in boards:
        r = 0.5 * math.hypot(w, thickness) + hm.res
        i0, i1 = max(0, int((x - r - hm.x0) / hm.res)), min(nx, int((x + r - hm.x0) / hm.res) + 1)
        j0, j1 = max(0, int((y - r - hm.y0) / hm.res)), min(ny, int((y + r - hm.y0) / hm.res) + 1)
        if i0 >= i1 or j0 >= j1:
            continue
        cx = hm.x0 + (np.arange(i0, i1) + 0.5) * hm.res - x
        cy = hm.y0 + (np.arange(j0, j1) + 0.5) * hm.res - y
        X, Y = np.meshgrid(cx, cy)
        across = X * math.cos(yaw) + Y * math.sin(yaw)          # along the normal
        along = -X * math.sin(yaw) + Y * math.cos(yaw)          # along the board
        cell = (np.abs(along) <= w / 2) & (np.abs(across) <= max(thickness, hm.res) / 2)
        sub = H[j0:j1, i0:i1]
        sub[cell] = np.maximum(sub[cell], h)
    return HeightMap(H, hm.res, hm.x0, hm.y0)


def load_heightmap(path: str = '') -> HeightMap:
    if not path:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config',
                            'arena_heightmap.npz')
        if not os.path.exists(path):                      # installed package: share/sar_mission/config
            from ament_index_python.packages import get_package_share_directory
            path = os.path.join(get_package_share_directory('sar_mission'), 'config', 'arena_heightmap.npz')
    d = np.load(os.path.expanduser(path))
    return HeightMap(d['H'].astype(np.float32), float(d['res']), float(d['x0']), float(d['y0']))


@dataclass
class SkylineObs:
    u: np.ndarray               # image columns used
    bearing: np.ndarray         # their direction in the car frame (rad, + = left)
    up: np.ndarray              # bool: something stands through the horizon in this column
    row: np.ndarray             # its top row (up) / the first non-wall row below the horizon (not up); nan = unknown

    @property
    def n_valid(self) -> int:
        return int(np.isfinite(self.row).sum())


def wall_mask(bgr: np.ndarray, horizon: float = None, grey_sat: int = 60, min_val: int = 90) -> np.ndarray:
    """bool mask of wall pixels: near-grey and bright, or the wall's own tint, learnt from the band 15-90 rows above
    the horizon (wall, in this court, except where obstacles stand; the scan's walls render bluish-white).
    Wood floor, cardboard, cones and mats differ in saturation or hue.
    9 Dec (170 real frames): grey_sat 14 / min_val 130 missed the bottom of the real walls (shadowed, tinted by the
    floor: S 10-25, V 125-150), so the observed line sat 20-60 px up the wall; 60 / 90 keeps the whole wall."""
    import cv2
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.int16)
    h_img = bgr.shape[0]
    hz = int(h_img * 0.55 if horizon is None else horizon)
    top = hsv[max(0, hz - 90):max(1, hz - 15)].reshape(-1, 3)
    top = top[top[:, 2] > min_val]
    grey = (hsv[..., 1] < grey_sat) & (hsv[..., 2] > min_val)
    m = grey
    if len(top) > 100:
        hm, sm, vm = np.median(top, axis=0)
        if sm >= grey_sat:                                   # tinted walls: match the tint too
            dh = np.abs(hsv[..., 0] - hm)
            dh = np.minimum(dh, 180 - dh)
            m = m | ((dh < 12) & (np.abs(hsv[..., 1] - sm) < 18) & (hsv[..., 2] > vm - 60))
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return m.astype(bool)


def floor_mask(bgr: np.ndarray, s_min: int = 80, h_lo: int = 5, h_hi: int = 32, v_min: int = 60) -> np.ndarray:
    """bool mask of the court's wooden floor: orange-yellow and saturated (real frames, 9 Dec: H 12-22, S 100-190;
    the walls are S < 25). s_min 80 matched best (45-80 tried)."""
    import cv2
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return (hsv[..., 1] >= s_min) & (hsv[..., 0] >= h_lo) & (hsv[..., 0] <= h_hi) & (hsv[..., 2] >= v_min)


def _first_run(seq: np.ndarray, value: bool, run: int = 3) -> Optional[int]:
    """Index of the first place where `run` consecutive entries equal `value`, or None."""
    hit = seq == value
    if len(hit) < run:
        return None
    c = np.convolve(hit.astype(np.int32), np.ones(run, np.int32), 'valid')
    i = np.flatnonzero(c == run)
    return int(i[0]) if len(i) else None


def observe(bgr: np.ndarray, K: Sequence[float], floor: FloorPlane, n_cols: int = 48, edge: int = 6,
            wall: np.ndarray = None, floor_px: np.ndarray = None) -> SkylineObs:
    """Per column: does something stand through the horizon, and the row of its top / of the wall's base.
    The wall's base is where the wooden floor starts going down from the horizon (9 Dec: the end of the wall mask
    ran 20-60 px high on real frames); where no floor is found (renders, mats), where the wall mask ends."""
    h_img, w_img = bgr.shape[:2]
    wall = wall_mask(bgr, horizon_row(K, floor)) if wall is None else wall
    floor_px = floor_mask(bgr) if floor_px is None else floor_px
    u = np.linspace(edge, w_img - 1 - edge, n_cols)
    up = np.zeros(n_cols, bool)
    row = np.full(n_cols, np.nan)
    bearing = np.zeros(n_cols)
    for j, uj in enumerate(u):
        hz = horizon_row(K, floor, uj)
        f, l = pixels_to_ground(np.array([uj]), np.array([min(h_img - 1.0, hz + 40)]), K, floor)
        bearing[j] = math.atan2(float(l[0]), float(f[0]))
        hzi = int(round(hz))
        if not (3 <= hzi < h_img - 3):
            continue
        col = wall[:, int(round(uj))]
        at_wall = col[hzi - 1:hzi + 2].sum() >= 2
        if not at_wall:
            up[j] = True
            i = _first_run(col[hzi::-1], True)            # going up: where the wall starts again
            if i is not None and hzi - i > 0:
                row[j] = hzi - i + 0.5                   # the object's top edge (between the rows)
        else:
            i = _first_run(floor_px[hzi:, int(round(uj))], True)   # going down: where the floor starts
            if i is None:
                i = _first_run(col[hzi:], False)         # no floor seen: where the wall ends
            if i is not None:
                row[j] = hzi + i - 0.5
    return SkylineObs(u, bearing, up, row)


def ranges(r_min: float = 0.12, r_max: float = 11.5, step: float = 0.025, growth: float = 1.03) -> np.ndarray:
    """Ray-march distances: `step` apart near the car, growing by `growth` per step (2.5 cm near, ~15 cm at 5 m):
    an image row covers more ground the further it looks."""
    out, r = [], r_min
    while r < r_max:
        out.append(r)
        r = r + max(step, r * (growth - 1))
    return np.array(out, np.float32)


R_DEFAULT = ranges()


def expected(hm: HeightMap, poses: np.ndarray, bearing: np.ndarray, K: Sequence[float], floor: FloorPlane,
             R: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
    """For poses (N, 3) and column bearings (n,): what observe() should see -> (up (N, n) bool, row (N, n))."""
    poses = np.atleast_2d(np.asarray(poses, float))
    R = R_DEFAULT if R is None else R                                 # (m,)
    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    f_ax, r_ax = floor.ground_axes()
    n = floor.normal
    bearing = np.asarray(bearing, np.float32)
    fwd = np.cos(bearing)[:, None] * R[None, :]                       # (n, m) car frame
    left = np.sin(bearing)[:, None] * R[None, :]
    base = (fwd[..., None] * f_ax - left[..., None] * r_ax).astype(np.float32)   # (n, m, 3): floor pt, camera frame
    n = n.astype(np.float32)

    def rows(z):                                                      # image row of (fwd, left, z); z (N, n, m)
        p1 = base[None, ..., 1] + (z - floor.height) * n[1]
        p2 = base[None, ..., 2] + (z - floor.height) * n[2]
        return fy * p1 / np.maximum(p2, 1e-6) + cy

    poses = poses.astype(np.float32)
    x, y, yaw = poses[:, 0, None, None], poses[:, 1, None, None], poses[:, 2, None, None]
    ang = yaw + bearing[None, :, None]
    Hc = hm.heights(x + np.cos(ang) * R, y + np.sin(ang) * R)         # (N, n, m)
    is_wall = Hc >= WALL_H
    first_wall = np.where(is_wall.any(-1), is_wall.argmax(-1), len(R) - 1)       # (N, n)
    before = np.arange(len(R))[None, None, :] < first_wall[..., None]
    obj = before & (Hc > 0)
    # 9 Dec (Jetson: 1.3 s a search): the image row only where a ray meets an object (few samples), and the floor
    # row (the wall base) once for all poses - it doesn't depend on the pose. Same values as computing them all.
    v_top = np.full(Hc.shape, np.inf, np.float32)
    if obj.any():
        _, ci, ri = np.nonzero(obj)
        z = Hc[obj]
        p1 = base[ci, ri, 1] + (z - floor.height) * n[1]
        p2 = base[ci, ri, 2] + (z - floor.height) * n[2]
        v_top[obj] = fy * p1 / np.maximum(p2, 1e-6) + cy
    tall = obj & (Hc > floor.height)
    up = tall.any(-1)
    row_up = np.where(tall, v_top, np.inf).min(-1)
    low = obj & ~tall
    rows0 = rows(np.zeros((1,) + base.shape[:2], np.float32))[0]                # (n, m)
    v_wall_base = rows0[np.arange(len(bearing))[None, :], first_wall]
    row_low = np.minimum(np.where(low, v_top, np.inf).min(-1), v_wall_base)
    return up, np.where(up, row_up, row_low)


def wall_sides(hm: HeightMap, pose: Tuple[float, float, float], bearing: np.ndarray, R: np.ndarray = None
               ) -> np.ndarray:
    """Which wall each column's ray ends on from `pose`: 0 right (+x), 1 front (+y), 2 left (-x), 3 back (-y)."""
    R = R_DEFAULT if R is None else R
    ang = pose[2] + bearing[:, None]
    X, Y = pose[0] + np.cos(ang) * R, pose[1] + np.sin(ang) * R
    is_wall = hm.heights(X, Y) >= WALL_H
    k = np.where(is_wall.any(-1), is_wall.argmax(-1), len(R) - 1)
    xe, ye = X[np.arange(len(k)), k], Y[np.arange(len(k)), k]
    hx, hy = -hm.x0 - 0.3, -hm.y0 - 0.3                         # the court's half sizes (grid has 0.3 m margins)
    d = np.stack([hx - xe, hy - ye, xe + hx, ye + hy], 1)      # distance to each wall line
    return np.argmin(np.abs(d), 1)


def mask_columns(obs: SkylineObs, boxes: Sequence[Tuple[float, float]], grow: float = 0.3) -> Tuple[SkylineObs, int]:
    """Drop the columns inside image x-ranges (x0, x1) of things known not to be in the map: the posters YOLO just
    recognised stand on standees. Each range grows by `grow` of its width on both sides (the standee is wider than
    its poster). -> (new observation, columns dropped)."""
    row = obs.row.copy()
    drop = np.zeros(len(row), bool)
    for x0, x1 in boxes:
        g = (x1 - x0) * grow
        drop |= (obs.u >= x0 - g) & (obs.u <= x1 + g)
    n = int((drop & np.isfinite(row)).sum())
    row[drop] = np.nan
    return SkylineObs(obs.u, obs.bearing, obs.up, row), n


def occluded(obs: SkylineObs, up_exp: np.ndarray, row_exp: np.ndarray, ok: np.ndarray, tol: float = 3.0
             ) -> np.ndarray:
    """Columns that something NOT in the map may hide (standees, people, bags): the image shows the skyline higher
    than the map predicts there (something through the horizon where the map has bare wall, or a top / first
    non-wall row above the predicted one). A missing object can only do that, never the opposite, so only this
    direction is forgiven. -> (N, n_ok) bool."""
    o_up, o_row = obs.up[None, ok], obs.row[None, ok]
    e_up, e_row = up_exp[:, ok], row_exp[:, ok]
    return (o_up & ~e_up) | ((o_up == e_up) & (o_row < e_row - tol))


def score(obs: SkylineObs, up_exp: np.ndarray, row_exp: np.ndarray, cap: float = 10.0,
          occl_cost: float = 3.0) -> np.ndarray:
    """Mean per-column mismatch in pixels -> (N,), lower is better. Each column is capped at `cap`; a column where
    the map has something through the horizon and the image doesn't costs `cap`; a column that something not in
    the map may hide (occluded()) costs only occl_cost (8 Dec: 12 unmapped standees in the drive renders)."""
    ok = np.isfinite(obs.row)
    if not ok.any():
        return np.full(len(row_exp), np.inf)
    same = up_exp[:, ok] == obs.up[None, ok]
    err = np.where(same, np.minimum(np.abs(row_exp[:, ok] - obs.row[None, ok]), cap), cap)
    err = np.where(occluded(obs, up_exp, row_exp, ok), np.minimum(err, occl_cost), err)
    return err.mean(-1)


def inlier_fraction(obs: SkylineObs, up_exp: np.ndarray, row_exp: np.ndarray, tol: float = 3.0,
                    min_cols: int = 12) -> np.ndarray:
    """Share of the columns not hidden by something unmapped (occluded()) whose observation matches the expected
    one within `tol` px (same type) -> (N,); nan where fewer than min_cols columns are left (no verdict: e.g. a
    standee fills the view). Higher is better. Separates right from wrong poses better than the mean (8 Dec drive
    renders: median 0.40 at the true pose, 0.23 at 0.3 m / 5 deg off, 0.04-0.06 at 1 m off): the 'am I lost' check."""
    ok = np.isfinite(obs.row)
    if not ok.any():
        return np.full(len(row_exp), np.nan)
    same = up_exp[:, ok] == obs.up[None, ok]
    good = same & (np.abs(row_exp[:, ok] - obs.row[None, ok]) < tol)
    valid = ~occluded(obs, up_exp, row_exp, ok, tol) | good
    n = valid.sum(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        frac = (good & valid).sum(-1) / n
    return np.where(n >= min_cols, frac, np.nan)


def _grid(c, span, step):
    return np.arange(c - span, c + span + 1e-9, step)


def search(hm: HeightMap, obs: SkylineObs, prior: Tuple[float, float, float], K: Sequence[float],
           floor: FloorPlane, span: float = 0.5, yaw_span: float = math.radians(10),
           coarse: Tuple[float, float] = (0.125, math.radians(10 / 3)),
           fine: Tuple[float, float] = (0.03125, math.radians(0.8)), away: float = 0.3) -> Optional[dict]:
    """Best pose within span m / yaw_span of the prior -> dict(x, y, yaw, score, runner_up, n_cols), or None.
    runner_up: the best score of the coarse poses more than `away` m or 5 deg from the best (how distinct it is)."""
    if obs.n_valid < 10:
        return None
    X, Y, A = np.meshgrid(_grid(prior[0], span, coarse[0]), _grid(prior[1], span, coarse[0]),
                          _grid(prior[2], yaw_span, coarse[1]), indexing='ij')
    P = np.stack([X.ravel(), Y.ravel(), A.ravel()], 1)
    s = _scores(hm, obs, P, K, floor)
    if not np.isfinite(s).any():
        return None
    b = P[int(np.argmin(s))]
    far = (np.hypot(P[:, 0] - b[0], P[:, 1] - b[1]) > away) | (np.abs(wrap_arr(P[:, 2] - b[2])) > math.radians(5))
    runner = float(s[far].min()) if far.any() else float('inf')
    X, Y, A = np.meshgrid(_grid(b[0], coarse[0] / 2, fine[0]), _grid(b[1], coarse[0] / 2, fine[0]),
                          _grid(b[2], coarse[1] / 2, fine[1]), indexing='ij')
    P = np.stack([X.ravel(), Y.ravel(), A.ravel()], 1)
    s = _scores(hm, obs, P, K, floor)
    k = int(np.argmin(s))
    best = (float(P[k, 0]), float(P[k, 1]), float(P[k, 2]))
    ok = np.isfinite(obs.row)
    sides = wall_sides(hm, best, obs.bearing)[ok & ~obs.up]
    occl = occluded(obs, *expected(hm, np.array([best]), obs.bearing, K, floor), ok)
    return dict(x=best[0], y=best[1], yaw=wrap(best[2]), score=float(s[k]), runner_up=runner, n_cols=obs.n_valid,
                n_up=int((ok & obs.up).sum()), n_walls=int(len(set(sides.tolist()))), occl=float(occl.mean()))


def _scores(hm: HeightMap, obs: SkylineObs, P: np.ndarray, K: Sequence[float], floor: FloorPlane) -> np.ndarray:
    """score() of each pose; inf for poses inside a wall or obstacle. 9 Dec real frames: without that the search
    ran out of the court, where every column looks 'occluded' and costs only occl_cost (fixes 0.56 m / 12 deg off,
    all on the edge of the search box)."""
    inside = hm.heights(P[:, 0:1], P[:, 1:2])[:, 0] > 0.0
    s = np.full(len(P), np.inf)
    Q = P[~inside]                       # 9 Dec: poses inside walls aren't worth the rays (they score inf anyway)
    if len(Q):
        s[~inside] = np.concatenate([score(obs, *expected(hm, Q[i:i + 64], obs.bearing, K, floor))
                                     for i in range(0, len(Q), 64)])
    return s


def wrap_arr(a: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(a), np.cos(a))


def skyline_ok(res: Optional[dict], max_score: float = 4.5, min_margin: float = 0.7, min_cols: int = 30,
               min_up: int = 5, max_occluded: float = 0.5) -> Tuple[bool, str]:
    """Is a search result good enough to correct AMCL with: from enough columns, not just one blank wall, a close
    match (mean <= max_score px), and clearly better than any pose 0.3 m / 5 deg away (by min_margin px).
    Thresholds from the 8 Dec synthetic test (renders of the arena scan at 120 random poses, search from 0.35 m /
    6 deg off): 36 of 120 views pass, error median 6 cm, p90 10 cm, none > 25 cm (with 5.0 / 0.5: 54 pass but 4
    are 27-58 cm off). The margin is what separates right from wrong fixes; the match score alone does not."""
    if res is None:
        return False, 'too few usable columns'
    if res['n_cols'] < min_cols:
        return False, f"only {res['n_cols']} usable columns"
    if res.get('n_up', min_up) < min_up and res.get('n_walls', 2) < 2:
        return False, 'one blank wall only: the position along it is unknown'
    if res.get('occl', 0.0) > max_occluded:
        return False, f"mostly explained away as unmapped things ({res['occl']:.0%} of the columns)"
    if res['score'] > max_score:
        return False, f"best match {res['score']:.1f} px off (> {max_score:.1f})"
    if res['runner_up'] - res['score'] < min_margin:
        return False, f"not distinct: {res['score']:.1f} px vs {res['runner_up']:.1f} px elsewhere"
    return True, 'clean'
