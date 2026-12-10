"""Coloured zone mats as landmarks for localisation (8 Dec 2026).

The four start/exit zones are filled coloured mats in the court corners, at fixed, known places. When the camera
sees one whole mat on the floor, that gives an absolute fix that doesn't depend on the ZED's tracking:
  - position: the mat's centre, projected onto the floor plane, is at (fwd, left) from the camera. Its arena
    position is known, so car = zone - R(heading) (fwd, left).
  - heading, modulo 90 deg: the mat's edges run along the court walls. Combined with a prior heading (AMCL or
    odometry, good to well under 45 deg), that gives the absolute heading.
The colours also tell the near-symmetric court's corners apart, which walls alone cannot.
Detection works on a top-down view of the floor (BirdsEye), so floor tape can be removed by its real width.
When the mat is right in front of the camera (the car is at the zone), analyse_frame reports OnMat instead.

Why: on 8 Dec, AMCL on the scan map tracked green -> blue along the front wall within ~0.2 m, then lost itself at
blue (the camera faced the plain white wall up close; the ZED's tracking slips there) and never recovered.
zone_fix.py uses these sightings to reset AMCL when it is unsure or disagrees.

Pure numpy/OpenCV, no ROS. Frames: camera optical (x right, y down, z forward); car ground frame (x forward,
y left, on the floor under the camera); arena (origin court centre, +x right, +y towards the front wall).

Colours (OpenCV HSV, H 0-179): measured on the 8 Dec green-zone frame (teal mat H 83 S 102 V 105; wood floor
H 19-22 S 110-128 V 130-146; white wall S < 10; red line H 1-4 / 174 S 75-205). Yellow is NOT tuned: the wooden
floor is a dull yellow-orange, so yellow needs a photo of the real mat before it is trusted (see ZONE_HSV).

Offline check on a saved frame:
  python3 -m sar_mission.zone_landmarks <frame.jpg> <camera_info.json> <floor_calib.json> [out.png]
"""

import json
import math
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sar_mission.depth_scan import FloorPlane

# OpenCV HSV ranges per zone colour: a list of (lo, hi) boxes (red wraps around the hue circle).
ZONE_HSV: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    'green': [((45, 60, 50), (95, 255, 255))],        # teal mat: H 83 (p10 54) S 102 V 105 on 8 Dec
    'blue': [((96, 80, 40), (130, 255, 255))],
    'red': [((0, 110, 60), (8, 255, 255)), ((170, 110, 60), (179, 255, 255))],
    # The wood floor is H 17-22 (S 30-128 depending on the light), so hue >= 24 keeps it out.
    # 10 Dec yellow start frame (tour_124337, the mat under the camera): H 30-33 S 132-174 V 150-184 (p10-p90);
    # wood floor H 17-21 S 30-96. Was S >= 140 (missed a quarter of the mat).
    'yellow': [((24, 110, 110), (36, 255, 255))],
}

# Zone mat centres in the arena frame (m). FIRST GUESS = where the car's camera stood in each zone on 8 Dec
# (yellow back-right, blue front-right, green front-left, red back-left). Measure the real mat centres (tape from
# the two walls) or read them off zone_fix's "implied zone centre" log while AMCL is good, then set zone_centres.
DEFAULT_ZONE_CENTRES: Dict[str, Tuple[float, float]] = {
    'yellow': (2.81, -4.33), 'blue': (2.81, 4.33), 'green': (-2.81, 4.33), 'red': (-2.81, -4.33)}


@dataclass
class ZoneSighting:
    colour: str
    fwd: float                  # mat centre ahead of the camera (m, on the floor)
    left: float                 # ... and to its left (m)
    area_m2: float              # mat area seen on the floor; reads ~10-20 % low at 2 m (outline is inside the mat)
    n_px: int
    complete: bool              # the blob doesn't touch the image sides/bottom: the centre isn't cut off
    edge_angle: Optional[float]  # direction of a mat edge in the car frame (rad, mod 90 deg); None = not square-ish
    fill: float                 # seen area / its best rectangle (1 = a clean rectangle)

    @property
    def range(self) -> float:
        return math.hypot(self.fwd, self.left)


def zone_mask(hsv: np.ndarray, colour: str, ranges=None) -> np.ndarray:
    """uint8 mask (255 = this zone colour) from an OpenCV HSV image."""
    import cv2
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in (ranges or ZONE_HSV)[colour]:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return m


def pixels_to_ground(u: np.ndarray, v: np.ndarray, K: Sequence[float], floor: FloorPlane
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Image pixels -> (fwd, left) on the floor in the car ground frame. NaN where the ray never meets the floor
    in front (at or above the horizon). K: row-major 3x3 camera matrix (CameraInfo.k)."""
    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    d = np.stack([(np.asarray(u, float) - cx) / fx, (np.asarray(v, float) - cy) / fy, np.ones(np.shape(u))], -1)
    nd = np.einsum('...i,i->...', d, floor.normal)   # (not @: Accelerate's matmul warns on NaN rows on macOS)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(nd < -1e-6, -floor.height / nd, np.nan)
    p = d * t[..., None]
    f_ax, r_ax = floor.ground_axes()
    return np.einsum('...i,i->...', p, f_ax), -np.einsum('...i,i->...', p, r_ax)


def horizon_row(K: Sequence[float], floor: FloorPlane, u: float = None) -> float:
    """Image row of the horizon (rays parallel to the floor) at column u (default: the image centre column)."""
    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    u = cx if u is None else u
    n = floor.normal                       # n . ((u-cx)/fx, (v-cy)/fy, 1) = 0
    return cy - fy * (n[0] * (u - cx) / fx + n[2]) / n[1]


def drop_standing(mask: np.ndarray, K: Sequence[float], floor: FloorPlane, rise_px: int = 3,
                  margin_px: int = 4) -> np.ndarray:
    """The mask without things that stand up from the floor: for each blob (8-connected) that reaches more than
    rise_px above the horizon, the columns its above-horizon part spans (+- margin_px) are cleared from the blob.
    A mat or tape lies flat, so it is entirely below the horizon; a cone, a person's legs or a standee stands up
    through it. 10 Dec (tours 123213 / 124337): every 'red mat' sighting was an orange cone (H 5-8, inside the red
    box), whose body, put onto the floor plane, became a long streak to the edge of the grid -> 'cut off'.
    Only the cone's own columns go, so a mat partly behind a cone keeps the rest of its blob."""
    import cv2
    if not mask.any():
        return mask
    n, lab, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    out = mask.copy()
    w_img = mask.shape[1]
    hz = horizon_row(K, floor, np.arange(w_img, dtype=float))          # per column
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        cols = np.arange(x, x + w)
        if not (y < hz[cols].max() - rise_px):
            continue                                                      # lies flat
        sub = lab[y:y + h, x:x + w] == i
        rows = np.arange(y, y + h)[:, None]
        above = sub & (rows < hz[cols][None, :] - rise_px)
        cu = np.nonzero(above.any(axis=0))[0]
        if cu.size == 0:
            continue
        c0, c1 = max(0, x + cu.min() - margin_px), min(w_img, x + cu.max() + margin_px + 1)
        blob = lab[:, c0:c1] == i
        out[:, c0:c1][blob] = 0
    return out


def ground_to_pixels(fwd: np.ndarray, left: np.ndarray, K: Sequence[float], floor: FloorPlane
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Floor points (fwd, left) in the car ground frame -> image (u, v) and whether they are in front of the camera.
    The inverse of pixels_to_ground."""
    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    f_ax, r_ax = floor.ground_axes()
    p = (-floor.height * floor.normal) + np.asarray(fwd, float)[..., None] * f_ax \
        - np.asarray(left, float)[..., None] * r_ax
    z = p[..., 2]
    ok = z > 1e-3
    zs = np.where(ok, z, 1.0)
    return fx * p[..., 0] / zs + cx, fy * p[..., 1] / zs + cy, ok


class BirdsEye:
    """A top-down grid of the floor in front of the car (fwd x left, `res` m cells) and the image pixel each cell
    comes from. Mats and tape are their real size in it at any distance, so cleanup can work in metres.
    Rows: fwd from f_min upwards; columns: left from +l_max (col 0) to -l_max."""

    def __init__(self, K: Sequence[float], floor: FloorPlane, width: int, height: int, res: float = 0.02,
                 f_min: float = 0.1, f_max: float = 3.6, l_max: float = 2.0):
        import cv2
        self.res = res
        self.fwd = f_min + (np.arange(int(round((f_max - f_min) / res))) + 0.5) * res
        self.left = l_max - (np.arange(int(round(2 * l_max / res))) + 0.5) * res
        F, L = np.meshgrid(self.fwd, self.left, indexing='ij')
        u, v, ok = ground_to_pixels(F, L, K, floor)
        self.visible = ok & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
        self.map_u = np.where(self.visible, u, -1).astype(np.float32)
        self.map_v = np.where(self.visible, v, -1).astype(np.float32)
        edge = ~self.visible
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True       # the grid's own border counts as unseen
        self.unseen_near = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        self.F, self.L = F, L
        # nearest floor the camera sees straight ahead (the image bottom)
        ahead = self.visible & (np.abs(L) <= 0.1)
        self.near_fwd = float(F[ahead].min()) if ahead.any() else float('nan')

    def warp(self, img: np.ndarray) -> np.ndarray:
        import cv2
        return cv2.remap(img, self.map_u, self.map_v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=0)


_BEV_CACHE: Dict[tuple, BirdsEye] = {}


def birds_eye(K: Sequence[float], floor: FloorPlane, width: int, height: int, **kw) -> BirdsEye:
    key = (tuple(np.round(K, 3)), round(floor.height, 4), tuple(np.round(floor.normal, 4)), width, height,
           tuple(sorted(kw.items())))
    if key not in _BEV_CACHE:
        if len(_BEV_CACHE) > 8:
            _BEV_CACHE.clear()
        _BEV_CACHE[key] = BirdsEye(K, floor, width, height, **kw)
    return _BEV_CACHE[key]


@dataclass
class OnMat:
    """The floor right in front of the camera (its nearest visible strip) is mat: the car is at or on that mat."""
    colour: str
    fraction: float             # of the near strip that is this colour
    strip_fwd: float            # the near strip's middle, ahead of the camera (m)


def analyse_frame(bgr: np.ndarray, K: Sequence[float], floor: FloorPlane, colours: Sequence[str] = None,
                  ranges=None, max_range: float = 3.5, min_area: float = 0.15, max_area: float = 3.0,
                  res: float = 0.02, line_m: float = 0.14, min_cells: int = 40, strip_len: float = 0.3,
                  strip_half_width: float = 0.25, min_on_fraction: float = 0.7, drop_upright: bool = True
                  ) -> Tuple[List[ZoneSighting], Optional[OnMat]]:
    """Zone mats in one frame -> (sightings, on_mat).

    The colour mask is warped to a top-down floor grid (BirdsEye), where it is cleaned in metres: an opening of
    `line_m` removes floor tape and lines up to ~line_m wide (8 Dec: the red mat's blob took in the red tape and
    grew from 0.5 to 1.8 m^2 as the car came closer, fill 0.57-0.67) and leaves a mat. Walls and wall lines above
    the camera height are above the horizon and never reach the grid.
    sightings: one per colour (its largest blob), area min_area..max_area m^2 within max_range. `complete` = the
      blob doesn't touch the edge of what the camera sees, so its centre is not cut off.
    drop_upright: first remove blobs that stand up through the horizon (drop_standing: cones, legs, standees).
    The grid spans +-max_range sideways (10 Dec: it was +-2.0 m, so with the 100 deg lens a mat 1.7 m or more ahead
    and to one side touched the grid's own border and read 'cut off' while it was whole in the image).
    on_mat: the near strip straight ahead (strip_len m from the nearest visible floor, +-strip_half_width) is at
      least min_on_fraction one zone colour (tape is too thin to fill it): the car is at that mat.
    """
    import cv2
    H, W = bgr.shape[:2]
    bev = birds_eye(K, floor, W, H, res=res, f_max=max_range + 0.1, l_max=max(2.0, max_range))
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    k = max(3, int(round(line_m / res)) | 1)
    open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    close_k = np.ones((3, 3), np.uint8)
    strip = (bev.visible & (np.abs(bev.L) <= strip_half_width) & (bev.F >= bev.near_fwd)
             & (bev.F <= bev.near_fwd + strip_len))
    sightings, on_mat = [], None
    for colour in (colours or list((ranges or ZONE_HSV))):
        cm = zone_mask(hsv, colour, ranges)
        if drop_upright:
            cm = drop_standing(cm, K, floor)
        raw = bev.warp(cm)
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, close_k)              # specks of glare inside the mat
        if strip.any():
            frac = float((raw[strip] > 0).mean())
            if frac >= min_on_fraction and (on_mat is None or frac > on_mat.fraction):
                on_mat = OnMat(colour, frac, bev.near_fwd + strip_len / 2)
        m = cv2.morphologyEx(raw, cv2.MORPH_OPEN, open_k)                   # drop tape / lines
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        if n <= 1:
            continue
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        cells = lab == i
        nc = int(stats[i, cv2.CC_STAT_AREA])
        area = nc * res * res
        if nc < min_cells or not (min_area <= area <= max_area):
            continue
        f, l = bev.F[cells], bev.L[cells]
        cf, cl = float(f.mean()), float(l.mean())
        if math.hypot(cf, cl) > max_range:
            continue
        complete = not bool((cells & bev.unseen_near).any())
        (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(np.stack([f, l], 1).astype(np.float32))
        fill = float(min(1.0, area / max((rw + res) * (rh + res), 1e-9)))
        edge = math.radians(ang) % (math.pi / 2) if complete and fill >= 0.75 else None
        sightings.append(ZoneSighting(colour, cf, cl, float(area), nc, complete, edge, fill))
    return sightings, on_mat


def detect_zones(bgr: np.ndarray, K: Sequence[float], floor: FloorPlane, colours: Sequence[str] = None,
                 ranges=None, max_range: float = 3.5, min_area: float = 0.15, max_area: float = 3.0,
                 **kw) -> List[ZoneSighting]:
    """Zone mats on the floor, one sighting per colour (see analyse_frame)."""
    return analyse_frame(bgr, K, floor, colours, ranges, max_range, min_area, max_area, **kw)[0]


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def heading_from_edges(edge_angle: float, prior_yaw: float) -> float:
    """Arena heading from a mat edge seen at `edge_angle` (car frame, mod 90 deg): the mat's edges run along the
    arena axes, so yaw + edge_angle = k * 90 deg. Returns the solution nearest prior_yaw."""
    q = math.pi / 2
    base = -edge_angle
    k = round((prior_yaw - base) / q)
    return wrap(base + k * q)


def car_pose_from_sighting(s: ZoneSighting, zone_xy: Tuple[float, float], prior_yaw: float,
                           max_heading_fix: float = math.radians(25)) -> Tuple[float, float, float, bool]:
    """Car (camera) pose in the arena from one mat sighting -> (x, y, yaw, yaw_from_edges).

    The heading comes from the mat's edges when they're clear and within max_heading_fix of the prior, else the
    prior is used as is. Position = zone centre - R(yaw) (fwd, left)."""
    yaw, from_edges = prior_yaw, False
    if s.edge_angle is not None:
        e = heading_from_edges(s.edge_angle, prior_yaw)
        if abs(wrap(e - prior_yaw)) <= max_heading_fix:
            yaw, from_edges = e, True
    c, sn = math.cos(yaw), math.sin(yaw)
    return zone_xy[0] - (c * s.fwd - sn * s.left), zone_xy[1] - (sn * s.fwd + c * s.left), yaw, from_edges


def implied_zone_centre(s: ZoneSighting, car_xy: Tuple[float, float], car_yaw: float) -> Tuple[float, float]:
    """Where the mat centre is in the arena if the car pose is right: for measuring the real mat positions."""
    c, sn = math.cos(car_yaw), math.sin(car_yaw)
    return car_xy[0] + c * s.fwd - sn * s.left, car_xy[1] + sn * s.fwd + c * s.left


def clean_sighting(s: ZoneSighting, max_range: float = 2.0, min_fill: float = 0.75,
                   area_range: Tuple[float, float] = (0.3, 1.0)) -> Tuple[bool, str]:
    """Is this sighting good enough to locate the car from? A whole mat (not cut by the image edge) within
    max_range, close to a rectangle (fill >= min_fill) and of about a mat's size on the floor (area_range m^2)."""
    if not s.complete:
        return False, 'mat cut off by the image edge'
    if s.range > max_range:
        return False, f'mat {s.range:.1f} m away (> {max_range:.1f})'
    if s.fill < min_fill:
        return False, f'not a clean rectangle (fill {s.fill:.2f} < {min_fill:.2f})'
    if not (area_range[0] <= s.area_m2 <= area_range[1]):
        return False, f"{s.area_m2:.2f} m2 is not a mat's size ({area_range[0]:.1f}-{area_range[1]:.1f})"
    return True, 'clean'


def mat_fix_std(rng: float, at: float = 1.5, std_at: float = 0.15, floor: float = 0.10) -> float:
    """A whole-mat fix's position std (m) at range rng: its distance comes from where it sits on the floor in the
    image, so a pitch error grows it ~ with range squared (10 Dec: 1 deg of pitch = +-0.11 m at 1 m, +-0.25 m at
    1.5 m, +0.95 / -0.55 m at 2.5 m). Before, every mat fix went in as 0.20 m (FIX_STD['mat'])."""
    return max(floor, std_at * (rng / at) ** 2)


def reset_decision(amcl_xy: Tuple[float, float], amcl_sd: float, fix_xy: Tuple[float, float], sighting: ZoneSighting,
                   max_sd: float = 0.6, max_disagree: float = 0.5, max_range: float = 2.0, min_fill: float = 0.75,
                   area_range: Tuple[float, float] = (0.3, 1.0), max_lost_sd: float = 1.5) -> Tuple[str, str]:
    """What to do with AMCL given one mat sighting -> ('keep' | 'reset' | 'restart', why).

    The fix is only used from a clean sighting: a whole mat (not cut by the image edge) within max_range, close
    to a rectangle (fill >= min_fill) and of about a mat's size on the floor (area_range m^2). On 8 Dec three resets
    from red "mats" 1.6-2.7 m away with fill 0.57-0.65 and areas 0.29-1.78 m^2 (the mat merged with the red tape)
    pulled AMCL ~0.8 m off the wall it was correctly following.
      - keep:    the sighting is not clean, or AMCL agrees (within max_disagree) and is confident (sd <= max_sd)
      - reset:   AMCL is unsure or disagrees: set its pose to the fix (/initialpose)
      - restart: AMCL is lost (sd > max_lost_sd): restart its filter first. An in-place /initialpose from a lost
                 state was followed by AMCL crashing (pf_update_resample assertion, nav2 Foxy) on 8 Dec.
    """
    ok, why = clean_sighting(sighting, max_range, min_fill, area_range)
    if not ok:
        return 'keep', why
    d = math.hypot(fix_xy[0] - amcl_xy[0], fix_xy[1] - amcl_xy[1])
    if amcl_sd > max_lost_sd:
        return 'restart', f'AMCL lost (sd {amcl_sd:.2f} m)'
    if amcl_sd > max_sd:
        return 'reset', f'AMCL unsure (sd {amcl_sd:.2f} m)'
    if d > max_disagree:
        return 'reset', f'AMCL {d:.2f} m from the zone fix'
    return 'keep', f'AMCL agrees ({d:.2f} m)'


def car_pose_on_mat(on: OnMat, zone_xy: Tuple[float, float], yaw: float) -> Tuple[float, float]:
    """Camera position when the floor just ahead of it is mat: that strip is taken as the mat centre (the error is
    at most about half the mat's size)."""
    return zone_xy[0] - math.cos(yaw) * on.strip_fwd, zone_xy[1] - math.sin(yaw) * on.strip_fwd


def on_mat_decision(amcl_xy: Tuple[float, float], amcl_sd: float, fix_xy: Tuple[float, float],
                    max_disagree: float = 0.9, max_lost_sd: float = 1.5) -> Tuple[str, str]:
    """keep / reset / restart from an 'at the mat' fix. It is only good to about half a mat (~0.4 m), so AMCL is
    only corrected when it is lost or puts the car more than max_disagree from the mat."""
    d = math.hypot(fix_xy[0] - amcl_xy[0], fix_xy[1] - amcl_xy[1])
    if amcl_sd > max_lost_sd:
        return 'restart', f'AMCL lost (sd {amcl_sd:.2f} m)'
    if d > max_disagree:
        return 'reset', f'AMCL {d:.2f} m from the mat the car is at'
    return 'keep', f'AMCL agrees ({d:.2f} m)'


class FixAgreement:
    """Only act on a fix that repeats: the last `n` clean fixes from the same mat, within `window` s, all within
    max_spread m and max_yaw_spread rad of their mean. One odd frame (glare, a passing obstacle) can't reset AMCL."""

    def __init__(self, n: int = 3, window: float = 2.5, max_spread: float = 0.2,
                 max_yaw_spread: float = math.radians(10)):
        self.n, self.window, self.max_spread, self.max_yaw_spread = n, window, max_spread, max_yaw_spread
        self.fixes: List[Tuple[float, str, float, float, float]] = []

    def clear(self):
        self.fixes = []

    def add(self, t: float, colour: str, x: float, y: float, yaw: float) -> Optional[Tuple[float, float, float]]:
        """Add a clean fix; returns the averaged (x, y, yaw) once n agree, else None."""
        self.fixes = [f for f in self.fixes if t - f[0] <= self.window and f[1] == colour] + [(t, colour, x, y, yaw)]
        if len(self.fixes) < self.n:
            return None
        last = self.fixes[-self.n:]
        mx, my = float(np.mean([f[2] for f in last])), float(np.mean([f[3] for f in last]))
        myaw = math.atan2(sum(math.sin(f[4]) for f in last), sum(math.cos(f[4]) for f in last))
        if any(math.hypot(f[2] - mx, f[3] - my) > self.max_spread or abs(wrap(f[4] - myaw)) > self.max_yaw_spread
               for f in last):
            return None
        return mx, my, myaw


class CentreEstimator:
    """Measures the real mat centres from the run: while AMCL is confident (sd <= max_sd) and a clean whole mat is
    in view, where AMCL's pose puts the mat centre. Median per colour; `ready` once min_n samples."""

    def __init__(self, max_sd: float = 0.2, min_n: int = 20):
        self.max_sd, self.min_n = max_sd, min_n
        self.samples: Dict[str, List[Tuple[float, float]]] = {}

    def add(self, colour: str, centre_xy: Tuple[float, float], amcl_sd: float) -> bool:
        if amcl_sd > self.max_sd:
            return False
        self.samples.setdefault(colour, []).append((float(centre_xy[0]), float(centre_xy[1])))
        return True

    def estimates(self) -> Dict[str, dict]:
        out = {}
        for colour, pts in self.samples.items():
            a = np.array(pts)
            med = np.median(a, axis=0)
            spread = float(np.median(np.hypot(a[:, 0] - med[0], a[:, 1] - med[1])))
            out[colour] = {'x': round(float(med[0]), 3), 'y': round(float(med[1]), 3), 'n': len(pts),
                           'spread_m': round(spread, 3), 'ready': len(pts) >= self.min_n}
        return out


def revive_pose(fstate: Optional[dict], fstate_age: float, last_good: Optional[tuple], odom_yaw: Optional[float],
                fix_sd: float, max_age: float = 2.0, yaw_sd: float = math.radians(15),
                last_amcl: Optional[tuple] = None, on_court=None, amcl_max_age: float = 10.0):
    """The pose to give a respawned AMCL: ((x, y, yaw, yaw_sd, pos_sd), source) or (None, reason).

    In order: (1) the mission's fused pose (EKF, /sar/fusion_state) when fresh, 'ok' and on the court; (2) AMCL's
    own last pose (x, y, yaw, pos_sd, age_s, odom_yaw then) when < amcl_max_age old and on the court, turned by the
    odometry since; (3) the EKF when fresh, not lost and on the court; (4) the last confident AMCL pose + odometry.
    on_court(x, y) -> bool (None: no check).
    10 Dec run 1: AMCL revived at a minutes-old confident pose sat 4.8 m off for the rest of the run, hence (1).
    10 Dec tour_150912: the EKF was 'unsure' and off the court at (-0.57, -8.36) when AMCL died; reviving there made
    the car's pose jump 7.37 m. AMCL's last pose, 3 s old, was on the court: hence (2) before an unsure EKF."""
    ok = (lambda x, y: True) if on_court is None else on_court

    def turned(yaw, odom_then):
        return wrap(yaw + odom_yaw - odom_then) if odom_yaw is not None and odom_then is not None else yaw

    ekf = None
    if fstate is not None and fstate_age < max_age and fstate.get('state') != 'lost':
        try:
            x, y, yaw = (float(v) for v in fstate['pose'][:3])
            if ok(x, y):
                ekf = ((x, y, yaw, max(yaw_sd, float(fstate.get('yaw_std', 0.0))),
                        max(fix_sd, float(fstate.get('std', fix_sd)))), f"EKF {fstate.get('state')}")
        except (KeyError, TypeError, ValueError):
            ekf = None
    if ekf is not None and fstate.get('state') == 'ok':
        return ekf
    if last_amcl is not None:
        try:
            x, y, yaw, sd, age, odom_then = last_amcl
            if age < amcl_max_age and ok(x, y):
                return ((x, y, turned(yaw, odom_then), yaw_sd, max(fix_sd, float(sd))),
                        f'last AMCL pose ({age:.0f} s old) + odom')
        except (TypeError, ValueError):
            pass
    if ekf is not None:
        return ekf
    if last_good is not None:
        return (last_good[0], last_good[1], turned(last_good[2], last_good[3]), yaw_sd, fix_sd), \
            'last confident AMCL + odom'
    return None, 'no EKF and no confident AMCL pose'


def load_zone_centres(path: str, defaults: Dict[str, Tuple[float, float]] = None) -> Dict[str, Tuple[float, float]]:
    """Zone centres from a json file ({colour: {x, y, ...}} as CentreEstimator.estimates writes, or {colour: [x, y]}),
    over the defaults. A missing or unreadable file gives the defaults."""
    import os
    out = dict(DEFAULT_ZONE_CENTRES if defaults is None else defaults)
    try:
        with open(os.path.expanduser(path)) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return out
    for colour, v in data.items():
        try:
            out[colour] = (float(v['x']), float(v['y'])) if isinstance(v, dict) else (float(v[0]), float(v[1]))
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    return out


def main():
    """Offline check on a saved frame: prints the sightings and writes an overlay picture."""
    import cv2
    img, info_path, floor_path = sys.argv[1:4]
    out = sys.argv[4] if len(sys.argv) > 4 else None
    bgr = cv2.imread(img)
    info = json.load(open(info_path))
    K = (info.get('info') or info)['K']
    floor = FloorPlane.from_dict(json.load(open(floor_path)))
    print(f'horizon row {horizon_row(K, floor):.1f}; camera {floor.height:.3f} m up, pitch {floor.pitch_down_deg:+.1f}')
    sightings = detect_zones(bgr, K, floor)
    for s in sightings:
        print(f'{s.colour:6s} fwd {s.fwd:+.2f} left {s.left:+.2f} (range {s.range:.2f} m) area {s.area_m2:.2f} m2 '
              f'{s.n_px} px fill {s.fill:.2f} complete {s.complete} '
              f'edge {"-" if s.edge_angle is None else f"{math.degrees(s.edge_angle):.1f} deg"}')
    if not sightings:
        print('no zone mats seen')
    if out:
        hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
        vis = bgr.copy()
        for colour, col in (('green', (0, 255, 0)), ('blue', (255, 0, 0)), ('red', (0, 0, 255)),
                            ('yellow', (0, 255, 255))):
            cnts, _ = cv2.findContours(zone_mask(hsv, colour), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, col, 1)
        cv2.line(vis, (0, int(horizon_row(K, floor))), (vis.shape[1], int(horizon_row(K, floor))), (255, 255, 255), 1)
        cv2.imwrite(out, vis)


if __name__ == '__main__':
    main()
