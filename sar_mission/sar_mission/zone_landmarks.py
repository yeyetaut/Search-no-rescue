"""Coloured zone mats as landmarks for localisation (8 Dec 2026).

The four start/exit zones are filled coloured mats in the court corners, at fixed, known places. When the camera
sees one whole mat on the floor, that gives an absolute fix that doesn't depend on the ZED's tracking:
  - position: the mat's centre, projected onto the floor plane, is at (fwd, left) from the camera. Its arena
    position is known, so car = zone - R(heading) (fwd, left).
  - heading, modulo 90 deg: the mat's edges run along the court walls. Combined with a prior heading (AMCL or
    odometry, good to well under 45 deg), that gives the absolute heading.
The colours also tell the near-symmetric court's corners apart, which walls alone cannot.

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
    # TUNE on a photo of the real mat: the wood floor is H 19-22 S ~115, so this box starts above both.
    'yellow': [((24, 140, 120), (34, 255, 255))],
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


def _polygon_area(x: np.ndarray, y: np.ndarray) -> float:
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def detect_zones(bgr: np.ndarray, K: Sequence[float], floor: FloorPlane, colours: Sequence[str] = None,
                 ranges=None, max_range: float = 3.5, min_area: float = 0.15, max_area: float = 3.0,
                 min_px: int = 120, open_px: int = 5, border_px: int = 2) -> List[ZoneSighting]:
    """Find whole-ish zone mats on the floor. One sighting per colour (its largest blob), or none.

    Rejected: blobs above the horizon or past max_range (walls, red wall lines, posters), smaller than min_area m^2
    on the floor (thin red floor lines, glare, far specks; `open_px` also erodes lines away), or bigger than
    max_area (a colour range that has caught the whole wooden floor).
    """
    import cv2
    H, W = bgr.shape[:2]
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    hz = horizon_row(K, floor)
    kernel = np.ones((open_px, open_px), np.uint8) if open_px > 1 else None
    out = []
    for colour in (colours or list((ranges or ZONE_HSV))):
        m = zone_mask(hsv, colour, ranges)
        m[:max(0, int(math.ceil(hz)) + 2)] = 0                     # nothing at or above the horizon is on the floor
        if kernel is not None:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            continue
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[i, cv2.CC_STAT_AREA] < min_px:
            continue
        x, y, w, h = (int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH,
                                                  cv2.CC_STAT_HEIGHT))
        vs, us = np.nonzero(lab == i)
        f, l = pixels_to_ground(us + 0.5, vs + 0.5, K, floor)
        ok = np.isfinite(f) & (np.hypot(f, l) <= max_range)
        if ok.sum() < min_px:
            continue
        f, l = f[ok], l[ok]
        cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=len)[:, 0, :].astype(float)
        cf, cl = pixels_to_ground(c[:, 0] + 0.5, c[:, 1] + 0.5, K, floor)
        good = np.isfinite(cf)
        if good.sum() < 4:
            continue
        cf, cl = cf[good], cl[good]
        area = _polygon_area(cf, cl)
        if not (min_area <= area <= max_area):
            continue
        complete = x > border_px and x + w < W - border_px and y + h < H - border_px
        pts = np.stack([cf, cl], 1).astype(np.float32)
        (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(pts)
        rect_area = max(rw * rh, 1e-9)
        fill = float(min(1.0, area / rect_area))
        edge = math.radians(ang) % (math.pi / 2) if complete and fill >= 0.75 else None
        # centre: the floor-area centroid of the projected outline (pixel means would favour the near end)
        out.append(ZoneSighting(colour, float(np.mean(cf) if not complete else _centroid(cf, cl)[0]),
                                float(np.mean(cl) if not complete else _centroid(cf, cl)[1]),
                                float(area), int(ok.sum()), bool(complete), edge, fill))
    return out


def _centroid(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Area centroid of a closed polygon (falls back to the vertex mean for a degenerate one)."""
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() / 2.0
    if abs(a) < 1e-9:
        return float(x.mean()), float(y.mean())
    return float(((x + x1) * cr).sum() / (6 * a)), float(((y + y1) * cr).sum() / (6 * a))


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


def amcl_lifecycle_action(state: Optional[str], since: Optional[float], now: float, grace: float = 8.0,
                          busy: bool = False) -> Optional[str]:
    """What to do about AMCL's lifecycle state (from /amcl/get_state), so a respawned AMCL is switched back on.

    Watching for the node to vanish missed the 8 Dec respawn test: AMCL was back 3.5 s after being killed, the
    node list still showed it, and it then sat unconfigured (no pose at all) for 12 min. Asking the state works
    however fast the respawn is.
      state: 'active' | 'inactive' | 'unconfigured' | transitional label | None (no answer: dead or starting)
      since: when AMCL was first seen in this non-active state (None while active)
      grace: s to leave a non-active AMCL alone first, so the lifecycle manager's own start-up isn't fought
    Returns 'revive' (configure + activate), 'activate', or None.
    """
    if busy or state in (None, 'active') or since is None or now - since < grace:
        return None
    if state == 'unconfigured':
        return 'revive'
    if state == 'inactive':
        return 'activate'
    return None                     # configuring / activating / finalized ...: nothing safe to do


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
