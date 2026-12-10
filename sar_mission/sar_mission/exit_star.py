"""Find the coloured exit star printed on the SAFE (Normal Survivor) poster and latch its colour.

Detection is our team's star detector from HW4 (star_exit_pkg/star_exit.py), unchanged apart from
dropping the Nav2 / arena-goal parts (the mission node does the navigation):
    1. HSV threshold for each exit colour (red / yellow / green / blue).
    2. Contours -> 5-pointed star shape test (solidity, aspect, 5 deep concavities, radial symmetry),
       which rejects the survivor's maroon shirt, clothes on the photo posters, chairs, tape...
    3. ExitLatch: commit to a colour only after it is seen consistently, then never change.
Checked on the real posters: all four star colours found, no false stars on the other 11 posters.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

# OpenCV HSV: H 0-179, S 0-255, V 0-255. Red wraps around the hue circle, so it has two ranges.
HSV_RANGES = {
    'red':    [((0, 100, 70), (10, 255, 255)), ((168, 100, 70), (179, 255, 255))],
    'yellow': [((18, 95, 100), (35, 255, 255))],
    'green':  [((36, 55, 50), (88, 255, 255))],
    'blue':   [((92, 95, 55), (135, 255, 255))],
}

# Hue bands for reading the star directly inside the warped Normal Survivor bottom-right corner
# (no hue gap between yellow and green so printed lime-green under warm light is never dropped)
POSTER_STAR_HUES = {
    'red':    ((0, 14), (165, 179)),
    'yellow': ((15, 35),),
    'green':  ((36, 88),),
    'blue':   ((89, 140),),
}

MIN_AREA_PX = 60              # ignore blobs smaller than this (~15 px wide star)
SOLIDITY_RANGE = (0.35, 0.75)
ASPECT_RANGE = (0.6, 1.6)
DEEP_DEFECT_RANGE = (4, 6)    # allow one defect to merge/split under blur or perspective
# Radial symmetry measured on the printouts: outer CV ~0.04, inner CV ~0.05, inner/outer ~0.42
MAX_OUTER_CV = 0.20
MAX_INNER_CV = 0.20
RADIUS_RATIO_RANGE = (0.28, 0.58)


@dataclass
class StarDetection:
    colour: str
    bbox: tuple               # x, y, w, h in pixels
    center: tuple             # u, v in pixels
    area: float
    solidity: float
    n_points: int


def colour_mask(hsv: np.ndarray, colour: str) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HSV_RANGES[colour]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def radial_symmetry_ok(contour: np.ndarray, defects) -> bool:
    if defects is None:
        return False
    m = cv2.moments(contour)
    if m['m00'] == 0:
        return False
    centre = np.array([m['m10'] / m['m00'], m['m01'] / m['m00']])
    d = defects.reshape(-1, 4)
    d = d[np.argsort(-d[:, 3])][:5]                       # 5 deepest concavities
    inner = np.linalg.norm(contour[d[:, 2], 0] - centre, axis=1)
    hull = cv2.convexHull(contour)
    tips = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    outer = np.linalg.norm(tips - centre, axis=1)
    return bool(outer.std() / outer.mean() <= MAX_OUTER_CV
                and inner.std() / inner.mean() <= MAX_INNER_CV
                and RADIUS_RATIO_RANGE[0] <= inner.mean() / outer.mean() <= RADIUS_RATIO_RANGE[1])


def star_shape(contour: np.ndarray):
    """Return (is_star, solidity, number_of_deep_concavities)."""
    area = cv2.contourArea(contour)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    if hull_area <= 0:
        return False, 0.0, 0
    solidity = area / hull_area
    x, y, w, h = cv2.boundingRect(contour)
    aspect = w / max(h, 1)
    hull_idx = cv2.convexHull(contour, returnPoints=False)
    n_deep, defects = 0, None
    if hull_idx is not None and len(hull_idx) > 3:
        try:
            defects = cv2.convexityDefects(contour, hull_idx)
        except cv2.error:
            defects = None
        if defects is not None:
            depths = defects.reshape(-1, 4)[:, 3] / 256.0
            n_deep = int(np.sum(depths > 0.12 * math.sqrt(area)))
    ok = (SOLIDITY_RANGE[0] <= solidity <= SOLIDITY_RANGE[1]
          and ASPECT_RANGE[0] <= aspect <= ASPECT_RANGE[1]
          and DEEP_DEFECT_RANGE[0] <= n_deep <= DEEP_DEFECT_RANGE[1]
          and radial_symmetry_ok(contour, defects))
    return ok, solidity, n_deep


def detect_stars(bgr: np.ndarray, colours=None) -> List[StarDetection]:
    """All coloured 5-pointed stars in a BGR image, largest first."""
    colours = colours or list(HSV_RANGES)
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    found = []
    for colour in colours:
        contours, _ = cv2.findContours(colour_mask(hsv, colour), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < MIN_AREA_PX:
                continue
            ok, solidity, n = star_shape(c)
            if ok:
                x, y, w, h = cv2.boundingRect(c)
                found.append(StarDetection(colour, (x, y, w, h), (x + w // 2, y + h // 2),
                                           area, round(solidity, 3), n))
    found.sort(key=lambda d: d.area, reverse=True)
    return found


def detect_star_on_poster(bgr: np.ndarray, quad: np.ndarray) -> Optional[StarDetection]:
    """Read the exit star directly from the known bottom-right corner of a matched SAFE poster.

    More reliable than full-frame contour matching at longer range, steep angles, blur, or
    warm indoor lighting (especially for printed green stars).
    """
    W, H = 600, 424
    dst = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    warp = cv2.warpPerspective(bgr, M, (W, H), flags=cv2.INTER_AREA)

    # Bottom-right corner where the star sits on all 4 star variants (plain poster is white here)
    x0, y0, x1, y1 = 445, 260, 590, 410
    roi = warp[y0:y1, x0:x1]
    hsv = cv2.cvtColor(cv2.GaussianBlur(roi, (3, 3), 0), cv2.COLOR_BGR2HSV)
    sat_mask = (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 50)
    n_sat = int(np.count_nonzero(sat_mask))
    roi_area = roi.shape[0] * roi.shape[1]
    if n_sat < 0.08 * roi_area:
        return None

    h_vals = hsv[:, :, 0][sat_mask]
    counts = {}
    for colour, bands in POSTER_STAR_HUES.items():
        m = np.zeros_like(h_vals, dtype=bool)
        for lo, hi in bands:
            m |= (h_vals >= lo) & (h_vals <= hi)
        counts[colour] = int(np.count_nonzero(m))

    best_colour, best_count = max(counts.items(), key=lambda kv: kv[1])
    if best_count < max(0.50 * n_sat, 0.06 * roi_area):
        return None

    # Project the star box back into image coordinates for display/logging
    M_inv = np.linalg.inv(M)
    box_warp = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
    box_img = cv2.perspectiveTransform(box_warp, M_inv).reshape(4, 2)
    bx, by, bw, bh = cv2.boundingRect(np.round(box_img).astype(np.int32))
    img_area = float(cv2.contourArea(box_img.astype(np.float32))) * (best_count / roi_area)
    return StarDetection(
        colour=best_colour,
        bbox=(bx, by, bw, bh),
        center=(bx + bw // 2, by + bh // 2),
        area=round(img_area, 1),
        solidity=0.5,
        n_points=5,
    )


# Star read inside an upright YOLO box (detect_star_in_box). The star is printed at the TOP-RIGHT of the
# portrait SAFE poster, next to the raised fist. Tuned on the 123 hand-checked SAFE boxes of the poster
# dataset (sessions 1-4, sample, ZED): 106/120 right, 0 wrong colours, 4 stray stars on far/edge-on posters.
# Bands: (hue ranges, minimum saturation, minimum value as a fraction of the poster paper's brightness).
BOX_STAR_BANDS = {
    'red':    (((0, 9), (168, 179)), 70, 0.50),   # dim red stars reach hue 168-179, same as the shirt
    'yellow': (((21, 40),), 60, 0.50),
    'green':  (((41, 92),), 40, 0.30),
    'blue':   (((93, 135),), 45, 0.30),
}
BOX_ROI = (0.40, 0.0, 1.0, 0.50)   # x0, y0, x1, y1 as fractions of the box: right 60 %, top half
BOX_ROI_WIDTH = 160                # ROI is rescaled to this width so the thresholds are size-independent


def detect_star_in_box(bgr: np.ndarray, box) -> Optional[StarDetection]:
    """Read the exit star inside an upright SAFE box (x1, y1, x2, y2), e.g. from YOLO.

    detect_star_on_poster expects the matcher's exact poster outline and reads the bottom-right
    corner of a landscape warp; on an upright YOLO box that lands on the floor or a cone. Here: the
    largest compact blob of one star colour in the top-right of the box that does not touch the
    ROI's top, right or bottom edge (cones, court lines, background) and sits on white paper.
    Red blobs must also lie right of / above the survivor's maroon shirt and head.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    fx0, fy0, fx1, fy1 = BOX_ROI
    rx0, ry0 = max(int(x1 + fx0 * w), 0), max(int(y1 + fy0 * h), 0)
    rx1, ry1 = min(int(x1 + fx1 * w), bgr.shape[1]), min(int(y1 + fy1 * h), bgr.shape[0])
    if rx1 - rx0 < 8 or ry1 - ry0 < 8:
        return None
    scale = BOX_ROI_WIDTH / (rx1 - rx0)
    roi = cv2.resize(bgr[ry0:ry1, rx0:rx1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(cv2.GaussianBlur(roi, (3, 3), 0), cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    rh, rw = hue.shape
    area_roi = rh * rw
    paper = sat < 50
    if paper.sum() < 0.15 * area_roi:
        return None                                   # no poster paper in view
    paper_v = float(np.median(val[paper]))
    white = (sat < 55) & (val >= 0.7 * paper_v)
    kernel = np.ones((3, 3), np.uint8)

    best = None
    for colour, (bands, s_min, v_frac) in BOX_STAR_BANDS.items():
        mask = np.zeros(hue.shape, bool)
        for lo, hi in bands:
            mask |= (hue >= lo) & (hue <= hi)
        mask &= (sat >= s_min) & (val >= max(40, v_frac * paper_v))
        mask = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < max(120, 0.004 * area_roi) or area > 0.25 * area_roi:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            if by <= 1 or bx + bw >= rw - 1 or by + bh >= rh - 1:
                continue                              # cut by the ROI edge: cone, line, background
            solidity = area / max(cv2.contourArea(cv2.convexHull(c)), 1.0)
            if not (0.5 <= bw / max(bh, 1) <= 1.8 and 0.5 <= solidity <= 0.97):
                continue
            cx, cy = (bx + bw / 2) / rw, (by + bh / 2) / rh
            if colour == 'red' and (cx < 0.3 or cy > 0.55):
                continue                              # the shirt / head, not a star
            blob = np.zeros(hue.shape, np.uint8)
            cv2.drawContours(blob, [c], -1, 255, -1)
            r = max(3, int(0.25 * max(bw, bh)))
            ring = (cv2.dilate(blob, np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0) & (blob == 0)
            if white[ring].mean() < 0.45:
                continue                              # not printed on white paper
            if best is None or area > best[1]:
                best = (colour, area, solidity, (bx, by, bw, bh))
    if best is None:
        return None
    colour, area, solidity, (bx, by, bw, bh) = best
    ix, iy = int(rx0 + bx / scale), int(ry0 + by / scale)
    iw, ih = max(1, int(bw / scale)), max(1, int(bh / scale))
    return StarDetection(colour, (ix, iy, iw, ih), (ix + iw // 2, iy + ih // 2),
                         round(area / scale ** 2, 1), round(solidity, 3), 5)


class ExitVotes:
    """Majority vote over the whole run (11 Dec 2026). There is ONE exit star colour per run, so every other colour
    seen is a misread; the first-to-5 latch locked in early misreads for good (10 Dec run 3 latched GREEN, a colour
    no poster has). Votes are only counted, never committed: decide() is asked when it is time to leave."""

    def __init__(self, required: int = 5):
        self.required = required
        self.counts = Counter()
        self._order = []                       # colours in the order they first reached `required` (tie break)

    def add(self, detections: List[StarDetection]) -> None:
        if detections:
            c = detections[0].colour           # largest = closest star
            self.counts[c] += 1
            if self.counts[c] == self.required:
                self._order.append(c)

    def decide(self) -> Optional[str]:
        """The colour with the most votes, if it has at least `required`; a tie goes to the first to get there."""
        if not self._order:
            return None
        top = max(self.counts[c] for c in self._order)
        return next(c for c in self._order if self.counts[c] == top)

    def summary(self) -> str:
        return ', '.join(f'{c} {n}' for c, n in self.counts.most_common()) or 'none'

    @property
    def sightings(self) -> int:
        return sum(self.counts.values())


@dataclass
class ExitLatch:
    """Commit to an exit colour once `required` of the last `window` star sightings agree."""
    window: int = 10
    required: int = 5
    exit_colour: Optional[str] = None
    _votes: deque = field(default=None, repr=False)

    def __post_init__(self):
        self._votes = deque(maxlen=self.window)

    def update(self, detections: List[StarDetection]) -> Optional[str]:
        if self.exit_colour is not None:
            return self.exit_colour            # latched: never change mid-run
        if detections:
            self._votes.append(detections[0].colour)   # largest = closest star
            colour, n = Counter(self._votes).most_common(1)[0]
            if n >= self.required:
                self.exit_colour = colour
        return self.exit_colour

    @property
    def sightings(self) -> int:
        return len(self._votes)
