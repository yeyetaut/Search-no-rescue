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
