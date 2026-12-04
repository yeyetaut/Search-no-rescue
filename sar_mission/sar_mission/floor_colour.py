"""Where does the coloured court floor end? A depth-free obstacle check for glass and plain walls (4 Dec).

The ZED's depth looks straight through the glass wall and gets nothing from a plain white wall, so neither
shows up in the depth scan. In colour they're easy: the court floor is warm, saturated wood (plus red lines and
coloured zone tape), while glass, its metal rail, the grey floor behind it, white walls, posters and people are
nearly colourless. Walking up each image column from the bottom, the first run of non-floor pixels is where
something stands on the floor; the floor plane turns that image row into a distance.

Tried on the 3 capture sessions (2-3 Dec, ~600 ZED frames): the edge sat on the glass rail, on the base of the
plain walls, boxes and posters, and nowhere on open floor (zone mats, red lines and light glare stay "floor").
Orange cones count as floor by colour - the depth scan sees those.
"""

import numpy as np

from sar_mission.depth_scan import FloorPlane, expected_floor_range

MASK_HEIGHT = 360   # the colour mask is worked out at this height whatever the camera resolution


def floor_mask_from_hsv(hsv: np.ndarray, sat_min: int = 50, val_min: int = 60) -> np.ndarray:
    """True where a pixel looks like court floor. hsv: OpenCV HSV (H 0-179, S and V 0-255)."""
    return (hsv[..., 1] >= sat_min) & (hsv[..., 2] >= val_min)


def floor_mask(bgr: np.ndarray, sat_min: int = 50, val_min: int = 60) -> np.ndarray:
    """Floor mask at MASK_HEIGHT rows. Needs OpenCV (on the car). The caller scales it against the depth image
    it is matched to (mask rows / depth rows): RGB and depth share the view, not always the resolution."""
    import cv2
    s = MASK_HEIGHT / bgr.shape[0]
    small = cv2.resize(bgr, (max(1, round(bgr.shape[1] * s)), MASK_HEIGHT), interpolation=cv2.INTER_AREA)
    return floor_mask_from_hsv(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), sat_min, val_min)


def nose_on_floor(mask: np.ndarray, bottom_frac: float = 0.04, min_cols: float = 0.4) -> bool:
    """True if the floor right in front of the car (the bottom rows) looks like court floor in at least
    `min_cols` of the columns. False = not on the wooden court (or the colours are off), so don't trust the
    check: every column would report an obstacle at the bumper."""
    rows = max(1, int(round(mask.shape[0] * bottom_frac)))
    return float(mask[-rows:].mean(axis=0).__ge__(0.5).mean()) >= min_cols


def floor_edge_rows(mask: np.ndarray, start_row: int, min_rows: int = 3, frac: float = 0.8) -> np.ndarray:
    """Per column, the image row where the floor ends: the bottom of the lowest window of `min_rows` rows that
    is at least `frac` non-floor. Only rows below start_row (the horizon) are searched. -1 = floor all the way.
    A thin red line or a glare spot is narrower than the window, so it doesn't end the floor."""
    H, W = mask.shape
    k = max(1, int(min_rows))
    nf = (~mask[::-1]).astype(np.int32)                      # row 0 = bottom of the image (nearest floor)
    c = np.vstack([np.zeros((1, W), np.int32), np.cumsum(nf, axis=0)])
    win = (c[k:] - c[:-k]) >= frac * k                       # window starting i rows up from the bottom
    last = H - 1 - max(int(start_row), 0)                    # don't look above the horizon
    win[max(last - k + 2, 0):] = False
    first = np.where(win.any(axis=0), np.argmax(win, axis=0), -1)
    return np.where(first >= 0, H - 1 - first, -1)


def colour_floor_ranges(mask: np.ndarray, scale: float, depth_cols: np.ndarray, fx: float, fy: float, cx: float,
                        cy: float, floor: FloorPlane, max_range: float = 2.5, min_range: float = 0.0,
                        min_rows: int = 3, frac: float = 0.8) -> np.ndarray:
    """Range (m, in the floor plane) to where the floor ends, for each depth-scan column; inf = nothing.

    mask/scale: from floor_mask (scale = mask px per depth-image px; depth and RGB share the view).
    depth_cols, fx, fy, cx, cy: the depth scan's columns and the depth camera's intrinsics.
    Edges farther than max_range are dropped (few image rows there, so a poor distance).
    """
    H, W = mask.shape
    fxs, fys, cxs, cys = fx * scale, fy * scale, cx * scale, cy * scale
    ucols = np.clip(np.round(np.asarray(depth_cols, dtype=np.float64) * scale).astype(int), 0, W - 1)
    rows = np.arange(H, dtype=np.float64)[:, None]
    exp_r, _ = expected_floor_range(rows, ucols[None, :].astype(np.float64), fxs, fys, cxs, cys, floor)
    below = np.isfinite(exp_r).any(axis=1)                   # rows whose rays reach the floor somewhere
    horizon = int(np.argmax(below)) if below.any() else H
    edge = floor_edge_rows(mask[:, ucols], horizon, min_rows, frac)
    r = np.full(len(ucols), np.inf)
    ok = edge >= 0
    r[ok] = exp_r[edge[ok], np.nonzero(ok)[0]]
    r[(r > max_range) | (r < min_range)] = np.inf
    return r.astype(np.float32)
