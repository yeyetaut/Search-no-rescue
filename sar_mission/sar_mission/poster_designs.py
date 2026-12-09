"""Which of the 15 poster designs a YOLO box shows (YOLO only knows the 4 classes).

Every poster in the arena has its own design, so the design tells two standees of the same class apart, and two
sightings of the same design are the same standee however far apart their depth put them (TargetRegistry).

- SAFE: the 5 designs are the same picture with a different star (blue, red, yellow, green, none). The star
  detector already reads it ('SAFE (BLUE Star)'), so nothing is done here.
- HOSTAGE (4), INJURED (2), THREAT (4): the box, without its edges, shrunk to 16 x 22 grey pixels and compared
  (normalised cross-correlation) with each reference of the same class, turned upright (the files are stored on
  their side).

Tuned on 9 Dec (63 YOLO boxes from the localisation test): accepting a design only when it is clearly the best
(distance <= 0.6 and 0.2 better than the next) named 7 of the 20 HOSTAGE / INJURED / THREAT boxes >= 40 px tall,
all right by eye; the rest (oblique, blurred, cut off by the image edge) stay unnamed rather than guessed. One
clear sighting is enough: a target's design is its most-voted one.
"""

import glob
import os
from typing import List, Optional, Tuple

import numpy as np

from sar_mission.target_matcher import class_from_filename

SIZE = (16, 22)          # (w, h) of the compared grey thumbnails: portrait, like the posters


def _thumb(bgr: np.ndarray, trim: float) -> np.ndarray:
    import cv2
    h, w = bgr.shape[:2]
    r0, c0 = int(h * trim), int(w * trim)
    c = bgr[r0:max(int(h * (1 - trim)), r0 + 1), c0:max(int(w * (1 - trim)), c0 + 1)]
    g = cv2.cvtColor(cv2.resize(c, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def design_name(path: str) -> str:
    """'targets/A3 - Threat 2.jpg' -> 'Threat 2'; 'A3 - Threat.jpg' -> 'Threat 1' (a bare class name would read as
    'class only, design unknown': targets.is_design)."""
    name = os.path.splitext(os.path.basename(path))[0]
    name = name.split(' - ', 1)[1] if ' - ' in name else name
    return f'{name} 1' if name.upper() in ('SAFE', 'INJURED', 'HOSTAGE', 'THREAT') else name


class DesignMatcher:
    def __init__(self, targets_dir: str, max_dist: float = 0.6, min_margin: float = 0.2, min_height: float = 40.0):
        import cv2
        self.max_dist, self.min_margin, self.min_height = max_dist, min_margin, min_height
        self.refs: List[Tuple[str, str, np.ndarray]] = []          # (design, class, thumbnail)
        for p in sorted(glob.glob(os.path.join(targets_dir, '*.jpg')) + glob.glob(os.path.join(targets_dir, '*.png'))):
            img = cv2.imread(p)
            label = class_from_filename(p)
            if img is None or label is None or label == 'SAFE':
                continue
            if img.shape[1] > img.shape[0]:                         # stored on its side: stand it up
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            self.refs.append((design_name(p), label, _thumb(img, 0.03)))

    def identify(self, bgr: np.ndarray, box: Tuple[float, float, float, float], label: str) -> Optional[str]:
        """Design shown in the image box (x0, y0, x1, y1) of a poster of class `label`, or None if unsure."""
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        h_img, w_img = bgr.shape[:2]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w_img, x1), min(h_img, y1)
        if y1 - y0 < self.min_height or x1 - x0 < 8:
            return None
        cands = sorted((1.0 - float((_thumb(bgr[y0:y1, x0:x1], 0.08) * t).sum()), d)
                       for d, lab, t in self.refs if lab == label)
        if not cands or cands[0][0] > self.max_dist:
            return None
        if len(cands) > 1 and cands[1][0] - cands[0][0] < self.min_margin:
            return None
        return cands[0][1]
