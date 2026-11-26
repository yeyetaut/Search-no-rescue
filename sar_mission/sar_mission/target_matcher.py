"""Recognise the challenge's printed targets (A3 posters) in a camera frame.

The 15 posters are fixed images (see ../targets/), so instead of reading body poses we recognise the
poster itself:

    1. ORB features of every reference poster are computed once.
    2. Per frame: ORB features of the frame, ratio-test matches against each reference, RANSAC homography.
    3. Every candidate homography is sanity-checked (convex, sensible size and shape: rejects the
       degenerate fits that squash all matches into one spot) and then *verified*: the matched region is
       warped back to the reference's shape and compared with the reference (grey correlation + colour
       histogram). Only verified matches are returned.

A match gives the poster's class (SAFE / INJURED / HOSTAGE / THREAT), the specific poster, and its corner
quad in the image, whose centre is used with the depth image to locate the target.

Pure OpenCV + numpy, no ROS, so it is unit-tested on the real poster images.
"""

import glob
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

CLASS_KEYWORDS = (('threat', 'THREAT'), ('injured', 'INJURED'), ('hostage', 'HOSTAGE'),
                  ('survivor', 'SAFE'), ('safe', 'SAFE'))


def class_from_filename(path: str) -> Optional[str]:
    name = os.path.basename(path).lower()
    for key, label in CLASS_KEYWORDS:
        if key in name:
            return label
    return None


@dataclass
class Reference:
    name: str
    label: str
    image: np.ndarray            # BGR, resized to ref_width
    keypoints: list
    descriptors: np.ndarray
    patch: np.ndarray            # small grey patch for verification
    hist: np.ndarray             # HSV colour histogram for verification


@dataclass
class Match:
    name: str                    # which poster, e.g. "Threat 4"
    label: str                   # SAFE / INJURED / HOSTAGE / THREAT
    inliers: int
    score: float                 # verification score, 0..1
    quad: np.ndarray             # 4x2 poster corners in the frame (pixels)

    @property
    def center(self) -> Tuple[float, float]:
        c = self.quad.mean(axis=0)
        return float(c[0]), float(c[1])

    @property
    def height_px(self) -> float:
        q = self.quad
        return float(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]),
                         np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))


PATCH_SIZE = (48, 34)            # (w, h) for the verification patch (A3 aspect)


def _patch(bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(bgr, PATCH_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g = g.astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)


def _hist(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def _convex_ok(quad: np.ndarray, min_area: float, max_aspect: float) -> bool:
    if not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
        return False
    area = cv2.contourArea(quad.astype(np.float32))
    if area < min_area:
        return False
    sides = [np.linalg.norm(quad[(i + 1) % 4] - quad[i]) for i in range(4)]
    if min(sides) < 1e-3:
        return False
    # opposite sides of a poster seen in perspective stay within a factor of each other
    if max(sides[0], sides[2]) / min(sides[0], sides[2]) > 3 or max(sides[1], sides[3]) / min(sides[1], sides[3]) > 3:
        return False
    w, h = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
    return max(w, h) / min(w, h) < max_aspect


class TargetMatcher:
    def __init__(self, ref_dir: str, ref_widths=(600, 250), n_features: int = 800,
                 frame_features: int = 1800, ratio: float = 0.8, min_inliers: int = 12,
                 min_score: float = 0.45, min_quad_area: float = 900.0):
        self.orb = cv2.ORB_create(nfeatures=n_features, fastThreshold=10)
        self.orb_frame = cv2.ORB_create(nfeatures=frame_features, fastThreshold=10)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ratio, self.min_inliers, self.min_score = ratio, min_inliers, min_score
        self.min_quad_area = min_quad_area
        self.refs: List[Reference] = []
        paths = sorted(glob.glob(os.path.join(ref_dir, '*.jpg')) + glob.glob(os.path.join(ref_dir, '*.png')))
        has_plain_survivor = any('(no sign)' in os.path.basename(p).lower() for p in paths)
        for path in paths:
            # All 5 Normal Survivor posters are ~97% identical (differing only in the small exit star,
            # which exit_star.py detects). Keep only the plain copy to avoid misleading colour flips
            # in poster names and cut matching time by ~27%.
            if has_plain_survivor and 'star)' in os.path.basename(path).lower():
                continue
            label = class_from_filename(path)
            img = cv2.imread(path)
            if label is None or img is None:
                continue
            name = os.path.splitext(os.path.basename(path))[0].replace('A3 - ', '')
            if '(no sign)' in name.lower():
                name = 'Normal Survivor'
            h, w = img.shape[:2]
            # Several sizes per poster: ORB only matches over a limited scale range, and the poster may
            # fill the frame (close) or be ~100 px tall (several metres away)
            for rw in ref_widths:
                im = cv2.resize(img, (rw, int(round(h * rw / w))), interpolation=cv2.INTER_AREA)
                kp, des = self.orb.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None)
                if des is not None and len(kp) >= self.min_inliers:
                    self.refs.append(Reference(name, label, im, kp, des, _patch(im), _hist(im)))
        if not self.refs:
            raise FileNotFoundError(f'No reference posters found in {ref_dir}')

    def verify(self, frame: np.ndarray, quad: np.ndarray, ref: Reference) -> float:
        """Warp the matched region back to the reference's shape and compare: 0 (different) .. 1 (same)."""
        h, w = ref.image.shape[:2]
        M = cv2.getPerspectiveTransform(quad.astype(np.float32),
                                        np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        back = cv2.warpPerspective(frame, M, (w, h), flags=cv2.INTER_AREA)
        ncc = float((_patch(back) * ref.patch).mean())                      # -1..1
        hist = float(cv2.compareHist(_hist(back), ref.hist, cv2.HISTCMP_CORREL))  # -1..1
        return max(0.0, 0.6 * ncc + 0.4 * hist)

    def match(self, frame: np.ndarray, max_results: int = 4) -> List[Match]:
        """All verified posters in a BGR frame, best first; at most one match per image region."""
        kp, des = self.orb_frame.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
        if des is None or len(kp) < self.min_inliers:
            return []
        frame_pts = np.float32([k.pt for k in kp])
        candidates: List[Match] = []
        for ref in self.refs:
            pairs = self.bf.knnMatch(ref.descriptors, des, k=2)
            good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < self.ratio * p[1].distance]
            if len(good) < self.min_inliers:
                continue
            src = np.float32([ref.keypoints[m.queryIdx].pt for m in good])
            dst = frame_pts[[m.trainIdx for m in good]]
            H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if H is None:
                continue
            inl = inl.ravel().astype(bool)
            # inliers must be distinct frame points (a degenerate fit maps many onto one)
            n_inl = len({m.trainIdx for m, ok in zip(good, inl) if ok})
            if n_inl < self.min_inliers:
                continue
            h, w = ref.image.shape[:2]
            quad = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2),
                                            H).reshape(4, 2)
            if not np.all(np.isfinite(quad)) or not _convex_ok(quad, self.min_quad_area, 3.0):
                continue
            score = self.verify(frame, quad, ref)
            if score >= self.min_score:
                candidates.append(Match(ref.name, ref.label, n_inl, score, quad))
        # Best first; drop weaker candidates covering the same poster (overlapping centres)
        candidates.sort(key=lambda m: (m.score, m.inliers), reverse=True)
        out: List[Match] = []
        for c in candidates:
            if all(not cv2.pointPolygonTest(o.quad.astype(np.float32).reshape(-1, 1, 2), c.center, False) >= 0
                   for o in out):
                out.append(c)
            if len(out) >= max_results:
                break
        return out


def pixel_to_camera(u: float, v: float, depth_m: float, fx: float, fy: float, cx: float, cy: float):
    """Back-project a pixel with depth to a 3D point in the camera *optical* frame (x right, y down, z fwd)."""
    return np.array([(u - cx) * depth_m / fx, (v - cy) * depth_m / fy, depth_m])


def depth_at(depth: np.ndarray, quad: np.ndarray, scale: float = 1.0) -> Optional[float]:
    """Median valid depth inside the central part of the poster quad (depth image may be a different size:
    `scale` = depth width / rgb width)."""
    c = quad.mean(axis=0)
    inner = (c + 0.4 * (quad - c)) * scale                     # central 40 %: avoid poster edges
    mask = np.zeros(depth.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(inner).astype(np.int32), 1)
    vals = depth[mask.astype(bool)]
    vals = vals[np.isfinite(vals) & (vals > 0.2)]
    return float(np.median(vals)) if len(vals) >= 5 else None
