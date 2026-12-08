"""Poster detectors behind one interface, so the mission can switch from feature matching to YOLO.

Every detector has ``detect(bgr) -> List[detection]``. A detection has the same fields as
``target_matcher.Match``: ``name`` (which poster / YOLO class), ``label`` (SAFE / INJURED / HOSTAGE /
THREAT), ``score`` (0..1), ``inliers`` and ``quad`` (4x2 corners in pixels, order TL, TR, BR, BL), plus
``center`` and ``height_px``. The rest of the pipeline (depth_at, detect_star_on_poster, TargetRegistry)
only uses those fields, so it does not care which detector produced them.

    matcher  ORB feature matching against the reference poster JPGs (target_matcher.TargetMatcher)
    yolo     a trained Ultralytics YOLO model (.pt, or an exported .onnx / .engine)

The YOLO class names are mapped to the four scored classes with the same keywords as the reference
file names ('survivor' -> SAFE, 'injured', 'hostage', 'threat'), so a model trained either on the 4
classes or on the individual posters ("Normal Survivor (BLUE Star)", "Threat 2", ...) works.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sar_mission.target_matcher import Match, TargetMatcher, class_from_filename


@dataclass
class Detection:
    name: str                    # YOLO class name (or poster name)
    label: str                   # SAFE / INJURED / HOSTAGE / THREAT
    score: float                 # detector confidence, 0..1
    quad: np.ndarray             # 4x2 corners (TL, TR, BR, BL), pixels
    inliers: int = 0             # feature-matching only; 0 for YOLO

    @property
    def center(self) -> Tuple[float, float]:
        c = self.quad.mean(axis=0)
        return float(c[0]), float(c[1])

    @property
    def height_px(self) -> float:
        """Longest side, same definition as Match.height_px (used for the minimum-size gate)."""
        q = self.quad
        return float(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]),
                         np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))


def box_to_quad(x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    """Axis-aligned box -> 4x2 quad in the TL, TR, BR, BL order the rest of the pipeline expects."""
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


class MatcherDetector:
    """Feature matching against the reference poster images (the original pipeline)."""

    def __init__(self, targets_dir: str, min_score: float = 0.45):
        self.matcher = TargetMatcher(targets_dir, min_score=min_score)

    def describe(self) -> str:
        return f'feature matcher, {len(self.matcher.refs)} reference posters'

    def detect(self, bgr: np.ndarray) -> List[Match]:
        return self.matcher.match(bgr)


class YoloDetector:
    """Ultralytics YOLO. ``model`` can be injected (tests); otherwise loaded from ``model_path``."""

    def __init__(self, model_path: str = '', conf: float = 0.5, imgsz: int = 1280,
                 class_map: Optional[Dict[str, str]] = None, model=None, device: Optional[str] = None):
        if model is None:
            if not model_path:
                raise ValueError("detector 'yolo' needs the yolo_model parameter (path to the trained weights)")
            from ultralytics import YOLO  # imported here so the matcher path never needs ultralytics
            model = YOLO(model_path)
        self.model = model
        self.model_path = model_path
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.names: Dict[int, str] = dict(getattr(model, 'names', {}) or {})
        self.class_map = {k.lower(): v for k, v in (class_map or {}).items()}
        # Fail at start-up, not mid-run, if a class name can't be mapped to a scored class
        unmapped = [n for n in self.names.values() if self.label_for(n) is None]
        if unmapped:
            raise ValueError(f'YOLO classes {unmapped} do not map to SAFE/INJURED/HOSTAGE/THREAT; '
                             'rename them or pass yolo_class_map')

    def label_for(self, name: str) -> Optional[str]:
        return self.class_map.get(name.lower()) or class_from_filename(name)

    def describe(self) -> str:
        return f'YOLO {self.model_path or "(injected)"}, imgsz={self.imgsz}, conf>={self.conf}, ' \
               f'classes={list(self.names.values())}'

    def detect(self, bgr: np.ndarray) -> List[Detection]:
        kwargs = dict(conf=self.conf, imgsz=self.imgsz, verbose=False)
        if self.device:
            kwargs['device'] = self.device
        result = self.model.predict(bgr, **kwargs)[0]
        boxes = result.boxes
        xyxy = _as_numpy(boxes.xyxy)
        confs = _as_numpy(boxes.conf)
        classes = _as_numpy(boxes.cls).astype(int)
        out = []
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, classes):
            name = self.names.get(int(k), str(k))
            label = self.label_for(name)
            if label is None:
                continue
            out.append(Detection(name, label, float(c), box_to_quad(x1, y1, x2, y2)))
        out.sort(key=lambda d: d.score, reverse=True)
        return out


def _as_numpy(x) -> np.ndarray:
    """Ultralytics returns torch tensors; tests pass numpy arrays."""
    if hasattr(x, 'cpu'):
        x = x.cpu().numpy()
    return np.asarray(x)


def parse_class_map(pairs: Sequence[str]) -> Dict[str, str]:
    """ROS can't take a dict parameter: ['person_red=SAFE', 'bad_guy=THREAT'] -> {...}. '' entries ignored."""
    out = {}
    for p in pairs:
        if p and '=' in p:
            k, v = p.split('=', 1)
            out[k.strip()] = v.strip().upper()
    return out


def make_detector(kind: str, *, targets_dir: str = '', min_score: float = 0.45, yolo_model: str = '',
                  yolo_conf: float = 0.5, yolo_imgsz: int = 1280, yolo_class_map: Sequence[str] = (),
                  yolo_device: str = '', yolo_class_names: Sequence[str] = ()):
    kind = kind.lower()
    if kind == 'matcher':
        return MatcherDetector(targets_dir, min_score=min_score)
    if kind == 'yolo' and yolo_model.endswith(('.engine', '.trt')):
        # TensorRT engine: our own runner (yolo_trt.py), no torch / ultralytics needed. The engine has no class
        # names, so they come from yolo_class_names (default: the training order SAFE, INJURED, HOSTAGE, THREAT).
        from sar_mission.yolo_trt import CLASS_NAMES, YoloTrtDetector
        names = [n for n in yolo_class_names if n] or list(CLASS_NAMES)
        return YoloTrtDetector(yolo_model, conf=yolo_conf, class_names=names,
                               class_map=parse_class_map(yolo_class_map))
    if kind == 'yolo':
        return YoloDetector(yolo_model, conf=yolo_conf, imgsz=yolo_imgsz,
                            class_map=parse_class_map(yolo_class_map), device=yolo_device or None)
    raise ValueError(f"unknown detector '{kind}' (use 'matcher' or 'yolo')")
