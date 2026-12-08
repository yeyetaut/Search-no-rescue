"""Detector interface: YOLO output -> detections the rest of the pipeline can use (no ultralytics needed)."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from sar_mission.detectors import (Detection, MatcherDetector, YoloDetector, box_to_quad, make_detector,
                                   parse_class_map)
from sar_mission.exit_star import detect_star_on_poster
from sar_mission.target_matcher import depth_at
from sar_mission.targets import HOSTAGE, INJURED, SAFE, THREAT

TARGETS = os.path.join(os.path.dirname(__file__), '..', 'targets')


class FakeYolo:
    """Mimics ultralytics.YOLO: .names and .predict() -> [result with .boxes.xyxy / .conf / .cls]."""

    def __init__(self, names, boxes):
        self.names = names
        self._boxes = boxes      # list of (x1, y1, x2, y2, conf, cls)
        self.calls = []

    def predict(self, img, **kwargs):
        self.calls.append(kwargs)
        b = np.array(self._boxes, dtype=np.float32).reshape(-1, 6)
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=b[:, :4], conf=b[:, 4], cls=b[:, 5]))]


FOUR_CLASSES = {0: 'survivor', 1: 'injured', 2: 'hostage', 3: 'threat'}


def test_box_to_quad_corner_order_matches_matcher():
    q = box_to_quad(10, 20, 110, 220)
    assert q.tolist() == [[10, 20], [110, 20], [110, 220], [10, 220]]   # TL, TR, BR, BL
    d = Detection('x', SAFE, 0.9, q)
    assert d.center == (60.0, 120.0)
    assert d.height_px == 200.0


def test_yolo_boxes_become_detections_with_scored_classes_best_first():
    model = FakeYolo(FOUR_CLASSES, [(0, 0, 50, 80, 0.6, 3), (100, 100, 200, 260, 0.9, 0), (5, 5, 9, 9, 0.7, 2)])
    det = YoloDetector(model=model, conf=0.4, imgsz=960)
    out = det.detect(np.zeros((720, 1280, 3), np.uint8))
    assert [d.label for d in out] == [SAFE, HOSTAGE, THREAT]
    assert [round(d.score, 2) for d in out] == [0.9, 0.7, 0.6]
    assert out[0].quad.shape == (4, 2)
    assert model.calls[0]['conf'] == 0.4 and model.calls[0]['imgsz'] == 960


def test_yolo_trained_on_individual_posters_maps_names_to_classes():
    names = {0: 'Normal Survivor (BLUE Star)', 1: 'Threat 2', 2: 'Injured', 3: 'Hostage 4'}
    det = YoloDetector(model=FakeYolo(names, [(0, 0, 10, 10, 0.8, k) for k in range(4)]))
    assert sorted(d.label for d in det.detect(np.zeros((10, 10, 3), np.uint8))) == \
        sorted([SAFE, THREAT, INJURED, HOSTAGE])


def test_unmappable_class_names_fail_at_startup_unless_mapped():
    names = {0: 'gunman', 1: 'person_star'}
    with pytest.raises(ValueError, match='gunman'):
        YoloDetector(model=FakeYolo(names, []))
    det = YoloDetector(model=FakeYolo(names, [(0, 0, 10, 10, 0.8, 0)]),
                       class_map=parse_class_map(['gunman=threat', 'person_star=SAFE', '']))
    assert det.detect(np.zeros((10, 10, 3), np.uint8))[0].label == THREAT


def test_no_boxes_gives_no_detections():
    det = YoloDetector(model=FakeYolo(FOUR_CLASSES, []))
    assert det.detect(np.zeros((10, 10, 3), np.uint8)) == []


def test_yolo_quad_works_with_depth_and_star_reader():
    """The axis-aligned YOLO quad must plug into depth_at and detect_star_on_poster unchanged."""
    depth = np.full((720, 1280), 5.0, np.float32)
    depth[200:400, 500:700] = 2.5                         # poster at 2.5 m, background at 5 m
    quad = box_to_quad(500, 200, 700, 400)
    assert depth_at(depth, quad) == pytest.approx(2.5)
    detect_star_on_poster(np.zeros((720, 1280, 3), np.uint8), quad)   # must not raise


def test_make_detector():
    assert isinstance(make_detector('matcher', targets_dir=TARGETS), MatcherDetector)
    with pytest.raises(ValueError, match='yolo_model'):
        make_detector('yolo')
    with pytest.raises(ValueError, match='unknown detector'):
        make_detector('lidar')


# ---------------- exit star inside an upright YOLO SAFE box (detect_star_in_box)

def _star(cx, cy, r_out, r_in):
    pts = []
    for i in range(10):
        r = r_out if i % 2 == 0 else r_in
        a = -np.pi / 2 + i * np.pi / 5
        pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return np.round(pts).astype(np.int32)


def _safe_poster(star_bgr=None, cone=False):
    """Grey court, white portrait poster at (500,150)-(700,450), maroon shirt, optional star top-right."""
    import cv2
    img = np.full((720, 1280, 3), (150, 160, 170), np.uint8)
    img[150:450, 500:700] = (235, 235, 235)                      # poster paper
    img[230:330, 560:620] = (40, 30, 110)                        # maroon shirt (BGR)
    cv2.circle(img, (590, 210), 14, (120, 150, 200), -1)         # head
    if star_bgr is not None:
        cv2.fillPoly(img, [_star(655, 215, 28, 12)], star_bgr)
    if cone:
        img[100:170, 640:720] = (30, 90, 240)                    # orange cone across the top edge
    return img


@pytest.mark.parametrize('colour,bgr', [('red', (40, 40, 220)), ('yellow', (40, 220, 230)),
                                        ('green', (60, 150, 40)), ('blue', (200, 110, 40))])
def test_star_in_yolo_box_reads_top_right_colour(colour, bgr):
    from sar_mission.exit_star import detect_star_in_box
    d = detect_star_in_box(_safe_poster(bgr), (500, 150, 700, 450))
    assert d is not None and d.colour == colour
    x, y, w, h = d.bbox
    assert 620 <= x + w / 2 <= 690 and 180 <= y + h / 2 <= 250    # found where the star is


def test_star_in_yolo_box_ignores_shirt_and_cone():
    """Plain SAFE poster: the maroon shirt and a cone cut by the box edge are not stars."""
    from sar_mission.exit_star import detect_star_in_box
    assert detect_star_in_box(_safe_poster(cone=True), (500, 150, 700, 450)) is None


def test_old_corner_reader_misreads_yolo_box():
    """Why the YOLO path needs detect_star_in_box: the matcher reader looks at the wrong corner."""
    d = detect_star_on_poster(_safe_poster((200, 110, 40)), box_to_quad(500, 150, 700, 450))
    assert d is None or d.colour != 'blue'
