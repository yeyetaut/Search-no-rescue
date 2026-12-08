"""TensorRT YOLO runner (yolo_trt.py): letterbox, decode + NMS, the detector interface, .engine routing (8 Dec)."""
import os

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

from sar_mission import yolo_trt  # noqa: E402
from sar_mission.yolo_trt import YoloTrtDetector, decode, letterbox  # noqa: E402


def head(boxes, n=200, nc=4):
    """A fake YOLOv8 head output (1, 4 + nc, n): boxes = [(cx, cy, w, h, cls, score)] in letterbox pixels."""
    out = np.zeros((1, 4 + nc, n), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(boxes):
        out[0, :4, i] = (cx, cy, w, h)
        out[0, 4 + c, i] = s
    return out


def test_letterbox_hd720_to_960():
    img = np.full((720, 1280, 3), 200, np.uint8)
    blob, r, (px, py) = letterbox(img, 960)
    assert blob.shape == (1, 3, 960, 960) and blob.dtype == np.float32
    assert abs(r - 0.75) < 1e-9 and px == 0 and py == 210                  # 1280x720 -> 960x540, 210 px bars
    assert abs(blob[0, 0, 0, 0] - 114 / 255) < 1e-6                         # grey bar
    assert abs(blob[0, 0, 480, 480] - 200 / 255) < 1e-6                     # image


def test_decode_maps_back_to_the_image_and_nms_per_class():
    r, pad, wh = 0.75, (0, 210), (1280, 720)
    # a poster at image (400..600, 200..500) -> letterbox centre (375, 472.5), size (150, 225)
    out = head([(375, 472.5, 150, 225, 2, 0.9),
                (378, 470, 150, 225, 2, 0.6),           # same poster, same class: suppressed
                (378, 470, 150, 225, 3, 0.55),          # same place, other class: kept (per-class NMS)
                (800, 400, 60, 90, 0, 0.3)])            # under conf
    d = decode(out, 0.5, r, pad, wh)
    assert [k for *_, k in d] == [2, 3]
    x1, y1, x2, y2, s, k = d[0]
    assert abs(x1 - 400) < 1e-3 and abs(y1 - 200) < 1e-3 and abs(x2 - 600) < 1e-3 and abs(y2 - 500) < 1e-3
    assert abs(s - 0.9) < 1e-6
    assert decode(out, 0.95, r, pad, wh) == []


def test_decode_clips_to_the_image():
    d = decode(head([(10, 230, 40, 60, 1, 0.8)]), 0.5, 0.75, (0, 210), (1280, 720))
    assert d[0][0] == 0.0 and d[0][1] >= 0.0


class FakeBackend:
    size = 960

    def __init__(self, out):
        self.out = out
        self.blobs = []

    def __call__(self, blob):
        self.blobs.append(blob.shape)
        return self.out


def test_detector_interface():
    det = YoloTrtDetector(backend=FakeBackend(head([(375, 472.5, 150, 225, 0, 0.8), (700, 400, 80, 120, 3, 0.7)])),
                          conf=0.5)
    found = det.detect(np.zeros((720, 1280, 3), np.uint8))
    assert [d.label for d in found] == ['SAFE', 'THREAT']
    assert found[0].quad.shape == (4, 2) and abs(found[0].center[0] - 500) < 1e-3
    assert 'TensorRT' in det.describe()


def test_detector_rejects_unmappable_class_names():
    with pytest.raises(ValueError):
        YoloTrtDetector(backend=FakeBackend(head([])), class_names=['cat', 'dog'])
    det = YoloTrtDetector(backend=FakeBackend(head([])), class_names=['cat'], class_map={'cat': 'SAFE'})
    assert det.label_for('cat') == 'SAFE'


def test_make_detector_routes_engines_to_tensorrt(monkeypatch):
    from sar_mission.detectors import make_detector
    made = {}

    class FakeTrt(FakeBackend):
        def __init__(self, path):
            made['path'] = path
            super().__init__(head([]))

    monkeypatch.setattr(yolo_trt, 'TrtYolo', FakeTrt)
    det = make_detector('yolo', yolo_model='/x/poster_v5_fp16_960.engine', yolo_conf=0.4)
    assert isinstance(det, YoloTrtDetector) and made['path'] == '/x/poster_v5_fp16_960.engine' and det.conf == 0.4
    assert list(det.names.values()) == ['SAFE', 'INJURED', 'HOSTAGE', 'THREAT']


ONNX = os.environ.get('SAR_POSTER_ONNX', '')


@pytest.mark.skipif(not (ONNX and os.path.exists(ONNX)), reason='set SAR_POSTER_ONNX to a poster .onnx to compare')
def test_onnx_pipeline_matches_ultralytics():
    """Same boxes as ultralytics on a real frame (needs onnxruntime, ultralytics and SAR_POSTER_ONNX + _IMAGE)."""
    ultra = pytest.importorskip('ultralytics')
    img = cv2.imread(os.environ['SAR_POSTER_IMAGE'])
    ours = yolo_trt.detect_boxes(yolo_trt.OnnxYolo(ONNX), img, 0.25)
    ref = ultra.YOLO(ONNX, task='detect').predict(img, imgsz=960, conf=0.25, verbose=False)[0].boxes
    assert len(ours) == len(ref)
    for (x1, y1, x2, y2, s, k), b in zip(ours, sorted(ref, key=lambda b: -float(b.conf))):
        assert k == int(b.cls) and abs(s - float(b.conf)) < 0.02
        assert np.allclose([x1, y1, x2, y2], b.xyxy[0].tolist(), atol=3)
