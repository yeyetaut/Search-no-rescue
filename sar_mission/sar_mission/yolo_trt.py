"""YOLOv8 poster detector on a TensorRT engine, without torch or ultralytics (8 Dec 2026).

Why: on the car (Xavier NX, JetPack 5.1.2) the .pt runs on the CPU at 4.6 s per frame (its torch has no CUDA),
while the FP16 TensorRT engine runs at ~18 ms. Ultralytics can't run the engine there (it needs CUDA torch), so
this does what it would: letterbox -> engine -> decode + per-class NMS. Needs only `tensorrt` (python3-libnvinfer)
and the CUDA runtime (libcudart, through ctypes), plus numpy and OpenCV.

Build the engine ON THE CAR from an ONNX export (made on the laptop with ultralytics):
  yolo export model=poster_v5.pt format=onnx imgsz=960 opset=12 simplify=True          # laptop
  /usr/src/tensorrt/bin/trtexec --onnx=poster_v5.onnx --fp16 --saveEngine=poster_v5_fp16_960.engine   # car, ~7 min
Then in mission.yaml: detector: yolo, yolo_model: ~/models/poster_v5_fp16_960.engine. The engine's input size
fixes the inference size (yolo_imgsz is ignored for engines). Class order (YOLO training order):
0 SAFE, 1 INJURED, 2 HOSTAGE, 3 THREAT, as in the v2 and v5 model cards; override with yolo_class_names.

OnnxYolo runs the same pipeline on the .onnx with onnxruntime: for checking this decoder on a laptop.
"""

import ctypes
import glob
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CLASS_NAMES = ('SAFE', 'INJURED', 'HOSTAGE', 'THREAT')


def letterbox(bgr: np.ndarray, size: int) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """BGR image -> (1, 3, size, size) float32 RGB 0..1 blob, scale, (pad_x, pad_y). As ultralytics: keep the aspect
    ratio, pad with grey 114, centred."""
    import cv2
    h, w = bgr.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (size - nw) / 2, (size - nh) / 2
    img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    # BGR -> RGB, HWC -> CHW, /255 in one OpenCV call (the numpy version took ~19 ms on the Xavier, as long as the net)
    blob = cv2.dnn.blobFromImage(img, scalefactor=1.0 / 255.0, swapRB=True)
    return np.ascontiguousarray(blob, np.float32), r, (left, top)


def decode(out: np.ndarray, conf: float, scale: float, pad: Tuple[float, float], img_wh: Tuple[int, int],
           iou: float = 0.7, max_det: int = 100) -> List[Tuple[float, float, float, float, float, int]]:
    """YOLOv8 head output (1, 4 + nc, N) -> [(x1, y1, x2, y2, score, class)] in image pixels, best first.
    Per-class NMS at `iou` (ultralytics' default 0.7)."""
    import cv2
    p = np.asarray(out, np.float32).reshape(out.shape[-2], out.shape[-1]).T          # (N, 4 + nc)
    scores = p[:, 4:]
    cls = scores.argmax(1)
    sc = scores[np.arange(len(cls)), cls]
    keep = sc >= conf
    if not keep.any():
        return []
    p, cls, sc = p[keep], cls[keep], sc[keep]
    cx, cy, w, h = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    x1 = (cx - w / 2 - pad[0]) / scale
    y1 = (cy - h / 2 - pad[1]) / scale
    x2 = (cx + w / 2 - pad[0]) / scale
    y2 = (cy + h / 2 - pad[1]) / scale
    W, H = img_wh
    x1, x2 = np.clip(x1, 0, W), np.clip(x2, 0, W)
    y1, y2 = np.clip(y1, 0, H), np.clip(y2, 0, H)
    off = cls.astype(np.float32) * 10000.0                       # one NMS call, classes kept apart
    rects = np.stack([x1 + off, y1 + off, x2 - x1, y2 - y1], 1)
    idx = cv2.dnn.NMSBoxes(rects.tolist(), sc.tolist(), conf, iou)
    idx = np.array(idx).reshape(-1)[:max_det] if len(idx) else np.array([], int)
    order = idx[np.argsort(-sc[idx])]
    return [(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]), float(sc[i]), int(cls[i])) for i in order]


class _Cuda:
    """The few CUDA runtime calls needed, through ctypes (no pycuda / cuda-python on the car)."""
    H2D, D2H = 1, 2

    def __init__(self):
        libs = sorted(glob.glob('/usr/local/cuda/lib64/libcudart.so*')) + ['libcudart.so']
        last = None
        for lib in libs:
            try:
                self.lib = ctypes.CDLL(lib)
                break
            except OSError as e:
                last = e
        else:
            raise OSError(f'CUDA runtime (libcudart) not found: {last}')
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]

    def check(self, err: int, what: str):
        if err != 0:
            raise RuntimeError(f'CUDA {what} failed (error {err})')

    def malloc(self, nbytes: int) -> int:
        p = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(p), nbytes), 'cudaMalloc')
        return p.value

    def to_device(self, dst: int, arr: np.ndarray):
        self.check(self.lib.cudaMemcpy(dst, arr.ctypes.data, arr.nbytes, self.H2D), 'cudaMemcpy H2D')

    def to_host(self, arr: np.ndarray, src: int):
        self.check(self.lib.cudaMemcpy(arr.ctypes.data, src, arr.nbytes, self.D2H), 'cudaMemcpy D2H')

    def free(self, p: int):
        self.lib.cudaFree(p)


class TrtYolo:
    """A TensorRT engine with one image input and one output (an ultralytics YOLOv8 ONNX built with trtexec)."""

    def __init__(self, engine_path: str):
        import tensorrt as trt
        self.cuda = _Cuda()
        logger = trt.Logger(trt.Logger.WARNING)
        with open(os.path.expanduser(engine_path), 'rb') as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f'could not load the TensorRT engine {engine_path} (built with another TensorRT?)')
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        ins = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        outs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        if len(ins) != 1 or len(outs) != 1:
            raise RuntimeError(f'expected 1 input and 1 output, got {ins} / {outs}')
        self.in_shape = tuple(self.engine.get_tensor_shape(ins[0]))
        self.out_shape = tuple(self.engine.get_tensor_shape(outs[0]))
        if self.engine.get_tensor_dtype(ins[0]) != trt.float32 or self.engine.get_tensor_dtype(outs[0]) != trt.float32:
            raise RuntimeError('expected float32 input and output (trtexec --fp16 keeps them float32)')
        self.size = int(self.in_shape[-1])
        self.out = np.empty(self.out_shape, np.float32)
        self.d_in = self.cuda.malloc(int(np.prod(self.in_shape)) * 4)
        self.d_out = self.cuda.malloc(self.out.nbytes)
        ptr = {ins[0]: self.d_in, outs[0]: self.d_out}
        self.bindings = [ptr[n] for n in names]          # io tensor order = binding order

    def __call__(self, blob: np.ndarray) -> np.ndarray:
        self.cuda.to_device(self.d_in, np.ascontiguousarray(blob, np.float32))
        if not self.context.execute_v2(self.bindings):
            raise RuntimeError('TensorRT inference failed')
        self.cuda.to_host(self.out, self.d_out)
        return self.out

    def __del__(self):
        try:
            self.cuda.free(self.d_in)
            self.cuda.free(self.d_out)
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass


class OnnxYolo:
    """The same model as an .onnx through onnxruntime: to check the pipeline on a laptop."""

    def __init__(self, onnx_path: str):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(os.path.expanduser(onnx_path), providers=['CPUExecutionProvider'])
        self.inp = self.sess.get_inputs()[0].name
        self.size = int(self.sess.get_inputs()[0].shape[-1])

    def __call__(self, blob: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.inp: blob})[0]


def detect_boxes(backend, bgr: np.ndarray, conf: float, iou: float = 0.7):
    """Run one frame through a backend (TrtYolo / OnnxYolo / a fake) -> decoded boxes."""
    blob, r, pad = letterbox(bgr, backend.size)
    return decode(backend(blob), conf, r, pad, (bgr.shape[1], bgr.shape[0]), iou)


class YoloTrtDetector:
    """The mission's detector interface (detect(bgr) -> [Detection]) on a TensorRT engine."""

    def __init__(self, model_path: str = '', conf: float = 0.5, class_names: Sequence[str] = CLASS_NAMES,
                 class_map: Optional[Dict[str, str]] = None, backend=None):
        from sar_mission.target_matcher import class_from_filename
        if backend is None:
            if not model_path:
                raise ValueError("detector 'yolo' needs the yolo_model parameter (path to the engine)")
            backend = OnnxYolo(model_path) if model_path.endswith('.onnx') else TrtYolo(model_path)
        self.backend = backend
        self.model_path = model_path
        self.conf = conf
        self.names: Dict[int, str] = dict(enumerate(class_names))
        self.class_map = {k.lower(): v for k, v in (class_map or {}).items()}
        self._from_name = class_from_filename
        unmapped = [n for n in self.names.values() if self.label_for(n) is None]
        if unmapped:
            raise ValueError(f'YOLO classes {unmapped} do not map to SAFE/INJURED/HOSTAGE/THREAT; '
                             'rename them or pass yolo_class_map')

    def label_for(self, name: str) -> Optional[str]:
        return self.class_map.get(name.lower()) or self._from_name(name)

    def describe(self) -> str:
        return (f'YOLO TensorRT {self.model_path or "(injected)"}, imgsz={self.backend.size}, conf>={self.conf}, '
                f'classes={list(self.names.values())}')

    def detect(self, bgr: np.ndarray):
        from sar_mission.detectors import Detection, box_to_quad
        out = []
        for x1, y1, x2, y2, score, k in detect_boxes(self.backend, bgr, self.conf):
            name = self.names.get(k, str(k))
            label = self.label_for(name)
            if label is not None:
                out.append(Detection(name, label, score, box_to_quad(x1, y1, x2, y2)))
        return out
