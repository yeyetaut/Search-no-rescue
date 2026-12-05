"""Convert the poster YOLO weights to TensorRT on the Jetson (much faster than the .pt), and time both.

  ros2 run sar_mission yolo_export ~/models/poster_v5.pt              # -> ~/models/poster_v5.engine, imgsz 960
  ros2 run sar_mission yolo_export ~/models/poster_v5.pt --imgsz 1280
  ros2 run sar_mission yolo_export ~/models/poster_v5.pt --time-only  # just time the .pt

Run it ON THE JETSON: a TensorRT engine only works on the GPU and TensorRT version it was built on. Takes a few
minutes. Then it prints the lines to put in config/mission.yaml. The engine only runs at the size it was exported
with, so yolo_imgsz must match.
"""

import argparse
import os
import time


def time_model(model, imgsz: int, runs: int = 20) -> float:
    """Median milliseconds per frame on a camera-sized (HD720) frame, after warm-up."""
    import numpy as np
    frame = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    for _ in range(3):
        model.predict(frame, imgsz=imgsz, verbose=False)
    ts = []
    for _ in range(runs):
        t = time.monotonic()
        model.predict(frame, imgsz=imgsz, verbose=False)
        ts.append(time.monotonic() - t)
    return 1000 * sorted(ts)[len(ts) // 2]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('weights', help='trained .pt weights, e.g. ~/models/poster_v5.pt')
    ap.add_argument('--imgsz', type=int, default=960, help='inference size (poster_v5 was trained at 960)')
    ap.add_argument('--fp32', action='store_true', help='full precision engine (default: half precision, faster)')
    ap.add_argument('--time-only', action='store_true', help='only time the .pt, no export')
    a = ap.parse_args(argv)
    weights = os.path.expanduser(a.weights)
    if not os.path.exists(weights):
        print(f'No such file: {weights}')
        return 1
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as e:
        print(f'{e}: install ultralytics on the Jetson first (pip3 install ultralytics)')
        return 1
    if not torch.cuda.is_available():
        print('No CUDA GPU visible to PyTorch: TensorRT needs the Jetson GPU (is this the Jetson? is the JetPack '
              'PyTorch installed, not the CPU-only pip one?)')
        if not a.time_only:
            return 1

    pt = YOLO(weights)
    pt_ms = time_model(pt, a.imgsz)
    print(f'.pt     imgsz {a.imgsz}: {pt_ms:.0f} ms per frame')
    if a.time_only:
        return 0

    print('Exporting to TensorRT (a few minutes) ...', flush=True)
    try:
        engine = pt.export(format='engine', imgsz=a.imgsz, half=not a.fp32, device=0)
    except Exception as e:  # noqa: BLE001
        print(f'Export failed: {e}\nKeep the .pt (yolo_model: {weights}, yolo_imgsz: {a.imgsz}).')
        return 1
    eng_ms = time_model(YOLO(engine, task='detect'), a.imgsz)
    print(f'.engine imgsz {a.imgsz}: {eng_ms:.0f} ms per frame ({pt_ms / max(eng_ms, 1e-3):.1f}x faster)')
    print('\nPut in config/mission.yaml:')
    print('    detector: yolo')
    print(f'    yolo_model: {engine}')
    print(f'    yolo_imgsz: {a.imgsz}')
    print('Then check the classes once: ros2 run sar_mission range_test ... --detector yolo --yolo-model <engine>')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
