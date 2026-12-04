"""Run the four-class poster baseline on images or video; no ROS integration."""
import argparse
import os
from pathlib import Path

from dataset import CLASSES

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--source', required=True, help='Image, image directory or video path')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--project', type=Path, default=ROOT / 'runs')
    parser.add_argument('--name', default='predictions')
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error('Weights file does not exist; obtain best.pt separately')
    if not 0 <= args.conf <= 1:
        parser.error('--conf must be between 0 and 1')
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.yolo'))
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib'))
    import torch
    from ultralytics import YOLO
    model = YOLO(args.weights)
    if [model.names[i] for i in range(len(model.names))] != CLASSES:
        parser.error('Expected class order SAFE, INJURED, HOSTAGE, THREAT')
    device = args.device
    if device == 'auto':
        device = '0' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    for result in model.predict(source=args.source, device=device, conf=args.conf,
                                imgsz=args.imgsz, save=True, save_txt=True,
                                save_conf=True, stream=True,
                                project=str(args.project.resolve()), name=args.name):
        print(f'{result.path}: {len(result.boxes)} detections; saved in {result.save_dir}')


if __name__ == '__main__':
    main()
