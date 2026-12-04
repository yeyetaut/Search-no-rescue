"""Train only an exported, reviewed dataset. No ROS or Jetson changes."""
import argparse
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--model',default='yolov8n.pt',help='Small established baseline; deployment compatibility still needs checking')
    p.add_argument('--device',default='auto',help='auto, mps, cpu, or CUDA device number')
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--imgsz',type=int,default=960)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--project',type=Path,default=Path(__file__).resolve().parent/'runs')
    p.add_argument('--name',default='poster_baseline')
    p.add_argument('--patience',type=int,default=15)
    p.add_argument('--fliplr',type=float,default=0.0,help='Left-right flip probability (poses keep their meaning mirrored)')
    p.add_argument('--mosaic',type=float,default=0.0,help='Mosaic probability; switched off for the last 10 epochs')
    a=p.parse_args()
    os.environ.setdefault('YOLO_CONFIG_DIR',str(Path(__file__).resolve().parent/'.yolo'))
    os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parent/'.matplotlib'))
    import torch
    from ultralytics import YOLO
    import yaml
    root=a.dataset.resolve()
    if not (root/'annotations_snapshot.json').exists():
        p.error('Build the reviewed dataset with dataset.py first')
    config=yaml.safe_load((root/'data.yaml').read_text())
    config['path']=str(root)
    (root/'data.local.yaml').write_text(yaml.safe_dump(config))
    device=a.device
    if device=='auto':
        device='0' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f'Training on {device}; no Jetson export or deployment is performed.')
    results=YOLO(a.model).train(data=str(root/'data.local.yaml'),device=device,epochs=a.epochs,
        imgsz=a.imgsz,batch=a.batch,workers=0,seed=42,patience=a.patience,cache=False,
        project=str(a.project.resolve()),name=a.name,
        fliplr=a.fliplr,flipud=0.0,hsv_h=0.0,hsv_s=0.2,hsv_v=0.2,
        degrees=5.0,mosaic=a.mosaic,close_mosaic=10,mixup=0.0)
    print('Training complete. Validation uses a repeated course session, not an independent final test.')
    print(results.save_dir)


if __name__=='__main__':
    main()
