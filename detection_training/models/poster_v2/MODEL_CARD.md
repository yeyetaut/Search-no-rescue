# Poster detector v2 — model card

Trained and evaluated 4 December 2026. A development model for integration testing; not yet validated on the Jetson or during autonomous driving.

## Checkpoint

- File: `best.pt` (YOLOv8n PyTorch checkpoint), SHA-256 `62b9deb06873026ac417a7ebcfc49556fe929cd8beb00af036b83645e8ec89cd`.
- Early stopping ended training after 48 epochs; best checkpoint selected at epoch 33.
- Starting weights: pretrained yolov8n.pt, not the first fine-tuned baseline.
- Settings match the first run: image size960, batch4, seed42, patience15, workers0, MPS training, modest rotation/brightness augmentation, no flips/hue shift/mosaic/mixup.
- Frozen annotation snapshot SHA-256: `3804f67fbe36c3c0ddf0fbbfeac1da0a06ece3f47fd1edb1da85b411b5ac235a`.

## Classes

0 SAFE; 1 INJURED; 2 HOSTAGE; 3 THREAT. One box covers one whole printed poster, including its visible paper border. Real people are not labelled targets.

## Data

104 training images (old sessions1/2 plus71 session4 selections). Training poster instances: SAFE83, INJURED32, HOSTAGE31, THREAT34; 17 negative images.

104 validation images (20 old session3 images plus84 ZED left-view selections). Validation poster instances: SAFE45, INJURED24, HOSTAGE33, THREAT36; one negative image. ZED images were captured at car camera height with rearranged posters. Left/right stereo captures were separated; only left views are used. All ZED captures are reserved from training.

## Fair fixed-threshold comparison

Both models were run on the same corrected validation labels at confidence0.25 and matched one-to-one using the correct class and IoU>=0.50. Counts below are poster appearances, not unique physical targets.

| Class | Baseline correct / labelled | V2 correct / labelled |
|---|---:|---:|
| SAFE | 36/45 | 34/45 |
| INJURED | 0/24 | 20/24 |
| HOSTAGE | 3/33 | 19/33 |
| THREAT | 23/36 | 24/36 |
| ALL | 62/138 | 97/138 |

Overall recall: 44.9% to 70.3%. Overall precision: 62.6% to 82.2%. Unmatched predictions: 37 to 21.
On the ZED subset alone: 37/91 to 67/91 correct.

Ultralytics final validation separately reported mAP50=0.827 and mAP50-95=0.553. These are different metrics from the fixed-threshold counts above.

## Remaining limitations

- SAFE correct detections declined from36 to34; inspect distant and partly obscured views.
- Some photographic THREAT targets become INJURED, including confident wrong predictions. More confidence filtering alone does not fix this.
- HOSTAGE recall remains19/33 at confidence0.25. At0.50 it drops to13/33, although the retained hostage predictions have no unmatched boxes in this sample.
- The older session3 subset remains difficult: only1/3 INJURED and5/10 HOSTAGE instances are correctly detected. New ZED results are stronger.
- Validation was used for checkpoint selection and development; this is not an independent final test. Closely related views and only one negative validation image limit estimates of generalisation/false alarms.
- No target localisation, unique-target counting, ROS adapter, TensorRT export or Jetson speed/compatibility verification is included.

## Try it

Use the cleaned repository detection_training README to create a fresh development environment. The checkpoint is included at models/poster_v2/best.pt. Run from detection_training:

```bash
python predict.py --weights models/poster_v2/best.pt --source /path/to/photo.jpg --device auto --conf 0.25 --imgsz 960
```

Use --device cpu if needed. Keep the original baseline available. Test recorded car footage and then live camera inference before integrating outputs with mission decisions. Confirm the Jetson model, JetPack, ROS and installed inference libraries first.

## Development environment

{
  "ultralytics": "8.4.225",
  "torch": "2.15.0",
  "torchvision": "0.29.2",
  "Pillow": "13.0.0",
  "PyYAML": "6.0.4"
}