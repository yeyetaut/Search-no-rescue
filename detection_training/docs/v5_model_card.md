# Poster detector v5 — model card

Trained 4 December 2026 on a Windows laptop CPU. Recommended development checkpoint for
integration testing. Not yet run on the Jetson or during autonomous driving.

Not to be confused with the separately shared "poster v2" model (`poster_v2_share`,
SHA-256 `62b9deb0…`); in this card that model is called the **teammate model**.

## Checkpoint

- File: `runs/poster_v5/weights/best.pt` (YOLOv8n, Ultralytics PyTorch checkpoint, shared separately).
- SHA-256: `10c900d679963abc54c3062cdadc1e15d4e18706d2aca1ae6e53cea1671c096d`
- Frozen annotation snapshot (`dataset/v4/annotations_snapshot.json`) SHA-256:
  `e18352fd6a78d58e34120952ee941eaaf4ca807bf3cd4dd63882e7daebde299e`
- Classes: 0 SAFE, 1 INJURED, 2 HOSTAGE, 3 THREAT. One box per whole printed poster. Real people are not targets.
- Starting weights: pretrained `yolov8n.pt` (not a previous fine-tune).
- Environment: Python 3.11.9, torch 2.15.0+cpu, ultralytics 8.4.225, Pillow 13.0.0, PyYAML 6.0.4.

## Training settings

```bash
python train.py --dataset dataset/v4 --name poster_v5 --device cpu --epochs 100 --patience 30 \
  --imgsz 960 --batch 4 --fliplr 0.5 --mosaic 0.5
```

Seed 42, workers 0, rotation ±5°, saturation/brightness ±20 %, no hue shift, no vertical flips,
no mixup, mosaic off for the last 10 epochs. Early stopping ended training after 78 epochs; the
best checkpoint is epoch 48 (validation mAP50 0.908, mAP50-95 0.670 — a different metric from
the fixed-threshold counts below). CPU inference ≈ 60 ms per 960 px image on an Intel Core Ultra 9 185H.

## Data

Source: `poster_dataset_20261203` (sessions 1–4, `sample`) plus 111 left-camera views from the
ZED stereo captures (every third photo, copied to `zed/runNN_HH-MM-SS.jpg`; 17 capture runs
separated by ≥ 60 s pauses). One middle frame per `session/stop_NNN` burst; one 1280×720 frame per ZED photo.
All boxes were reviewed by hand; boxes first proposed by a model were corrected, and a
cross-check against the fifteen poster print files fixed ten wrong classes before training.

| Split | Images | SAFE | INJURED | HOSTAGE | THREAT |
|---|---:|---:|---:|---:|---:|
| train | 144 | 85 | 37 | 46 | 57 |
| val | 31 | 17 | 8 | 11 | 12 |
| test | 44 | 21 | 11 | 12 | 16 |

Splits were balanced per class with `split.py`. Sessions 1–4 move blocks of three consecutive
stops; ZED moves whole runs. ZED test = runs 4, 8, 9, 10 (28 photos); ZED val = runs 3, 15, 17.
There are **no negative (empty) images** in any split.

## Results

Fixed-threshold counts: correct = right class and IoU ≥ 0.50, one-to-one matching
(`review_predictions.py`). Counts are poster appearances, not unique physical targets.

**Held-out ZED test runs (new layouts, car camera height, never trained on):**

| Model | Conf | SAFE | INJURED | HOSTAGE | THREAT | Correct | Wrong boxes |
|---|---|---:|---:|---:|---:|---:|---:|
| **v5** | 0.25 | 8/9 | 5/5 | 6/6 | 8/8 | **27/28** | 1 |
| v4 | 0.25 | 9/9 | 4/5 | 3/6 | 8/8 | 24/28 | 2 |
| teammate | 0.25 | 7/9 | 4/5 | 4/6 | 5/8 | 20/28 | 1 |
| **v5** | 0.50 | 8/9 | 5/5 | 6/6 | 8/8 | **27/28** | 0 |
| v4 | 0.50 | 8/9 | 4/5 | 2/6 | 7/8 | 21/28 | 0 |
| teammate | 0.50 | 6/9 | 4/5 | 2/6 | 4/8 | 16/28 | 0 |

v4 never saw ZED. The teammate model did not train on ZED but used ZED views for checkpoint selection.

**Test images from sessions 1–4 and `sample` (32 posters):** v5 26/32, v4 28/32, teammate 29/32 at
confidence 0.25. The teammate model trained on sessions 1, 2 and 4, so its count here is optimistic.
v5 is two THREAT posters behind v4 on this subset; at this size that is within noise.

## Limitations

- No empty scenes in training or evaluation: the false-alarm rate on empty floor and walls is unmeasured.
- Rare designs: Hostage 4, Threat (black-and-white photo) and Threat 4 had few or no training views.
- Test sets are small (28 and 32 posters); one poster moves a class score by 15–20 points.
- ZED and session captures share the same physical posters and court; a placement on challenge
  day may still differ in lighting, distance and occlusion.
- Not verified on the Jetson (speed, JetPack/TensorRT compatibility). `sar_mission` still uses the
  ORB `matcher` detector; no YOLO adapter is wired into the mission yet.
- The star colour on SAFE posters is not a class; it must be read separately from the SAFE box.

## Try it

```bash
python predict.py --weights weights/poster_v5.pt --source /path/to/photo.jpg --device auto --conf 0.25 --imgsz 960
```

Confirm the SHA-256 after transferring the file. Keep v4 and the baseline until live-car testing is done.
