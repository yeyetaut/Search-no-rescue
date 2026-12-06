# Poster detection: annotation, training and baseline inference

Offline YOLO tooling for SAFE / INJURED / HOSTAGE / THREAT posters. The first
YOLOv8n baseline was trained on 2 December 2026. This directory does not change
the ROS mission package or deploy anything to the car.

## Version 2 checkpoint and results

This branch publishes **v2**, trained on 4 December 2026. Version numbers identify
specific runs; this is not a claim that v2 supersedes work on other branches.
The checkpoint, class mapping and checksum are in [`models/poster_v2/`](models/poster_v2/).

All 208 included images were reviewed: 104 train and 104 validation. Training
used original sessions1/2 plus71 session4 images; validation used20 original
session3 images plus84 left-view ZED captures with rearranged posters. ZED
captures remain out of training. Training stopped after48 epochs and selected
the best checkpoint at epoch33.

Both models were evaluated on the **same corrected 104-image validation set**,
at confidence0.25 with correct class and bounding-box IoU>=0.50:

| Class ID | Class | Baseline correct / labelled | V2 correct / labelled |
|---|---|---:|---:|
| 0 | SAFE | 36 / 45 | 34 / 45 |
| 1 | INJURED | 0 / 24 | 20 / 24 |
| 2 | HOSTAGE | 3 / 33 | 19 / 33 |
| 3 | THREAT | 23 / 36 | 24 / 36 |
| | Total | 62 / 138 | 97 / 138 |

These are poster appearances, not unique physical targets. On the newer ZED
subset alone, correct detections improved from37/91 to67/91. Some photographic
THREAT posters still become INJURED, HOSTAGE recall remains limited, and SAFE
recall regressed slightly. Validation informed checkpoint selection; this is
not an independent final test. Jetson compatibility and live-car speed remain
unverified **for this checkpoint**.

See the [v2 model card](models/poster_v2/MODEL_CARD.md),
[full comparison](docs/v2_comparison.md), and
[historical first-baseline review](docs/baseline_review.md).

## Install on a development Mac or Linux computer

Run commands below from this directory. Python 3.10+ is required by the code;
the original Mac environment used Python 3.12. Create a fresh environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -p 'test_*.py' -v
```

`requirements-mac-lock.txt` records the original Mac package versions for
reference; it is not a Linux or Jetson installation specification. Do not copy
someone else's virtual environment or install this environment over the car's
working ROS/ZED environment.

## Try the included v2 weights

After installing the development environment, run from `detection_training`:

```bash
python predict.py --weights models/poster_v2/best.pt --source /path/to/photo.jpg --device auto --conf 0.25 --imgsz 960
```

The 6.5 MB checkpoint is included in Git for this handoff. Its SHA-256 is in
`models/poster_v2/SHA256SUMS`. Other generated weights, photos and datasets remain
excluded. The model card records the class order, settings and limitations.

The source may also be an image directory or video file. Output images and YOLO
text predictions are saved under `runs/predictions*`; the printed path is the
actual output directory. Defaults: image size 960, confidence 0.25. `auto`
selects CUDA, Apple MPS, then CPU. Use `--device cpu` to force CPU execution.
The script verifies the four-class mapping before inference.

## Dataset layout and existing annotations

Example layout (raw data is shared separately):

```text
Search-no-rescue/
  detection_training/
    annotations.json
    models/poster_v2/best.pt
  poster_dataset/
    session1/stop_001_1.jpg
    session2/...
    session3/...
```

If continuing existing work, obtain the current `annotations.json` from its
owner and retain the original relative image paths. Do not run initialization
to replace completed annotations. Only one person should own edits to a shared
annotation file at a time; don't overwrite another person's newer copy.

For a NEW dataset only:

```bash
python prepare.py --source ../poster_dataset
```

Initialization chooses one middle frame per `session/stop_NNN` capture group.
It creates EMPTY, unreviewed boxes; there is no dependency on the old project
ZIP or ORB matcher. Existing annotations are preserved. Session1/2 default to
train, session3 to val, and unknown sessions to exclude. Inspect and deliberately
assign new sessions. Appending images to an existing annotation file is not
implemented; preparing again does not import new captures into it.

## Review annotations

```bash
python review.py --source ../poster_dataset --annotations annotations.json
```

Open <http://127.0.0.1:8765>. The server binds only to the local computer.

- Draw one box around the whole visible printed poster, including its border.
- Label every identifiable poster, including background ones. Do not label real people.
- Select an existing box to change its class; use **Delete selected** to redraw it.
- Click **Reviewed — save & next** after checking every poster, or **Save draft**.
- A reviewed empty image is a negative example; an untouched empty draft is not.
- Exclude genuinely ambiguous images for this baseline. Follow the instructor's
  poster definitions for composite artwork. The exit star is not a fifth class.

All paths are configurable; the images need not live inside the repository.
The annotation server rejects stale saves from another browser window.

## Export and train a new version

```bash
python dataset.py --source ../poster_dataset --annotations annotations.json --output dataset/v2
python train.py --dataset dataset/v2 --name poster_v2 --device auto --epochs 60 --imgsz 960 --batch 4
```

Use a new dataset version after editing labels; export refuses to overwrite an
existing directory. It checks review status, coordinates, image dimensions,
class coverage, and capture-group/exact-file leakage between splits. It cannot
detect all similar scenes. Keep adjacent burst frames together, and don't move
difficult validation examples into training to improve the score.

Training fine-tunes pretrained `yolov8n.pt` (downloaded on first use), with seed
42, patience 15, workers 0, small rotation/brightness augmentation, no flips,
no hue shift, no mosaic and no mixup. These are baseline settings, not proven
optimal values. Reduce batch size if memory is insufficient. The data root is
regenerated locally when training a transferred export.

The printed run directory contains `weights/best.pt`, `weights/last.pt`,
metrics and plots. Existing run directories are not deliberately overwritten.

## Review a trained model

```bash
python review_predictions.py --weights runs/poster_v2/weights/best.pt --dataset dataset/v2 --output runs/poster_v2/review --device auto
```

Use the actual run path printed by training. Review uses the exported images
and frozen annotation snapshot, not your subsequently edited working labels.
It produces comparisons, overview images and JSON counts at confidence 0.25
and 0.50 with class-aware, one-to-one matching at IoU 0.50. Choose a new output
directory each time. Its inference settings and metric calculation differ
from Ultralytics validation; do not equate its counts with mAP.

## Compare a new run fairly

Run `review_predictions.py` for both checkpoints using the same exported dataset,
then compare the resulting directories:

```bash
python compare_models.py --baseline runs/baseline_on_v2_review --candidate runs/poster_v2/review --dataset dataset/v2 --output runs/poster_v2/comparison
```

The comparison checks identical image coverage and ground-truth labels before
reporting counts at confidence0.25 and0.50. It separates results by the annotation
snapshot's `dataset_source` field, when present. Raw images/annotations and full
prediction reviews are shared separately, so reproducing the comparison requires
those inputs; the saved summary is included in this repository.

## Next team work

Test recorded footage and live camera inference, focusing on remaining
THREAT/INJURED confusion and distant/occluded SAFE targets. Obtain a fresh held-out
recording, including empty scenes. Confirm the Jetson environment and benchmark
this checkpoint before connecting detections to mission decisions. Coordinate
with the ROS integration work on the main branch; this offline directory does
not deploy the checkpoint, project boxes into the map, or merge repeated targets.

## Files

| File | Role |
|---|---|
| `prepare.py` | Initialize empty annotation drafts without overwriting existing work |
| `review.py`, `review.html` | Local annotation editor |
| `dataset.py` | Validate and export reviewed labels to YOLO format |
| `train.py` | Fine-tune a model |
| `predict.py` | Run image/video inference with shared weights |
| `review_predictions.py` | Inspect a model against frozen validation labels |
| `compare_models.py` | Compare two reviews on identical labels, including per-session results |
| `test_*.py` | Export guards, initialization, matching and comparison checks |

Generated data, annotations, environments, arbitrary weights and caches are
ignored by Git. The explicit exception is the versioned v2 checkpoint under
`models/poster_v2/`, accompanied by its checksum and evaluation summary.
