# Poster detection: annotation, training and baseline inference

Offline YOLO tooling for SAFE / INJURED / HOSTAGE / THREAT posters. The first
YOLOv8n baseline was trained on 2 December 2026. This directory does not change
the ROS mission package or deploy anything to the car.

## Current model: v5 (4 December 2026)

v5 is the recommended checkpoint. On four held-out ZED capture runs (rearranged
posters, car camera height, never used for training) it found 27 of 28 posters
with the correct class and no wrong boxes at confidence 0.50. It is not yet
verified on the Jetson or wired into `sar_mission`. See the
[v5 model card](docs/v5_model_card.md) for data, settings, all comparisons and
limitations. The section below records the first baseline for history.

## Baseline status (2 December 2026)

The baseline used 33 training images and 20 validation images. At confidence
0.25 and matching IoU 0.50, the separate inference review found:

| Class ID | Class | Correct / labelled validation instances |
|---|---|---|
| 0 | SAFE | 12 / 13 |
| 1 | INJURED | 0 / 3 |
| 2 | HOSTAGE | 0 / 10 |
| 3 | THREAT | 13 / 18 |

INJURED and HOSTAGE are unreliable. Training contains only three INJURED and
five HOSTAGE instances. Some annotations omit background posters and are being
corrected. These are preliminary fixed-threshold counts, not the training
log's mAP. See [baseline review](docs/baseline_review.md).

The three capture sessions repeat the same course. Session3 is validation,
not an independent final test. Jetson performance and compatibility are not
yet verified. Use these weights for integration experiments, not as evidence
that detection is challenge-ready.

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

## Try the trained weights

Obtain `best.pt` from the team's separately shared `poster_baseline_share`
bundle. Copy it to `weights/best.pt`. The bundle's model card records its hash,
class order, training settings and limitations. Weights, photos and generated
results are intentionally excluded from Git.

```bash
python predict.py --weights weights/best.pt --source /path/to/photo.jpg --device auto
```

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
    weights/best.pt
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

Initialization chooses one middle frame per `session/stop_NNN` capture group
(files with other names are one group each). It creates unreviewed drafts;
there is no dependency on the old project ZIP or ORB matcher. Existing
annotations are preserved and unreadable (e.g. zero-byte) images are skipped
with a warning. Session1/2 default to train, session3 to val, and unknown
sessions to exclude. Assign other splits deliberately with `--assign`; later
rules win:

```bash
python prepare.py --source ../poster_dataset   --assign session4=train --assign session4/stop_040-052=val --assign sample=test   --prefill-weights weights/best.pt
```

`--prefill-weights` proposes boxes with an existing model (saved with
`source: "model"`); they are only drafts and every image still needs review.
To add a new capture session to existing work, use `--append`: only capture
groups not already present are added, a timestamped backup is written first,
and completed labels are untouched.

```bash
python prepare.py --append --source ../poster_dataset --assign zed=train --prefill-weights runs/poster_v5/weights/best.pt
```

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

Label by poster design, not by the written body-language description: the
fifteen print files define the classes. Every THREAT poster shows a captor
with a victim; every HOSTAGE poster shows one person tied to a chair.

## Balance the splits

```bash
python split.py --keep sample=test                 # dry run over all sessions
python split.py --only zed --val 0.15 --test 0.25 --write
```

`split.py` reassigns train/val/test so each class has a similar share in each
split. It moves blocks of consecutive stops (default 3) or, for `runNN_*`
captures, whole runs, so near-identical views never straddle two splits.
Excluded images stay excluded, `--keep` pins a session, and `--only` changes
one session while leaving every other image's split alone. It is a dry run
unless `--write` is given, which saves a backup first. All included images
must be reviewed.

## Export and train a new version

```bash
python dataset.py --source ../poster_dataset --annotations annotations.json --output dataset/v2
python train.py --dataset dataset/v2 --name poster_v2 --device auto --epochs 60 --imgsz 960 --batch 4
# v5 settings:
python train.py --dataset dataset/v4 --name poster_v5 --device auto --epochs 100 --patience 30 --imgsz 960 --batch 4 --fliplr 0.5 --mosaic 0.5
```

Use a new dataset version after editing labels; export refuses to overwrite an
existing directory. It checks review status, coordinates, image dimensions,
class coverage, and capture-group/exact-file leakage between splits. It cannot
detect all similar scenes. Keep adjacent burst frames together, and don't move
difficult validation examples into training to improve the score.

Training fine-tunes pretrained `yolov8n.pt` (downloaded on first use), with seed
42, patience 15, workers 0, small rotation/brightness augmentation, no flips,
no hue shift, no mosaic and no mixup by default. `--fliplr` (left-right flips:
poses keep their class when mirrored), `--mosaic` (switched off for the last
10 epochs) and `--patience` override these; v5 uses 0.5 / 0.5 / 30, which
raised HOSTAGE recall clearly over the defaults. These are not proven optimal
values. Reduce batch size if memory is insufficient. The data root is
regenerated locally when training a transferred export.

The printed run directory contains `weights/best.pt`, `weights/last.pt`,
metrics and plots. Existing run directories are not deliberately overwritten.

## Review a trained model

```bash
python review_predictions.py --weights runs/poster_v2/weights/best.pt --dataset dataset/v2 --output runs/poster_v2/review --device auto
python review_predictions.py --weights runs/poster_v2/weights/best.pt --dataset dataset/v2 --split test --output runs/poster_v2/review_test --device auto
```

Use the actual run path printed by training. Review uses the exported images
and frozen annotation snapshot, not your subsequently edited working labels.
It produces comparisons, overview images and JSON counts at confidence 0.25
and 0.50 with class-aware, one-to-one matching at IoU 0.50. Choose a new output
directory each time. Its inference settings and metric calculation differ
from Ultralytics validation; do not equate its counts with mAP.

## Next team work

Label some empty frames as reviewed negatives (v5 has none), photograph the
designs that are still rare (Hostage 4, Threat, Threat 4), and evaluate on a
fresh held-out capture run. Confirm Jetson/JetPack/ROS
versions before selecting the deployment runtime. A future ROS adapter still
needs timestamped boxes/classes/confidences, aligned depth and pose, repeated
target merging, and an agreed interface to mission control.

## Files

| File | Role |
|---|---|
| `prepare.py` | Initialize or append annotation drafts (optional model proposals) without overwriting existing work |
| `split.py` | Rebalance train/val/test per class, keeping capture blocks together |
| `review.py`, `review.html` | Local annotation editor |
| `dataset.py` | Validate and export reviewed labels to YOLO format |
| `train.py` | Fine-tune a model |
| `predict.py` | Run image/video inference with shared weights |
| `review_predictions.py` | Inspect a model against frozen validation or test labels |
| `test_dataset.py`, `test_workflow.py`, `test_split.py` | Export guards, initialization, append, split and matching checks |

Generated data, annotations, environments, weights and caches are ignored by
Git. The repository contains code and a written baseline summary only.
