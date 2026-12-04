# First model review — 2 December 2026

This is the historical v1 review. Referenced images and JSON files are generated artifacts shared separately; they are not included in this code commit. Paths below refer to the original baseline review folder.

Training completed, but the current model is not ready for reliable four-class use on the car. SAFE and THREAT work on many views; INJURED and HOSTAGE are the priorities for improvement.

## What was checked

- Ran `weights/best.pt` on all 20 validation images, at image size 960.
- Compared predictions against the frozen `dataset/v1/annotations_snapshot.json` used for training, not potentially newer working annotations.
- Counted a correct detection only when its class matched and bounding-box IoU was at least 0.50, using one-to-one matching.
- Visually inspected validation prediction overviews, rare-class crops, and annotation overviews for all 33 training images. Overview inspection is not a complete pixel-level annotation audit.
- No annotations, split assignments, or trained weights were changed.

## Results at confidence threshold 0.25

| Class | Labelled validation instances | Correct detections | Recall |
|---|---:|---:|---:|
| SAFE | 13 | 12 | 92% |
| INJURED | 3 | 0 | 0% |
| HOSTAGE | 10 | 0 | 0% |
| THREAT | 18 | 13 | 72% |

There were no INJURED or HOSTAGE predictions above this threshold. At threshold 0.50, SAFE correct detections fell to 8, THREAT stayed at 13, and both rare classes remained at zero. Raising the threshold does not solve the classification failures.

These are fixed-threshold inference results. They should not be equated with the training log's mAP or its precision/recall operating point. The evaluation pipeline also differs from Ultralytics validation.

## Concrete examples

Each `stop_*.jpg` in this directory shows human labels above, model predictions below.

- `stop_005_2.jpg`: the orange INJURED poster is labelled SAFE at confidence 0.49.
- `stop_006_2.jpg`: the large orange INJURED poster is missed. Small target size alone cannot explain the failures.
- `stop_010_2.jpg`: the prominent seated HOSTAGE is labelled THREAT at approximately 0.33.
- `stop_015_2.jpg`: a smaller HOSTAGE is labelled THREAT at approximately 0.82. Some wrong classifications are confident.
- `stop_014_2.jpg`: substantial motion blur and difficult views accompany missed THREAT posters.

## Annotation corrections to prioritise

| Split / image | Finding |
|---|---|
| train: `session2/stop_014_2.jpg` | Unlabelled SAFE poster at the far right edge. |
| train: `session2/stop_015_2.jpg` | Unlabelled background SAFE poster to the right of the large THREAT poster. |
| val: `session3/stop_001_2.jpg` | Unlabelled background SAFE poster immediately left of the THREAT poster; the model detects it. |
| val: `session3/stop_008_2.jpg` | Additional visible posters at the right need annotation review; only the central HOSTAGE is currently labelled. |

Check the remaining images for the same omission pattern. Include every identifiable target poster, including background and partially visible posters. Keep one class per poster and boxes around the visible paper extent, rather than just the person illustration. Inspect oblique views carefully. Do not guess classes for genuinely unrecognisable fragments.

Missing validation labels can make real detections count as false positives. Therefore the raw false-positive totals in `summary.json` are provisional. Missing training labels also give inconsistent supervision.

## Why the weak classes need more data

The training set has 33 SAFE and 21 THREAT instances, but only 3 INJURED and 5 HOSTAGE instances. The rare-class crop sheet does not show an obvious systematic class swap. Scarce examples and limited view diversity are plausible contributors, not a proven sole cause.

## Next iteration

1. Correct omitted labels and inconsistent box extents across train and validation images.
2. Add varied INJURED and HOSTAGE training views: every poster design, front and oblique angles, different distances and placements. Adjacent burst frames are not independent examples.
3. Preserve session3 as validation; do not move its difficult examples into training to improve the score. Keep all frames from a capture stop together.
4. Export a new dataset version and train into a new run directory, retaining this baseline.
5. Compare class-by-class results and visual errors at the same fixed threshold. Then test on a freshly captured, separately held-out run, including empty scenes.
6. Verify camera inference speed and detection stability on the Jetson before connecting predictions to mission decisions. Its model and software versions still need confirmation.

Because the sessions are repeated passes through the same course, current validation results do not establish performance on new placements or lighting. Training completion also does not mean deployment or target localisation has been completed.

## Review files

- `summary.json`: fixed-threshold counts.
- `predictions.json`: predictions, labels, matches and misses per image.
- `overview_1.jpg` through `overview_5.jpg`: validation predictions.
- `train_overview_1.jpg` through `train_overview_4.jpg`: training annotations.
- `train_rare_classes.jpg` and `val_rare_classes.jpg`: rare-class labelled crops.
