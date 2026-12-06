# Baseline versus version 2

Both models were evaluated on the same frozen v2 validation labels. A correct detection requires the right class and bounding-box IoU >= 0.50, with one-to-one matching. These are fixed-threshold inference counts, not mAP.

Validation influences checkpoint selection. These results are development validation, not an independent final test or a Jetson/live-driving benchmark. Instances are poster appearances in images, not unique physical posters.

## all: 104 images

### Confidence >= 0.25

| Class | Labelled | Baseline correct | V2 correct | Baseline recall | V2 recall | Baseline unmatched predictions | V2 unmatched predictions |
|---|---:|---:|---:|---:|---:|---:|---:|
| SAFE | 45 | 36 | 34 | 80.0% | 75.6% | 5 | 3 |
| INJURED | 24 | 0 | 20 | 0.0% | 83.3% | 0 | 9 |
| HOSTAGE | 33 | 3 | 19 | 9.1% | 57.6% | 4 | 8 |
| THREAT | 36 | 23 | 24 | 63.9% | 66.7% | 28 | 1 |
| ALL | 138 | 62 | 97 | 44.9% | 70.3% | 37 | 21 |

Overall precision: 62.6% → 82.2%.

### Confidence >= 0.5

| Class | Labelled | Baseline correct | V2 correct | Baseline recall | V2 recall | Baseline unmatched predictions | V2 unmatched predictions |
|---|---:|---:|---:|---:|---:|---:|---:|
| SAFE | 45 | 29 | 26 | 64.4% | 57.8% | 1 | 1 |
| INJURED | 24 | 0 | 17 | 0.0% | 70.8% | 0 | 6 |
| HOSTAGE | 33 | 2 | 13 | 6.1% | 39.4% | 1 | 0 |
| THREAT | 36 | 21 | 16 | 58.3% | 44.4% | 13 | 0 |
| ALL | 138 | 52 | 72 | 37.7% | 52.2% | 15 | 7 |

Overall precision: 77.6% → 91.1%.

## zed_left: 84 images

### Confidence >= 0.25

| Class | Labelled | Baseline correct | V2 correct | Baseline recall | V2 recall | Baseline unmatched predictions | V2 unmatched predictions |
|---|---:|---:|---:|---:|---:|---:|---:|
| SAFE | 29 | 24 | 22 | 82.8% | 75.9% | 2 | 1 |
| INJURED | 21 | 0 | 19 | 0.0% | 90.5% | 0 | 7 |
| HOSTAGE | 23 | 3 | 14 | 13.0% | 60.9% | 4 | 5 |
| THREAT | 18 | 10 | 12 | 55.6% | 66.7% | 18 | 0 |
| ALL | 91 | 37 | 67 | 40.7% | 73.6% | 24 | 13 |

Overall precision: 60.7% → 83.8%.

### Confidence >= 0.5

| Class | Labelled | Baseline correct | V2 correct | Baseline recall | V2 recall | Baseline unmatched predictions | V2 unmatched predictions |
|---|---:|---:|---:|---:|---:|---:|---:|
| SAFE | 29 | 21 | 15 | 72.4% | 51.7% | 1 | 1 |
| INJURED | 21 | 0 | 17 | 0.0% | 81.0% | 0 | 5 |
| HOSTAGE | 23 | 2 | 9 | 8.7% | 39.1% | 1 | 0 |
| THREAT | 18 | 8 | 6 | 44.4% | 33.3% | 9 | 0 |
| ALL | 91 | 31 | 47 | 34.1% | 51.6% | 11 | 6 |

Overall precision: 73.8% → 88.7%.

## original: 20 images

### Confidence >= 0.25

| Class | Labelled | Baseline correct | V2 correct | Baseline recall | V2 recall | Baseline unmatched predictions | V2 unmatched predictions |
|---|---:|---:|---:|---:|---:|---:|---:|
| SAFE | 16 | 12 | 12 | 75.0% | 75.0% | 3 | 2 |
| INJURED | 3 | 0 | 1 | 0.0% | 33.3% | 0 | 2 |
| HOSTAGE | 10 | 0 | 5 | 0.0% | 50.0% | 0 | 3 |
| THREAT | 18 | 13 | 12 | 72.2% | 66.7% | 10 | 1 |
| ALL | 47 | 25 | 30 | 53.2% | 63.8% | 13 | 8 |

Overall precision: 65.8% → 78.9%.

### Confidence >= 0.5

| Class | Labelled | Baseline correct | V2 correct | Baseline recall | V2 recall | Baseline unmatched predictions | V2 unmatched predictions |
|---|---:|---:|---:|---:|---:|---:|---:|
| SAFE | 16 | 8 | 11 | 50.0% | 68.8% | 0 | 0 |
| INJURED | 3 | 0 | 0 | 0.0% | 0.0% | 0 | 1 |
| HOSTAGE | 10 | 0 | 4 | 0.0% | 40.0% | 0 | 0 |
| THREAT | 18 | 13 | 10 | 72.2% | 55.6% | 4 | 0 |
| ALL | 47 | 21 | 25 | 44.7% | 53.2% | 4 | 1 |

Overall precision: 84.0% → 96.2%.

## Reading the errors

Unmatched predictions include wrong classes, poorly aligned boxes, duplicates and detections with no annotation. Missing or loose ground-truth labels can affect these counts. Inspect the review images before interpreting every unmatched prediction as a real-world false alarm.

Keep the original and ZED session results separate when assessing whether the new model transfers to changed placements. Do not tune against a future final test recording. Keep both checkpoints until live-car testing is complete.
