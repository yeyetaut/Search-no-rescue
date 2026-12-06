"""Compare two fixed-threshold reviews against exactly the same labelled images."""
import argparse
import json
from collections import Counter
from pathlib import Path


def aggregate(rows, classes, threshold):
    stats = {name: Counter(ground_truth=0, predictions=0, tp=0) for name in classes}
    for row in rows:
        evaluation = row['evaluations'][threshold]
        for box in row['ground_truth']:
            stats[classes[box['cls']]]['ground_truth'] += 1
        for box in evaluation['predictions']:
            stats[classes[box['cls']]]['predictions'] += 1
        for gi, pi in evaluation['matches']:
            gt, pred = row['ground_truth'][gi], evaluation['predictions'][pi]
            if gt['cls'] != pred['cls']:
                raise ValueError('Review contains a wrong-class true positive')
            stats[classes[gt['cls']]]['tp'] += 1
    totals = Counter()
    for counts in stats.values():
        totals.update(counts)
    stats['ALL'] = totals
    for counts in stats.values():
        counts['fn'] = counts['ground_truth'] - counts['tp']
        counts['fp'] = counts['predictions'] - counts['tp']
        counts['precision'] = counts['tp'] / counts['predictions'] if counts['predictions'] else None
        counts['recall'] = counts['tp'] / counts['ground_truth'] if counts['ground_truth'] else None
    return stats


def compare(baseline, candidate, snapshot):
    old = {r['path']: r for r in baseline}
    new = {r['path']: r for r in candidate}
    if len(old) != len(baseline) or len(new) != len(candidate):
        raise ValueError('Duplicate paths in review')
    expected = {r['path']: r for r in snapshot['images'] if r['split'] == 'val'}
    if old.keys() != new.keys() or old.keys() != expected.keys():
        raise ValueError('Reviews do not cover exactly the same validation images')
    for path in old:
        if old[path]['ground_truth'] != new[path]['ground_truth'] or old[path]['ground_truth'] != expected[path]['boxes']:
            raise ValueError(f'Ground truth differs for {path}')
    groups = {'all': list(old)}
    for path, row in expected.items():
        groups.setdefault(row.get('dataset_source', 'unspecified'), []).append(path)
    result = {}
    for group, paths in groups.items():
        result[group] = dict(images=len(paths), thresholds={})
        for threshold in ('0.25', '0.5'):
            result[group]['thresholds'][threshold] = {
                'baseline': aggregate([old[p] for p in paths], snapshot['classes'], threshold),
                'v2': aggregate([new[p] for p in paths], snapshot['classes'], threshold),
            }
    per_image = []
    for path in old:
        before, after = old[path]['evaluations']['0.25'], new[path]['evaluations']['0.25']
        per_image.append(dict(path=path,
                              baseline_correct=len(before['matches']), v2_correct=len(after['matches']),
                              ground_truth=len(old[path]['ground_truth']),
                              baseline_unmatched=len(before['unmatched_predictions']),
                              v2_unmatched=len(after['unmatched_predictions'])))
    return result, per_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; use a new comparison directory')
    snapshot = json.loads((args.dataset / 'annotations_snapshot.json').read_text())
    result, per_image = compare(
        json.loads((args.baseline / 'predictions.json').read_text()),
        json.loads((args.candidate / 'predictions.json').read_text()), snapshot)
    args.output.mkdir(parents=True)
    (args.output / 'comparison.json').write_text(json.dumps(result, indent=2))
    (args.output / 'per_image.json').write_text(json.dumps(per_image, indent=2))
    text = ['# Baseline versus version 2\n',
            'Both models were evaluated on the same frozen v2 validation labels. '
            'A correct detection requires the right class and bounding-box IoU >= 0.50, '
            'with one-to-one matching. These are fixed-threshold inference counts, not mAP.\n',
            'Validation influences checkpoint selection. These results are development '
            'validation, not an independent final test or a Jetson/live-driving benchmark. '
            'Instances are poster appearances in images, not unique physical posters.\n']
    percent = lambda value: 'n/a' if value is None else f'{value:.1%}'
    for group, values in result.items():
        text.append(f'## {group}: {values["images"]} images\n')
        for threshold, models in values['thresholds'].items():
            text.extend([f'### Confidence >= {threshold}\n',
                         '| Class | Labelled | Baseline correct | V2 correct | Baseline recall | V2 recall | Baseline unmatched predictions | V2 unmatched predictions |',
                         '|---|---:|---:|---:|---:|---:|---:|---:|'])
            for name in snapshot['classes'] + ['ALL']:
                before, after = models['baseline'][name], models['v2'][name]
                text.append(f'| {name} | {before["ground_truth"]} | {before["tp"]} | {after["tp"]} | '
                            f'{percent(before["recall"])} | {percent(after["recall"])} | {before["fp"]} | {after["fp"]} |')
            before, after = models['baseline']['ALL'], models['v2']['ALL']
            text.append(f'\nOverall precision: {percent(before["precision"])} → {percent(after["precision"])}.\n')
    text.extend(['## Reading the errors\n',
                 'Unmatched predictions include wrong classes, poorly aligned boxes, duplicates and '
                 'detections with no annotation. Missing or loose ground-truth labels can affect '
                 'these counts. Inspect the review images before interpreting every unmatched '
                 'prediction as a real-world false alarm.\n',
                 'Keep the original and ZED session results separate when assessing whether the '
                 'new model transfers to changed placements. Do not tune against a future final '
                 'test recording. Keep both checkpoints until live-car testing is complete.\n'])
    (args.output / 'README.md').write_text('\n'.join(text))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
