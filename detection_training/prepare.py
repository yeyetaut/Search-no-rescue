"""Create draft annotations, selecting one middle frame per capture stop.

Existing annotations are preserved. This portable initializer does not run ORB
or require the old project ZIP. A blank draft is NOT a reviewed negative.

--assign overrides the default split per session or stop range, e.g.
  --assign session4=train --assign session4/stop_040-052=val
Later rules win. --prefill-weights proposes boxes from an existing model; they
are saved unreviewed with source "model" and must still be checked by hand.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

from dataset import CLASSES

ROOT = Path(__file__).resolve().parent


def parse_rule(text):
    """'session4/stop_040-052=val' -> (session, lo, hi, split)."""
    target, _, split = text.partition('=')
    if split not in ('train', 'val', 'test', 'exclude'):
        raise ValueError(f'Bad split in --assign {text!r}')
    session, _, stops = target.partition('/')
    m = re.fullmatch(r'(?:stop_)?(\d+)(?:-(\d+))?', stops) if stops else None
    if stops and not m:
        raise ValueError(f'Bad stop range in --assign {text!r}')
    lo = int(m[1]) if m else None
    hi = int(m[2] or m[1]) if m else None
    return session, lo, hi, split


def default_split(path, rules):
    parts = Path(path).parts
    session = parts[0]
    split = 'train' if session in ('session1', 'session2') else 'val' if session == 'session3' else 'exclude'
    m = re.match(r'stop_(\d+)', parts[-1])
    for rule_session, lo, hi, rule_split in rules:
        if rule_session != session:
            continue
        if lo is None or (m and lo <= int(m[1]) <= hi):
            split = rule_split
    return split


def propose_boxes(records, source, weights, conf, imgsz):
    import os
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.yolo'))
    from ultralytics import YOLO
    model = YOLO(weights)
    if [model.names[i] for i in range(len(model.names))] != CLASSES:
        raise ValueError('Prefill model must use class order SAFE, INJURED, HOSTAGE, THREAT')
    for i, record in enumerate(records, 1):
        result = model.predict(str(source / record['path']), conf=conf, imgsz=imgsz,
                               device='cpu', verbose=False)[0]
        boxes = []
        for xyxy, cls, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                    result.boxes.conf.tolist()):
            x1, y1, x2, y2 = (round(v, 1) for v in xyxy)
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(record['width']), x2), min(float(record['height']), y2)
            if x1 < x2 and y1 < y2:
                boxes.append(dict(cls=int(cls), xyxy=[x1, y1, x2, y2],
                                  source='model', conf=round(score, 3)))
        record['boxes'] = boxes
        print(f'[{i}/{len(records)}] {record["path"]}: {len(boxes)} proposed', flush=True)


def prepare(source, annotations, rules=(), prefill_weights=None, prefill_conf=0.25, imgsz=960,
            append=False):
    from PIL import Image
    source, annotations = Path(source).resolve(), Path(annotations).resolve()
    existing = None
    if annotations.exists():
        if not append:
            print(f'Preserving existing annotations: {annotations}')
            print('Use --append to add capture groups that are not in it yet.')
            return
        existing = json.loads(annotations.read_text())
        if existing['classes'] != CLASSES:
            raise ValueError('Existing annotations use a different class order')
    if not source.is_dir():
        raise ValueError(f'Image directory does not exist: {source}')
    groups = defaultdict(list)
    rows = []
    for path in sorted(source.rglob('*')):
        if path.suffix.lower() not in ('.jpg', '.jpeg', '.png') or not path.is_file():
            continue
        rel = path.relative_to(source)
        # Recognise stop_001_2, but do not merge arbitrary unrelated filenames.
        stem = re.sub(r'^(stop_\d+)_\d+$', r'\1', path.stem)
        group = (rel.parent / stem).as_posix()
        try:
            with Image.open(path) as im:
                im.load()
                width, height = im.size
        except (OSError, SyntaxError) as error:
            print(f'Skipping unreadable image {rel.as_posix()}: {error}')
            continue
        row = dict(path=rel.as_posix(), group=group, width=width, height=height,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        rows.append(row)
        groups[group].append(row)
    if not rows:
        raise ValueError(f'No JPG/PNG images found in {source}')
    records = []
    for group, members in sorted(groups.items()):
        row = members[len(members) // 2]
        split = default_split(row['path'], rules)
        records.append({k: row[k] for k in ('path', 'group', 'width', 'height')} |
                       dict(split=split, reviewed=False, boxes=[]))
    if existing is not None:
        known = {r['group'] for r in existing['images']}
        records = [r for r in records if r['group'] not in known]
        if not records:
            print('No new capture groups to append.')
            return
    if prefill_weights:
        propose_boxes(records, source, prefill_weights, prefill_conf, imgsz)
    if existing is not None:
        backup = annotations.with_name(f'{annotations.stem}.backup-{time.strftime("%Y%m%d-%H%M%S")}.json')
        shutil.copy2(annotations, backup)
        existing['images'].extend(records)
        tmp = annotations.with_suffix('.tmp')
        tmp.write_text(json.dumps(existing, indent=2))
        tmp.replace(annotations)
        print(f'Appended {len(records)} drafts; previous file backed up to {backup.name}.')
        print('Splits of appended drafts:', dict(Counter(r['split'] for r in records)))
        return
    annotations.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting annotations created meanwhile.
    with annotations.open('x') as stream:
        json.dump(dict(classes=CLASSES, images=records), stream, indent=2)
    with (annotations.parent / 'image_manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    audit = dict(image_count=len(rows), group_count=len(groups),
                 sessions=dict(Counter(Path(r['path']).parts[0] for r in rows)),
                 exact_duplicate_count=len(rows) - len({r['sha256'] for r in rows}))
    (annotations.parent / 'audit.json').write_text(json.dumps(audit, indent=2))
    kind = 'model-proposed' if prefill_weights else 'EMPTY'
    print(f'Created {len(records)} {kind} drafts. Label and review every included image.')
    print('Splits:', dict(Counter(r['split'] for r in records)))
    print('Unknown session names default to exclude; assign their splits deliberately.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT.parent / 'poster_dataset')
    parser.add_argument('--annotations', type=Path, default=ROOT / 'annotations.json')
    parser.add_argument('--assign', action='append', default=[], metavar='SESSION[/stop_A-B]=SPLIT',
                        help='Override split for a session or stop range; repeatable, later wins')
    parser.add_argument('--prefill-weights', type=Path, help='Propose boxes with this YOLO model')
    parser.add_argument('--prefill-conf', type=float, default=0.25)
    parser.add_argument('--imgsz', type=int, default=960)
    parser.add_argument('--append', action='store_true',
                        help='Add new capture groups to existing annotations (backup made first)')
    args = parser.parse_args()
    if args.prefill_weights and not args.prefill_weights.is_file():
        parser.error('--prefill-weights file does not exist')
    prepare(args.source, args.annotations, [parse_rule(r) for r in args.assign],
            args.prefill_weights, args.prefill_conf, args.imgsz, args.append)
