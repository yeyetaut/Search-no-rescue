"""Create empty draft annotations, selecting one middle frame per capture stop.

Existing annotations are preserved. This portable initializer does not run ORB
or require the old project ZIP. A blank draft is NOT a reviewed negative.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from dataset import CLASSES

ROOT = Path(__file__).resolve().parent


def prepare(source, annotations):
    from PIL import Image
    source, annotations = Path(source).resolve(), Path(annotations).resolve()
    if annotations.exists():
        print(f'Preserving existing annotations: {annotations}')
        return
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
        with Image.open(path) as im:
            im.load()
            width, height = im.size
        row = dict(path=rel.as_posix(), group=group, width=width, height=height,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        rows.append(row)
        groups[group].append(row)
    if not rows:
        raise ValueError(f'No JPG/PNG images found in {source}')
    records = []
    for group, members in sorted(groups.items()):
        row = members[len(members) // 2]
        session = Path(row['path']).parts[0]
        split = 'train' if session in ('session1', 'session2') else 'val' if session == 'session3' else 'exclude'
        records.append({k: row[k] for k in ('path', 'group', 'width', 'height')} |
                       dict(split=split, reviewed=False, boxes=[]))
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
    print(f'Created {len(records)} EMPTY drafts. Label and review every included image.')
    print('Unknown session names default to exclude; assign their splits deliberately.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT.parent / 'poster_dataset')
    parser.add_argument('--annotations', type=Path, default=ROOT / 'annotations.json')
    args = parser.parse_args()
    prepare(args.source, args.annotations)
