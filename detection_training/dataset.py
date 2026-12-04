"""Validate reviewed annotations and export Ultralytics YOLO detection format."""
import argparse
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLASSES = ['SAFE', 'INJURED', 'HOSTAGE', 'THREAT']


def validate_box(box, width, height):
    if type(box.get('cls')) is not int or not 0 <= box['cls'] < len(CLASSES):
        raise ValueError('Class must be an integer 0..3')
    coords = box.get('xyxy', [])
    if len(coords) != 4 or not all(isinstance(v, (int,float)) and math.isfinite(v) for v in coords):
        raise ValueError('Box needs four finite pixel coordinates')
    x1,y1,x2,y2 = coords
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError('Box is empty or outside the original image')
    return f'{box["cls"]} {(x1+x2)/2/width:.8f} {(y1+y2)/2/height:.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}'


def build(source, annotations, output):
    from PIL import Image
    source, output = Path(source).resolve(), Path(output).resolve()
    data = json.loads(Path(annotations).read_text())
    if data['classes'] != CLASSES:
        raise ValueError('Class order must be SAFE, INJURED, HOSTAGE, THREAT')
    counts = defaultdict(Counter)
    hashes, groups, names = {}, {}, set()
    prepared = []
    for r in data['images']:
        split = r['split']
        if split == 'exclude':
            continue
        if split not in ('train','val','test') or r.get('reviewed') is not True:
            raise ValueError(f'{r["path"]}: must be explicitly reviewed and assigned a split')
        path = (source / r['path']).resolve()
        if not path.is_relative_to(source):
            raise ValueError('Image path escapes dataset root')
        with Image.open(path) as im:
            im.load()
            if im.size != (r['width'], r['height']):
                raise ValueError(f'Image dimensions changed: {path}')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for table, key in ((hashes,digest),(groups,r['group'])):
            if key in table and table[key] != split:
                raise ValueError('Duplicate image or same capture burst crosses splits')
            table[key] = split
        name = '__'.join(Path(r['path']).parts)
        if name in names:
            raise ValueError('Duplicate image name')
        names.add(name)
        lines = [validate_box(b,r['width'],r['height']) for b in r['boxes']]
        counts[split]['images'] += 1
        counts[split]['negatives'] += not bool(lines)
        for box in r['boxes']:
            counts[split][CLASSES[box['cls']]] += 1
        prepared.append((path,name,split,lines))
    if not counts['train']['images'] or not counts['val']['images']:
        raise ValueError('Both training and validation images are required')
    missing = [c for c in CLASSES if not counts['train'][c]]
    if missing:
        raise ValueError(f'Training set has no reviewed examples for: {missing}')
    if output.exists():
        raise ValueError('Output already exists; choose a new version directory')
    output.mkdir(parents=True)
    for path,name,split,lines in prepared:
        images, labels = output/'images'/split, output/'labels'/split
        images.mkdir(parents=True,exist_ok=True)
        labels.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,images/name)
        (labels/(Path(name).stem+'.txt')).write_text('\n'.join(lines)+ ('\n' if lines else ''))
    # Absolute root is generated for this machine. train.py regenerates it after transfer.
    config = 'path: '+json.dumps(str(output))+'\ntrain: images/train\nval: images/val\n'
    if counts.get('test',{}).get('images'):
        config += 'test: images/test\n'
    config += 'names:\n'+''.join(f'  {i}: {c}\n' for i,c in enumerate(CLASSES))
    (output/'data.yaml').write_text(config)
    (output/'build_report.json').write_text(json.dumps(counts,indent=2))
    shutil.copy2(annotations,output/'annotations_snapshot.json')
    print(json.dumps(counts,indent=2))
    return output/'data.yaml'


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=ROOT.parent/'poster_dataset')
    p.add_argument('--annotations',type=Path,default=ROOT/'annotations.json')
    p.add_argument('--output',type=Path,default=ROOT/'dataset/v1')
    a=p.parse_args()
    print(build(a.source,a.annotations,a.output))
