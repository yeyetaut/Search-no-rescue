"""Rebalance train/val/test so every class has a similar share in each split.

Images are moved in blocks of consecutive stops from one session (default 3 stops)
or, for runNN_* captures, one whole run per block,
so neighbouring, near-identical views never straddle two splits. Excluded images
stay excluded; --keep pins whole sessions (e.g. the separate sample/test captures).
A random search over block assignments minimises the deviation of each class's
val/test share (and the image share) from the targets.

Dry run by default; --write saves a timestamped backup, then updates the splits.
"""
import argparse
import json
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

from dataset import CLASSES

ROOT = Path(__file__).resolve().parent
SPLITS = ('train', 'val', 'test')


def make_blocks(images, block, keep, only=None):
    blocks = defaultdict(list)
    for i, r in enumerate(images):
        if r['split'] == 'exclude':
            continue
        session = Path(r['path']).parts[0]
        if session in keep or (only and session not in only):
            continue
        m = re.search(r'stop_(\d+)', r['group'])
        run = re.search(r'/run(\d+)_', r['group'])
        index = (int(m[1]) - 1) // block if m else f'run{run[1]}' if run else r['group']
        blocks[(session, index)].append(i)
    return [blocks[k] for k in sorted(blocks, key=str)]


def tally(images, indices):
    c = Counter()
    for i in indices:
        c['images'] += 1
        for b in images[i]['boxes']:
            c[CLASSES[b['cls']]] += 1
    return c


def cost(totals, parts, targets):
    err = 0.0
    for split, target in targets.items():
        for key in ['images', *CLASSES]:
            if totals[key]:
                err += (parts[split][key] / totals[key] - target) ** 2
        # Every class must appear in every split.
        err += sum(10.0 for k in CLASSES if totals[k] and not parts[split][k])
    return err


def search(images, blocks, fixed, targets, iterations, seed):
    rng = random.Random(seed)
    block_counts = [tally(images, b) for b in blocks]
    fixed_counts = {s: tally(images, ix) for s, ix in fixed.items()}
    totals = sum(block_counts, Counter()) + sum(fixed_counts.values(), Counter())

    def parts_of(assign):
        parts = {s: Counter(fixed_counts.get(s, Counter())) for s in SPLITS}
        for a, c in zip(assign, block_counts):
            parts[a] += c
        return parts

    best, best_cost = None, float('inf')
    for _ in range(iterations):
        assign = [rng.choices(SPLITS, weights=(1 - sum(targets.values()), *targets.values()))[0]
                  for _ in blocks]
        # Local improvement: try moving each block to every other split.
        current = cost(totals, parts_of(assign), targets)
        improved = True
        while improved:
            improved = False
            for i in rng.sample(range(len(blocks)), len(blocks)):
                for s in SPLITS:
                    if s == assign[i]:
                        continue
                    old, assign[i] = assign[i], s
                    c = cost(totals, parts_of(assign), targets)
                    if c < current - 1e-12:
                        current, improved = c, True
                    else:
                        assign[i] = old
        if current < best_cost:
            best, best_cost = list(assign), current
    return best, parts_of(best), totals


def report(parts, totals):
    keys = ['images', *CLASSES]
    print(f'{"":8}' + ''.join(f'{k:>16}' for k in keys))
    for s in SPLITS:
        print(f'{s:8}' + ''.join(
            f'{parts[s][k]:>8} ({parts[s][k] / max(totals[k], 1):>4.0%})' for k in keys))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--annotations', type=Path, default=ROOT / 'annotations.json')
    p.add_argument('--val', type=float, default=0.15)
    p.add_argument('--test', type=float, default=0.15)
    p.add_argument('--block', type=int, default=3, help='Consecutive stops moved together')
    p.add_argument('--keep', action='append', default=[], metavar='SESSION=SPLIT',
                   help='Pin a whole session to a split, e.g. sample=test (repeatable)')
    p.add_argument('--only', action='append', default=[], metavar='SESSION',
                   help='Rebalance only these sessions; every other image keeps its split and is not counted')
    p.add_argument('--iterations', type=int, default=200)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--write', action='store_true')
    a = p.parse_args()

    keep = dict(k.split('=', 1) for k in a.keep)
    if any(v not in SPLITS for v in keep.values()):
        p.error('--keep split must be train, val or test')
    data = json.loads(a.annotations.read_text())
    images = data['images']
    unreviewed = [r['path'] for r in images if r['split'] != 'exclude' and not r['reviewed']]
    if unreviewed:
        p.error(f'{len(unreviewed)} included images are not reviewed yet, e.g. {unreviewed[0]}')

    fixed = defaultdict(list)
    for i, r in enumerate(images):
        session = Path(r['path']).parts[0]
        if r['split'] != 'exclude' and session in keep and (not a.only or session in a.only):
            fixed[keep[session]].append(i)
    blocks = make_blocks(images, a.block, keep, set(a.only))
    targets = {'val': a.val, 'test': a.test}
    assign, parts, totals = search(images, blocks, fixed, targets, a.iterations, a.seed)

    scope = lambda r: not a.only or Path(r['path']).parts[0] in a.only
    print('Current split' + (f' of {a.only}' if a.only else '') + ':')
    report({s: tally(images, [i for i, r in enumerate(images) if r['split'] == s and scope(r)])
            for s in SPLITS}, totals)
    print(f'\nProposed split ({len(blocks)} blocks of {a.block} stops, seed {a.seed}):')
    report(parts, totals)
    for split in ('val', 'test'):
        groups = sorted(images[i]['group'] for b, s in zip(blocks, assign) if s == split for i in b)
        groups += sorted(images[i]['group'] for i in fixed.get(split, []))
        print(f'\n{split}: ' + ', '.join(groups))

    if not a.write:
        print('\nDry run. Add --write to save these splits (a backup is made first).')
        return
    backup = a.annotations.with_name(f'{a.annotations.stem}.backup-{time.strftime("%Y%m%d-%H%M%S")}.json')
    shutil.copy2(a.annotations, backup)
    for b, s in zip(blocks, assign):
        for i in b:
            images[i]['split'] = s
    for s, ix in fixed.items():
        for i in ix:
            images[i]['split'] = s
    tmp = a.annotations.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(a.annotations)
    print(f'\nSaved. Backup of the previous splits: {backup}')


if __name__ == '__main__':
    main()
