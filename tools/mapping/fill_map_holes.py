#!/usr/bin/env python3
"""Fill the free pockets of a map_server PGM that the car can't reach from the main floor (hollow box outlines, gaps
in a wall line), so AMCL, the planner and target snapping all see solid boxes. 9 Dec: court_ply.pgm had 39 pockets,
12 of them inside boxes; AMCL could put the car inside one.

    python3 tools/mapping/fill_map_holes.py ~/maps/court_ply.pgm            # in place, keeps <name>.pgm.orig
    python3 tools/mapping/fill_map_holes.py in.pgm out.pgm

Occupied = darker than 128 (map_server, negate 0); filled cells get value 0. Needs numpy + OpenCV only."""
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'sar_mission'))
from sar_mission.planner import fill_enclosed  # noqa: E402


def main():
    src = os.path.expanduser(sys.argv[1])
    dst = os.path.expanduser(sys.argv[2]) if len(sys.argv) > 2 else src
    img = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f'cannot read {src}')
    occ = img < 128
    filled = fill_enclosed(occ)
    new = filled & ~occ
    n, _ = cv2.connectedComponents(new.astype(np.uint8), connectivity=4)
    if not new.any():
        print(f'{src}: no enclosed pockets, unchanged')
        return
    out = img.copy()
    out[new] = 0
    if dst == src and not os.path.exists(src + '.orig'):
        shutil.copy2(src, src + '.orig')
    cv2.imwrite(dst, out)
    print(f'{dst}: filled {n - 1} pockets, {int(new.sum())} cells' + (f' (original: {src}.orig)' if dst == src else ''))


if __name__ == '__main__':
    main()
