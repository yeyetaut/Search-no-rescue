"""Is a mapping database good enough to use as the pre-built map?  map_check <database.db>

Reads the RTAB-Map database directly (no ROS needed) and prints: map nodes, time, path length, the size of the
area covered, the fastest move between two nodes (a jump = tracking lost; the car does ~0.3 m/s), and loop
closures (the drift corrections).
"""

import math
import sqlite3
import sys
from typing import Dict, List

import numpy as np

LOOP_TYPES = (1, 2, 3, 4)     # RTAB-Map Link.type: global, local space, local time, user loop closure
MIN_LOOP_GAP = 30            # nodes apart. 7 Dec: 139 'loop closures' were all links to the node before, made while
                             # the car stood still; real revisits (the ones that correct drift) join distant nodes


def summarise(path: str) -> Dict:
    c = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
    rows = c.execute('select id, stamp, pose from Node order by id').fetchall()
    pts, stamps = [], [r[1] for r in rows]
    for _, _, pose in rows:
        m = np.frombuffer(pose, np.float32).reshape(3, 4)
        pts.append((float(m[0, 3]), float(m[1, 3])))
    links = c.execute(f'select from_id, to_id from Link where type in {LOOP_TYPES}').fetchall()
    loops = len({(min(a, b), max(a, b)) for a, b in links if abs(a - b) >= MIN_LOOP_GAP})   # once per pair
    c.close()
    steps = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    speeds = [d / max(t1 - t0, 0.05) for d, t0, t1 in zip(steps, stamps, stamps[1:])]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return {
        'nodes': len(rows),
        'seconds': (rows[-1][1] - rows[0][1]) if rows else 0.0,
        'path_m': sum(steps),
        'size_m': (max(xs) - min(xs), max(ys) - min(ys)) if pts else (0.0, 0.0),
        'max_speed': max(speeds) if speeds else 0.0,
        'loop_closures': int(loops),
    }


def verdict(s: Dict, max_speed: float = 1.0, court=(7.0, 10.0)) -> List[str]:
    problems = []
    if s['nodes'] < 30:
        problems.append(f'only {s["nodes"]} map nodes: drive longer')
    if s['max_speed'] > max_speed:
        problems.append(f'the pose moved {s["max_speed"]:.1f} m/s between two nodes, faster than the car can: '
                        f'tracking was lost somewhere. Check the map in rtabmap-databaseViewer before using it')
    if s['loop_closures'] == 0:
        problems.append('no loop closures: nothing corrected the drift. Drive back past the start, facing the '
                        'same way as at the start. If RTAB-Map logged "Loop closure ... rejected", check that it '
                        'read /zed/odom_cov (odom_cov node), not the raw ZED odometry')
    big, small = max(s['size_m']), min(s['size_m'])
    if big > max(court) + 1.5 or small > min(court) + 1.5:
        problems.append(f'covers {s["size_m"][0]:.1f} x {s["size_m"][1]:.1f} m, bigger than the '
                        f'{court[0]:.0f} x {court[1]:.0f} m court: drift or a bad jump')
    return problems


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print('usage: map_check <database.db>')
        return 2
    s = summarise(args[0])
    print(f'{args[0]}: {s["nodes"]} nodes over {s["seconds"]:.0f} s, {s["path_m"]:.1f} m driven, '
          f'area {s["size_m"][0]:.1f} x {s["size_m"][1]:.1f} m, fastest {s["max_speed"]:.2f} m/s, '
          f'{s["loop_closures"]} loop closures (revisits >= {MIN_LOOP_GAP} nodes apart)')
    problems = verdict(s)
    for p in problems:
        print('PROBLEM: ' + p)
    print('Map looks usable' if not problems else 'Map needs checking (see above)')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
