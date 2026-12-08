#!/usr/bin/env python3
"""How far away, and how far off its front, is a poster still recognised? Sets view_range and
max_view_angle_deg for the coverage planner (4 Dec), which otherwise rest on a guess.

On the car, car standing still, ZED running. Stand ONE poster at a tape-measured distance from the camera,
turned `--angle` degrees away from facing it, then:

    ros2 run sar_mission range_test --truth HOSTAGE --dist 2.0 --angle 0
    ros2 run sar_mission range_test --truth HOSTAGE --dist 2.5 --angle 0
    ...                                                 # e.g. 1.0-4.0 m in 0.5 m steps, angles 0/30/45/60
    ros2 run sar_mission range_test --summary           # table + suggested view_range / max_view_angle_deg

Each run grabs --frames frames, runs the SAME detector the mission uses (settings from the installed
mission.yaml unless overridden) and appends one row to --out (default ~/sar_reports/range_test.csv): how often
it found a poster, how often with the right class, the median score, the poster's size in pixels and the median
ZED depth on it (compare with --dist: it checks the depth too). Doesn't publish /cmd_vel.

A frame only counts as found if the mission would use it: the poster is at least min_poster_px tall, has ZED
depth, and is within max_target_range (mission.yaml). Smaller or farther posters are recognised but ignored by
the mission, so counting them would give a view_range it can't reach. With several boxes in one frame, the
highest-scoring one is taken, as that's the class the mission would add the strongest vote for.
"""

import argparse
import csv
import math
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence

CLASSES = ('SAFE', 'INJURED', 'HOSTAGE', 'THREAT')
FIELDS = ['truth', 'dist_m', 'angle_deg', 'frames', 'detect_rate', 'correct_rate', 'wrong_labels',
          'median_score', 'median_height_px', 'median_depth_m', 'detector']


# ---------------------------------------------------------------- pure logic (tested on the laptop)
NOTHING = (False, False, None, None, None, None)


def frame_result(detections, truth: str, min_px: float = 0.0):
    """Top-scoring detection at least min_px tall (the mission's size gate) in one frame:
    (found, correct, label, score, height_px, det). One poster is in view, so any other box is a false one."""
    big = [d for d in detections if d.height_px >= min_px]
    if not big:
        return NOTHING
    best = max(big, key=lambda d: d.score)
    return True, best.label == truth, best.label, float(best.score), float(best.height_px), best


def _median(xs: Sequence[float]) -> Optional[float]:
    xs = sorted(x for x in xs if x is not None and math.isfinite(x))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def summarise_run(truth: str, dist: float, angle: float, results: List[tuple], depths: List[Optional[float]],
                  detector: str) -> Dict:
    """One CSV row from per-frame frame_result tuples and the depth measured on each found poster."""
    n = len(results)
    found = [r for r in results if r[0]]
    wrong = Counter(r[2] for r in found if not r[1])
    return {
        'truth': truth, 'dist_m': round(dist, 2), 'angle_deg': round(angle, 1), 'frames': n,
        'detect_rate': round(len(found) / n, 3) if n else 0.0,
        'correct_rate': round(sum(1 for r in found if r[1]) / n, 3) if n else 0.0,
        'wrong_labels': ' '.join(f'{k}:{v}' for k, v in wrong.most_common()),
        'median_score': _round(_median([r[3] for r in found])),
        'median_height_px': _round(_median([r[4] for r in found])),
        'median_depth_m': _round(_median(depths), 3),
        'detector': detector,
    }


def _round(x, nd=2):
    return '' if x is None else round(x, nd)


def for_detector(rows: List[Dict], detector: str) -> List[Dict]:
    """Rows from one detector only ('' = all). Results from the matcher and YOLO mustn't be mixed."""
    return [r for r in rows if not detector or r.get('detector') == detector]


def reliable_range(rows: List[Dict], angle: float, min_rate: float) -> Optional[float]:
    """Farthest distance at `angle` up to which EVERY tested distance (and every class tried there) reached
    min_rate correct. None if even the nearest one failed or nothing was tested at that angle."""
    by_dist = defaultdict(list)
    for r in rows:
        if abs(float(r['angle_deg']) - angle) < 1e-6:
            by_dist[float(r['dist_m'])].append(float(r['correct_rate']))
    best = None
    for d in sorted(by_dist):
        if min(by_dist[d]) < min_rate:
            break
        best = d
    return best


def recommend(rows: List[Dict], min_rate: float = 0.7, angle_keep: float = 0.7) -> Dict:
    """view_range = reliable range facing the camera (angle 0). max_view_angle_deg = the widest tested angle
    whose reliable range is still >= angle_keep x view_range (the planner uses one range for all angles)."""
    angles = sorted({float(r['angle_deg']) for r in rows})
    ranges = {a: reliable_range(rows, a, min_rate) for a in angles}
    view = ranges.get(0.0)
    max_angle = None
    if view:
        ok = [a for a in angles if ranges[a] is not None and ranges[a] >= angle_keep * view]
        max_angle = max(ok) if ok else 0.0
    per_class = {}
    for c in CLASSES:
        rc = [r for r in rows if r['truth'] == c]
        if rc:
            per_class[c] = reliable_range(rc, 0.0, min_rate)
    return {'view_range': view, 'max_view_angle_deg': max_angle, 'range_by_angle': ranges, 'range_by_class': per_class}


def read_rows(path: str) -> List[Dict]:
    with open(os.path.expanduser(path)) as f:
        return list(csv.DictReader(f))


def append_row(path: str, row: Dict) -> None:
    path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def print_summary(path: str, min_rate: float, detector: str = '') -> None:
    if not os.path.exists(os.path.expanduser(path)):
        print(f'{path}: no results yet - run a test first (--truth ... --dist ...)')
        return
    rows = read_rows(path)
    kinds = sorted({r.get('detector', '') for r in rows})
    if not detector and len(kinds) > 1:
        print(f'{path} has results from several detectors {kinds}: pick one with --detector')
        return
    rows = for_detector(rows, detector)
    if not rows:
        print(f'{path}: no rows yet' + (f' for detector {detector}' if detector else ''))
        return
    print(f'{"class":8} {"dist":>5} {"angle":>5} {"found":>6} {"right":>6}  wrong / score / px / depth')
    for r in sorted(rows, key=lambda r: (r['truth'], float(r['angle_deg']), float(r['dist_m']))):
        print(f'{r["truth"]:8} {float(r["dist_m"]):5.1f} {float(r["angle_deg"]):5.0f} '
              f'{float(r["detect_rate"]):6.0%} {float(r["correct_rate"]):6.0%}  {r["wrong_labels"] or "-"} / '
              f'{r["median_score"]} / {r["median_height_px"]} / {r["median_depth_m"]}')
    rec = recommend(rows, min_rate)
    print(f'\nReliable (>= {min_rate:.0%} right at every distance up to it):')
    for a, d in rec['range_by_angle'].items():
        print(f'  {a:4.0f} deg off the front: {d if d is not None else "none"} m')
    for c, d in rec['range_by_class'].items():
        print(f'  {c:8} facing: {d if d is not None else "none"} m')
    if rec['view_range']:
        print(f'\nSuggested mission.yaml: view_range: {rec["view_range"]}   max_view_angle_deg: '
              f'{rec["max_view_angle_deg"]}')
    else:
        print('\nNo reliable range facing the camera (angle 0) yet - test closer, or the detector needs work.')


# ---------------------------------------------------------------- ROS part (car only)
def _mission_params() -> Dict:
    import yaml
    from ament_index_python.packages import get_package_share_directory
    path = os.path.join(get_package_share_directory('sar_mission'), 'config', 'mission.yaml')
    with open(path) as f:
        return yaml.safe_load(f)['sar_mission']['ros__parameters']


def run(a) -> None:
    import time
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from ament_index_python.packages import get_package_share_directory
    from sar_mission.detectors import make_detector
    from sar_mission.target_matcher import depth_at

    P = _mission_params()
    kind = a.detector or P.get('detector', 'matcher')
    targets_dir = P.get('targets_dir', '') or os.path.join(get_package_share_directory('sar_mission'), 'targets')
    det = make_detector(kind, targets_dir=targets_dir, min_score=P.get('min_match_score', 0.45),
                        yolo_model=os.path.expanduser(a.yolo_model or P.get('yolo_model', '')),
                        yolo_conf=P.get('yolo_conf', 0.5), yolo_imgsz=P.get('yolo_imgsz', 960),
                        yolo_class_map=P.get('yolo_class_map', ['']), yolo_device=P.get('yolo_device', ''),
                        yolo_class_names=P.get('yolo_class_names', ['']))
    print(f'Detector: {det.describe()}')

    rclpy.init()
    node = rclpy.create_node('range_test')
    bridge = CvBridge()
    st = {'rgb': None, 'depth': None}
    node.create_subscription(Image, a.rgb_topic, lambda m: st.__setitem__('rgb', m), qos_profile_sensor_data)
    node.create_subscription(Image, a.depth_topic, lambda m: st.__setitem__('depth', m), qos_profile_sensor_data)
    min_px, max_range = P.get('min_poster_px', 40.0), P.get('max_target_range', 4.0)
    print(f'Counting posters >= {min_px:.0f} px tall with depth <= {max_range} m (mission.yaml gates)')
    results, depths, last = [], [], None
    t_end = time.time() + a.timeout
    while len(results) < a.frames and time.time() < t_end:
        rclpy.spin_once(node, timeout_sec=0.1)
        msg = st['rgb']
        if msg is None or msg is last:
            continue
        last = msg
        bgr = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        r = frame_result(det.detect(bgr), a.truth, min_px)
        z, why = None, ''
        if r[0]:
            if st['depth'] is not None:
                depth = bridge.imgmsg_to_cv2(st['depth'], desired_encoding='32FC1')
                z = depth_at(depth, r[5].quad, depth.shape[1] / bgr.shape[1])
            if z is None or z > max_range:      # the mission drops these (z ~ range for a poster ahead)
                why = f'  (ignored: {"no depth" if z is None else f"depth {z:.2f} > {max_range}"})'
                r = NOTHING
        results.append(r[:5])
        depths.append(z)
        print(f'  frame {len(results):2d}: ' + (f'{r[2]} {r[3]:.2f}, {r[4]:.0f} px, depth {z:.2f}'
                                                 if r[0] else 'nothing') + why)
    node.destroy_node()
    rclpy.shutdown()
    if not results:
        raise SystemExit(f'no RGB frames on {a.rgb_topic} in {a.timeout:.0f} s')
    row = summarise_run(a.truth, a.dist, a.angle, results, depths, kind)
    append_row(a.out, row)
    print(f'\n{a.truth} at {a.dist} m, {a.angle} deg: found {row["detect_rate"]:.0%}, right class '
          f'{row["correct_rate"]:.0%}, depth {row["median_depth_m"] or "-"} m  -> {a.out}')


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--truth', choices=CLASSES, help='class of the poster in front of the camera')
    ap.add_argument('--dist', type=float, help='tape-measured distance camera -> poster (m)')
    ap.add_argument('--angle', type=float, default=0.0, help='poster turned this far from facing the camera (deg)')
    ap.add_argument('--frames', type=int, default=30)
    ap.add_argument('--timeout', type=float, default=60.0)
    ap.add_argument('--out', default='~/sar_reports/range_test.csv')
    ap.add_argument('--detector', default='',
                    help="override mission.yaml: 'matcher' or 'yolo'; with --summary, which results to use")
    ap.add_argument('--yolo-model', default='', help='override mission.yaml yolo_model')
    ap.add_argument('--rgb-topic', default='/zed/zed_node/rgb/image_rect_color')
    ap.add_argument('--depth-topic', default='/zed/zed_node/depth/depth_registered')
    ap.add_argument('--summary', action='store_true', help='print the table and suggested settings, then exit')
    ap.add_argument('--min-rate', type=float, default=0.7, help='share of frames right that counts as reliable')
    a = ap.parse_args(argv)
    if a.summary:
        print_summary(a.out, a.min_rate, a.detector)
        return
    if not a.truth or a.dist is None:
        ap.error('--truth and --dist are needed (or --summary)')
    run(a)


if __name__ == '__main__':
    main()
