"""Does the ZED measure distance right? Drive along a tape, compare.  ros2 run sar_mission tape_test --tape 5.0 --label noroi

Why (8 Dec 2026): on the shiny court the ZED's odometry came out short (4 Dec: ~2 m short at the far wall; 7 Dec: the
map optimisation stretched single steps by 8-11 cm). Ceiling lights reflected in the floor move with the camera
and can fool its tracking. The ZED's region of interest can hide the floor near the car from the tracking
(config/zed_mapping_roi.yaml, scripts/zed_roi_check.sh). This tool measures whether that helps.

  tape_test --tape 5.0 --label noroi     put the car at the tape's 0, start, drive to 5.0 m by controller, press Enter
  tape_test --tape 5.0 --label roi       the same with the region of interest on
  tape_test --summary                    ratio ZED / tape per label (1.00 = right, 0.85 = 15 % short)
  tape_test --depth-check                % of valid depth in the masked band: must stay the same with the ROI on
                                         (the floor fit and obstacle checks need it)

Rows go to ~/sar_reports/tape_test.csv. Measure the tape from the point under the camera lens.
"""

import argparse
import csv
import math
import os
import sys
import threading
import time
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

CSV = os.path.expanduser('~/sar_reports/tape_test.csv')
FIELDS = ['time', 'label', 'tape_m', 'zed_path_m', 'zed_straight_m', 'zed_along_m', 'zed_side_m', 'ratio',
          'heading_change_deg']
ROI_TOP = 0.7                 # the band below this (fraction of the image height) is masked in zed_mapping_roi.yaml


def path_stats(poses: Sequence[Tuple[float, float, float]]) -> Tuple[float, float, float]:
    """(path length, start-to-end distance, heading change in deg) of a list of (x, y, yaw)."""
    if len(poses) < 2:
        return 0.0, 0.0, 0.0
    path = sum(math.dist(a[:2], b[:2]) for a, b in zip(poses, poses[1:]))
    straight = math.dist(poses[0][:2], poses[-1][:2])
    dyaw = math.degrees(math.atan2(math.sin(poses[-1][2] - poses[0][2]), math.cos(poses[-1][2] - poses[0][2])))
    return path, straight, dyaw


def along_start(poses: Sequence[Tuple[float, float, float]]) -> Tuple[float, float]:
    """Displacement split into along the starting heading and sideways (m). The car starts parallel to the court
    lines, so 'along' is what the lines (or a tape) measure even if the car wanders or turns on the way."""
    if len(poses) < 2:
        return 0.0, 0.0
    dx, dy = poses[-1][0] - poses[0][0], poses[-1][1] - poses[0][1]
    c, s = math.cos(poses[0][2]), math.sin(poses[0][2])
    return c * dx + s * dy, -s * dx + c * dy


def band_valid_fraction(depth: np.ndarray, top: float = ROI_TOP) -> float:
    """Fraction of valid (finite, > 0) depth pixels in the rows from `top` (fraction of the height) to the bottom."""
    band = depth[int(depth.shape[0] * top):]
    return float(np.count_nonzero(np.isfinite(band) & (band > 0))) / max(band.size, 1)


def summarise(rows: List[Dict[str, str]]) -> Dict[str, Tuple[int, float, float]]:
    """label -> (runs, mean ratio, spread max - min)."""
    by = defaultdict(list)
    for r in rows:
        by[r['label']].append(float(r['ratio']))
    return {k: (len(v), float(np.mean(v)), max(v) - min(v)) for k, v in by.items()}


def print_summary(path: str = CSV):
    if not os.path.exists(path):
        sys.exit(f'nothing recorded yet ({path})')
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for label, (n, mean, spread) in sorted(summarise(rows).items()):
        print(f'{label:10s} {n} runs: ZED / tape = {mean:.3f} (spread {spread:.3f}) -> the ZED reads '
              f'{abs(1 - mean) * 100:.1f} % {"short" if mean < 1 else "long"}')
    print('Same ratio every run = a scale error (the EKF can learn it). Spread > ~0.05 = it depends on where '
          'the car is (reflections): the map has to fix it.')


def ros_node(name):
    import rclpy
    rclpy.init()
    return rclpy, rclpy.create_node(name)


def depth_check(seconds: float = 2.0):
    from cv_bridge import CvBridge
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    rclpy, n = ros_node('tape_test_depth')
    bridge, got = CvBridge(), []
    n.create_subscription(Image, '/zed/zed_node/depth/depth_registered',
                          lambda m: got.append(band_valid_fraction(bridge.imgmsg_to_cv2(m).astype(np.float32))),
                          qos_profile_sensor_data)
    t0 = time.time()
    while time.time() - t0 < seconds:
        rclpy.spin_once(n, timeout_sec=0.1)
    if not got:
        sys.exit('no depth images: is the ZED running?')
    print(f'valid depth in the bottom {100 * (1 - ROI_TOP):.0f} % of the image: {100 * np.mean(got):.0f} % '
          f'({len(got)} frames). Run it with the ROI off and on: it must not drop with the ROI on.')


def tape_run(tape: float, label: str):
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    rclpy, n = ros_node('tape_test')
    poses = []

    def on_odom(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        poses.append((p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))))

    n.create_subscription(Odometry, '/zed/zed_node/odom', on_odom, qos_profile_sensor_data)
    done = threading.Event()
    print(f'Car at the tape\'s 0. Drive straight to {tape:.2f} m, stop, then press Enter.')
    threading.Thread(target=lambda: (sys.stdin.readline(), done.set()), daemon=True).start()
    last = 0.0
    while not done.is_set():
        rclpy.spin_once(n, timeout_sec=0.05)
        if time.time() - last > 1.0 and poses:
            last = time.time()
            print(f'  ZED so far: {path_stats(poses)[0]:.2f} m', flush=True)
    t_end = time.time() + 0.3
    while time.time() < t_end:
        rclpy.spin_once(n, timeout_sec=0.05)
    if len(poses) < 10:
        sys.exit('hardly any odometry: is the ZED running?')
    path, straight, dyaw = path_stats(poses)
    along, side = along_start(poses)
    ratio = along / tape
    print(f'ZED: {along:.3f} m along the start heading ({side:+.3f} m sideways, path {path:.3f} m, heading change '
          f'{dyaw:+.1f} deg). Tape {tape:.3f} m -> ZED / tape = {ratio:.3f}: the ZED reads '
          f'{abs(ratio - 1) * 100:.1f} % {"short" if ratio < 1 else "long"}')
    os.makedirs(os.path.dirname(CSV), exist_ok=True)
    new = not os.path.exists(CSV)
    with open(CSV, 'a', newline='') as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({'time': time.strftime('%H:%M:%S'), 'label': label, 'tape_m': f'{tape:.3f}',
                    'zed_path_m': f'{path:.3f}', 'zed_straight_m': f'{straight:.3f}', 'zed_along_m': f'{along:.3f}',
                    'zed_side_m': f'{side:.3f}', 'ratio': f'{ratio:.4f}',
                    'heading_change_deg': f'{dyaw:.1f}'})
    n.destroy_node()
    rclpy.shutdown()


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('--tape', type=float, help='tape distance driven (m)')
    a.add_argument('--label', default='noroi', help='e.g. noroi / roi')
    a.add_argument('--summary', action='store_true')
    a.add_argument('--depth-check', action='store_true')
    args = a.parse_args(argv)
    if args.summary:
        return print_summary()
    if args.depth_check:
        return depth_check()
    if not args.tape or args.tape <= 0:
        a.error('give --tape <m> (or --summary / --depth-check)')
    tape_run(args.tape, args.label)


if __name__ == '__main__':
    main()
