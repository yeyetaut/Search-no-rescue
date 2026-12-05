"""Obstacle checks against a tape measure (car standing still, nothing drives it).

Point the car straight at the thing. Measure along the floor from the point under the CAMERA LENS (not the
bumper: every range here is from the camera) to the foot of the thing, and run:
  ros2 run sar_mission obstacle_test --what wall --dist 1.0
  what: wall (plain wall), glass, box (cardboard box), lowbox (8-10 cm), open (open floor: nothing within 2 m)
  ros2 run sar_mission obstacle_test --summary

It runs the mission's own obstacle checks (same functions, same mission.yaml settings, floor tilt from the ZED IMU)
on ~15 frames and reports, straight ahead (+-10 deg), the nearest obstacle that each one sees:
  depth         the depth scan (things standing above the floor)
  floor end     where the textured floor stops (plain walls give no depth)
  floor colour  where the court colour stops (glass, white walls; NOT brown cardboard, which is floor-coloured)
  combined      what the mission acts on (the nearest of the three)
PASS = combined within max(0.15 m, 15 %) of the tape. Appended to ~/sar_reports/obstacle_tests.csv.
"""

import argparse
import csv
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np

KINDS = ('wall', 'glass', 'box', 'lowbox', 'open')
SOURCES = ('depth', 'floor end', 'floor colour', 'combined')
CSV_PATH = '~/sar_reports/obstacle_tests.csv'
FIELDS = ['time', 'what', 'dist_m', 'verdict', 'depth', 'floor end', 'floor colour', 'combined', 'frames', 'note']


def front_nearest(ranges: np.ndarray, angles: np.ndarray, half_angle_deg: float = 10.0) -> float:
    front = np.abs(angles) <= math.radians(half_angle_deg)
    r = np.asarray(ranges)[front]
    return float(r.min()) if r.size else math.inf


def median_nearest(per_frame: List[Dict[str, float]]) -> Dict[str, float]:
    """Median over frames of each source's nearest range (inf counts: a check that sees it half the time is
    not reliable)."""
    return {s: float(np.median([f.get(s, math.inf) for f in per_frame])) if per_frame else math.inf
            for s in SOURCES}


def judge(kind: str, dist: float, near: Dict[str, float], tol_abs: float = 0.15, tol_rel: float = 0.15,
          open_clear: float = 2.0) -> Tuple[str, str]:
    """(verdict, note). PASS / MISS (not seen, or seen too far) / EARLY (seen too close: stops early) /
    PHANTOM (open floor reads as an obstacle)."""
    c = near['combined']
    if kind == 'open':
        if c > open_clear:
            return 'PASS', ''
        who = [s for s in SOURCES[:3] if near[s] <= open_clear]
        return 'PHANTOM', f'{", ".join(who)} sees something at {c:.2f} m on open floor'
    tol = max(tol_abs, tol_rel * dist)
    seen_by = [s for s in SOURCES[:3] if abs(near[s] - dist) <= tol]
    note = 'seen by ' + (', '.join(seen_by) if seen_by else 'nothing within tolerance')
    if not math.isfinite(c) or c - dist > tol:
        return 'MISS', note
    if dist - c > tol:
        who = [s for s in SOURCES[:3] if dist - near[s] > tol]
        return 'EARLY', note + f'; too close from {", ".join(who)}'
    return 'PASS', note


def fmt(r: float) -> str:
    return '-' if not math.isfinite(r) else f'{r:.2f}'


def append_row(path: str, row: Dict) -> None:
    path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def print_summary(path: str) -> None:
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        print(f'No results yet ({path})')
        return
    with open(path) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: (r['what'], float(r['dist_m'])))
    print(f'{"what":7s} {"tape":>5s} {"verdict":8s} {"depth":>6s} {"f.end":>6s} {"colour":>6s} {"comb.":>6s}  note')
    for r in rows:
        print(f'{r["what"]:7s} {float(r["dist_m"]):5.2f} {r["verdict"]:8s} {r["depth"]:>6s} {r["floor end"]:>6s} '
              f'{r["floor colour"]:>6s} {r["combined"]:>6s}  {r["note"]}')
    bad = [r for r in rows if r['verdict'] != 'PASS']
    print(f'{len(rows) - len(bad)}/{len(rows)} pass')


def mission_params() -> Dict:
    import yaml
    from ament_index_python.packages import get_package_share_directory
    path = os.path.join(get_package_share_directory('sar_mission'), 'config', 'mission.yaml')
    with open(path) as f:
        return yaml.safe_load(f)['sar_mission']['ros__parameters']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--what', choices=KINDS)
    ap.add_argument('--dist', type=float, default=0.0, help='tape-measured distance from the camera lens (m)')
    ap.add_argument('--frames', type=int, default=15)
    ap.add_argument('--csv', default=CSV_PATH)
    ap.add_argument('--summary', action='store_true')
    a, ros_args = ap.parse_known_args(argv)
    if a.summary:
        print_summary(a.csv)
        return 0
    if not a.what or (a.what != 'open' and a.dist <= 0):
        ap.error('give --what, and --dist for anything but open')

    import rclpy
    from cv_bridge import CvBridge
    from rclpy.duration import Duration
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from sensor_msgs.msg import CameraInfo, Image, Imu
    from tf2_ros import Buffer, TransformListener

    from sar_mission.depth_scan import FloorEndCheck, depth_to_scan, floor_from_gravity, scan_columns
    from sar_mission.floor_colour import colour_floor_ranges, floor_mask, nose_on_floor
    from sar_mission.mission_node import quat_to_matrix

    P = mission_params()
    g = lambda k, d: P.get(k, d)  # noqa: E731
    cam_h = g('camera_height', 0.15)
    min_h, slope = g('obstacle_min_height', 0.06), g('obstacle_min_height_slope', 0.02)
    min_range = g('depth_min_range', 0.3)
    fe_range = g('floor_end_range', 3.0)
    floor_end = FloorEndCheck(fe_range, g('floor_end_tol', 0.04), slope, g('floor_end_min_rows', 3),
                              g('floor_end_invalid_frac', 0.8), g('floor_end_row_step', 1),
                              min_range=min_range) if fe_range > 0 else None

    rclpy.init(args=ros_args)
    node = Node('obstacle_test')
    bridge = CvBridge()
    tf_buffer = Buffer()
    _tf_listener = TransformListener(tf_buffer, node)  # noqa: F841 - must stay alive
    st = {'K': None, 'rgb': None, 'imu_frame': None, 'depth': []}
    acc = []

    def stamp(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def on_imu(m):
        acc.append((m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z))
        st['imu_frame'] = m.header.frame_id

    node.create_subscription(Imu, '/zed/zed_node/imu/data', on_imu, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, '/zed/zed_node/depth/camera_info',
                             lambda m: st.update(K=(m.k[0], m.k[4], m.k[2], m.k[5])), qos_profile_sensor_data)
    node.create_subscription(Image, '/zed/zed_node/rgb/image_rect_color', lambda m: st.update(rgb=m),
                             qos_profile_sensor_data)
    node.create_subscription(Image, '/zed/zed_node/depth/depth_registered', lambda m: st['depth'].append(m),
                             qos_profile_sensor_data)

    print('Keep the car still ...', flush=True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 2.0 or st['K'] is None or not st['depth']:
        rclpy.spin_once(node, timeout_sec=0.05)
        if time.monotonic() - t0 > 15.0:
            print('No depth / camera info from the ZED: is it running?')
            return 1
    a_arr = np.array(acc[-200:])
    first = st['depth'][-1]
    try:
        tf = tf_buffer.lookup_transform(first.header.frame_id, st['imu_frame'], Time(), Duration(seconds=1.0))
        up = quat_to_matrix(tf.transform.rotation) @ a_arr.mean(axis=0)
    except Exception as e:  # noqa: BLE001
        print(f'No IMU / TF for the floor tilt: {e}')
        return 1
    fx, fy, cx, cy = st['K']
    floor = floor_from_gravity(up, cam_h, bridge.imgmsg_to_cv2(first, desired_encoding='32FC1'), fx, fy, cx, cy)
    if floor is None:
        print('Camera tilted more than 15 deg: check the mount')
        return 1
    print(f'Floor: camera {floor.height:.3f} m up, pitch {floor.pitch_down_deg:+.1f} deg (+ = down)')

    st['depth'].clear()
    per_frame, colour_skipped = [], 0
    while len(per_frame) < a.frames:
        rclpy.spin_once(node, timeout_sec=0.05)
        if not st['depth']:
            continue
        msg = st['depth'].pop(0)
        depth = bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
        ranges, angles = depth_to_scan(depth, fx, fy, cx, cy, cam_h, min_h, g('obstacle_max_height', 1.0),
                                       min_points=g('depth_min_points', 3), floor=floor, min_range=min_range,
                                       min_height_slope=slope)
        f = {'depth': front_nearest(ranges, angles)}
        comb = ranges.copy()
        if floor_end is not None:
            fe = floor_end.ranges(depth, fx, fy, cx, cy, floor)
            f['floor end'] = front_nearest(fe, angles)
            comb = np.minimum(comb, fe)
        rgb = st['rgb']
        if g('floor_colour_check', True) and rgb is not None and \
                abs(stamp(rgb) - stamp(msg)) <= g('floor_colour_max_age', 0.3):
            mask = floor_mask(bridge.imgmsg_to_cv2(rgb, desired_encoding='bgr8'), g('floor_colour_sat_min', 50),
                              g('floor_colour_val_min', 60))
            if nose_on_floor(mask):
                cr = colour_floor_ranges(mask, mask.shape[0] / depth.shape[0], scan_columns(depth.shape[1]),
                                         fx, fy, cx, cy, floor, g('floor_colour_max_range', 2.5),
                                         min_rows=g('floor_colour_min_rows', 3))
                f['floor colour'] = front_nearest(cr, angles)
                comb = np.minimum(comb, cr)
            else:
                colour_skipped += 1
        f['combined'] = front_nearest(comb, angles)
        per_frame.append(f)

    near = median_nearest(per_frame)
    verdict, note = judge(a.what, a.dist, near)
    if colour_skipped > len(per_frame) // 2:
        note += '; colour check skipped (floor under the nose not court-coloured)'
    print(f'\n{a.what} at {a.dist:.2f} m (tape), nearest straight ahead over {len(per_frame)} frames:')
    for s in SOURCES:
        print(f'  {s:13s} {fmt(near[s]):>6s} m')
    print(f'{verdict}  {note}')
    append_row(a.csv, {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'what': a.what, 'dist_m': a.dist,
                       'verdict': verdict, **{s: fmt(near[s]) for s in SOURCES}, 'frames': len(per_frame),
                       'note': note})
    print(f'saved to {a.csv}')
    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
