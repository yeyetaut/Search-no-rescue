#!/usr/bin/env python3
"""Per-stage timing of the mission's depth and poster pipelines on live ZED frames (9 Dec 2026).

Static: grabs N depth + RGB pairs from the running ZED, then times each stage the mission node runs per frame,
with the same calls and default parameters. Needs only the ZED running (no mission, no car_control).
  python3 bench_perf.py [N] [engine]
Prints median / p90 ms per stage. The poster stages load the TensorRT engine in this process, so run it while
the mission is NOT running (the GPU is then free, as in a real run with the detector process).
"""
import os
import pickle
import sys
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
ENGINE = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else '~/models/poster_v5_fp16_960.engine')


class Grab(Node):
    def __init__(self):
        super().__init__('bench_perf')
        self.K, self.rgb, self.pairs, self.t = None, None, [], {'depth': [], 'rgb': []}
        self.create_subscription(CameraInfo, '/zed/zed_node/depth/camera_info', self.on_info, 10)
        self.create_subscription(Image, '/zed/zed_node/depth/depth_registered', self.on_depth, qos_profile_sensor_data)
        self.create_subscription(Image, '/zed/zed_node/rgb/image_rect_color', self.on_rgb, qos_profile_sensor_data)

    def on_info(self, m):
        self.K = (m.k[0], m.k[4], m.k[2], m.k[5])

    def on_rgb(self, m):
        self.t['rgb'].append(time.monotonic())
        self.rgb = m

    def on_depth(self, m):
        self.t['depth'].append(time.monotonic())
        if self.rgb is not None and self.K is not None and len(self.pairs) < N:
            self.pairs.append((m, self.rgb))


def stats(name, xs):
    xs = np.array(xs) * 1000
    print(f'{name:34s} median {np.median(xs):7.1f} ms   p90 {np.percentile(xs, 90):7.1f}   max {xs.max():7.1f}')


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t0


def main():
    rclpy.init()
    g = Grab()
    t_end = time.monotonic() + 90
    while len(g.pairs) < N and time.monotonic() < t_end:
        rclpy.spin_once(g, timeout_sec=0.1)
    for k, ts in g.t.items():
        if len(ts) > 2:
            print(f'{k} topic: {(len(ts) - 1) / (ts[-1] - ts[0]):.1f} Hz over {ts[-1] - ts[0]:.0f} s')
    if not g.pairs:
        print('no frames - is the ZED running?')
        return
    fx, fy, cx, cy = g.K
    pairs = g.pairs
    g.destroy_node()
    rclpy.shutdown()

    import cv2
    from ament_index_python.packages import get_package_share_directory
    from sar_mission.depth_scan import FloorEndCheck, FloorPlane, blind_fraction, depth_to_scan, load_floor, scan_columns
    from sar_mission.floor_colour import colour_floor_ranges, floor_mask, nose_on_floor
    print(f'{len(pairs)} frame pairs; cv2 threads {cv2.getNumThreads()}, CPUs {os.cpu_count()}')
    br = CvBridge()
    floor = load_floor('~/sar_reports/floor_calib.json', 0.147) or FloorPlane.level(0.147)
    fe = FloorEndCheck(3.0, 0.04, 0.02, 3, 0.8, 1, min_range=0.3)
    T = {k: [] for k in ('depth: cv_bridge', 'depth: depth_to_scan', 'depth: floor end', 'depth: rgb cv_bridge',
                         'depth: floor_mask', 'depth: colour_floor_ranges', 'depth: blind + median', 'depth: TOTAL')}
    scans = []
    for dm, rm in pairs:
        t0 = time.perf_counter()
        depth, dt = timed(br.imgmsg_to_cv2, dm, desired_encoding='32FC1'); T['depth: cv_bridge'].append(dt)
        (ranges, _), dt = timed(depth_to_scan, depth, fx, fy, cx, cy, 0.147, 0.06, 1.0, min_points=3, floor=floor,
                                min_range=0.3, min_height_slope=0.02); T['depth: depth_to_scan'].append(dt)
        _, dt = timed(fe.ranges, depth, fx, fy, cx, cy, floor); T['depth: floor end'].append(dt)
        bgr, dt = timed(br.imgmsg_to_cv2, rm, desired_encoding='bgr8'); T['depth: rgb cv_bridge'].append(dt)
        mask, dt = timed(floor_mask, bgr, 50, 60); T['depth: floor_mask'].append(dt)
        if nose_on_floor(mask):
            _, dt = timed(colour_floor_ranges, mask, mask.shape[0] / depth.shape[0], scan_columns(depth.shape[1]),
                          fx, fy, cx, cy, floor, 3.5, min_rows=3)
            T['depth: colour_floor_ranges'].append(dt)
        t1 = time.perf_counter()
        blind_fraction(depth, 0.3)
        scans = (scans + [ranges])[-3:]
        np.median(np.stack(scans), axis=0)
        T['depth: blind + median'].append(time.perf_counter() - t1)
        T['depth: TOTAL'].append(time.perf_counter() - t0)
    print(f'depth {depth.shape}, rgb {bgr.shape}')
    for k, v in T.items():
        if v:
            stats(k, v)

    if not os.path.exists(ENGINE):
        print(f'no engine at {ENGINE}: poster stages skipped')
        return
    from sar_mission.detectors import make_detector
    from sar_mission.exit_star import detect_stars
    from sar_mission.perception_worker import find_posters, make_designs
    from sar_mission.yolo_trt import decode, letterbox
    kw = dict(targets_dir=os.path.join(get_package_share_directory('sar_mission'), 'targets'), yolo_model=ENGINE,
              yolo_conf=0.5, yolo_imgsz=960)
    det = make_detector('yolo', **kw)
    designs = make_designs('yolo', kw)
    be = det.backend
    imgs = [br.imgmsg_to_cv2(rm, desired_encoding='bgr8') for _, rm in pairs]
    for im in imgs[:3]:
        be(letterbox(im, be.size)[0])                        # warm up
    P = {k: [] for k in ('posters: letterbox', 'posters: TRT (H2D+run+D2H)', 'posters: decode',
                         'posters: full-frame stars', 'posters: find_posters TOTAL', 'posters: pickle frame')}
    nd = 0
    for im in imgs:
        (blob, r, pad), dt = timed(letterbox, im, be.size); P['posters: letterbox'].append(dt)
        out, dt = timed(be, blob); P['posters: TRT (H2D+run+D2H)'].append(dt)
        _, dt = timed(decode, out, 0.5, r, pad, (im.shape[1], im.shape[0])); P['posters: decode'].append(dt)
        _, dt = timed(detect_stars, im); P['posters: full-frame stars'].append(dt)
        (m, _, _), dt = timed(find_posters, det, im, True, designs); P['posters: find_posters TOTAL'].append(dt)
        nd += len(m)
        _, dt = timed(pickle.dumps, im, protocol=pickle.HIGHEST_PROTOCOL); P['posters: pickle frame'].append(dt)
    print(f'engine input {be.size}, {nd} detections over {len(imgs)} frames')
    for k, v in P.items():
        stats(k, v)


if __name__ == '__main__':
    main()
