#!/usr/bin/env python3
"""CPU cost of just RECEIVING each ZED topic in rclpy (Foxy), one topic at a time (9 Dec 2026).

The mission node's single ROS thread decodes every message before its callback runs. This measures messages per
second and the process CPU per message with an empty callback, for each topic the mission subscribes to.
  python3 bench_topics.py [seconds per topic] [--raw]   (--raw: serialized bytes, no decoding)
Static: needs only the ZED running.
"""
import os
import sys
import threading
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, Imu

SECS = float(next((a for a in sys.argv[1:] if not a.startswith('-')), 8.0))
TOPICS = [('/zed/zed_node/imu/data', Imu, QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)),
          ('/zed/zed_node/odom', Odometry, qos_profile_sensor_data),
          ('/zed/zed_node/depth/depth_registered', Image, qos_profile_sensor_data),
          ('/zed/zed_node/rgb/image_rect_color', Image, qos_profile_sensor_data)]


def thread_cpu():
    """(CPU s of this Python main thread, CPU s of all other threads: DDS receive etc.) from /proc."""
    tck = os.sysconf('SC_CLK_TCK')
    main_tid, main, other = threading.get_native_id(), 0.0, 0.0
    for tid in os.listdir('/proc/self/task'):
        try:
            f = open(f'/proc/self/task/{tid}/stat').read().rsplit(')', 1)[1].split()
        except OSError:
            continue
        cpu = (int(f[11]) + int(f[12])) / tck
        if int(tid) == main_tid:
            main += cpu
        else:
            other += cpu
    return main, other


def measure(node, topic, typ, qos, raw=False):
    n = [0]
    sub = None if typ is None else \
        node.create_subscription(typ, topic, lambda m: n.__setitem__(0, n[0] + 1), qos, raw=raw)
    t_end = time.monotonic() + 2.0                       # let discovery settle
    while time.monotonic() < t_end:
        rclpy.spin_once(node, timeout_sec=0.05)
    n[0] = 0
    (m0, o0), w0 = thread_cpu(), time.monotonic()
    while time.monotonic() - w0 < SECS:
        rclpy.spin_once(node, timeout_sec=0.05)
    (m1, o1), wall = thread_cpu(), time.monotonic() - w0
    if sub is not None:
        node.destroy_subscription(sub)
    rate = n[0] / wall
    main, other = m1 - m0, o1 - o0
    per = 1000 * main / n[0] if n[0] else float('nan')
    print(f'{topic + (" RAW" if raw else ""):46s} {rate:6.1f} msg/s   main thread {100 * main / wall:5.1f} % '
          f'({per:5.2f} ms/msg)   other threads {100 * other / wall:5.1f} %')


def main():
    rclpy.init()
    node = rclpy.create_node('bench_topics')
    raw = '--raw' in sys.argv
    measure(node, '(no subscription: idle spin)', None, None)
    for t in TOPICS:
        measure(node, *t, raw=raw)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
