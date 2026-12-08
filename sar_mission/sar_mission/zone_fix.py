"""zone_fix: the coloured zone mats as landmarks for AMCL (8 Dec 2026). See zone_landmarks.py for the method.

Every `period` s it looks for whole zone mats in the ZED colour image. For each one seen within `max_range` it
works out where the car must be (mat centre - what the camera sees, heading from the mat edges near AMCL's
heading) and compares that with /amcl_pose:
  mode 'log'   (default): only logs. Use it to check detections and to measure the real mat positions: each line
                gives the "implied zone centre" from AMCL's pose (good while AMCL is confident).
  mode 'reset': also publishes /initialpose (AMCL's reset) when AMCL is unsure (sd > max_sd) or disagrees with
                the fix by more than max_disagree, at most every reset_interval s.
Never publishes /cmd_vel.

  ros2 run sar_mission zone_fix --ros-args -p mode:=log
Parameters: zone_centres (flat [x, y] per colour in `colours` order, arena frame), floor_file, camera_height.
"""

import math
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from sar_mission.depth_scan import FloorPlane, load_floor
from sar_mission.zone_landmarks import (DEFAULT_ZONE_CENTRES, car_pose_from_sighting, detect_zones,
                                        implied_zone_centre, should_reset)


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class ZoneFix(Node):
    def __init__(self):
        super().__init__('zone_fix')
        P = lambda n, d: self.declare_parameter(n, d).value  # noqa: E731
        self.mode = P('mode', 'log')
        self.colours = list(P('colours', ['green', 'blue', 'red', 'yellow']))
        flat = list(P('zone_centres', [c for col in self.colours for c in DEFAULT_ZONE_CENTRES[col]]))
        self.zones = {col: (flat[2 * i], flat[2 * i + 1]) for i, col in enumerate(self.colours)}
        self.period = P('period', 0.5)
        self.max_range = P('max_range', 3.0)
        self.max_sd = P('max_sd', 0.6)
        self.max_disagree = P('max_disagree', 0.5)
        self.reset_interval = P('reset_interval', 3.0)
        self.fix_sd = P('fix_sd', 0.15)                       # m, the reset's position spread
        cam_h = P('camera_height', 0.15)
        self.floor = load_floor(P('floor_file', '~/sar_reports/floor_calib.json'), cam_h) or FloorPlane.level(cam_h)
        self.bridge = CvBridge()
        self.K, self.amcl, self.last_run, self.last_reset = None, None, 0.0, 0.0
        self.frames, self.seen = 0, {}
        self.create_timer(10.0, self.status)
        self.pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.create_subscription(CameraInfo, P('info_topic', '/zed/zed_node/rgb/camera_info'), self.on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, P('rgb_topic', '/zed/zed_node/rgb/image_rect_color'), self.on_rgb,
                                 qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.on_amcl,
                                 QoSProfile(depth=5, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                            reliability=ReliabilityPolicy.RELIABLE))
        self.get_logger().info(f'zone_fix mode {self.mode}; zones {self.zones}; floor {self.floor.height:.3f} m up, '
                               f'pitch {self.floor.pitch_down_deg:+.1f} deg')

    def on_info(self, m):
        self.K = list(m.k)

    def on_amcl(self, m):
        p, c = m.pose.pose, m.pose.covariance
        self.amcl = (p.position.x, p.position.y, yaw_of(p.orientation), math.sqrt(max(c[0], c[7], 0.0)),
                     math.sqrt(max(c[35], 0.0)))

    def on_rgb(self, m):
        now = time.monotonic()
        if self.K is None or now - self.last_run < self.period:
            return
        self.last_run = now
        bgr = self.bridge.imgmsg_to_cv2(m, desired_encoding='bgr8')
        self.frames += 1
        for s in detect_zones(bgr, self.K, self.floor, colours=self.colours, max_range=self.max_range + 0.5):
            self.on_sighting(s, now)

    def status(self):
        self.get_logger().info(f'{self.frames} frames checked in 10 s (camera_info {"ok" if self.K else "MISSING"}, '
                               f'AMCL {"ok" if self.amcl else "none"}); mats seen: {self.seen or "none"}')
        self.frames, self.seen = 0, {}

    def on_sighting(self, s, now):   # (not "handle": that is rclpy Node's own attribute)
        self.seen[s.colour] = self.seen.get(s.colour, 0) + 1
        log = self.get_logger()
        seen = (f'ZONE {s.colour}: {s.fwd:+.2f} fwd {s.left:+.2f} left ({s.range:.2f} m), {s.area_m2:.2f} m2, '
                f'fill {s.fill:.2f}, {"whole" if s.complete else "cut off"}')
        if self.amcl is None:
            log.info(seen + ' | no AMCL pose yet')
            return
        ax, ay, ayaw, asd, ayaw_sd = self.amcl
        x, y, yaw, from_edges = car_pose_from_sighting(s, self.zones[s.colour], ayaw)
        zx, zy = implied_zone_centre(s, (ax, ay), ayaw)
        go, why = should_reset((ax, ay), asd, (x, y), s, self.max_sd, self.max_disagree, self.max_range)
        log.info(f'{seen} | fix ({x:+.2f}, {y:+.2f}) yaw {math.degrees(yaw):+.0f}{" (edges)" if from_edges else ""} | '
                 f'AMCL ({ax:+.2f}, {ay:+.2f}) yaw {math.degrees(ayaw):+.0f} sd {asd:.2f} | implied {s.colour} centre '
                 f'({zx:+.2f}, {zy:+.2f}) | {"RESET: " if go else ""}{why}')
        if go and self.mode == 'reset' and now - self.last_reset >= self.reset_interval:
            self.last_reset = now
            self.publish_reset(x, y, yaw, math.radians(8) if from_edges else max(ayaw_sd, math.radians(10)))
            log.warn(f'AMCL reset from the {s.colour} mat: ({x:+.2f}, {y:+.2f}) yaw {math.degrees(yaw):+.0f}')

    def publish_reset(self, x, y, yaw, yaw_sd):
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = float(x), float(y)
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        cov = np.zeros(36)
        cov[0] = cov[7] = self.fix_sd ** 2
        cov[35] = yaw_sd ** 2
        m.pose.covariance = cov.tolist()
        self.pub.publish(m)


def main():
    rclpy.init()
    rclpy.spin(ZoneFix())


if __name__ == '__main__':
    main()
