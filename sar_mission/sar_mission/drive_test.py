"""Drive test for tuning the heading PID (sar_mission) and the speed PID (car_control).

Needs only ZED odometry and car_control - no map, route, depth or perception. NO obstacle avoidance:
give it a clear floor and keep the joystick in hand (button 1 = manual override in car_control).

Modes (-p mode:=...):
  heading_step  drive at `speed`, hold start yaw + `step_deg`  -> overshoot, settling time, steady error
  straight      hold the start heading for `distance` m        -> cross-track RMS / max, heading error
  speed_step    straight at `speed` for `distance` m           -> rise time, overshoot, steady speed

Example:
  ros2 run sar_mission drive_test --ros-args -p mode:=heading_step -p step_deg:=30.0 -p heading_kp:=0.5
Gains can also be changed while it runs: ros2 param set /drive_test heading_kd 0.1
Each run writes a CSV to `log_dir` and prints a one-line summary.
"""

import csv
import math
import os
import time
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32MultiArray

from sar_mission.arena import wrap_angle
from sar_mission.avoidance import HeadingPID, SteeringFilter, heading_clearance
from sar_mission.depth_scan import FloorCalibrator, blind_fraction, depth_to_scan
from sar_mission.tuning import heading_step_metrics, speed_step_metrics, straight_metrics

MODES = ('heading_step', 'straight', 'speed_step')


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class DriveTest(Node):
    def __init__(self):
        super().__init__('drive_test')
        P = self._param
        self.mode = P('mode', 'heading_step')
        if self.mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}')
        self.speed = P('speed', 0.5)
        self.step = math.radians(P('step_deg', 30.0)) if self.mode == 'heading_step' else 0.0
        self.distance = P('distance', 5.0)
        self.duration = P('duration', 15.0)          # hard time limit of a run (s)
        self.rate = P('rate', 10.0)                  # Hz, same as the mission control loop
        self.log_dir = os.path.expanduser(P('log_dir', '~/sar_reports'))
        max_steer = P('max_steer', 0.2)
        self.pid = HeadingPID(kp=P('heading_kp', 0.5), ki=P('heading_ki', 0.0), kd=P('heading_kd', 0.0),
                              max_out=max_steer, i_limit=P('heading_i_limit', 0.5),
                              d_alpha=P('heading_d_alpha', 0.5), i_zone=P('heading_i_zone', 0.15))
        # same post-filter as the mission (set steer_alpha 1, deadband 0, hold 0 to test the bare PID)
        self.filter = SteeringFilter(P('steer_alpha', 0.4), P('steer_deadband', 0.04), P('steer_hold_time', 0.5))
        self.add_on_set_parameters_callback(self.on_set_params)

        self.pose = None          # (t, x, y, yaw)
        self.start = None         # (t, x, y, yaw)
        self.prev = None          # previous pose sample, for speed
        self.speed_meas = 0.0
        self.rows = []
        self.done = False
        self.create_subscription(Odometry, P('odom_topic', '/zed/zed_node/odom'), self.on_odom,
                                 qos_profile_sensor_data)
        self.cmd_pub = self.create_publisher(Twist, P('cmd_vel_topic', '/cmd_vel'), 10)
        self.debug_pub = self.create_publisher(Float32MultiArray, '/sar/steer_debug', 10)
        # safety stop: depth camera corridor check straight ahead (drive_test has no avoidance)
        self.safety = P('safety_stop', True)
        self.stop_dist = P('stop_dist', 0.7)                # stop if anything is closer than this ahead (m)
        self.half_width = P('car_half_width', 0.30)
        self.cam_height = P('camera_height', 0.18)
        # same floor handling as the mission: plane fitted on the first frames (car still), ignore depth
        # closer than the ZED2's minimum, and an obstacle must be in 2 of the last 3 frames (median)
        self.floor_cal = FloorCalibrator(self.cam_height, P('floor_calib_frames', 10), P('floor_calib_timeout', 10.0))
        self.depth_min_range = P('depth_min_range', 0.3)
        self.obst_min_h = P('obstacle_min_height', 0.10)
        self.blind_max = P('depth_blind_fraction', 0.5)     # clear scenes: 0-4 % invalid     # floor reads up to ~7 cm high near the camera
        self.clear_hist = deque(maxlen=max(1, P('scan_median_frames', 3)))
        self.K = None
        self.clearance = None                               # (metres free ahead, monotonic time)
        self.stop_reason = ''
        if self.safety:
            self.bridge = CvBridge()
            self.create_subscription(CameraInfo, P('depth_info_topic', '/zed/zed_node/depth/camera_info'),
                                     self.on_info, qos_profile_sensor_data)
            self.create_subscription(Image, P('depth_topic', '/zed/zed_node/depth/depth_registered'),
                                     self.on_depth, qos_profile_sensor_data)
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(f'drive_test {self.mode}: speed {self.speed}, step {math.degrees(self.step):.0f} deg, '
                               f'distance {self.distance} m, kp/ki/kd {self.pid.kp}/{self.pid.ki}/{self.pid.kd}. '
                               'Waiting for odometry...')

    def _param(self, name, default):
        self.declare_parameter(name, default)
        return self.get_parameter(name).value

    def on_set_params(self, params):
        names = {'heading_kp': 'kp', 'heading_ki': 'ki', 'heading_kd': 'kd',
                 'heading_i_limit': 'i_limit', 'heading_d_alpha': 'd_alpha', 'heading_i_zone': 'i_zone'}
        for prm in params:
            if prm.name in names:
                setattr(self.pid, names[prm.name], float(prm.value))
                self.get_logger().info(f'{prm.name} = {float(prm.value)}')
        return SetParametersResult(successful=True)

    def on_odom(self, msg: Odometry):
        p = msg.pose.pose
        now = time.monotonic()
        pose = (now, p.position.x, p.position.y, yaw_from_quat(p.orientation))
        if self.prev is not None and now - self.prev[0] >= 0.05:
            dt = now - self.prev[0]
            dx, dy = pose[1] - self.prev[1], pose[2] - self.prev[2]
            v = (dx * math.cos(pose[3]) + dy * math.sin(pose[3])) / dt     # forward component
            self.speed_meas = 0.5 * v + 0.5 * self.speed_meas
            self.prev = pose
        elif self.prev is None:
            self.prev = pose
        self.pose = pose

    def on_info(self, msg: CameraInfo):
        self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_depth(self, msg: Image):
        if self.K is None:
            return
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
        if not self.floor_cal.add(depth, *self.K, time.monotonic()):
            return                                          # no clearance yet -> 'Not starting' until fitted
        if not self.clear_hist and self.floor_cal.plane is not None:
            f = self.floor_cal.plane
            self.get_logger().info(f'Floor: camera {f.height:.3f} m up, pitch {f.pitch_down_deg:+.1f} deg, '
                                   f'roll {f.roll_deg:+.1f} deg' + (' (FALLBACK level)' if self.floor_cal.fell_back else ''))
        ranges, angles = depth_to_scan(depth, *self.K, self.cam_height, self.obst_min_h, min_points=3,
                                       floor=self.floor_cal.plane,
                                       min_range=self.depth_min_range)
        clear = heading_clearance(ranges, angles, 0.0, self.half_width)
        if blind_fraction(depth, self.depth_min_range) >= self.blind_max:
            clear = 0.0                                     # view blocked closer than the ZED can measure
        self.clear_hist.append(clear)
        self.clearance = (float(np.median(self.clear_hist)), time.monotonic())

    def safety_check(self) -> str:
        """'' if it is safe to drive, else the reason to stop."""
        if not self.safety:
            return ''
        if self.clearance is None or time.monotonic() - self.clearance[1] > 0.5:
            return 'no depth'
        if self.clearance[0] < self.stop_dist:
            return f'OBSTACLE {self.clearance[0]:.2f} m ahead'
        return ''

    def tick(self):
        if self.done:
            return self.send(0.0, 0.0)
        if self.pose is None or time.monotonic() - self.pose[0] > 0.5:
            if self.start is not None:
                self.get_logger().warn('Odometry stale - stopping', throttle_duration_sec=1.0)
            return self.send(0.0, 0.0)
        if self.start is None:
            self.start = self.pose
        t0, x0, y0, yaw0 = self.start
        now, x, y, yaw = self.pose
        t = time.monotonic() - t0
        dx, dy = x - x0, y - y0
        along = dx * math.cos(yaw0) + dy * math.sin(yaw0)
        cross = -dx * math.sin(yaw0) + dy * math.cos(yaw0)          # left of the start line = +
        err = wrap_angle(yaw0 + self.step - yaw)

        if t > self.duration or (self.mode != 'heading_step' and along >= self.distance):
            return self.finish()
        unsafe = self.safety_check()
        if unsafe:
            if not self.rows:
                self.get_logger().warn(f'Not starting: {unsafe}', throttle_duration_sec=1.0)
                self.start = None
                return self.send(0.0, 0.0)
            self.stop_reason = unsafe
            self.get_logger().warn(f'SAFETY STOP: {unsafe}')
            return self.finish()
        if not self.rows:
            self.get_logger().info('Path clear - driving')
        raw = self.pid(err, time.monotonic())
        steer = self.filter(raw, time.monotonic())
        p, i, d = self.pid.terms
        self.debug_pub.publish(Float32MultiArray(data=[float(err), p, i, d, float(steer)]))
        clear = self.clearance[0] if self.clearance else float('nan')
        self.rows.append((round(t, 3), err, cross, along, self.speed_meas, p, i, d, steer, round(clear, 2)))
        self.send(self.speed, steer)

    def finish(self):
        self.done = True
        self.send(0.0, 0.0)
        if self.mode == 'heading_step':
            m = heading_step_metrics([(r[0], r[1]) for r in self.rows], self.step)
        elif self.mode == 'straight':
            m = straight_metrics([(r[0], r[1], r[2]) for r in self.rows])
        else:
            m = speed_step_metrics([(r[0], r[4]) for r in self.rows], self.speed)
        gains = f'kp={self.pid.kp} ki={self.pid.ki} kd={self.pid.kd}'
        summary = ', '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in m.items())
        if self.stop_reason:
            summary += f', stopped_early={self.stop_reason!r}'
        self.get_logger().info(f'RESULT {self.mode} [{gains}] {summary}')
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            path = os.path.join(self.log_dir, f'drive_test_{self.mode}_{time.strftime("%Y%m%d_%H%M%S")}.csv')
            with open(path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow([f'# {self.mode} {gains} speed={self.speed} {summary}'])
                w.writerow(['t', 'heading_err', 'cross', 'along', 'speed', 'p', 'i', 'd', 'steer', 'clearance'])
                w.writerows(self.rows)
            self.get_logger().info(f'Log: {path}  (Ctrl-C to exit)')
        except OSError as e:
            self.get_logger().error(f'could not write log: {e}')

    def send(self, v, steer):
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(v), float(steer)
        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = DriveTest()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(3):
            node.send(0.0, 0.0)
            time.sleep(0.05)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
