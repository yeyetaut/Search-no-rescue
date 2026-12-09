#!/usr/bin/env python3
"""Drive calibration on the car (9 Dec 2026): reverse (or drive forward) the way mission_node does - cmd_vel
-speed with wheel * max_steer * steer_frac at 10 Hz - until the ZED odometry says `dist` m, stop, and report.

usage (on the car, ROS sourced): python3 reverse_cal.py dist [speed 0.3] [steer_frac 0.6] [wheel +1 left/-1 right/0]
       [pre_fwd_s 0] [rev|fwd] [coast_t 0]
  pre_fwd_s > 0: drive forward at 0.6 for that long first, stop 0.5 s, then reverse (ESC brake -> reverse).
  coast_t > 0: stop early when moved + speed * coast_t >= dist (tried 0.9: the ZED speed is too noisy, don't).
Reports: delay until the car moves, distance at the stop command, final distance after it coasts, heading change,
mean speed, turn radius. NO obstacle checks: clear floor, controller in hand (O = take over).

9 Dec results (tape; the ZED tracks well only with something textured 1-3 m in front of the camera):
  reverse asked 0.5 m -> 0.80 m, asked 0.7 m -> 1.00 m (coast ~0.27 m) => mission reverse_coast 0.20:
  a 0.7 m reverse = 0.70 m (left, ~24 deg) / just under 0.70 m (right, ~31 deg). Forward at 0.5: 0.5 -> 0.72 m.
  Bare view: the ZED under-reads and car_control's speed PID (on ZED odometry) surges: forward 0.5 m went 1.3 m.
"""
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

MAX_STEER = 0.3


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Cal(Node):
    def __init__(self, dist, speed, frac, wheel, pre_fwd, sign=-1, coast_t=0.0):
        super().__init__('reverse_cal')
        self.sign = sign            # -1 reverse, +1 forward (same steering = retrace the arc)
        self.coast_t = coast_t      # s: stop when moved + speed * coast_t >= dist (0 = plain)
        self.hist = []
        self.dist, self.speed, self.frac, self.wheel, self.pre_fwd = dist, speed, frac, wheel, pre_fwd
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Odometry, '/zed/zed_node/odom', self.on_odom, qos_profile_sensor_data)
        self.pose = None
        self.phase, self.t_phase = 'wait_odom', time.monotonic()
        self.start = self.t_move = self.at_stop = None
        self.create_timer(0.1, self.tick)

    def on_odom(self, m):
        p = m.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_of(p.orientation), time.monotonic())

    def send(self, v, w):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.pub.publish(t)

    def go(self, phase):
        self.phase, self.t_phase = phase, time.monotonic()
        print(f'{time.strftime("%H:%M:%S")} {phase}', flush=True)

    def moved(self):
        return math.hypot(self.pose[0] - self.start[0], self.pose[1] - self.start[1])

    def tick(self):
        now = time.monotonic()
        el = now - self.t_phase
        if self.phase == 'wait_odom':
            if self.pose is not None and now - self.pose[3] < 0.5:
                self.go("pre_forward" if self.pre_fwd > 0 else "drive")
                if self.phase == "drive":
                    self.start = self.pose
            return
        if self.phase == 'pre_forward':
            if el < self.pre_fwd:
                return self.send(0.6, 0.0)
            self.go('pause')
            return self.send(0.0, 0.0)
        if self.phase == 'pause':
            self.send(0.0, 0.0)
            if el > 0.5:
                self.start = self.pose
                self.go("drive")
            return
        if self.phase == "drive":
            d = self.moved()
            self.hist = [(t, x) for t, x in self.hist if now - t < 0.4] + [(now, d)]
            v_now = (self.hist[-1][1] - self.hist[0][1]) / max(0.05, self.hist[-1][0] - self.hist[0][0])
            if self.t_move is None and d > 0.03:
                self.t_move = el
                print(f'  moving {"backwards" if self.sign < 0 else "forwards"} after {el:.2f} s', flush=True)
            if d + max(0.0, v_now) * self.coast_t >= self.dist or el > 3.0 + 3 * self.dist / max(0.1, self.speed):
                self.at_stop = (d, el, self.pose)
                print(f'  stop sent at {d:.2f} m, speed {v_now:.2f} m/s (predicted coast {v_now * self.coast_t:.2f} m)', flush=True)
                self.go('stopping' if el <= 3.0 + 3 * self.dist / max(0.1, self.speed) else 'stopping (TIMED OUT)')
                return self.send(0.0, 0.0)
            return self.send(self.sign * self.speed, self.wheel * MAX_STEER * self.frac)
        if self.phase.startswith('stopping'):
            self.send(0.0, 0.0)
            if el > 2.0:
                self.report()
                self.phase = 'done'
                raise SystemExit

    def report(self):
        d_stop, t_rev, p_stop = self.at_stop
        d_end = self.moved()
        dyaw = math.degrees(math.atan2(math.sin(self.pose[2] - self.start[2]), math.cos(self.pose[2] - self.start[2])))
        t_mv = self.t_move if self.t_move is not None else float('nan')
        v = d_stop / max(0.1, t_rev - (self.t_move or 0))
        rad = d_end / abs(math.radians(dyaw)) if abs(dyaw) > 3 else float('inf')
        print(f'RESULT {"REVERSE" if self.sign < 0 else "FORWARD"} asked {self.dist:.2f} m | speed {self.speed} frac {self.frac} wheel {self.wheel:+d} '
              f'pre_fwd {self.pre_fwd}s | start delay {t_mv:.2f} s | at stop cmd {d_stop:.2f} m | '
              f'after coasting {d_end:.2f} m (+{d_end - d_stop:.2f}) | heading {dyaw:+.0f} deg | '
              f'mean speed {v:.2f} m/s | turn radius {rad:.2f} m', flush=True)


def main():
    a = sys.argv[1:]
    dist = float(a[0])
    speed = float(a[1]) if len(a) > 1 else 0.3
    frac = float(a[2]) if len(a) > 2 else 0.6
    wheel = int(a[3]) if len(a) > 3 else 1
    pre = float(a[4]) if len(a) > 4 else 0.0
    sign = 1 if len(a) > 5 and a[5] == 'fwd' else -1
    coast_t = float(a[6]) if len(a) > 6 else 0.0
    rclpy.init()
    n = Cal(dist, speed, frac, wheel, pre, sign, coast_t)
    try:
        rclpy.spin(n)
    except SystemExit:
        pass
    finally:
        for _ in range(5):
            n.send(0.0, 0.0)
            time.sleep(0.05)
        n.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
