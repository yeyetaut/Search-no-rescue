"""loc_watch.py: print where RTAB-Map localises the car (8 Dec 2026 localisation test). Run on the car.

Listens to /rtabmap/localization_pose (published on each successful localisation, light on the CPU unlike a full TF
listener) and prints the map pose, the arena position under the laps 1-2 fit of the 8 Dec map (overlay_drawing.py:
origin = yellow zone centre facing up the right wall, s 0.989, theta +3.6 deg) and the nearest zone, both as the map
itself recorded the zones (where the car stood in the map) and in the arena.
"""
import math
import time

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.node import Node

FIT = (2.81, -4.325, 0.989, math.radians(3.6))          # map -> arena, 8 Dec map (laps 1-2)
ZONES_ARENA = {'yellow': (2.81, -4.325), 'blue': (2.81, 4.33), 'red': (-2.81, -4.325), 'green': (-2.81, 4.33)}
ZONES_MAP = {'yellow': (0.0, 0.0), 'blue': (8.39, 0.13), 'green': (8.13, 6.55), 'red': (0.0, 5.62)}  # as recorded
                                                                                                    # (red: nominal)


def to_arena(mx, my):
    tx, ty, s, th = FIT
    u, v = -my, mx
    return tx + s * (math.cos(th) * u - math.sin(th) * v), ty + s * (math.sin(th) * u + math.cos(th) * v)


def nearest(zones, x, y):
    z = min(zones, key=lambda k: math.hypot(zones[k][0] - x, zones[k][1] - y))
    return z, math.hypot(zones[z][0] - x, zones[z][1] - y)


class LocWatch(Node):
    def __init__(self):
        super().__init__('loc_watch')
        self.n, self.t0 = 0, time.time()
        self.create_subscription(PoseWithCovarianceStamped, '/rtabmap/localization_pose', self.cb, 10)
        self.create_timer(10.0, self.tick)

    def cb(self, m):
        self.n += 1
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        ax, ay = to_arena(p.x, p.y)
        zm, dm = nearest(ZONES_MAP, p.x, p.y)
        za, da = nearest(ZONES_ARENA, ax, ay)
        sd = math.sqrt(max(m.pose.covariance[0], 0.0))
        self.get_logger().info(f'LOCALISED #{self.n}: map ({p.x:+.2f}, {p.y:+.2f}) yaw {yaw:+.0f} deg (sd {sd:.2f} m) | '
                               f'arena ({ax:+.2f}, {ay:+.2f}) | nearest zone: map {zm} {dm:.2f} m, arena {za} {da:.2f} m')

    def tick(self):
        if self.n == 0:
            self.get_logger().info(f'no localisation yet ({time.time() - self.t0:.0f} s)')


def main():
    rclpy.init()
    rclpy.spin(LocWatch())


if __name__ == '__main__':
    main()
