"""Tell RTAB-Map the car is parked on a corner zone, so the map is pinned to the court.  ros2 run sar_mission ref_point blue

Why (8 Dec 2026): ZED odometry drifts (heading slips, ~7 % distance error), and loop closures only fix how the map
agrees with itself, not with the court. The four corner zones are at known places, so each visit is an absolute
position fix: a pose prior in RTAB-Map's graph (needs Optimizer/PriorsIgnored false: live_slam.launch.py
priors:=true). Position only: the heading at each zone is left free (the car stops however the turn leaves it).

How: park with the CAMERA (front of the car) over the middle of the zone and run this. It sends the zone's position
on /rtabmap/global_pose twice a second for `--seconds`. RTAB-Map attaches the latest one to the next map node it
adds, and it adds nodes only when the car moves (>= 5 cm), so after ~3 s creep forward 10 cm, then stop.

Coordinates: RTAB-Map's map frame is where the camera started (x ahead, y left). The zones come from the court as
measured (6.38 x 9.72 m, zone centres +-2.81, +-4.325 in the arena frame: centre origin, +x towards the
blue/yellow side, +y towards the front wall; config/mission.yaml on feature/png-map-amcl).
"""

import argparse
import math
import time
from typing import Dict, Tuple

ZONES: Dict[str, Tuple[float, float]] = {
    'green': (-2.81, 4.325), 'blue': (2.81, 4.325), 'red': (-2.81, -4.325), 'yellow': (2.81, -4.325)}


def zone_in_map(zone: str, start_zone: str = 'yellow', start_yaw_deg: float = 90.0) -> Tuple[float, float]:
    """Where `zone`'s centre is in RTAB-Map's map frame, for a start with the camera over `start_zone`'s centre
    facing start_yaw_deg (arena frame; 90 = towards the front wall)."""
    zx, zy = ZONES[zone]
    sx, sy = ZONES[start_zone]
    dx, dy = zx - sx, zy - sy
    a = math.radians(start_yaw_deg)
    return math.cos(a) * dx + math.sin(a) * dy, -math.sin(a) * dx + math.cos(a) * dy


def prior_covariance(pos_std: float, free_var: float = 1e4, y_std: float = None):
    """Row-major 6x6: x known to pos_std, y to y_std (default pos_std); z, roll, pitch, yaw left free."""
    d = [pos_std ** 2, (pos_std if y_std is None else y_std) ** 2] + [free_var] * 4
    return [d[i] if i == j else 0.0 for i in range(6) for j in range(6)]


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('zone', choices=sorted(ZONES))
    a.add_argument('--start-zone', default='yellow', choices=sorted(ZONES))
    a.add_argument('--start-yaw-deg', type=float, default=90.0)
    a.add_argument('--pos-std', type=float, default=0.15, help='how well the camera is over the zone centre (m)')
    a.add_argument('--y-std', type=float, default=None, help='sideways std (m), if different from --pos-std')
    a.add_argument('--x', type=float, default=None, help='override: position in the map frame (m), e.g. when the '
                   'camera is not over the zone centre (8 Dec: blue, camera 1.0 m from the front wall -> 8.2)')
    a.add_argument('--y', type=float, default=None)
    a.add_argument('--seconds', type=float, default=10.0)
    a.add_argument('--topic', default='/rtabmap/global_pose')
    args = a.parse_args(argv)
    x, y = zone_in_map(args.zone, args.start_zone, args.start_yaw_deg)
    x = x if args.x is None else args.x
    y = y if args.y is None else args.y

    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    rclpy.init()
    node = rclpy.create_node('ref_point')
    pub = node.create_publisher(PoseWithCovarianceStamped, args.topic, 10)
    print(f'{args.zone}: ({x:.2f}, {y:.2f}) m in the map frame, +-{args.pos_std} m (sideways +-{args.y_std or args.pos_std}). Sending for {args.seconds:.0f} s: '
          f'after ~3 s creep forward ~10 cm and stop.', flush=True)
    t_end = time.time() + args.seconds
    n = 0
    while time.time() < t_end:
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.header.stamp = node.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        m.pose.pose.orientation.w = 1.0
        m.pose.covariance = prior_covariance(args.pos_std, y_std=args.y_std)
        pub.publish(m)
        n += 1
        rclpy.spin_once(node, timeout_sec=0.5)
    print(f'sent {n}. Done: drive on.', flush=True)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
