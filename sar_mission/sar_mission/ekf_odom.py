"""The pose EKF (ZED odometry + ZED gyro) as an odometry source for RTAB-Map.  ros2 run sar_mission ekf_odom

Why (8 Dec 2026 remap): the map drifted ~3 m after one 230 deg/s turn (the ZED's heading slipped), and later the
ZED's tracking failed outright (jumps of 1-6 m). RTAB-Map took the ZED odometry as it came. This node runs the
same filter as the mission (pose_ekf.PoseFusion) and publishes its pose instead:
  - heading from the gyro: a ZED heading slip in a fast turn doesn't turn the map;
  - ZED steps are velocity measurements behind a Mahalanobis gate: a tracking jump is rejected, the filter coasts.
What it can't do: bridge a long ZED failure. There are no wheel encoders, so position comes from the ZED alone;
after `lost_after` s of rejected ZED steps the covariance it publishes goes up to lost_linear_std / lost_angular_std,
so RTAB-Map knows that stretch of odometry is unreliable.

Output, /ekf/odom (nav_msgs/Odometry), one per ZED odometry message with the same stamp and frames (odom ->
zed_camera_link), so RTAB-Map's image sync is unchanged:
  x, y, yaw   from the filter;
  z, roll, pitch   from the ZED (the camera is tilted ~6.5 deg: RTAB-Map uses it to level the depth for the grid);
  twist       from the ZED, unchanged;
  covariance  per-node std linear_std / angular_std (as odom_cov does for the raw ZED), higher when lost.
No TF is published (the ZED keeps publishing odom -> zed_camera_link). RTAB-Map reads the odometry from this topic
(odom_frame_id is empty in the zed rtabmap launch), so its map -> odom then corrects the filter's pose, and TF
map -> camera (only the live view uses it while mapping) is off by however far the ZED and the filter disagree.

zed_scale multiplies the ZED's distances before they reach the filter (8 Dec tape test: the ZED read ~7 % long on
1.6 m, so 0.93; not certain, default 1.0).
"""

import math
from typing import List, Sequence, Tuple

from sar_mission.odom_cov import realistic_covariance


def rpy_of(q) -> Tuple[float, float, float]:
    """Roll, pitch, yaw (ZYX) of a quaternion with fields x, y, z, w."""
    roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return roll, pitch, yaw


def quat_of(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """(x, y, z, w) of the ZYX rotation yaw, then pitch, then roll."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def with_yaw(q, yaw: float) -> Tuple[float, float, float, float]:
    """The orientation q with its yaw replaced (roll and pitch kept)."""
    r, p, _ = rpy_of(q)
    return quat_of(r, p, yaw)


def output_covariance(lost: bool, linear_std: float, angular_std: float,
                      lost_linear_std: float, lost_angular_std: float) -> List[float]:
    return realistic_covariance(lost_linear_std, lost_angular_std) if lost else \
        realistic_covariance(linear_std, angular_std)


def scaled(pose: Sequence[float], s: float) -> Tuple[float, float, float]:
    return pose[0] * s, pose[1] * s, pose[2]


def main(argv=None):
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import Imu

    from sar_mission.pose_ekf import PoseFusion

    rclpy.init(args=argv)
    node = Node('ekf_odom')
    P = lambda name, default: node.declare_parameter(name, default).value  # noqa: E731
    odom_in, imu_in, out = P('odom_topic', '/zed/zed_node/odom'), P('imu_topic', '/zed/zed_node/imu/data'), \
        P('output_topic', '/ekf/odom')
    lin, ang = float(P('linear_std', 0.03)), float(P('angular_std', 0.035))
    lost_lin, lost_ang = float(P('lost_linear_std', 0.5)), float(P('lost_angular_std', 0.2))
    zscale = float(P('zed_scale', 1.0))
    log_period = float(P('log_period', 5.0))
    fusion = PoseFusion(hold_after=float(P('lost_after', 0.5)))
    pub = node.create_publisher(Odometry, out, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    log = node.get_logger()
    state = {'last_log': 0.0, 'lost': False}
    stamp = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9  # noqa: E731

    def on_imu(m):
        a, g = m.linear_acceleration, m.angular_velocity
        fusion.on_imu(stamp(m.header), (g.x, g.y, g.z), (a.x, a.y, a.z))

    def on_odom(m):
        t = stamp(m.header)
        p, q = m.pose.pose.position, m.pose.pose.orientation
        zed = scaled((p.x, p.y, rpy_of(q)[2]), zscale)
        fusion.on_odom(t, zed, zed)
        if not fusion.ekf.initialised:
            return
        x, y, yaw = fusion.ekf.pose
        lost = fusion.lost()
        if lost != state['lost']:
            state['lost'] = lost
            # two call sites: on Foxy one logging line can't switch severity ("Logger severity cannot be changed
            # between calls"); the single-line version crashed ekf_odom when the ZED recovered (8 Dec, lap 3)
            if lost:
                log.warn('ZED steps rejected: coasting, covariance raised')
            else:
                log.warn('ZED steps accepted again')
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        qx, qy, qz, qw = with_yaw(q, yaw)
        o = m.pose.pose.orientation
        o.x, o.y, o.z, o.w = qx, qy, qz, qw
        m.pose.covariance = output_covariance(lost, lin, ang, lost_lin, lost_ang)
        pub.publish(m)
        if t - state['last_log'] > log_period:
            state['last_log'] = t
            log.info(fusion.summary(zed))

    node.create_subscription(Imu, imu_in, on_imu, qos_profile_sensor_data)
    node.create_subscription(Odometry, odom_in, on_odom, qos_profile_sensor_data)
    log.info(f'{odom_in} + {imu_in} -> EKF -> {out} (std {lin} m / {ang} rad per node, zed_scale {zscale})')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
