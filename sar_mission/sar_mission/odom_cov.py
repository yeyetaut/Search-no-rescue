"""Republish the ZED odometry with a realistic covariance, for RTAB-Map.  ros2 run sar_mission odom_cov

Why (7 Dec 2026 pre-map): the ZED publishes its odometry with a standard deviation of about 0.2 mm and 0.1 mrad.
RTAB-Map puts that on every odometry link of the map graph. When it recognised a place it had seen before, even a 2 cm
correction looked like a 31-sigma error, so it rejected all 211 revisits ("RGBD/OptimizeMaxError is 3 of std
deviation"), and the live map was never corrected. On this court the ZED really under-measures distance by up to 20 %
(4 Dec). With 3 cm / 2 deg per link, rtabmap-detectMoreLoopClosures accepted 253 closures on the same data; with
1 cm it still rejected 383 (docs/premap-2026-12-07).

The tiny covariance alone isn't the problem: the 26 Nov map has the same ~0.37 mm and 34 accepted closures. It blocks
a correction when the real odometry error is more than ~3 x that per link (~1 mm), which on the shiny court it is.
That matters most in LOCALISATION, where each relocalisation (~1 Hz) is checked against the odometry since the last
one: several cm per link of real error would get most of them rejected, leaving the car on raw ZED odometry.

Trade-off: a looser covariance also weakens the check against FALSE matches. In localisation the chain between two
corrections is short, so a match in the wrong (look-alike) corner still needs metres per link and is rejected. In
mapping, a false match between nodes minutes apart spreads over hundreds of links and could pass: look at each new
map's drawing (tools/mapping/render_db.py) for warping, and raise Vis/MinInliers (default 20) if it appears.

RTAB-Map takes the covariance of the odometry message as the covariance of the link to the next map node (the
largest one seen since the last node), so this is a per-node standard deviation. With RGBD/LinearUpdate 0.05 a node
is added every >= 5 cm of motion.

Only pose.covariance changes, and only upwards: each diagonal entry becomes max(ZED's value, the floor below), so a
large covariance the ZED reports (lost tracking, fast spins) still reaches RTAB-Map. The pose, twist, frames and
stamp are passed on unchanged, so RTAB-Map's sync with the camera images still works. The mission node and map_watch keep reading the raw /zed/zed_node/odom.

Parameters: input_topic (/zed/zed_node/odom), output_topic (/zed/odom_cov), linear_std (0.03 m),
angular_std (0.035 rad, ~2 deg).
"""

from typing import List, Sequence


def realistic_covariance(linear_std: float, angular_std: float) -> List[float]:
    """Row-major 6x6 covariance (x, y, z, roll, pitch, yaw), as in geometry_msgs PoseWithCovariance."""
    if linear_std <= 0 or angular_std <= 0:
        raise ValueError('standard deviations must be positive')
    diag = [linear_std ** 2] * 3 + [angular_std ** 2] * 3
    return [diag[i] if i == j else 0.0 for i in range(6) for j in range(6)]


def loosen_covariance(cov: Sequence[float], floor: Sequence[float]) -> List[float]:
    """`cov` with each diagonal entry raised to at least `floor`'s (both row-major 6x6). Never lowers anything:
    the off-diagonal terms and any diagonal entry already above the floor are kept as they are."""
    out = [float(c) for c in cov]
    for i in range(6):
        out[i * 7] = max(out[i * 7], float(floor[i * 7]))
    return out


def std_of(cov: Sequence[float]) -> List[float]:
    """Standard deviations on the diagonal of a row-major 6x6 covariance (for the log line)."""
    return [max(cov[i * 7], 0.0) ** 0.5 for i in range(6)]


def main(argv=None):
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data

    rclpy.init(args=argv)
    node = Node('odom_cov')
    P = lambda name, default: node.declare_parameter(name, default).value  # noqa: E731
    src, dst = P('input_topic', '/zed/zed_node/odom'), P('output_topic', '/zed/odom_cov')
    floor = realistic_covariance(float(P('linear_std', 0.03)), float(P('angular_std', 0.035)))
    pub = node.create_publisher(Odometry, dst, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    first = []

    def on_odom(m):
        if not first:
            first.append(True)
            node.get_logger().info(
                f'{src} -> {dst}: covariance std was {[round(s, 5) for s in std_of(m.pose.covariance)]}, '
                f'raised to at least {[round(s, 3) for s in std_of(floor)]}')
        m.pose.covariance = loosen_covariance(m.pose.covariance, floor)
        pub.publish(m)

    # best effort matches both a reliable and a best-effort publisher (map_watch reads the ZED odom the same way)
    node.create_subscription(Odometry, src, on_odom, qos_profile_sensor_data)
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
