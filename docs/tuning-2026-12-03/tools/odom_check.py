"""Stationary odometry quality: rate, jumps between consecutive messages, drift, and pose covariance."""
import math, sys, time
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data as Q
dur = float(sys.argv[1]) if len(sys.argv) > 1 else 10
rclpy.init(); n = rclpy.create_node('odom_check'); rows = []
def yaw(q): return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
n.create_subscription(Odometry, '/zed/zed_node/odom', lambda m: rows.append((time.time(), m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.pose.pose.position.x, m.pose.pose.position.y, yaw(m.pose.pose.orientation), m.pose.covariance[0])), Q)
t0 = time.time()
while time.time() - t0 < dur: rclpy.spin_once(n, timeout_sec=0.05)
if len(rows) < 2: sys.exit(f'only {len(rows)} odom msgs')
jumps = [(math.hypot(b[2] - a[2], b[3] - a[3]), abs(math.degrees(math.atan2(math.sin(b[4] - a[4]), math.cos(b[4] - a[4])))), b[1] - a[1]) for a, b in zip(rows, rows[1:])]
print(f'{len(rows)} msgs in {dur:.0f} s ({len(rows) / dur:.1f} Hz); max stamp gap {max(j[2] for j in jumps):.2f} s')
print(f'max step: {max(j[0] for j in jumps):.3f} m, {max(j[1] for j in jumps):.2f} deg; net drift {math.hypot(rows[-1][2] - rows[0][2], rows[-1][3] - rows[0][3]):.3f} m, '
      f'{math.degrees(rows[-1][4] - rows[0][4]):+.2f} deg; pose ({rows[-1][2]:.2f}, {rows[-1][3]:.2f}); cov_xx {rows[-1][5]:.2e}')
print('steps > 5 cm:', [(round(r[0] - t0, 1), round(j[0], 2)) for r, j in zip(rows[1:], jumps) if j[0] > 0.05][:10])
