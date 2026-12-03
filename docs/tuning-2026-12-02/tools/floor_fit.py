import rclpy, numpy as np, math
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data as Q
rclpy.init(); n = rclpy.create_node("floor_fit"); st = {}
n.create_subscription(CameraInfo, "/zed/zed_node/depth/camera_info", lambda m: st.__setitem__("K", m.k), Q)
n.create_subscription(Image, "/zed/zed_node/depth/depth_registered", lambda m: st.__setitem__("d", m), Q)
n.create_subscription(Odometry, "/zed/zed_node/odom", lambda m: st.__setitem__("o", m), Q)
while not all(k in st for k in "Kdo"): rclpy.spin_once(n, timeout_sec=0.1)
fx, cx, fy, cy = st["K"][0], st["K"][2], st["K"][4], st["K"][5]
d = CvBridge().imgmsg_to_cv2(st["d"], "32FC1"); H, W = d.shape
rows = np.arange(H)[:, None].repeat(W, 1); cols = np.arange(W)[None, :].repeat(H, 0)
ok = np.isfinite(d) & (d > 0.2) & (d < 3.0) & (rows > cy + 0.15 * H) & (abs(cols - cx) < 0.25 * W)
z = d[ok]; y = (rows[ok] - cy) * z / fy
b, a = np.polyfit(z, y, 1)           # floor: y_down = a + b*z
res = y - (a + b * z); inl = abs(res) < 0.03
b, a = np.polyfit(z[inl], y[inl], 1)
pitch_up = math.degrees(math.atan(b)); h = a / math.sqrt(1 + b * b)   # floor y_down = h/cos(t) + z*tan(t) for a camera tilted UP by t
q = st["o"].pose.pose.orientation
imu_pitch = math.degrees(math.asin(max(-1, min(1, 2 * (q.w * q.y - q.z * q.x)))))
print(f"image {W}x{H}, floor points {inl.sum()} of {ok.sum()}")
print(f"camera height above floor ~ {h:.3f} m (config says 0.25)")
print(f"camera tilted UP by ~ {pitch_up:.1f} deg (floor fit; check the inlier count); odom pitch {imu_pitch:.1f} deg (REP-103: negative = nose up)")
for D in (0.4, 0.6, 1.0):
    print(f"  with config 0.25 & no pitch handling, floor at {D} m reads as height {0.25 - (a + b*D):+.3f} m")
