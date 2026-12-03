"""What does the depth camera see straight ahead right now (car stationary)?"""
import math, time
import numpy as np, rclpy
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data as Q
from sensor_msgs.msg import CameraInfo, Image
from sar_mission.depth_scan import depth_to_scan, fit_floor_plane, _back_project
rclpy.init(); n = rclpy.create_node('front_check'); st = {'f': []}; br = CvBridge()
n.create_subscription(CameraInfo, '/zed/zed_node/depth/camera_info', lambda m: st.__setitem__('K', m.k), Q)
n.create_subscription(Image, '/zed/zed_node/depth/depth_registered', lambda m: st['f'].append(br.imgmsg_to_cv2(m, '32FC1')), Q)
t = time.time()
while (len(st['f']) < 5 or 'K' not in st) and time.time() - t < 15: rclpy.spin_once(n, timeout_sec=0.1)
fx, cx, fy, cy = st['K'][0], st['K'][2], st['K'][4], st['K'][5]
for d in st['f'][-3:]:
    r, a = depth_to_scan(d, fx, fy, cx, cy, 0.18, min_points=3)
    front = np.abs(np.degrees(a)) < 15
    print(f'level@0.18: nearest within +-15 deg = {np.min(r[front]):.2f} m', end='; ')
    f = fit_floor_plane(d, fx, fy, cx, cy, 0.18)
    if f is not None:
        r2, _ = depth_to_scan(d, fx, fy, cx, cy, 0.18, min_points=3, floor=f)
        print(f'fitted (pitch {f.pitch_down_deg:+.1f}, h {f.height:.3f}): {np.min(r2[front]):.2f} m', end='')
    H, W = d.shape
    c = d[H // 2 - 40:H // 2 + 40, W // 2 - 60:W // 2 + 60]
    print(f'; raw centre-patch depth median {np.nanmedian(np.where(np.isfinite(c), c, np.nan)):.2f} m, '
          f'bottom-centre {np.nanmedian(np.where(np.isfinite(d[-60:, W//2-60:W//2+60]), d[-60:, W//2-60:W//2+60], np.nan)):.2f} m')
