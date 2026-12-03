"""What is straight ahead: depth percentiles in the image centre, and heights/forward distances (level camera)."""
import time, numpy as np, rclpy
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data as Q
from sensor_msgs.msg import CameraInfo, Image
from sar_mission.depth_scan import FloorPlane, _back_project
rclpy.init(); n = rclpy.create_node('centre_depth'); st = {'K': None, 'd': []}; br = CvBridge()
n.create_subscription(CameraInfo, '/zed/zed_node/depth/camera_info', lambda m: st.__setitem__('K', (m.k[0], m.k[4], m.k[2], m.k[5])), Q)
n.create_subscription(Image, '/zed/zed_node/depth/depth_registered', lambda m: st['d'].append(br.imgmsg_to_cv2(m, '32FC1')), Q)
t = time.time()
while (len(st['d']) < 3 or st['K'] is None) and time.time() - t < 10: rclpy.spin_once(n, timeout_sec=0.1)
d = st['d'][-1]; H, W = d.shape
for name, (r0, r1) in {'upper': (0.2, 0.45), 'middle': (0.45, 0.6), 'lower': (0.6, 0.9)}.items():
    c = d[int(r0 * H):int(r1 * H), int(0.4 * W):int(0.6 * W)]; v = c[np.isfinite(c)]
    print(f'{name:6s} rows: depth p5/p50/p95 = {np.percentile(v, 5):.2f}/{np.percentile(v, 50):.2f}/{np.percentile(v, 95):.2f} m' if v.size else f'{name}: no valid depth')
x, y, z = _back_project(d, *st['K'], 4, 4)
f = FloorPlane.level(0.18); h = 0.18 - y
m = np.isfinite(z) & (np.abs(x) < 0.3) & (z < 2.0)
if m.any():
    print(f'corridor points < 2 m: {m.sum()}, forward {np.percentile(z[m], 5):.2f}-{np.percentile(z[m], 95):.2f} m, height {np.percentile(h[m], 5):.2f}-{np.percentile(h[m], 95):.2f} m')
    for lo, hi in [(-1, 0.05), (0.05, 0.10), (0.10, 1.0), (1.0, 9)]:
        k = m & (h >= lo) & (h < hi); print(f'   height {lo:+.2f}..{hi:.2f} m: {k.sum()} pts' + (f', nearest {z[k].min():.2f} m' if k.any() else ''))
else:
    print('no depth points in the corridor within 2 m')
