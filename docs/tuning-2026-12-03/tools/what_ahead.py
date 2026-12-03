"""Stationary: describe the nearest depth points in the drive corridor (|lateral| < 0.3 m, ahead < 1.5 m)."""
import time
import numpy as np, rclpy
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data as Q
from sensor_msgs.msg import CameraInfo, Image
from sar_mission.depth_scan import FloorCalibrator, _back_project
rclpy.init(); n = rclpy.create_node('what_ahead'); st = {'K': None, 'd': None}; br = CvBridge()
n.create_subscription(CameraInfo, '/zed/zed_node/depth/camera_info', lambda m: st.__setitem__('K', (m.k[0], m.k[4], m.k[2], m.k[5])), Q)
n.create_subscription(Image, '/zed/zed_node/depth/depth_registered', lambda m: st.__setitem__('d', br.imgmsg_to_cv2(m, '32FC1')), Q)
cal = FloorCalibrator(0.18, frames=10, timeout=15.0); t0 = time.time()
while time.time() - t0 < 25:
    rclpy.spin_once(n, timeout_sec=0.1)
    if st['K'] and st['d'] is not None:
        if cal.add(st['d'], *st['K'], time.time()): break
        st['d'] = None
f = cal.plane; print(f'floor: h {f.height:.3f} pitch {f.pitch_down_deg:+.1f} roll {f.roll_deg:+.1f} fallback={cal.fell_back} fits={len(cal.fits)}')
st['d'] = None
while st['d'] is None: rclpy.spin_once(n, timeout_sec=0.1)
d = st['d']; H, W = d.shape
x, y, z = _back_project(d, *st['K'], 4, 4)
rows = np.arange(0, H, 4)[:, None].repeat(x.shape[1], 1); cols = np.arange(0, W, 4)[None, :].repeat(x.shape[0], 0)
fwd_ax, right_ax = f.ground_axes(); nn = f.normal
with np.errstate(invalid='ignore'):
    h = nn[0] * x + nn[1] * y + nn[2] * z + f.height
    fw = fwd_ax[0] * x + fwd_ax[1] * y + fwd_ax[2] * z
    lat = right_ax[0] * x + right_ax[1] * y + right_ax[2] * z
    m = np.isfinite(z) & (z > 0.3) & (np.abs(lat) < 0.3) & (fw < 1.5) & (h > 0.05) & (h < 1.0)
print(f'{m.sum()} depth points in the corridor < 1.5 m ahead, 0.05-1.0 m above the floor')
if m.sum():
    print(f'  forward {np.percentile(fw[m], 5):.2f}-{np.percentile(fw[m], 95):.2f} m, height {np.percentile(h[m], 5):.2f}-{np.percentile(h[m], 95):.2f} m, '
          f'lateral {np.percentile(lat[m], 5):+.2f}..{np.percentile(lat[m], 95):+.2f} m (+ = right)')
    print(f'  image rows {rows[m].min()}-{rows[m].max()} of {H}, cols {cols[m].min()}-{cols[m].max()} of {W}')
    hb = np.histogram(h[m], bins=[0.05, 0.08, 0.12, 0.2, 0.4, 1.0])[0]; print('  height histogram 5-8/8-12/12-20/20-40/40-100 cm:', list(hb))
