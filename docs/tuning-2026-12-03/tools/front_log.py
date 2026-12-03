"""Log the nearest 'obstacle' within +-15 deg ahead from every depth frame for N s: level camera vs a
floor plane fitted on the first frames (taken while the car is still). Also logs the fitted pitch per frame."""
import sys, time
import numpy as np, rclpy
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data as Q
from sensor_msgs.msg import CameraInfo, Image
from sar_mission.depth_scan import FloorPlane, depth_to_scan, fit_floor_plane
dur = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
rclpy.init(); n = rclpy.create_node('front_log'); st = {'K': None, 'floor': None, 'fits': [], 'rows': [], 't0': time.time()}
br = CvBridge()
def on_depth(m):
    if st['K'] is None: return
    d = br.imgmsg_to_cv2(m, '32FC1'); fx, cx, fy, cy = st['K']
    if st['floor'] is None:
        f = fit_floor_plane(d, fx, fy, cx, cy, 0.18)
        if f is not None: st['fits'].append(f)
        if len(st['fits']) >= 5:
            nrm = np.median([f.normal for f in st['fits']], axis=0)
            st['floor'] = FloorPlane(nrm / np.linalg.norm(nrm), float(np.median([f.height for f in st['fits']])))
            print(f'READY floor pitch {st["floor"].pitch_down_deg:+.1f} h {st["floor"].height:.3f}', flush=True)
        return
    r1, a = depth_to_scan(d, fx, fy, cx, cy, 0.18, min_points=3)
    r2, _ = depth_to_scan(d, fx, fy, cx, cy, 0.18, min_points=3, floor=st['floor'])
    fr = np.abs(np.degrees(a)) < 15
    f = fit_floor_plane(d, fx, fy, cx, cy, 0.18, iters=60)
    st['rows'].append((time.time() - st['t0'], float(np.min(r1[fr])), float(np.min(r2[fr])),
                       f.pitch_down_deg if f else float('nan')))
n.create_subscription(CameraInfo, '/zed/zed_node/depth/camera_info',
                      lambda m: st.__setitem__('K', (m.k[0], m.k[2], m.k[4], m.k[5])), Q)
n.create_subscription(Image, '/zed/zed_node/depth/depth_registered', on_depth, Q)
while time.time() - st['t0'] < dur: rclpy.spin_once(n, timeout_sec=0.05)
print('t, nearest_level, nearest_fitted, frame_pitch_down')
for t, a_, b_, p in st['rows']:
    print(f'{t:5.1f}s level {a_:5.2f} m  fitted {b_:5.2f} m  pitch {p:+5.1f}')
