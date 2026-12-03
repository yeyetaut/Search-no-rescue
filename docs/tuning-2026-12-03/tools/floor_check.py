"""Live check of sar_mission's floor-plane fit (car stationary): fit, inlier share, phantom obstacles."""
import math, time
import numpy as np, rclpy
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data as Q
from sensor_msgs.msg import CameraInfo, Image
from sar_mission.depth_scan import FloorPlane, depth_to_scan, fit_floor_plane, _back_project

rclpy.init(); n = rclpy.create_node('floor_check'); st = {'frames': []}; br = CvBridge()
n.create_subscription(CameraInfo, '/zed/zed_node/depth/camera_info', lambda m: st.__setitem__('K', m.k), Q)
n.create_subscription(Image, '/zed/zed_node/depth/depth_registered',
                      lambda m: st['frames'].append(br.imgmsg_to_cv2(m, '32FC1')), Q)
t = time.time()
while (len(st['frames']) < 10 or 'K' not in st) and time.time() - t < 20:
    rclpy.spin_once(n, timeout_sec=0.1)
if 'K' not in st or not st['frames']:
    raise SystemExit(f"no depth/camera_info after 20 s (frames={len(st['frames'])})")
fx, cx, fy, cy = st['K'][0], st['K'][2], st['K'][4], st['K'][5]
H, W = st['frames'][0].shape
print(f'{len(st["frames"])} frames {W}x{H}, fx={fx:.0f}')
fits = []
for d in st['frames']:
    t0 = time.time()
    for frac in (0.3, 0.15, 0.05):                    # what inlier share would the fit need?
        f = fit_floor_plane(d, fx, fy, cx, cy, 0.15, min_inlier_frac=frac)
        if f is not None:
            break
    dt = (time.time() - t0) * 1e3
    if f is None:
        print(f'  fit FAILED even at 5% inliers ({dt:.0f} ms)'); continue
    x, y, z = _back_project(d[H // 2:], fx, fy, cx, cy - H // 2, 8, 8)
    ok = np.isfinite(z) & (z > 0.1) & (z < 4.0)
    res = np.abs(f.normal[0] * x[ok] + f.normal[1] * y[ok] + f.normal[2] * z[ok] + f.height)
    share = (res < 0.02).mean()
    fits.append((f, share, frac))
    print(f'  pitch {f.pitch_down_deg:+5.1f} deg down, roll {f.roll_deg:+5.1f}, height {f.height:.3f} m, '
          f'floor inliers {share:.0%} (accepted at min_inlier_frac {frac}), {dt:.0f} ms')
d = st['frames'][-1]
lvl, _ = depth_to_scan(d, fx, fy, cx, cy, 0.15, min_points=3)
print(f'level camera @0.15 m : {np.isfinite(lvl).sum()}/{lvl.size} beams see an obstacle, nearest '
      f'{np.nanmin(np.where(np.isfinite(lvl), lvl, np.nan)) if np.isfinite(lvl).any() else float("inf"):.2f} m')
if fits:
    nrm = np.median([f.normal for f, _, _ in fits], axis=0); nrm /= np.linalg.norm(nrm)
    fl = FloorPlane(nrm, float(np.median([f.height for f, _, _ in fits])))
    sc, ang = depth_to_scan(d, fx, fy, cx, cy, 0.15, min_points=3, floor=fl)
    print(f'fitted floor          : {np.isfinite(sc).sum()}/{sc.size} beams see an obstacle, nearest '
          f'{np.nanmin(np.where(np.isfinite(sc), sc, np.nan)) if np.isfinite(sc).any() else float("inf"):.2f} m')
    print(f'MEDIAN: pitch {fl.pitch_down_deg:+.1f} deg, roll {fl.roll_deg:+.1f} deg, height {fl.height:.3f} m')
    hits = [(round(math.degrees(a)), round(float(r), 2)) for a, r in zip(ang, sc) if np.isfinite(r)]
    print('obstacles (deg, m):', hits[:: max(1, len(hits) // 12)])
