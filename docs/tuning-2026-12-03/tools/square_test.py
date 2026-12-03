"""Drive a rectangle through waypoints like the mission does (bearing to waypoint -> HeadingPID -> steering filter).

usage: square_test.py [a=1.8] [b=1.5] [speed=0.5] [loops=1]   (left turns; waypoints in the start frame)
Depth safety stop (level floor, >= 10 cm, 2 of 3 frames, blind view) at 0.5 m. Logs ~/sar_reports/square_*.csv.
"""
import csv, math, sys, time
from collections import deque
import numpy as np, rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data as Q
from sensor_msgs.msg import CameraInfo, Image
from sar_mission.avoidance import HeadingPID, SteeringFilter, heading_clearance
from sar_mission.depth_scan import blind_fraction, depth_to_scan

a, b, speed, loops = (float(sys.argv[1]) if len(sys.argv) > 1 else 1.8, float(sys.argv[2]) if len(sys.argv) > 2 else 1.5,
                      float(sys.argv[3]) if len(sys.argv) > 3 else 0.5, int(sys.argv[4]) if len(sys.argv) > 4 else 1)
WP_R, STOP, TMAX = 0.4, 0.5, 25.0 * loops + 15
rclpy.init(); n = rclpy.create_node('square_test'); br = CvBridge()
pub = n.create_publisher(Twist, '/cmd_vel', 10)
st = {'pose': None, 'K': None, 'clear': deque(maxlen=3), 'clear_t': 0.0, 'bf': 0.0, 'dts': []}
def yaw_of(q): return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
n.create_subscription(Odometry, '/zed/zed_node/odom', lambda m: st.__setitem__('pose', (time.time(), m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation))), Q)
n.create_subscription(CameraInfo, '/zed/zed_node/depth/camera_info', lambda m: st.__setitem__('K', (m.k[0], m.k[4], m.k[2], m.k[5])), Q)
def on_depth(m):
    if st['K'] is None: return
    d = br.imgmsg_to_cv2(m, '32FC1')
    r, ang = depth_to_scan(d, *st['K'], 0.18, 0.10, min_points=3, min_range=0.3)
    bf = blind_fraction(d); st['bf'] = bf
    c = 0.0 if bf >= 0.5 else heading_clearance(r, ang, 0.0, 0.30)
    if st['clear_t']: st['dts'].append(time.time() - st['clear_t'])
    st['clear'].append(c); st['clear_t'] = time.time()
n.create_subscription(Image, '/zed/zed_node/depth/depth_registered', on_depth, Q)
pid = HeadingPID(kp=0.8, ki=0.3, kd=0.1, max_out=0.2, i_limit=0.3, d_alpha=0.5, i_zone=0.15)
filt = SteeringFilter(0.4, 0.0, 0.5)
t0 = time.time()
while (st['pose'] is None or len(st['clear']) < 3) and time.time() - t0 < 10: rclpy.spin_once(n, timeout_sec=0.05)
if st['pose'] is None or len(st['clear']) < 3: sys.exit('no odometry/depth')
_, x0, y0, th0 = st['pose']; c0, s0 = math.cos(th0), math.sin(th0)
corners = [(a, 0.0), (a, b), (0.0, b), (0.0, 0.0)] * loops
wps = [(x0 + c0 * u - s0 * v, y0 + s0 * u + c0 * v) for u, v in corners]
print(f'start clearance ahead {float(np.median(st["clear"])):.2f} m; rectangle {a} x {b} m, {loops} loop(s), speed {speed}', flush=True)
i, rows, reason, t0, wp_t, prev = 0, [], 'done', time.time(), time.time(), None
dist_tot, spd = 0.0, 0.0
while i < len(wps):
    rclpy.spin_once(n, timeout_sec=0.02)
    now = time.time()
    if prev is not None and now - prev < 0.1: continue
    prev = now
    tp, x, y, yw = st['pose']; t = now - t0
    clear = float(np.median(st['clear'])) if now - st['clear_t'] < 1.0 else 0.0
    if rows: dist_tot += math.hypot(x - rows[-1][1], y - rows[-1][2])
    gx, gy = wps[i]
    dgoal = math.hypot(gx - x, gy - y)
    if dgoal < WP_R:
        print(f'  reached wp {i} {corners[i]} at t={t:.1f}s (leg {now - wp_t:.1f}s)', flush=True)
        i += 1; wp_t = now; pid.soft_reset(); continue
    if clear < STOP:
        age = now - st['clear_t']
        reason = f'OBSTACLE {clear:.2f} m (blind fraction {st["bf"]:.0%}, depth age {age:.2f} s, last clears {list(st["clear"])})'; break
    if t > TMAX: reason = 'time'; break
    err = math.atan2(math.sin(math.atan2(gy - y, gx - x) - yw), math.cos(math.atan2(gy - y, gx - x) - yw))
    steer = filt(pid(err, now), now)
    m = Twist(); m.linear.x = speed; m.angular.z = steer; pub.publish(m)
    if len(rows) > 1:
        spd = 0.6 * spd + 0.4 * math.hypot(x - rows[-1][1], y - rows[-1][2]) / max(1e-3, t - rows[-1][0])
    rows.append((round(t, 2), round(x, 3), round(y, 3), round(math.degrees(yw), 1), i, round(math.degrees(err), 1), round(steer, 3), round(spd, 2), round(clear, 2), *[round(v, 3) for v in pid.terms]))
for _ in range(15): pub.publish(Twist()); rclpy.spin_once(n, timeout_sec=0.05)
tp, x, y, yw = st['pose']
lx, ly = c0 * (x - x0) + s0 * (y - y0), -s0 * (x - x0) + c0 * (y - y0)
out = time.strftime('/home/nvidia/sar_reports/square_%H%M%S.csv')
with open(out, 'w') as f:
    w = csv.writer(f); w.writerow([f'# square a={a} b={b} speed={speed} loops={loops}'])
    w.writerow(['t', 'x', 'y', 'yaw_deg', 'wp', 'err_deg', 'steer', 'speed', 'clear', 'p', 'i', 'd']); w.writerows(rows)
moving = [r[7] for r in rows if r[0] > 3]
print(f'RESULT {reason}: {i}/{len(wps)} waypoints in {rows[-1][0] if rows else 0:.1f}s, {dist_tot:.1f} m driven, '
      f'avg speed {dist_tot / max(1e-3, rows[-1][0]) if rows else 0:.2f} m/s, end ({lx:+.2f}, {ly:+.2f}) m from start, '
      f'heading {math.degrees(math.atan2(math.sin(yw - th0), math.cos(yw - th0))):+.0f} deg vs start; I term at end {pid.terms[1]:+.3f}')
dts = st['dts']
print(f'depth frames: {len(dts) + 1}, gap mean {np.mean(dts) if dts else 0:.2f} s, max {max(dts) if dts else 0:.2f} s')
for r in rows[::8]: print('  t=%5.1f wp=%d err=%+6.1f steer=%+.3f v=%.2f clear=%.2f' % (r[0], r[4], r[5], r[6], r[7], r[8]))
print('log:', out)
