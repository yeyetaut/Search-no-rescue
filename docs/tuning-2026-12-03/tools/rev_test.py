"""Reverse test: steering centred, linear.x = -v until `dist` m travelled backwards (odometry) or `tmax` s.

usage: rev_test.py <v> <dist> <tmax>   e.g. rev_test.py 0.3 1.5 8
Prints a summary and a CSV (t, speed (+ = forward), along (- = backwards), cross, heading change deg, throttle).
"""
import csv, math, sys, time
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data as Q
from std_msgs.msg import Int32
try:
    from zed_interfaces.msg import PosTrackStatus
except ImportError:
    PosTrackStatus = None

v, dist, tmax = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
rclpy.init(); n = rclpy.create_node('rev_test')
pub = n.create_publisher(Twist, '/cmd_vel', 10)
st = {'pose': None, 'thr': None, 'trk': None}
def yaw(q): return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
n.create_subscription(Odometry, '/zed/zed_node/odom', lambda m: st.__setitem__('pose', (time.time(), m.pose.pose.position.x, m.pose.pose.position.y, yaw(m.pose.pose.orientation))), Q)
if PosTrackStatus is not None:
    n.create_subscription(PosTrackStatus, '/zed/zed_node/odom/status', lambda m: st.__setitem__('trk', {0: 'SEARCHING', 1: 'OK', 2: 'OFF', 3: 'FPS_LOW'}.get(m.status, m.status)), 10)
n.create_subscription(Int32, '/micro_ros_arduino_subscriber', lambda m: st.__setitem__('thr', m.data % 1000), 50)
t0 = time.time()
while st['pose'] is None and time.time() - t0 < 5: rclpy.spin_once(n, timeout_sec=0.05)
if st['pose'] is None: sys.exit('no odometry')
_, x0, y0, yaw0 = st['pose']; t0 = time.time(); rows = []; prev = (t0, x0, y0); spd = 0.0; moved_at = None; reason = 'time'
while True:
    m = Twist(); m.linear.x = -v; pub.publish(m)
    rclpy.spin_once(n, timeout_sec=0.05)
    tp, x, y, yw = st['pose']; t = time.time() - t0
    dx, dy = x - x0, y - y0
    along = dx * math.cos(yaw0) + dy * math.sin(yaw0); cross = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
    if tp - prev[0] >= 0.1:
        spd = 0.5 * spd + 0.5 * ((x - prev[1]) * math.cos(yw) + (y - prev[2]) * math.sin(yw)) / (tp - prev[0]); prev = (tp, x, y)
    if moved_at is None and along < -0.05: moved_at = t
    rows.append((round(t, 2), round(spd, 3), round(along, 3), round(cross, 3), round(math.degrees(yw - yaw0), 1), st['thr'], st['trk']))
    if -along >= dist: reason = 'distance'; break
    if t >= tmax: break
for _ in range(20):
    pub.publish(Twist()); rclpy.spin_once(n, timeout_sec=0.05)
out = time.strftime('/home/nvidia/sar_reports/rev_test_%H%M%S.csv')
with open(out, 'w') as f:
    w = csv.writer(f); w.writerow([f'# reverse v={v} dist={dist} tmax={tmax}']); w.writerow(['t', 'speed', 'along', 'cross', 'dheading_deg', 'throttle', 'tracking']); w.writerows(rows)
moving = [r for r in rows if moved_at is not None and r[0] >= moved_at + 0.5]
avg = (rows[-1][2] - moving[0][2]) / (rows[-1][0] - moving[0][0]) if len(moving) > 2 else float('nan')
thr = sorted({r[5] for r in rows if r[5] is not None})
print(f'RESULT reverse cmd {-v} m/s: stopped by {reason} at t={rows[-1][0]}s, along {rows[-1][2]:+.2f} m, cross {rows[-1][3]:+.2f} m, '
      f'heading {rows[-1][4]:+.1f} deg; started moving at {moved_at}s; avg speed once moving {avg:+.2f} m/s; throttle sent {thr}')
for r in rows[::4]: print('  t=%5.2f v=%+5.2f along=%+5.2f cross=%+5.2f dhead=%+5.1f thr=%s trk=%s' % r)
print('tracking states seen:', sorted({str(r[6]) for r in rows}))
print('log:', out)
