import time, rclpy
from zed_interfaces.msg import PosTrackStatus
rclpy.init(); n = rclpy.create_node('trk_status'); seen = []
n.create_subscription(PosTrackStatus, '/zed/zed_node/odom/status', lambda m: seen.append(m.status), 10)
t = time.time()
while time.time() - t < 4: rclpy.spin_once(n, timeout_sec=0.1)
names = {0: 'SEARCHING', 1: 'OK', 2: 'OFF', 3: 'FPS_LOW'}
print('tracking status:', {names.get(s, s): seen.count(s) for s in set(seen)})
