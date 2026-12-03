"""Log /car_control/speed_debug [target, measured, throttle, p, i, d] and the Arduino command (steer, throttle)."""
import sys, time
import rclpy
from std_msgs.msg import Float32MultiArray, Int32
dur, out = float(sys.argv[1]), sys.argv[2]
rclpy.init(); n = rclpy.create_node('spdlog'); t0 = time.time(); last = {'ard': (0, 0)}; rows = []
n.create_subscription(Int32, '/micro_ros_arduino_subscriber', lambda m: last.__setitem__('ard', (m.data // 1000, m.data % 1000)), 50)
n.create_subscription(Float32MultiArray, '/car_control/speed_debug',
                      lambda m: rows.append((time.time() - t0, *[round(v, 3) for v in m.data], *last['ard'])), 50)
while time.time() - t0 < dur: rclpy.spin_once(n, timeout_sec=0.05)
with open(out, 'w') as f:
    f.write('t,target,measured,throttle,p,i,d,ard_steer,ard_throttle\n')
    for r in rows: f.write(','.join(str(round(v, 3)) if isinstance(v, float) else str(v) for v in r) + '\n')
