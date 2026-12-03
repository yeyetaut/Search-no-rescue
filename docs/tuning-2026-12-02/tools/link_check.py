import rclpy, time
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32
rclpy.init(); n = rclpy.create_node("link_check"); pub = n.create_publisher(Twist, "/cmd_vel", 10); seen = []
n.create_subscription(Int32, "/micro_ros_arduino_subscriber", lambda m: seen.append((time.time(), m.data)), 50)
t0 = time.time()
while time.time() - t0 < 8:
    m = Twist(); m.angular.z = 0.1; pub.publish(m); rclpy.spin_once(n, timeout_sec=0.05)
first = {}
for t, v in seen: first.setdefault((v // 1000, v % 1000), round(t - t0, 2))
print("first seen (steer, throttle) -> seconds after start:", first)
print("cmd_vel subscribers:", n.count_subscribers("/cmd_vel"))
