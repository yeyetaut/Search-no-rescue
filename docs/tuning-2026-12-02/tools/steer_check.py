import rclpy, time
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32
rclpy.init(); n = rclpy.create_node("steer_check")
pub = n.create_publisher(Twist, "/cmd_vel", 10)
seen = []
n.create_subscription(Int32, "/micro_ros_arduino_subscriber", lambda m: seen.append(m.data), 50)
steps = [("1 CENTRE", 0.0), ("2 angular.z=+0.2 (should be LEFT)", 0.2), ("3 CENTRE", 0.0),
         ("4 angular.z=-0.2 (should be RIGHT)", -0.2), ("5 CENTRE", 0.0)]
for name, az in steps:
    seen.clear(); t = time.time()
    while time.time() - t < 3.0:
        m = Twist(); m.linear.x = 0.0; m.angular.z = az; pub.publish(m)
        rclpy.spin_once(n, timeout_sec=0.05)
    vals = sorted(set(seen))
    print(f"{name:40s} arduino={[(v//1000, v%1000) for v in vals]}", flush=True)
for _ in range(5): pub.publish(Twist()); time.sleep(0.05)
