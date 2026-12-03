import rclpy, time
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data as Q
rclpy.init(); n = rclpy.create_node("rate"); ts = []
n.create_subscription(Image, "/zed/zed_node/depth/depth_registered", lambda m: ts.append(time.time()), Q)
t = time.time()
while time.time() - t < 10: rclpy.spin_once(n, timeout_sec=0.05)
g = [b - a for a, b in zip(ts, ts[1:])]
print(f"depth frames in 10 s: {len(ts)}; max gap {max(g) if g else 0:.2f} s; mean {sum(g)/len(g) if g else 0:.2f} s")
