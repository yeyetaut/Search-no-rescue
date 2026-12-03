import time, numpy as np, rclpy
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data as Q
from sensor_msgs.msg import Image
rclpy.init(); n = rclpy.create_node('invalid_frac'); fr = []; br = CvBridge()
n.create_subscription(Image, '/zed/zed_node/depth/depth_registered', lambda m: fr.append(br.imgmsg_to_cv2(m, '32FC1')), Q)
t = time.time()
while len(fr) < 10 and time.time() - t < 10: rclpy.spin_once(n, timeout_sec=0.1)
for d in fr[-5:]:
    H, W = d.shape
    c = d[int(0.25 * H):int(0.9 * H), int(0.25 * W):int(0.75 * W)]
    bad = ~np.isfinite(c) | (c <= 0.3)
    print(f'centre region invalid {bad.mean():.0%} (nan/inf {(~np.isfinite(c)).mean():.0%}, <=0.3 m {(np.isfinite(c) & (c <= 0.3)).mean():.0%})')
