"""info_peek.py [seconds]: print /rtabmap/info per update (ref, loop/proximity ids, best hypothesis, inliers). Run on the car."""
import rclpy, time, sys
from rtabmap_msgs.msg import Info
rclpy.init(); n = rclpy.create_node('info_peek'); t0 = time.time()
K = ['Loop/Highest_hypothesis_id/', 'Loop/Highest_hypothesis_value/', 'Loop/Visual_inliers/', 'Loop/Visual_matches/',
     'Loop/Rejected_hypothesis/', 'Loop/Hypothesis_reactivated/', 'Proximity/Space_paths/']
def cb(m):
    s = dict(zip(m.stats_keys, m.stats_values))
    print('ref', m.ref_id, 'loop', m.loop_closure_id, 'prox', m.proximity_detection_id, '|',
          ' '.join('%s=%.3g' % (k.split('/')[1], s[k]) for k in K if k in s), flush=True)
n.create_subscription(Info, '/rtabmap/info', cb, 10)
while time.time() - t0 < float(sys.argv[1] if len(sys.argv) > 1 else 20):
    rclpy.spin_once(n, timeout_sec=0.5)
