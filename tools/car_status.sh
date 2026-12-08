#!/bin/bash
# One-shot car status: everything a session usually asks the car for, in ONE ssh round trip (8 Dec 2026).
#   ssh car 'bash -s' < tools/car_status.sh            # ~10 s (5 s topic sample)
#   ssh car 'bash -s -- 15' < tools/car_status.sh      # longer topic sample
# Read-only: never starts, stops or publishes anything.
SAMPLE=${1:-5}
source /opt/ros/foxy/setup.bash 2>/dev/null
source ~/ros2_ws/install/setup.bash 2>/dev/null
source ~/tour/env.sh 2>/dev/null

echo "== $(date '+%F %T')  $(hostname)  ip $(hostname -I | awk '{print $1}')  up $(uptime -p)"
echo "load $(cut -d' ' -f1-3 /proc/loadavg)  disk $(df -h ~ | awk 'NR==2{print $4" free"}')  mem $(free -m | awk '/Mem/{print $7" MB avail"}')"

echo "== ROS / car processes (pid, elapsed, command)"
ps -eo pid,etime,args | grep -E "[m]icro_ros_agent serial|[c]ar_control_test|[z]ed_wrapper/zed_wrapper|[r]tabmap_slam/rtabmap|[r]gbd_sync|[e]kf_odom|[o]dom_cov|[m]ap_watch|[s]ar_mission/mission|[l]ive_view.py|[l]oc_watch.py|[r]os2 launch|[r]os2 bag" \
  | grep -v "ros2 run micro_ros_agent" | cut -c1-170

echo "== maps"
cd ~/maps 2>/dev/null && {
  echo "BEST -> $(readlink arena_premap_BEST.db)"
  ls -la --time-style=+%m-%d_%H:%M *.db 2>/dev/null | awk '{print $6, $5/1e6 " MB", $7, $8, $9}' | tail -12
  L=$(ls -td logs_* 2>/dev/null | head -1); echo "latest log dir: ~/maps/$L"
  ls -t "$L" 2>/dev/null | head -8 | sed 's/^/  /'
}

echo "== last lines of the newest launch / watcher logs"
for f in $(ls -t ~/maps/logs_*/*.log 2>/dev/null | head -3); do
  echo "-- $f"
  sed 's/\x1b\[[0-9;]*m//g' "$f" | grep -vE "rgbd_sync.*time difference|cannot interpolate imu" | tail -4 | cut -c1-220
done

echo "== topics (${SAMPLE} s sample)"
timeout $((SAMPLE + 15)) python3 -u - "$SAMPLE" <<'EOF'
import math, sys, time
import rclpy
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped
try:
    from rtabmap_msgs.msg import Info
except ImportError:
    Info = None
T = float(sys.argv[1])
rclpy.init()
n = rclpy.create_node('car_status_peek')
c, last = {}, {}
def rec(name):
    def cb(m):
        c[name] = c.get(name, 0) + 1
        last[name] = m
    return cb
yaw = lambda q: math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
subs = [(Odometry, '/zed/zed_node/odom'), (Odometry, '/ekf/odom'), (Image, '/zed/zed_node/depth/depth_registered'),
        (Twist, '/cmd_vel'), (PoseWithCovarianceStamped, '/rtabmap/localization_pose')]
for typ, topic in subs:
    n.create_subscription(typ, topic, rec(topic), qos_profile_sensor_data if typ is not PoseWithCovarianceStamped else 10)
if Info:
    n.create_subscription(Info, '/rtabmap/info', rec('/rtabmap/info'), 10)
t0 = time.time()
while time.time() - t0 < T:
    rclpy.spin_once(n, timeout_sec=0.2)
for typ, topic in subs + ([(Info, '/rtabmap/info')] if Info else []):
    k = c.get(topic, 0)
    s = f'{topic:45s} {k / T:5.1f} Hz'
    m = last.get(topic)
    if isinstance(m, Odometry) or isinstance(m, PoseWithCovarianceStamped):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        s += f'  pose ({p.x:+.2f}, {p.y:+.2f}) yaw {yaw(q):+.0f}'
    elif isinstance(m, Twist):
        s += f'  last lin {m.linear.x:+.2f} ang {m.angular.z:+.2f}'
    elif Info and isinstance(m, Info):
        st = dict(zip(m.stats_keys, m.stats_values))
        g = lambda key: st.get(key, float('nan'))
        s += (f'  ref {m.ref_id} loop {m.loop_closure_id} prox {m.proximity_detection_id}'
              f'  best hyp {g("Loop/Highest_hypothesis_id/"):.0f} ({g("Loop/Highest_hypothesis_value/"):.2f})'
              f' inliers {g("Loop/Visual_inliers/"):.0f}')
    print(s)
pubs = n.get_publishers_info_by_topic('/cmd_vel')
print(f'/cmd_vel publishers: {[p.node_name for p in pubs]}')
EOF
echo "== done"
