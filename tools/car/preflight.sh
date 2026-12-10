#!/bin/bash
# Run-day preflight (10 Dec 2026): one ssh round trip, read-only, prints PASS / WARN / FAIL per check.
#   ssh car 'bash -s' < tools/car/preflight.sh          (or on the car: bash ~/maps/preflight.sh)
# Never starts, stops or publishes anything. Checks: base stack, Arduino, CPU hogs, code == expected md5s
# (~/maps/expected_md5.txt, written at deploy time by tools/car/make_manifest.sh), model / map / scripts present,
# floor calibration sane, answer file writable + judges' frame, no run already going, sensor rates.
source /opt/ros/foxy/setup.bash 2>/dev/null
source ~/ros2_ws/install/setup.bash 2>/dev/null
source ~/tour/env.sh 2>/dev/null
NF=0; NW=0
ok()   { printf '  PASS  %s\n' "$*"; }
warn() { printf '  WARN  %s\n' "$*"; NW=$((NW + 1)); }
bad()  { printf '  FAIL  %s\n' "$*"; NF=$((NF + 1)); }
running() { ps -eo args | grep -qE "$1"; }
PKG=~/ros2_ws/src/sar_mission

echo "== preflight $(date '+%F %T')  ip $(hostname -I | awk '{print $1}')  up $(uptime -p)"

echo "-- base stack"
running "[z]ed_wrapper/zed_wrapper" && ok "ZED running" || bad "ZED not running: setsid nohup bash ~/maps/start_zed.sh ..."
running "[m]icro_ros_agent serial" && ok "micro_ros_agent running" || bad "micro_ros_agent not running: start_agent.sh, then Arduino RESET"
running "[c]ar_control_test" && ok "car_control running" || bad "car_control not running: start_car.sh"
ls /dev/ttyACM0 >/dev/null 2>&1 && ok "Arduino on /dev/ttyACM0" || bad "no /dev/ttyACM0: reseat the Arduino USB cable"

echo "-- CPU hogs"
JOY=$(pgrep -x joy_node); if [ -n "$JOY" ] && ! ls /dev/input/js* >/dev/null 2>&1; then
  bad "joy_node running with no gamepad (~80 % CPU): kill -KILL $JOY"; else ok "joy_node ok"; fi
for p in gnome-control-c nvpmodel_indicat update-notifier tracker-miner-f; do
  P=$(pgrep -x "$p" | head -1); [ -n "$P" ] && warn "$p running (pid $P): close / kill it"; done
PK=$(ps -eo pcpu=,comm= | awk '$2=="polkitd"{print int($1)}' | head -1)
[ -n "$PK" ] && [ "$PK" -gt 30 ] && warn "polkitd at ${PK} % CPU: GNOME Settings open on the car?" || ok "polkitd ${PK:-0} %"
systemctl is-active --quiet whoopsie && bad "whoopsie active (90 % CPU)" || ok "whoopsie off"
TOP=$(ps -eo pcpu=,comm= --sort=-pcpu | head -1); echo "        top process: $TOP"

echo "-- code"
if [ -f ~/maps/expected_md5.txt ]; then
  BADF=$(cd $PKG && md5sum -c --quiet ~/maps/expected_md5.txt 2>&1 | grep -v '^md5sum:' | head -5)
  [ -z "$BADF" ] && ok "sar_mission == $(head -1 ~/maps/expected_md5.txt.ref 2>/dev/null || echo manifest) ($(wc -l < ~/maps/expected_md5.txt) files)" \
                 || bad "code differs from manifest: $BADF"
else warn "no ~/maps/expected_md5.txt (run tools/car/make_manifest.sh at deploy)"; fi
python3 -c "import sar_mission.mission_node, sar_mission.zone_fix" 2>/dev/null && ok "mission_node + zone_fix import" \
  || bad "import failed: python3 -c 'import sar_mission.mission_node, sar_mission.zone_fix'"
grep -qE '^\s*answer_frame:\s*court_corner' $PKG/config/mission.yaml && ok "answer_frame court_corner (judges' CSV, cm)" \
  || bad "mission.yaml answer_frame is not court_corner"

echo "-- files"
for f in ~/models/poster_v5_fp16_960.engine ~/maps/court_ply.yaml ~/maps/court_ply.pgm ~/maps/start_run.sh \
         ~/maps/start_zed.sh ~/maps/start_agent.sh ~/maps/start_car.sh ~/premap/stop_car.sh ~/tour/env.sh; do
  [ -s "$f" ] && ok "$f" || bad "missing: $f"; done
mkdir -p ~/sar_reports && touch ~/sar_reports/.w && rm ~/sar_reports/.w && ok "~/sar_reports writable" || bad "~/sar_reports not writable"
FREE=$(df -BG ~ | awk 'NR==2{print int($4)}'); [ "$FREE" -gt 5 ] && ok "disk ${FREE} GB free" || bad "disk only ${FREE} GB free"

echo "-- floor calibration"
python3 - <<'EOF'
import json, os
p = os.path.expanduser('~/sar_reports/floor_calib.json')
try:
    c = json.load(open(p))
    h, pitch, roll = c['height'], c.get('pitch_down_deg', 0), c.get('roll_deg', 0)
    good = 0.13 <= h <= 0.16 and -8.5 <= pitch <= -5 and abs(roll) <= 2.0
    print(f"  {'PASS' if good else 'WARN'}  floor_calib h {h:.3f} m, pitch {pitch:+.1f}, roll {roll:+.1f} ({c.get('note', '')})"
          + ('' if good else '  <- expected h 0.14-0.15, pitch ~-6.7, roll ~0; restore a floor_calib.json.bak_*'))
except Exception as e:
    print(f'  FAIL  floor_calib.json unreadable: {e}')
EOF

echo "-- nothing already running"
running "[s]ar_mission/mission" && bad "a mission node is already running (stop it first)" || ok "no mission node running"
N=$(ps -eo args | grep -cE "^[r]os2 launch sar_mission"); [ "$N" -eq 0 ] && ok "no sar_mission launch" || bad "$N sar_mission launch(es) running"

echo "-- sensor rates (4 s)"
if running "[z]ed_wrapper/zed_wrapper"; then
timeout 20 python3 -u - <<'EOF'
import time, rclpy
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu
rclpy.init(); n = rclpy.create_node('preflight_peek'); c = {}
def rec(k):
    def cb(m): c[k] = c.get(k, 0) + 1
    return cb
want = [(Odometry, '/zed/zed_node/odom', 10), (Image, '/zed/zed_node/depth/depth_registered', 6),
        (Image, '/zed/zed_node/left/image_rect_color', 6), (Imu, '/zed/zed_node/imu/data', 50)]
for t, topic, _ in want: n.create_subscription(t, topic, rec(topic), qos_profile_sensor_data)
t0 = time.time()
while time.time() - t0 < 4.0: rclpy.spin_once(n, timeout_sec=0.1)
for _, topic, lo in want:
    hz = c.get(topic, 0) / 4.0
    print(f"  {'PASS' if hz >= lo else 'FAIL'}  {topic} {hz:.1f} Hz (want >= {lo})")
EOF
else echo "  (ZED not running: skipped)"; fi

echo "== $NF FAIL, $NW WARN"
if [ "$NF" -eq 0 ]; then echo "READY (still ask: start zone, facing, autonomous mode = even O presses, court clear)"
else echo "NOT READY: fix the FAIL lines"; fi
exit 0
