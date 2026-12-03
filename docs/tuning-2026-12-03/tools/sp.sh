#!/bin/bash
# sp.sh <mode> [ros args...] : safety checks, one drive_test run (safety stop ON), summary + speed_debug
source ~/tour/env.sh; source ~/ros2_ws/install/setup.bash
m=$1; shift
n=$(grep -c "Button 1 pressed" ~/tour/car_control.log)
[ $((n % 2)) -eq 0 ] || { echo "!! JOYSTICK mode (O pressed $n times) - press O once"; exit 1; }
p=$(timeout 6 ros2 topic info /cmd_vel | grep -oP "Publisher count: \K\d+")
[ "$p" = "0" ] || { echo "!! $p other /cmd_vel publishers"; exit 1; }
cd ~/tune
dbg=~/sar_reports/speed_debug_$(date +%H%M%S).csv
python3 ~/tune/spdlog.py 42 $dbg > /dev/null 2>&1 &
E=$!
timeout -s INT 40 python3 dt.py --ros-args -p mode:=$m -p distance:=3.0 -p duration:=15.0 -p camera_height:=0.18 \
  -p heading_kp:=0.5 -p heading_ki:=0.3 -p heading_i_limit:=0.15 -p steer_deadband:=0.0 "$@" 2>&1 \
  | grep -E "RESULT|STOP|Floor|Path clear|Traceback|Error" | uniq | sed -E "s/^\[[A-Z]+\] \[[0-9.]+\] \[drive_test\]: //"
timeout 4 ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{}" >/dev/null 2>&1
wait $E
f=$(ls -t ~/sar_reports/drive_test_*.csv | head -1); echo "log: $f"
awk -F, -v k=${EVERY:-5} 'NR>2 && (NR-3)%k==0 {printf "  t=%5.1fs v=%5.2f along=%5.2f cross=%+5.2f head_err=%+6.1fdeg steer=%+5.2f clear=%s\n", $1, $5, $4, $3, $2*57.3, $9, $10}' $f
tail -1 $f | awk -F, '{printf "  END t=%5.1fs along=%4.2fm cross=%+5.2fm head_err=%+5.1fdeg\n", $1, $4, $3, $2*57.3}'
n=$(($(wc -l < $dbg)-1)); echo "speed_debug: $n rows -> $dbg"; [ $n -gt 0 ] && awk -F, -v k=${EVERY:-5} 'NR==1 || (NR-2)%k==0 {print "  "$0}' $dbg | head -35; [ $n -gt 0 ] && awk -F, 'NR>1 {c[$9]++} END {printf "  throttle sent:"; for (t in c) printf " %s x%d", t, c[t]; print ""}' $dbg
