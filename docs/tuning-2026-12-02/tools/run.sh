#!/bin/bash
# run.sh <mode> [extra ros args...]   e.g. run.sh straight -p heading_kp:=0.5
source ~/pid_run/env.sh
m=$1; shift
n=$(grep -c "Button 1 pressed" ~/pid_run/car_today.log)
[ $((n % 2)) -eq 0 ] || { echo "!! car_control is in JOYSTICK mode (O pressed $n times) - press O once"; exit 1; }
p=$(timeout 5 ros2 topic info /cmd_vel | grep -oP "Publisher count: \K\d+")
[ "$p" = "0" ] || { echo "!! $p other /cmd_vel publishers"; exit 1; }
cd ~/tune
timeout -s INT 30 python3 dt.py --ros-args -p mode:=$m -p speed:=0.6 -p distance:=3.0 -p duration:=15.0 -p camera_height:=0.15 -p steer_deadband:=0.0 -p steer_hold_time:=0.0 -p steer_alpha:=1.0 "$@" 2>&1 | grep -E "RESULT|STOP|Not starting|Traceback|Error" | sed -E "s/^\[[A-Z]+\] \[[0-9.]+\] \[drive_test\]: //"
timeout 4 ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "{}" >/dev/null 2>&1
f=$(ls -t ~/sar_reports/*.csv | head -1); echo "log: $f"
awk -F, "NR>2 && (NR-3)%10==0 {printf \"  t=%5.1fs head_err=%+6.1fdeg cross=%+5.2fm along=%4.2fm v=%4.2f steer=%+5.2f\n\", \$1, \$2*57.3, \$3, \$4, \$5, \$9}" $f
tail -1 $f | awk -F, "{printf \"  END t=%5.1fs head_err=%+6.1fdeg cross=%+5.2fm along=%4.2fm\n\", \$1, \$2*57.3, \$3, \$4}"
