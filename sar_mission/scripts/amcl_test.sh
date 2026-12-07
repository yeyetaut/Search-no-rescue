#!/bin/bash
# Localise on the drawn court map (AMCL), all in one: clean rebuild, ZED, camera check, Arduino + car_control,
# map_server + AMCL + mission node + rviz, and a bag of the run. Ctrl-C stops everything. Run on the car:
#
#   bash ~/ros2_ws/src/sar_mission/scripts/amcl_test.sh <zone> <heading_deg> [test|patrol|run]
#
#   zone:        red | blue | green | yellow - where the car stands now
#   heading_deg: where it faces, arena frame: -90 = towards the back wall, 90 = front wall,
#                0 = towards blue/yellow, 180 = towards green/red, 999 = towards the court centre
#   test   (default) localisation only: the car never drives itself, drive it with the controller
#   patrol the car drives config/patrol_example.yaml, then to the exit zone
#   run    the full mission (coverage search, then exit)
#
# e.g.  bash ~/ros2_ws/src/sar_mission/scripts/amcl_test.sh blue -90
ZONE=${1:-}
YAW=${2:-999}
MODE=${3:-test}
case "$ZONE" in red|blue|green|yellow) ;; *) sed -n '2,15p' "$0"; exit 1 ;; esac
case "$MODE" in test|patrol|run) ;; *) echo "mode must be test, patrol or run"; exit 1 ;; esac

source /opt/ros/foxy/setup.bash                       # before set -u: the ROS setup scripts read unset variables
[ -f ~/tour/env.sh ] && source ~/tour/env.sh          # Fast DDS over UDP (3 Dec discovery fix)

echo "== 0. Build sar_mission (clean)"
cd ~/ros2_ws || exit 1
rm -rf build/sar_mission install/sar_mission          # stale build output breaks --symlink-install builds
if ! colcon build --symlink-install --packages-select sar_mission > /tmp/sar_build.log 2>&1; then
    tail -30 /tmp/sar_build.log; echo "BUILD FAILED (full log /tmp/sar_build.log)"; exit 1
fi
source ~/ros2_ws/install/setup.bash
set -u
SHARE=$(ros2 pkg prefix sar_mission)/share/sar_mission
STAMP=$(date +%Y%m%d_%H%M)
LOGS=~/sar_reports/amcl_$STAMP
mkdir -p "$LOGS"
export DISPLAY=${DISPLAY:-:0}
PGIDS=()

start() {   # start <name> <command...>: own process group, output to $LOGS/<name>.log
    local name=$1; shift
    setsid bash -c "$*" > "$LOGS/$name.log" 2>&1 < /dev/null &
    PGIDS+=("$!")
    echo "  started $name (log $LOGS/$name.log)"
}

stop_all() {
    echo "Stopping everything ..."
    for ((i=${#PGIDS[@]}-1; i>=0; i--)); do kill -INT -- -"${PGIDS[i]}" 2>/dev/null; done
    sleep 5
    for p in "${PGIDS[@]}"; do kill -TERM -- -"$p" 2>/dev/null; done
    sleep 2
    for p in "${PGIDS[@]}"; do kill -KILL -- -"$p" 2>/dev/null; done
    echo "Logs and bag: $LOGS"
}

ask() { read -r -p "$1 [Enter] " _; }
trap 'echo; stop_all; exit 1' INT

echo "== 1. Camera"
if ros2 node list 2>/dev/null | grep -q zed_node; then
    echo "A ZED node is already running: stop it first (Ctrl-C in its terminal)."; exit 1
fi
start zed "ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2 publish_map_tf:=false \
    ros_params_override_path:=$SHARE/config/zed_mapping.yaml"
echo "  waiting for the ZED (about 20 s) ..."
sleep 20

echo "== 2. Camera check (car still, in the $ZONE zone)"
HEIGHT=
while true; do
    OUT=$(ros2 run sar_mission camera_check 2>&1); OK=$?
    echo "$OUT" | grep -v '^CAMERA_HEIGHT='
    HEIGHT=$(echo "$OUT" | sed -n 's/^CAMERA_HEIGHT=//p')
    [ $OK -eq 0 ] && break
    read -r -p "Fix that and press Enter to check again, or type 'skip' to go on: " a
    [ "$a" = skip ] && break
done
HEIGHT=${HEIGHT:-0.15}
echo "  camera height $HEIGHT m"

echo "== 3. Car"
start agent "ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyACM0"
sleep 3
ask "Press RESET on the Arduino, wait 3 s."
start car "ros2 launch car_control car_control.launch.py"
sleep 5
if [ "$MODE" = test ]; then
    ask "Press O ONCE on the controller (controller mode). Check the wheels answer the sticks, put the car back in the $ZONE zone facing $YAW deg."
else
    ask "Put the car back in the $ZONE zone facing $YAW deg. car_control must be in AUTONOMOUS mode. The car will DRIVE."
fi

echo "== 4. Map + AMCL ($MODE)"
xset q > /dev/null 2>&1 && RVIZ=true || { RVIZ=false; echo "  no desktop on $DISPLAY: rviz not opened"; }
ARGS="start_zone:=$ZONE start_yaw_deg:=$YAW camera_height:=$HEIGHT rviz:=$RVIZ"
case "$MODE" in
    test)   ARGS="$ARGS drive:=false" ;;
    patrol) ARGS="$ARGS params_file:=$SHARE/config/patrol_example.yaml" ;;
esac
start amcl "ros2 launch sar_mission png_map.launch.py $ARGS"
start bag "ros2 bag record -o $LOGS/bag /tf /tf_static /sar/scan /zed/zed_node/odom /amcl_pose /particlecloud /map /initialpose"
echo "  Watching for: 'AMCL has the start pose'. Ctrl-C here to stop everything."
[ "$MODE" = test ] && echo "  Then drive slowly with the controller; in rviz the scan should sit on the walls and boxes."
tail -n +1 -F "$LOGS/amcl.log" 2>/dev/null | grep --line-buffered -E \
    "AMCL has the start pose|Initial pose|Map received|Reached waypoint|State |ERROR|Error|process has died|Traceback|drive: false" \
    | sed -u -E 's/^\[[a-z_]+-[0-9]+\] //; s/\[[0-9]+\.[0-9]+\] //'
