#!/bin/bash
# Pre-map the arena by driving the car with the controller. Run on the car, from a terminal on its desktop
# (rviz opens there) or over ssh:
#   bash ~/ros2_ws/src/sar_mission/scripts/manual_map.sh
# It starts the ZED, checks the camera (tilt, height, depth rate), starts the Arduino link and car_control,
# then RTAB-Map + rviz + map_watch. Nothing in it drives the car. Ctrl-C when you're back at the start: the map is
# saved, everything is stopped and the map is checked. Steps and driving tips: docs/manual-mapping-2026-12-04.
source /opt/ros/foxy/setup.bash                       # before set -u: the ROS setup scripts read unset variables
source ~/ros2_ws/install/setup.bash
[ -f ~/tour/env.sh ] && source ~/tour/env.sh          # Fast DDS over UDP (3 Dec discovery fix)
set -u
SHARE=$(ros2 pkg prefix sar_mission 2>/dev/null)/share/sar_mission
[ -d "$SHARE/config" ] || { echo "sar_mission isn't built: cd ~/ros2_ws && colcon build --packages-select sar_mission"; exit 1; }
STAMP=$(date +%Y%m%d_%H%M)
DB=~/maps/arena_premap_$STAMP.db
LOGS=~/maps/logs_$STAMP
mkdir -p ~/maps "$LOGS"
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
}

ask() { read -r -p "$1 [Enter] " _; }
trap 'echo; stop_all; exit 1' INT        # Ctrl-C before mapping starts: stop what was started

echo "== 1. Camera"
if ros2 node list 2>/dev/null | grep -q zed_node; then
    echo "A ZED node is already running: stop it first (it may have the wrong settings)."; exit 1
fi
start zed "ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2 publish_map_tf:=false \
    ros_params_override_path:=$SHARE/config/zed_mapping.yaml"
echo "  waiting for the ZED (about 20 s) ..."
sleep 20

echo "== 2. Camera check"
ask "Put the car in the start zone, facing open floor, and don't touch it."
while true; do
    OUT=$(ros2 run sar_mission camera_check 2>&1); OK=$?
    echo "$OUT" | grep -v '^CAMERA_HEIGHT='
    HEIGHT=$(echo "$OUT" | sed -n 's/^CAMERA_HEIGHT=//p')
    [ $OK -eq 0 ] && break
    read -r -p "Fix that and press Enter to check again, or type 'skip' to map anyway: " a
    [ "$a" = skip ] && break
done
HEIGHT=${HEIGHT:-0.15}
echo "  RTAB-Map will use camera height $HEIGHT m"

echo "== 3. Car (controller)"
start agent "ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyACM0"
sleep 3
ask "Press RESET on the Arduino, wait 3 s."
start car "ros2 launch car_control car_control.launch.py"
sleep 5
ask "Press O ONCE on the controller (controller mode). Check the wheels answer the sticks, then put the car back."

echo "== 4. Mapping"
xset q > /dev/null 2>&1 && RVIZ=true || { RVIZ=false; echo "  no desktop on $DISPLAY: rviz not opened"; }
start map "ros2 launch sar_mission live_slam.launch.py mission:=false rviz:=$RVIZ camera_height:=$HEIGHT \
    database_path:=$DB sigterm_timeout:=30 sigkill_timeout:=30"
MAP_PGID=${PGIDS[-1]}
trap 'echo; echo "Saving the map ..."; kill -INT -- -$MAP_PGID 2>/dev/null' INT
echo "  map: $DB"
echo "  Drive now. Stop ~2 s every metre, turn slowly, stay ~1 m off plain walls, finish at the start facing"
echo "  the way you started. Ctrl-C here when done. Advice from map_watch:"
setsid bash -c "tail -n 0 -F '$LOGS/map.log' 2>/dev/null | grep --line-buffered -E 'map_watch|process has died' \
    | sed -u -E 's/^\[map_watch-[0-9]+\] //; s/\[[0-9]+\.[0-9]+\] //; s/\[map_watch\]: //'" &
TAIL=$!
while kill -0 "$MAP_PGID" 2>/dev/null; do sleep 1; done      # until the launch has exited (map saved)
kill -- -"$TAIL" 2>/dev/null
trap - INT
stop_all
echo "== 5. Map check"
if [ -f "$DB" ]; then ros2 run sar_mission map_check "$DB"; else echo "No database at $DB: see $LOGS/map.log"; fi
echo "Logs: $LOGS"
