#!/bin/bash
# A/B CPU test of the static localisation stack (drive:=false, no car_control). $1 = label, $2 = ZED override yaml
cp ~/sar_reports/floor_calib.json /tmp/floor_calib.keep.json; trap "cp /tmp/floor_calib.keep.json ~/sar_reports/floor_calib.json" EXIT
source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/tour/env.sh
D=~/maps/logs_20261209; ZL=$D/cpu_ab_zed_$1.log; ML=$D/cpu_ab_stack_$1.log
setsid nohup bash -c "source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/tour/env.sh; exec ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2 publish_map_tf:=false ros_params_override_path:=$2" > $ZL 2>&1 < /dev/null &
ZPID=$!
for i in $(seq 40); do grep -qi "depth" $ZL 2>/dev/null && break; sleep 1; done; sleep 5
setsid nohup bash ~/maps/start_loc_test.sh > $ML 2>&1 < /dev/null &
SPID=$!
for i in $(seq 120); do grep -q "Poster detector:" $ML 2>/dev/null && break; sleep 1; done
sleep 20
top -b -d 30 -n 2 -o %CPU | awk '/^top -/{n++} n==2' | sed -n 7,20p > $D/cpu_ab_top_$1.txt
sleep 30
echo "=== $1  ($(grep -c . $ML) log lines)"
grep -E "Timing:" $ML | tail -5 | sed -E 's/.*Timing:/Timing:/'
grep -iE "fell behind|stale" $ML | tail -2 | cut -c1-160
cat $D/cpu_ab_top_$1.txt | awk '{printf "%6s %5s%% %s\n", $1, $9, $12}'
kill -TERM -- -$SPID 2>/dev/null; sleep 6; kill -TERM -- -$ZPID 2>/dev/null; sleep 5
kill -KILL -- -$SPID 2>/dev/null; kill -KILL -- -$ZPID 2>/dev/null
echo "left: $(ps -eo comm | grep -cE '[z]ed_wrapper|[m]ission|[a]mcl|[z]one_fix')"
