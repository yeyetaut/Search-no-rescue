#!/bin/bash
# static stack (drive:=false, no car_control) with SAR_PROFILE_S, then print the profiles. $1 = name prefix to print (e.g. zf_)
cp ~/sar_reports/floor_calib.json /tmp/floor_calib.keep.json; trap "cp /tmp/floor_calib.keep.json ~/sar_reports/floor_calib.json" EXIT
source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/tour/env.sh
D=~/maps/logs_20261209; mkdir -p ~/maps/profiles; rm -f ~/maps/profiles/*.prof
setsid nohup bash ~/maps/start_zed.sh > $D/prof_zed.log 2>&1 < /dev/null &
ZPID=$!
for i in $(seq 40); do grep -qi "depth" $D/prof_zed.log 2>/dev/null && break; sleep 1; done; sleep 5
SAR_PROFILE_S=90 SAR_PROFILE_DIR=$HOME/maps/profiles setsid nohup bash ~/maps/start_loc_test.sh > $D/prof_stack.log 2>&1 < /dev/null &
SPID=$!
for i in $(seq 200); do [ $(ls ~/maps/profiles/*.prof 2>/dev/null | wc -l) -ge 5 ] && break; sleep 1; done
grep -E "Timing:" $D/prof_stack.log | tail -3 | sed -E 's/.*Timing:/Timing:/'
kill -TERM -- -$SPID 2>/dev/null; sleep 6; kill -TERM -- -$ZPID 2>/dev/null; sleep 5
kill -KILL -- -$SPID 2>/dev/null; kill -KILL -- -$ZPID 2>/dev/null
cd ~/maps/profiles && for f in profile_${1:-}*.prof; do echo "=========== $f"; python3 -c "
import pstats, sys
s = pstats.Stats('$f'); s.sort_stats('tottime').print_stats(22)" 2>&1 | grep -vE "^\s*$|Ordered by|List reduced" | sed -E 's#/home/nvidia/ros2_ws/(src|install)/sar_mission/[^ ]*sar_mission/##; s#/opt/ros/foxy/lib/python3.8/site-packages/##; s#/usr/lib/python3.8/##' | cut -c1-150; done
