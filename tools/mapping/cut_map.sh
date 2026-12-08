#!/bin/bash
# Rebuild the 7 Dec map from the nodes BEFORE the heading drift, then add loop closures and draw it.  Run ON THE CAR:
#   bash cut_map.sh [cut_node_id]
#
# Why: at ~12:34:50 the car spun at 190 and then 168 deg/s (map_watch "TURN SLOWER"). From then on the map draws the
# right-hand wall again at ~30 deg near the start box, so the ZED heading slipped. The first two laps (before the spins)
# already cover almost the whole arena. Without an argument, the cut is the last node 3 s before the first turn
# faster than 150 deg/s in the mapping log.
#
# Leaves the existing maps alone. Writes ~/maps/arena_premap_20261207_cut.db and ~/maps/render_cut.png.
# arena_premap_BEST.db is NOT changed: look at the render first, then  ln -sfn arena_premap_20261207_cut.db ~/maps/arena_premap_BEST.db
source /opt/ros/foxy/setup.bash      # before set -u: the ROS setup scripts read unset variables
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
M=~/maps
RAW=$M/arena_premap_20261207_1226_raw.db
LOG=$M/logs_20261207/map.log
OUT=$M/arena_premap_20261207_cut.db
WORK=$(mktemp -d)
[ -f "$RAW" ] || { echo "missing $RAW"; exit 1; }
[ ! -e "$OUT" ] || { echo "$OUT exists already: move it away first"; exit 1; }

# 1. where to cut
if [ $# -ge 1 ]; then
    CUT=$1
else
    T=$(sed -E 's/\x1b\[[0-9;]*m//g' "$LOG" | python3 -c '
import re, sys
for ln in sys.stdin:
    m = re.search(r"\[(\d+\.\d+)\] \[map_watch\]: TURN SLOWER \((\d+) deg/s\)", ln)
    if m and int(m.group(2)) >= 150:
        print(m.group(1)); break')
    [ -n "$T" ] || { echo "no fast turn found in $LOG: give the cut node id"; exit 1; }
    CUT=$(python3 -c "
import sqlite3
c = sqlite3.connect('file:$RAW?mode=ro', uri=True)
print(c.execute('select max(id) from Node where stamp < ?', ($T - 3.0,)).fetchone()[0])")
    [[ "$CUT" =~ ^[0-9]+$ ]] || { echo "no map node 3 s before the first fast turn ($T): give the cut node id"; exit 1; }
    echo "first fast turn at $(date -d @${T%.*} +%H:%M:%S): cutting after node $CUT"
fi
python3 -c "
import sqlite3
c = sqlite3.connect('file:$RAW?mode=ro', uri=True)
n, t0 = c.execute('select count(*), min(stamp) from Node').fetchone()
k, t1 = c.execute('select count(*), max(stamp) from Node where id <= $CUT').fetchone()
print(f'keeping {k} of {n} nodes, the first {t1 - t0:.0f} s of the run')"

# 2. realistic odometry uncertainty on a copy (the reprocess reads the input's links)
cp "$RAW" "$WORK/in.db"
python3 "$HERE/fix_odom_covariance.py" "$WORK/in.db" 0.03 0.035

# 3. rebuild from nodes 1..CUT
rtabmap-reprocess 2>&1 | grep -q -- '-stop ' || { echo "this rtabmap-reprocess has no -stop option: tell Claude"; exit 1; }
echo "reprocessing (a few minutes) ..."
rtabmap-reprocess -stop "$CUT" "$WORK/in.db" "$OUT" > $M/logs_20261207/cut_reprocess.log 2>&1 \
    || { echo "reprocess failed, see $M/logs_20261207/cut_reprocess.log"; exit 1; }

# 4. the reprocess writes fresh odometry links: fix them again, then look for loop closures over the whole cut map
python3 "$HERE/fix_odom_covariance.py" "$OUT" 0.03 0.035
rtabmap-detectMoreLoopClosures --uinfo -r 2.5 -a 45 -i 3 "$OUT" > $M/logs_20261207/cut_detect.log 2>&1
sed -E 's/\x1b\[[0-9;]*m//g' $M/logs_20261207/cut_detect.log | grep -E "Total added" | sed -E 's/.*\) //'
echo "rejected: $(grep -c 'Rejecting edge' $M/logs_20261207/cut_detect.log)"

# 5. how it looks (compare with render_raw.png / render_lc3.png)
rtabmap-export --poses --output_dir "$WORK/exp" "$OUT" > /dev/null 2>&1
python3 "$HERE/render_db.py" "$OUT" "$WORK/exp/$(basename "${OUT%.db}")_poses.txt" $M/render_cut.png
python3 -c "
import sqlite3
c = sqlite3.connect('file:$OUT?mode=ro', uri=True)
r = c.execute('select from_id, to_id from Link where type in (1,2,3,4)').fetchall()
print('revisit loop closures (>= 30 nodes apart):', len({(min(a, b), max(a, b)) for a, b in r if abs(a - b) >= 30}))"
rm -rf "$WORK"
echo "done: $OUT  (BEST.db unchanged)"
