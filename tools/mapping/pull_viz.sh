#!/bin/bash
# Laptop side of loc_viz (sar_mission/loc_viz.py, launch viz:=true): copy the car's ~/maps/loc_viz.jpg here every ~2 s.
#   bash pull_viz.sh <car-ip>      then open loc_viz.html (in this folder) in a browser; it reloads the picture.
# Needs ssh key access to nvidia@<car-ip>. Ctrl-C to stop. ~100 KB a picture: fine on the hotspot (~160 KB/s).
set -u
CAR=${1:?usage: pull_viz.sh <car-ip>}
DIR=$(cd "$(dirname "$0")" && pwd)
while true; do
  scp -q -o ConnectTimeout=4 "nvidia@$CAR:maps/loc_viz.jpg" "$DIR/loc_viz.dl.jpg" 2>/dev/null \
    && mv "$DIR/loc_viz.dl.jpg" "$DIR/loc_viz.jpg"
  sleep 2
done
