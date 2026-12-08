#!/bin/bash
# Laptop side of the live map: copy the car's ~/maps/live_map.png here every ~1.5 s.
#   bash pull_map.sh <car-ip>      then open live_map.html (in this folder) in a browser; it reloads the picture.
# Needs ssh key access to nvidia@<car-ip>. Ctrl-C to stop.
set -u
CAR=${1:?usage: pull_map.sh <car-ip>}
DIR=$(cd "$(dirname "$0")" && pwd)
while true; do
  scp -q -o ConnectTimeout=4 "nvidia@$CAR:maps/live_map.png" "$DIR/live_map.dl.png" 2>/dev/null \
    && mv "$DIR/live_map.dl.png" "$DIR/live_map.png"
  sleep 1.5
done
