#!/bin/bash
# Pull a localisation test session from the car (loc_viz's record: ~/maps/loc_sessions/<time>/) and print the report.
#   bash tools/mapping/pull_session.sh [car-ip|car] [session name] [--no-frames]
# Default: the newest session. Lands in ~/Desktop/Term 7/Mobile Robotics/maps/loc_sessions/<time>/ with the car's
# ~/maps/posters_expected.json beside it. ~100 KB a frame at ~160 KB/s on the hotspot: --no-frames for numbers only.
set -euo pipefail
HOST=${1:-car}; NAME=${2:-}; FRAMES=1
for a in "$@"; do [ "$a" = "--no-frames" ] && FRAMES=0; done
[ "$NAME" = "--no-frames" ] && NAME=""
[ "$HOST" = "--no-frames" ] && HOST=car
SSH=(ssh car); [ "$HOST" != "car" ] && SSH=(ssh -o HostName="$HOST" car)
HERE=$(cd "$(dirname "$0")" && pwd)
DEST="$HERE/../../../maps/loc_sessions"
mkdir -p "$DEST"
"${SSH[@]}" "bash -s" <<REMOTE | tar -xf - -C "$DEST"
set -e
cd ~/maps/loc_sessions
N="$NAME"; [ -n "\$N" ] || N=\$(ls -1 | sort | tail -1)
cp ~/maps/posters_expected.json "\$N/" 2>/dev/null || true
if [ $FRAMES = 1 ]; then tar -cf - "\$N"; else tar -cf - --exclude="\$N/frames" "\$N"; fi
REMOTE
S=$(ls -1d "$DEST"/*/ | sort | tail -1)
[ -n "$NAME" ] && S="$DEST/$NAME/"
echo "session: $S"
python3 "$HERE/loc_report.py" "$S" $([ $FRAMES = 1 ] && echo --skyline)
