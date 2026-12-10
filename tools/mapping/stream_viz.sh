#!/bin/bash
# Laptop side of loc_viz over ONE ssh connection (pull_viz.sh opens a new one per picture: ~4 s each from Windows,
# which has no ssh connection sharing). The car sends ~/maps/loc_viz.jpg as one base64 line whenever it changes
# (checked 4x a second); this writes it to loc_viz.jpg for loc_viz.html. Reconnects if the link drops.
#   bash stream_viz.sh [ssh host = car] [extra ssh options, e.g. -o HostName=10.163.255.224]
set -u
HOST=${1:-car}; shift || true
DIR=$(cd "$(dirname "$0")" && pwd)
while true; do
  ssh -o ConnectTimeout=8 -o ServerAliveInterval=10 "$@" "$HOST" '
    f=~/maps/loc_viz.jpg; last=""
    while true; do
      m=$(stat -c %Y.%s "$f" 2>/dev/null)
      if [ -n "$m" ] && [ "$m" != "$last" ]; then last=$m; base64 -w0 "$f"; echo; fi
      sleep 0.25
    done' 2>/dev/null |
  while IFS= read -r line; do
    printf '%s' "$line" | base64 -d > "$DIR/loc_viz.dl.jpg" 2>/dev/null && mv -f "$DIR/loc_viz.dl.jpg" "$DIR/loc_viz.jpg"
  done
  sleep 2
done
