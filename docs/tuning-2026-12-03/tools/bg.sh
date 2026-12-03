#!/bin/bash
# bg.sh <command...> : run detached (survives ssh drops), wait up to 90 s, print its output
out=~/tune/last.out
setsid nohup bash -c "$*" > $out 2>&1 < /dev/null &
pid=$!
for i in $(seq 1 180); do kill -0 $pid 2>/dev/null || break; sleep 0.5; done
kill -0 $pid 2>/dev/null && echo "(still running after 90 s, pid $pid)"
cat $out
