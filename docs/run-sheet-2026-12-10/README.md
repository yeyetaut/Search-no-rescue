# Run sheet for an agent driving the car (10 Dec 2026)

You are helping the team run the RC car in the squash-court arena. The user is at the arena next to the car and is
waiting on you, so be quick and batch things. Read the **"How to work with the car"** section of `CLAUDE.md`
first: this sheet only adds the run procedure and today's lessons.

Code state: `main` = `feature/cone-landmarks` = **9b99366**, and the car's `~/ros2_ws/src/sar_mission` has exactly
these files (md5-checked at ~13:10). If you or anyone changes code, see "Deploying a fix" below.

## Hard rules

1. **Nothing that moves the car starts before the user says "go".** "The car is placed" is not a go. A go is good
   for one run; a crashed or restarted run needs a fresh one unless the user clearly asks for the restart
   ("restart round 2").
2. **One ssh round trip per question.** The hotspot is slow (2–20 s per call). Put everything in one command or
   heredoc. For general state, use `ssh car 'bash -s' < tools/car_status.sh`.
3. **Stop a run with its whole process group**, never single nodes (see "Stopping"). On 10 Dec a Ctrl-C that
   reached only map_server/AMCL left the mission driving with no map.
4. **Never `pkill -f` / `pgrep -f`** with a pattern that also appears in your own ssh command line, because it
   kills your session. Find PIDs first, then kill by number, or use the `[x]yz` bracket trick.
5. **Other Claude sessions may be editing the same worktree** (`../sar_zone_wt`). Check `ListAgents`, then message
   them which files you are taking, and say when you're done. On 10 Dec a half-copied pair of files from two sessions
   crashed the mission node at launch (`unexpected keyword argument 'skyline_lost'`).

## Before a run (one ssh)

- **Reach the car:** `ssh car` (mDNS `nvidia-desktop.local`). If it doesn't resolve, the **Mac has probably fallen
  off the phone hotspot onto campus Wi-Fi** (Mac IP `10.32.x.x`). Ask the user to rejoin the hotspot. The fallback is
  `ssh -o HostName=<ip> car` (host part `.224`; 10 Dec it was `10.44.58.224`).
- **Base stack:** these must be running: `zed_wrapper`, `micro_ros_agent`, `car_control_test` (`car_status.sh` lists
  them). If not, start them with `~/maps/start_zed.sh`, `~/maps/start_agent.sh` (then ask the user to press the
  Arduino RESET), then `~/maps/start_car.sh`, each detached:
  `setsid nohup bash ~/maps/start_X.sh > ~/maps/logs_$(date +%Y%m%d)/X.log 2>&1 < /dev/null &`
- **CPU hogs:** check `top`, and fix them. On 10 Dec the driving loop "fell behind" 10× in one run because of these:
  - `joy_node` at ~80 % when no gamepad is plugged in (no `/dev/input/js*`): `kill -KILL <pid>` (it ignores TERM).
    Without it the controller's O toggle is gone until car_control is restarted.
  - `polkitd` at ~50 %: caused by desktop apps. Close any open GNOME Settings window on the car (ask the user), and
    kill `nvpmodel_indicator`, `update-notifier` and `tracker-miner-fs` (they're user-owned and harmless).
- **Ask the user, all in one message:** the start zone, which way the car faces, which tour, whether car_control is
  in autonomous mode (an even number of O presses), and whether the court is clear of people and other cars. People
  on the court hide the walls and wreck localisation (run 1 on 10 Dec). Then wait for "go".

## Starting a run

Tour runs (the vantage-point tours in `~/maps/short_tours.yaml`; repo copy `tools/car/short_tours.yaml`):

```
ssh car 'L=~/maps/logs_$(date +%Y%m%d)/tour_$(date +%H%M%S).log; setsid nohup bash ~/maps/start_tour.sh <tour> <zone> <yaw_deg> > $L 2>&1 < /dev/null & sleep 1; echo $L; echo pgid $(ps -o pgid= -p $!)'
```

- `<tour>` is red, green, blue or yellow (the visit order). `<zone>` is the start zone. `<yaw_deg>` is in the arena
  frame (0 = +x towards the right wall, 90 = +y towards the front wall). 999 means facing the court centre (the
  default, recommended by the 10 Dec note in `start_run.sh`). The 10 Dec runs used `yellow yellow 90`, which faces
  blue.
- At each vantage point the car turns to the yaml heading (within 15°, giving up after 20 s), then **dwells 1.5 s
  still**. Still frames measured about **2× sharper** than moving ones. Env `HEADINGS=0` turns headings off and
  `DWELL=<s>` changes the dwell. The car stops when the tour is done (`MISSION DONE`). There is no exit drive, and the
  time budget is disabled (15 min hard stop).
- **Save the pgid it prints.** You need it to stop the run.

Competition run (full mission with exit): `~/maps/start_run.sh <zone> [yaw_deg]` (see the header of
`tools/car/start_run.sh` for START_X/START_Y/ANSWER_* env).

Zone centres (arena frame, m): yellow (2.81, −4.33), blue (2.81, 4.33), green (−2.81, 4.33), red (−2.81, −4.33).
Court x ±3.19, y ±4.86. The tour yaml is in the court-corner frame; `start_tour.sh` subtracts (3.19, 4.86).

## Watching a run

Use a Monitor on the log, filtered, never `ros2 topic echo`:

```
ssh car 'tail -n +1 -F <log>' 2>&1 | grep -v --line-buffered "EKF differs" | grep -E --line-buffered "AMCL has the start|State |Reached waypoint|dwell at waypoint|moved .*heading kept|skipping|Stuck|LOST|recovered after|gave up waiting|No path|resetting AMCL|MISSION DONE|Traceback|Error|died|Assertion"
```

Drop "EKF differs" first: it contains the word "recovered" and fires every 5 s.

- **Visualizer (laptop):** `bash tools/mapping/pull_viz.sh car`, then open `tools/mapping/loc_viz.html` (updates every
  1 s). Use `car`, not the IP: the laptop's known_hosts only has the car's key under its old IPs.
- **Normal rates on the car:** control 10/s, depth ~8/s, posters ~2.9/s (`perception_hz: 3`), zone/cone checks
  ~2/s, AMCL every 5 cm / 6°. Check them on the `Timing:` log line.

## Stopping

```
ssh car 'bash ~/premap/stop_car.sh; kill -INT -<pgid>; sleep 6; P=$(ps -eo pid=,pgid= | awk "\$2==<pgid>{print \$1}"); [ -n "$P" ] && kill -TERM $P; sleep 3; P=$(ps -eo pid=,pgid= | awk "\$2==<pgid>{print \$1}"); [ -n "$P" ] && kill -KILL $P; echo left $(ps -eo pgid= | grep -cw <pgid>)'
```

`stop_car.sh` stops the mission node first (TERM, then KILL, plus zero `/cmd_vel`): it ignores SIGINT, and a SIGINT to
the group alone stops only map_server, AMCL and the lifecycle manager while the mission drives on (10 Dec tour_150912).
Several other nodes ignore SIGINT too, which is why there's a TERM, then KILL fallback. `left 0` means it's done. car_control then
logs "No cmd_vel – stopping". Stop the launch after `MISSION DONE` too: the other nodes keep running otherwise.

## After a run: summary in one ssh

```
L=<log>; echo "LOST $(grep -c 'LOST:' $L)  AMCL resets $(grep -c 'resetting AMCL' $L)  cone fixes $(grep -c 'LANDMARK cone.*accepted' $L)  fell behind $(grep -c 'fell behind' $L)  stuck $(grep -c Stuck $L)"; grep -E 'Reached waypoint|skipping|MISSION DONE' $L
```

The run's recording is `~/maps/loc_sessions/<date_time>/` (`session.jsonl` with EKF/AMCL poses and state every
~0.3 s, `frames/*.jpg` every ~3.5 s). To find where the pose went wrong, print EKF vs AMCL heading over time from the
`state` rows. Look at 3–6 frames (~60 KB each) around the event to see what the camera really saw.

## Deploying a fix (laptop → car)

1. Run the full suite on the laptop: `cd sar_mission && python3 -m pytest test -q`. Also run the Python 3.8 syntax
   check (`ast.parse(..., feature_version=(3, 8))`), because the car runs 3.8.
2. Back up on the car: `tar -cf ~/sar_mission_backups/before_<what>_$(date +%H%M).tar <files>`.
3. Copy **all files that belong together** in one tar. `scp` the tar, then untar on the car. Streaming
   `tar | ssh tar` hangs if the session drops. In zsh, a `$F` file list doesn't word-split, so run it under `bash -c`.
4. **Verify:** compare md5 laptop vs car, then on the car run `python3 -c "import sar_mission.mission_node,
   sar_mission.zone_fix"` (this catches the cross-file mismatch that crashed run 2's first launch), then the new tests.
5. Python changes need no rebuild (symlink install). A new entry point needs
   `colcon build --symlink-install --packages-select sar_mission`.
6. Commit/push only when the user asks: `git push origin feature/cone-landmarks` and
   `git push origin feature/cone-landmarks:main`. Check `gh auth status` shows **yeyetaut** first.

## Results so far (10 Dec, yellow tour from yellow facing blue)

| Run | Log | Reached | Time | LOST | Notes |
|---|---|---|---|---|---|
| 1 | `tour_123213.log` | 0/9 | stopped ~3:30 | 5 | People on court → skyline "lost". AMCL jumped 2.5 m. Our inside-wall reset re-seeded AMCL at its own wrong spot (off the court). Lost-recovery adopted it → the car believed it was on the mirror (yellow) side while near red. |
| 2 (first try) | `tour_123955.log` | — | — | — | Crashed at launch: half-copied files from two sessions (`skyline_lost`). |
| 2 | `tour_124337.log` | 7/9 | 3:06 | 0 | Skyline-lost off, off-court reset fix. Skipped C4 + M2: pinned by a cone after C1, 0 m behind. |
| 3 | `tour_125049.log` | **9/9** | 2:39 | 0 | Same code. R1 inside INJURED's no-go circle → "No path", reached reactively. Exit latched GREEN at 51 s from a SAFE poster. |

Fixes since run 3 (in 9b99366, **not yet driven**): headings + dwell, forward escape when boxed in, waypoints moved
out of standee circles, cones no longer read as red mats, wider mat grid, cone tip-only range, yellow mat HSV. In
run 4's log, check for: `dwell at waypoint`, `moved … heading kept`, `CONES … tip only`, few or no `ZONE red` lines
while cones are in view, and more `LANDMARK cone … accepted` than run 2's 22.

## Open issues

- **The car steers by AMCL** (`pose_ekf: shadow`). AMCL was inside a box 8× and 2–3 m off the EKF in run 2.
  `pose_ekf: drive` is an untried option. Ask the user before changing it.
- **Exit sign:** `ExitLatch` takes the first colour seen. The same spot read red, blue and green star across runs.
  How to identify the real exit sign is an open question to the user.
- **Camera pitch calibration** seems 0.5–1° off: the cone base reads nearer than the tip beyond 2.5 m. The start-up
  floor fit gave h 0.184 m (it's 0.147). Start with plain floor in front of the camera.
- **Floor-colour check** reports an obstacle at −35° to −50°, 0.55–0.76 m almost everywhere (red court lines or a
  cone?), which pushes the car into "avoid".
- **`polkitd` is still ~22 %** after closing the helpers. Needs sudo to trace.
