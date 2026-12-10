# Run sheet: competition day (11 Dec 2026)

You are helping the team run the RC car in the squash-court arena on the scored day. The user is next to the car and
waiting on you, so be quick and batch things. Read **"How to work with the car"** in `CLAUDE.md` first. This sheet
replaces `docs/run-sheet-2026-12-10/README.md`; that one still has the 10 Dec run history.

**Code state:** `main` = `feature/cone-landmarks` = **f860efb**. The car's `~/ros2_ws/src/sar_mission` is that
commit, md5-checked on 10 Dec ~21:05. `~/maps/expected_md5.txt` is the manifest that `preflight.sh` checks against.

## Hard rules

1. **Nothing that moves the car starts before the user says "go".** "The car is placed" is not a go. A go covers
   one run. A crashed or restarted run needs a fresh go unless the user clearly asks for the restart.
2. **One ssh round trip per question.** The hotspot takes 2–20 s per call.
3. **Stop a run with its whole process group, `stop_car.sh` first** (see "Stopping"). The mission node ignores
   SIGINT and keeps driving.
4. **Never use `pkill -f` / `pgrep -f`** with a pattern that also appears in your own ssh command line.
5. **Never relaunch anything after the scored run** until the judges have read `~/sar_reports/answers.csv`. Every
   launch moves that file aside (`answers_<time>.csv`) and starts an empty one. This includes `preflight.sh`-style
   checks that start the mission node, localisation checks and tours.
6. **Never set `EXIT_COLOR` (or `fallback_exit_color`) in the scored run.** The exit must come from the sign.
   Typing in the colour counts as hardcoding and can void the exit points. It is fine in warm-up tests.
7. **Other Claude sessions may edit `../sar_zone_wt`.** Check `ListAgents` before changing files.
8. **Code freeze.** Change only what a warm-up run shows is broken. Then deploy it the way "Deploying a fix" says,
   including `make_manifest.sh`.

## Scoring facts that drive the procedure

- The clock starts when the car **first moves**. Full time points for an exit within 5 min, then a linear drop to
  half at 10 min. The run ends at 10 min.
- **The exit counts only with all four wheels on the exit mat.**
- Answers: `~/sar_reports/answers.csv`, one `CLASS, x, y` line per target, in **whole cm** in the judges' frame:
  - origin at the red corner (where the red mat's corner meets the two walls);
  - +x along the short edge towards yellow (638, 0);
  - +y along the long edge towards green (0, 972); blue is (638, 972).
  The code writes this itself (`answer_frame: court_corner`). Off-court answers are clamped 5 cm inside the walls.
- −5 per hand reorientation, −1 per bump. Only the **last** run of the 13-min session is scored.

## Before the session (no driving)

1. **Power.** Use a fully charged pack, with a spare in the bag. Weak packs caused the 0 m/s stalls on 10 Dec
   (v = 0.5 commanded, nothing moved for 23 s). Charge the hotspot phone too.
2. **Reach the car:** `ssh car`. If that fails, the Mac is probably on campus Wi-Fi (Mac IP `10.32.x.x`): ask the user
   to rejoin the hotspot. Fallback: `ssh -o HostName=<subnet>.224 car`. Scan the hotspot /24 for port 22 if needed.
3. **Base stack.** Start each one detached:
   `setsid nohup bash ~/maps/start_X.sh > ~/maps/logs_$(date +%Y%m%d)/X.log 2>&1 < /dev/null &`
   - `start_zed.sh`
   - `start_agent.sh`, then ask the user to press the **Arduino RESET**
   - `start_car.sh`
4. **Preflight:** `ssh car 'bash ~/maps/preflight.sh'`. It is read-only and prints one PASS/WARN/FAIL table:
   base stack, Arduino, CPU hogs, code md5 vs manifest, model/map/scripts, floor calibration, sensor rates. Fix
   every FAIL.
   - `joy_node` with no gamepad: `kill -KILL <pid>` (it ignores TERM).
   - polkitd high: ask the user to close any GNOME Settings window on the car. Kill `update-notifier`,
     `tracker-miner-fs` and `nvpmodel_indicator`.
5. **Ask the user all of these in ONE message:**
   - start zone and which way the car faces;
   - car_control in autonomous mode (an even number of O presses);
   - court clear of people;
   - **nobody walking behind the glass back wall** (see "Known risks");
   - where the star (exit-sign) poster is;
   - **the measured mat size** and **the gap from each right-hand mat to the right wall** (tape measure; see
     "Exit dock").

## Warm-up runs (each needs "go")

### 1. Exit dock test (about 1 min each): do this first

```
ssh car 'L=~/maps/logs_$(date +%Y%m%d)/exittest_$(date +%H%M%S).log; setsid nohup bash ~/maps/start_exit_test.sh <start zone> <exit colour> [yaw_deg] [m1|m2] > $L 2>&1 < /dev/null & sleep 1; echo $L; echo pgid $(ps -o pgid= -p $! | tr -d " ")'
```

- What it does: drives to M1 (or M2), then to a staging point 1.2 m out from the given mat, turns to face the mat,
  and drives straight in. It reports `MISSION DONE` when the whole car is 8 cm inside the mat and the camera is
  within 15 cm of the mat centre. Star votes are off.
- Suggested pair: `yellow blue` (right-hand mat), then `red green` (left-hand mat).
- **Ask the user: are all four wheels on the mat?**
- Log lines to expect: `heading to BLUE exit via ...`, `Waypoint N heading: facing ...`,
  `Exit dock: straight in to the zone centre`, `MISSION DONE`.

### 2. Scored-run rehearsal

`start_scored.sh` with the real settings (see below). If turning to face each vantage point and pausing there
causes trouble, run it again with `HEADINGS=0` in front. That is closest to the 12:50 run on 10 Dec, the one that
reached 9/9 vantage points. Keep whichever goes round cleanly.

## The scored run

```
ssh car 'L=~/maps/logs_$(date +%Y%m%d)/scored_$(date +%H%M%S).log; setsid nohup bash ~/maps/start_scored.sh <zone> [yaw_deg] > $L 2>&1 < /dev/null & sleep 1; echo $L; echo pgid $(ps -o pgid= -p $! | tr -d " ")'
```

- **Launch at least 60 s before the user's go.** YOLO is ready about 57 s after launch, AMCL takes the start pose
  after about 6 s, and the car doesn't move before both. The clock starts when the car moves, not at launch.
- `<zone>` is the start zone. `[yaw_deg]` is in the arena frame: 0 = +x towards the right wall, 90 = +y towards the
  front wall, 999 = facing the court centre (default). The 9/9 run was `yellow 90`.
- **After a restart:** put `TIME_AVAILABLE=<seconds left in the 13-min session>` in front, and every deadline moves
  earlier.
- **What it does:**
  - drives the short tour for that zone (`~/maps/short_tours.yaml`);
  - looks for posters and stars the whole time;
  - **leaves for the exit when the time left only just covers the drive there (in the zone by 540 s)**; stops
    searching at 480 s;
  - route done with no star yet: looks at the SAFE posters again instead of guessing;
  - **guesses the exit zone at 540 s** if no star was seen; **hard stop at 590 s**.
- **Exit colour** (`exit_vote: majority`):
  - stars are counted only while driving (not while it waits at the start);
  - when it's time to leave, it takes the colour with the most votes (at least 5);
  - log: `saw <colour> star (votes: ...)`, then `EXIT SIGN by majority vote: <COLOUR>`.

## Watching a run

Use a Monitor on the log, filtered. Never `ros2 topic echo`.

```
ssh car 'tail -n +1 -F <log>' 2>&1 | grep -v --line-buffered "EKF differs" | grep -E --line-buffered "AMCL has the start|State |Reached waypoint|heading:|skipping|Stuck|LOST|recovered after|gave up waiting|No path|resetting AMCL|saw .* star|EXIT SIGN|heading to [A-Z]+ exit|Exit dock|Time budget|MISSION DONE|Traceback|Error|died|Assertion"
```

- Visualiser: `bash tools/mapping/pull_viz.sh car`, then open `tools/mapping/loc_viz.html`.
- Normal rates: control 10/s, depth ~8/s, posters ~2.9/s (the `Timing:` line).

## Stopping

```
ssh car 'bash ~/premap/stop_car.sh; kill -INT -<pgid>; sleep 6; P=$(ps -eo pid=,pgid= | awk "\$2==<pgid>{print \$1}"); [ -n "$P" ] && kill -TERM $P; sleep 3; P=$(ps -eo pid=,pgid= | awk "\$2==<pgid>{print \$1}"); [ -n "$P" ] && kill -KILL $P; echo left $(ps -eo pgid= | grep -cw <pgid>)'
```

- Type the pgid in as a number. On 10 Dec a pgid read with `ps -o pgid=` kept its leading spaces and broke
  `awk -v`. `tr -d " "` in the start commands above prevents that.
- `left 0` = done. Stop the launch after `MISSION DONE` too: the other nodes keep running otherwise.
- Launches off the court overwrite `~/sar_reports/floor_calib.json`. Back it up before any static test, and put it
  back afterwards. The good one is the IMU value (h 0.146, pitch −6.7, roll 0); there are backups
  `floor_calib.json.bak_*`.

## After the scored run

1. **Don't relaunch anything** (rule 5).
2. Show the judges the file: `ssh car 'cat ~/sar_reports/answers.csv'`. It should be `CLASS, x, y` lines, x 0–638,
   y 0–972. At most 12 lines; duplicates cost nothing.
3. Summary in one ssh:
   ```
   L=<log>; echo "LOST $(grep -c 'LOST' $L)  AMCL resets $(grep -c 'resetting AMCL' $L)  stuck $(grep -c Stuck $L)"; grep -E 'Reached waypoint|skipping|EXIT SIGN|heading to [A-Z]+ exit|Exit dock|MISSION DONE' $L
   ```

## Exit dock: settings to tune from the warm-up

All in `config/mission.yaml`. A Python/yaml edit needs no rebuild.

| Symptom | Setting |
|---|---|
| Stops short / never says done although on the mat | `exit_centre_tol` 0.15 (raise to 0.2) or `exit_inside_margin` 0.08 (lower to 0.05) |
| Ends on the mat but crooked / scraping the side wall | `exit_target_<colour>` x (move away from the wall) |
| Can't turn to face the mat at the staging point | `exit_dock_dist` 1.2 (raise to 1.5) |
| "straight line ... blocked on the map - using A*" | `exit_dock_clearance` 0.18 (lower to 0.15) |
| Measured mat size differs | `zone_size` [0.76, 1.07]; the scan measured about 0.67 × 1.0 |
| Turn the dock off | `exit_dock_dist: 0` (old diagonal approach + old arrival rule: known to leave wheels off) |

- Dock targets: green (−2.877, 4.275), blue (2.753, 4.303), yellow (2.778, −4.31), red (−2.852, −4.335). These are
  the mat centres measured on the arena scan. The scan's **right wall is at x ≈ 3.06–3.12, not 3.19**, so the
  right-hand mats leave only 8–10 cm beside the car on the map.

## Known risks (10 Dec findings)

- **Localisation loss: the 16:12 yellow tour.**
  - The cause, in order:
    1. AMCL flipped (3 m, about 160°) while the camera saw only a bare white corner during a 3-point-turn reverse.
    2. `amcl_reset_from_ekf` was off then. It is on now, and a replay says it would have fixed this.
    3. The EKF went 30 s without cones in view.
    4. The car wedged nose-first at the **glass back wall (−y)**, where the camera saw people moving outside, and
       visual odometry "drove" 3 m in 2 s. The `ekf_offmap` guard now catches that and makes the car stop and
       look around.
  - **Ask people not to walk behind the glass back wall,** especially for **red or yellow exits**: those mats are
    against it, so the dock faces it the whole way in.
- **The exit star is seen rarely.** On 10 Dec there were 1–3 logged sightings per run, often a different colour each
  run. A majority vote can't fix a star the car barely sees. Check that the tour actually looks at the star poster.
  With no votes, the car guesses at 540 s, roughly a one-in-three chance.
- **The exit dock and the scored-run time limits have never been driven.** Both passed launch tests with the car
  standing still, plus unit tests and a check on the real map.
- **Duplicate answers.** Two posters by the right wall were about 0.2 m apart in the 16:12 run. That costs nothing,
  but uses answer lines.

## Deploying a fix (laptop → car)

1. Laptop: `cd sar_mission && python3 -m pytest test -q`, plus the Python 3.8 syntax check
   (`ast.parse(..., feature_version=(3, 8))`).
2. Car backup: `tar -cf ~/sar_mission_backups/before_<what>_$(date +%H%M).tar <files>`.
3. Copy all files that belong together in one tar: `scp`, then untar. Never stream `tar | ssh` over a weak link.
4. Verify:
   - md5 on the laptop vs the car;
   - `python3 -c "import sar_mission.mission_node, sar_mission.zone_fix"` on the car;
   - the relevant tests on the car. The 2 `test_loc_report` failures are known: that tool isn't on the car.
5. `bash tools/car/make_manifest.sh` so that `preflight.sh` matches the new code.
6. Commit/push only when the user asks. Check `gh auth status` shows **yeyetaut** first. Push to
   `feature/cone-landmarks` and `feature/cone-landmarks:main`.

## Fallbacks

- Full mission with the coverage route instead of the tour: `~/maps/start_run.sh <zone> [yaw]`. It has the time
  budget, but it wasn't driven with the 10 Dec code.
- Old exit rule: `exit_vote: latch`. Old exit approach: `exit_dock_dist: 0`.
- Known-good code from before tonight's changes: `~/sar_mission_backups/known_good_c27d6e1_20261210_2027.tar`.
  Per-change backups are `before_answer_fmt_*`, `before_clamp_*`, `before_votes_*` and `before_dock_*`.
