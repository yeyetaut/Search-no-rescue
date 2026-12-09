# Handover: 9 Dec 2026 (localisation test + first autonomous goal drives)

Everything below is on `main`. The car runs the same code. The open problems and their evidence are in
[`TODO.md`](../../TODO.md) at the repo root; read it next.

## Where things stand

| Item | Status |
|---|---|
| Localisation while driving by hand | **Works.** AMCL vs the fused pose: median 9 cm, p90 59 cm; heading median 7°, p90 25° (mostly during turns). |
| Poster recognition | **Works.** YOLO v5 TensorRT, ~2.7 frames/s, in its own process. 23 targets for ~12 standees: duplicates still to merge. |
| Autonomous drive to one goal | **Reached the goal once in 6 tries** (drive 3: 8 m in 107 s, lots of back-and-forth). The other tries failed at the green start (see below). |
| Skyline landmark | **Broken on real frames.** The map side is right; the observed wall line sits 20–60 px up the wall. All 9 "LOST" alarms in the localisation test were false. Harmless while `pose_ekf: shadow`. |
| Cone landmark | Right cone, wrong distance past ~2.5 m (0.65 m short at 3.5 m): image-row range is very pitch-sensitive. |
| Control loop | Fixed: every 100–105 ms, worst < 0.3 s (was up to 4.4 s on 8 Dec). The poster detector now runs in its own process. |

## What changed in the code today (commits on `main`, oldest first)

1. **`d1a0304`, `8d94e1b` skyline:** unmapped things (standees, people) no longer count as a mismatch.
   Recognised posters become standee boards in the skyline height map.
2. **`286ad86` CPU split:**
   - `perception_worker.py`: the detector runs in a spawned process;
   - the control loop runs on its own thread;
   - coverage and extra-search planning run in the background;
   - zone_fix searches the skyline less often.
   - Switches: `detector_process`, `control_thread`.
3. **`1e4f212` recording and report:**
   - `loc_viz` records each run to `~/maps/loc_sessions/<time>/` (`session.jsonl` + a frame every 3 s);
   - `tools/mapping/pull_session.sh` pulls a session and runs `tools/mapping/loc_report.py` (numbers +
     `report.png`, `--skyline --draw` for the per-frame skyline check).
4. **`7170d25`:** the detector process warms up on a blank frame before reporting ready. Without it, the first
   TensorRT frame took > 5 s and the worker was restarted.
5. **`5df2a71` goal-drive tests:**
   - `stop_after_route` (stop when the route is done);
   - `/sar/nav` (state, waypoints, A* path), drawn by `loc_viz`;
   - recognised standees block A* (`standee_block_radius` 0.2);
   - `inflation_radius` 0.35 → 0.4;
   - gentler reverse (`reverse_steer_frac` 0.6, `max_reverse_dist` 0.7, `impact_reverse_dist` 0.5).
6. **This commit:**
   - the stuck check measures progress on the ZED odometry, not AMCL (AMCL lagged 0.3–0.5 m at the start, so
     the car was called "stuck" mid-drive);
   - copies of the car-only scripts in [`tools/car/`](../../tools/car/);
   - this handover.

`pose_ekf` is still `shadow`: the car **steers on AMCL**. The fused pose (EKF over ZED odometry + AMCL + cones,
mats and skyline) only runs alongside and is recorded.

## The car right now

- Code: `~/ros2_ws/src/sar_mission` == `main` (symlink install: Python edits apply without a rebuild; a new
  module or entry point needs `colcon build --symlink-install --packages-select sar_mission`).
  - Backup of the code before today: `~/sar_mission_backups/sar_mission_20261209_1327_d1a0304.tar`.
- **Car-only files** (copies in [`tools/car/`](../../tools/car/); the car's copies are the ones that run):

  | On the car | What |
  |---|---|
  | `~/maps/start_zed.sh` | ZED2 (no map→odom TF; AMCL publishes it) |
  | `~/maps/start_agent.sh` | micro-ROS agent on `/dev/ttyACM0` (Arduino) |
  | `~/maps/start_car.sh` | car_control (+ joy_node) |
  | `~/maps/start_loc_test.sh x y yaw` | localisation only, never drives: AMCL + zone_fix fuse + YOLO + loc_viz |
  | `~/maps/start_goto.sh gx gy [sx sy syaw]` | **drives** to one point and stops (see the drive-test params inside) |
  | `~/maps/start_amcl_main.sh x y yaw [off\|log\|reset]` | the older AMCL-only stack |
  | `~/maps/loc_yolo.yaml` | params for the localisation test (YOLO engine, perception in WAIT) |
  | `~/maps/posters_expected.json` | where the posters really are, for the dashboard/report. **Not filled in yet** (example beside it) |
  | `~/ros2_ws/src/car_control/launch/car_control.launch.py` | reverse throttle changed today: `rev_throttle_ff` 95, `rev_throttle_slow` 96, `rev_throttle_fast` 95 (was ff 96 / 97 / 95). Backup `.bak_20261209` |

- jtop's service was stopped (it comes back after a reboot; harmless).

## How to run

Laptop and car on the phone hotspot (the car is `ssh car` or `nvidia@<subnet>.224`). Every ROS process needs
`source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/tour/env.sh`; the scripts do that.
Start things detached, e.g.:

```
setsid nohup bash ~/maps/start_zed.sh > ~/maps/logs_$(date +%Y%m%d)/zed.log 2>&1 < /dev/null &
```

1. **Camera:** `start_zed.sh`.
2. **Motors** (only for driving):
   - `start_agent.sh`, then **press the Arduino's RESET**; then `start_car.sh`.
   - car_control starts in **AUTO** (follows `/cmd_vel`). Each **O** press on the controller toggles
     MANUAL ↔ AUTO.
   - **O is the take-over/stop button** during autonomous tests.
3. **Localisation test** (never drives): `start_loc_test.sh -2.81 4.325 -90` (green zone, facing red).
   - Drive the car by hand with the controller in MANUAL.
4. **Goal drive:** `start_goto.sh 1.0 -2.2`.
   - The car starts by itself ~40–60 s after launch, once the camera, AMCL and the detector are up.
   - **Never start this before everyone has agreed to "go".**
5. **Dashboard:** on the laptop, `bash tools/mapping/pull_viz.sh <car-ip>`, then open `tools/mapping/loc_viz.html`.
   - It shows the map, AMCL and fused pose, the planned path (purple), recognised posters and the camera view.
6. **After a run:** `bash tools/mapping/pull_session.sh car` pulls the newest session to
   `../maps/loc_sessions/` (outside the repo) and prints the report.
7. **Stop:**
   - `kill -INT -<pgid>` of the launch (the PID that `setsid` printed); TERM/KILL if it hangs.
   - Never `pkill -f` a pattern that appears in your own ssh command line.

Arena frame everywhere: metres from the court centre, x across the 6.38 m width, y towards the front wall.
Zones: green (−2.81, 4.33), blue (2.81, 4.33), red (−2.81, −4.33), yellow (2.81, −4.33).

## Results

### Localisation test (10 min, driven by hand from green)

![loc test report](loc_test_report.png)

| | |
|---|---|
| Localised OK / "lost" | 79 % / 19 % (9 false alarms from the skyline, each recovered in 2–23 s) |
| Fused vs AMCL | position median 9 cm, p90 59 cm; heading median 6.9°, p90 25.5° |
| AMCL resets from the EKF | 14, all from heading > 15° apart |
| Cone fixes | 15/16 used, 30 cm median off |
| Skyline fixes | 0/5 used; columns matching at the fused pose: median 3 % (simulation: ~40 %) |

### Goal drives to (1.0, −2.2) from green

![planned path](goal_drive_path.jpg)

| Drive | What happened | Changed afterwards |
|---|---|---|
| 1 | A far cone measured 0.65 m short pulled the EKF 0.6 m; the EKF reset AMCL; the car steered into the HOSTAGE standee; stuck at 7 s | `amcl_reset_from_ekf: false` for drive tests |
| 2 | 3 false "impacts" (5–6 m/s² jolts when stopping) marked fake obstacles on the path; looped; stuck | `impact_min_jolt` 8 for drive tests |
| 3 | **Reached the goal**, 107 s for 8 m: wiggling near the start, circling at the goal, reverses at full lock went round in circles | inflation 0.4, standees block A*, `waypoint_radius` 0.5, gentler/shorter reverse, reverse throttle |
| 4 | Motor power was off: never moved | – |
| 5 | Moved 1.4 m, but "stuck" at 7 s: progress was measured on AMCL, which lagged | stuck check on ZED odometry |
| 6 | Veered left into the HOSTAGE standee at the start (wall 0.38 m to the right, standee ~0.8 m ahead-left), avoid → blocked → no room to reverse in the corner → stuck at 22 s | see next steps |

## Next steps (details in `TODO.md`)

1. **Goal drive from a clear start.**
   - The green start is a tight corridor: right wall 0.38 m away, a standee ~0.8 m ahead-left.
   - Start elsewhere: `start_goto.sh gx gy sx sy syaw`, or move the standee for the test.
   - Then look at why the reactive avoidance steers towards the standee instead of along the path (`car_half_width`
     is 0.30 in the avoidance; the car is ~0.13).
2. **Skyline:** retune `skyline.observe` / `wall_mask` on the 170 recorded frames (session `20261209_141514`).
   - Detect the wooden floor from the bottom up instead of the white wall.
   - Goal: ~40 % matching columns, no false LOST.
3. **Cones:** make the cone sd grow with distance (or only use < ~2 m), and gate the first fixes after the start.
4. **Posters:**
   - one target per design (feature-match each YOLO box against the 15 images in `sar_mission/targets/`);
   - snap targets to the nearest wall/obstacle along the line of sight;
   - fill in `posters_expected.json` to score them.
5. **Then** steer on the fused pose (`pose_ekf: drive`). AMCL lags 0.3–0.5 m when the car starts moving and is
   weak at the glass end (it put the car 0.6 m outside the court there).
6. Before run day: the jolt threshold. 2.5 gives false impacts on hard stops; 8 (drive tests) may miss soft bumps.

## Gotchas met today

- **Arduino not on USB** after a reboot until the cable was reseated.
  - When it appears, micro_ros_agent can fail with errno 13 (port permissions not set yet) and exit.
  - Fix: restart `start_agent.sh`, then press RESET.
- **Wi-Fi:** the car couldn't rejoin the hotspot once.
  - iPhone: keep the Personal Hotspot page open while it joins.
  - On the car: `nmcli dev wifi rescan; nmcli con up <ssid>`.
- **CPU:** `polkitd` eats ~50 % of a core because NetworkManager runs permission checks for the GNOME desktop
  (`gnome-shell`, `gsd-sharing`).
  - Killing `gsd-sharing` halves it.
  - Don't leave the Settings app open on the car.
- **No car movement in AUTO?** Check the motor/ESC power switch first.
- The **floor fit** at start-up fails when a standee or wall fills the view; it then uses the IMU (fine: 0.146 m
  high, ~7° up, roll ~1°).
