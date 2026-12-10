# CLAUDE.md: SAR car project (50.047 Mobile Robotics, team search-and-rescue challenge)

## How to work with the car (read first)
**Competition day (11 Dec):** follow `docs/run-sheet-2026-12-11/README.md` (preflight, exit-dock warm-up,
`start_scored.sh`, watch, stop, after the run, tuning, known risks). The 10 Dec sheet
(`docs/run-sheet-2026-12-10/README.md`) has the earlier run history.

Every ssh round trip over the phone hotspot is slow (2–20 s), and the user is waiting at the arena. So:
- **Think before touching the car.** Work out everything you need first, then get it in ONE ssh call.
  - For general state: `ssh car 'bash -s' < tools/car_status.sh` (~20 s). It reports processes, maps,
    the BEST link, the newest logs, topic rates and poses, RTAB-Map match stats and `/cmd_vel` publishers.
  - For anything else, put all the commands in one heredoc script (`ssh car 'bash -s' <<'EOF' … EOF`), not one
    ssh per question.
- **Ask the user everything at once.** Before a test, list every question you need answered (car placement,
  heading, what they see, what's next) in one message. Don't drip-feed questions.
- **Never move the car before the user says "go".** Anything that publishes `/cmd_vel` or starts the mission
  node needs it. "The car is placed" is not a go. Static tests (camera, localisation with the car still or
  carried by hand) are fine.
- **Don't use `ros2 topic echo` / `ros2 service list` to probe.** DDS discovery makes each call take 10 s or more,
  and they often print nothing. Use one small rclpy script that samples several topics (as `car_status.sh`
  does), or `tools/mapping/info_peek.py`.
- **No `sleep` polling from the laptop.** Wait on the car side with `until …; do sleep 1; done` inside the ssh
  command, or use a Monitor on `tail -F` of a log, filtered to the lines that matter.

## Access
- `ssh car` is set up in `~/.ssh/config`: mDNS `nvidia-desktop.local`, user `nvidia`, ControlMaster 30 min.
  - On the hotspot the IP is `10.180.232.224` (the host part is always .224, the subnet changes).
  - Fallback: `ssh -o HostName=<ip> car`.
- The car is a Jetson running Ubuntu 20.04 and **ROS 2 Foxy**. Workspace `~/ros2_ws` (symlink install).
  - Python edits in `src/sar_mission` and launch files take effect without a rebuild.
  - New entry points need `colcon build --symlink-install --packages-select sar_mission`.
- **Every** ROS process needs, in this order:
  ```
  source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/tour/env.sh
  ```
  `env.sh` is the Fast DDS UDP profile. Without it, nodes don't see each other.
- **Copying code:** `scp` single files, or `COPYFILE_DISABLE=1 tar -cf - … | ssh car 'tar -xf - -C …'`.
  macOS openrsync silently copies nothing.
- **Bandwidth is ~160 KB/s.** Never pull a map database (450–750 MB) over the hotspot. Process on the car and
  pull small `.npz` files (see `tools/mapping/dump_points.py`).

## Process control gotchas
- Start long-running things detached:
  ```
  setsid nohup bash <script> > ~/maps/logs_<date>/<name>.log 2>&1 < /dev/null &
  ```
- Background-started ROS processes **ignore SIGINT**. Stop them with `kill -TERM <pids>`: the launch PID and its
  children. Database writes need ~10–30 s.
- **Never use `pkill -f` / `pgrep -f`, or `ps | grep pattern | kill`, in an ssh command whose own text contains
  the pattern.** It kills your own ssh session (exit 255). This happened 3× on 8 Dec.
  - Find PIDs in one call and kill them by number in a separate call.
  - Or use a `[x]yz` bracket pattern, with no other literal copy of the name in the same command.
- **After micro_ros_agent restarts,** the Arduino needs its RESET button pressed (ask the user).
- **ZED odometry jumps when a plain wall fills the view** or the car is spun or carried fast.
  - Reset with `ros2 service call /zed/zed_node/reset_pos_tracking std_srvs/srv/Trigger`, car still.
  - Expect the call itself to print nothing for 10 s or more.

## Normal stack on the car
| What | How | Notes |
|---|---|---|
| micro-ROS agent | `~/maps/start_agent.sh` | serial `/dev/ttyACM0`, then Arduino RESET |
| car_control | `~/maps/start_car.sh` | starts AUTONOMOUS; each O press toggles to the joystick (odd presses = `/cmd_vel` ignored) |
| ZED2 | `~/maps/start_zed.sh` | `config/zed_mapping.yaml`; depth ~11 Hz, odom ~14 Hz |
| mapping | `~/maps/start_map_remap3.sh <db> [fresh_db]` | `live_slam`, `odom_source:=ekf closure_max_error:=8` |
| localisation | `~/maps/start_loc.sh <db copy> ["x y z r p yaw"]` | `live_slam localization:=true`, no mission node |
| **scored run (11 Dec)** | `~/maps/start_scored.sh <zone> [yaw_deg]` | drives! Needs "go". The short tour + exit with the competition time limits; env TIME_AVAILABLE. See the 11 Dec run sheet |
| exit dock test | `~/maps/start_exit_test.sh <zone> <exit colour> [yaw] [m1\|m2]` | drives! Needs "go". Warm-up only |
| preflight | `bash ~/maps/preflight.sh` | read-only PASS/WARN/FAIL table |
| full mission (fallback) | `~/maps/start_run.sh <zone> [yaw_deg]` | drives! Needs "go". Coverage route + time budget; not driven with the 10 Dec code; env START_X/START_Y, TIME_AVAILABLE |
| AMCL (scan map) | `~/maps/start_amcl_main.sh [x y yaw_deg off\|log\|reset]` | `png_map.launch.py` on `~/maps/court_ply.yaml`, mission node in WAIT (`drive:=false`), `zone_fix`; AMCL respawns, `zone_fix` revives it |
| pose EKF (standalone) | `~/maps/start_ekf.sh` | `/ekf/odom` (ZED + gyro); the mission node runs the same filter itself (`pose_ekf: shadow`) with AMCL's corrections as gated fixes |
| live map | `~/premap/live_view.py <launch log>` with `LIVE_ODOM=/ekf/odom` | writes `~/maps/live_map.png`; Mac: `tools/mapping/pull_map.sh <ip>` + `live_map.html` |
| fix watcher | `~/premap/loc_watch.py` | prints `/rtabmap/localization_pose` (**not proof of a match**, see below) |

- `car_control` `/cmd_vel`:
  - `linear.x` 0.1–0.5 → throttle 104 (too weak), 0.5–1 → 105; use ~0.6
  - `angular.z`: + = left
  - needs a continuous stream, or it stops
- Steering centre is 92. The car curves left at 97.
- Camera: height 0.147 m, pitch ~7° up, roll ~1°. The ground segmentation marks far floor as obstacle (tilt).
- Logs go in `~/maps/logs_<YYYYMMDD>/`.
- Car-side helper tools live in `~/premap/`: copies of `tools/mapping/*`, `render_db.py`, `fix_odom_covariance.py`.

- **Car code (9 Dec night):** `~/ros2_ws/src/sar_mission` = `main` = `feature/cone-landmarks` (the latest commit;
  check with `git log -1` here vs the backup names on the car). Backups before each install:
  `~/sar_mission_backups/before_<commit or what>_<time>`.
  - The old overlay `~/amcl_ws` (Sakura's branch copy) is obsolete: don't source it.
  - After a reboot nothing runs (start the ZED etc. again).
- **Defaults as of 10 Dec night (f860efb):**
  - detector YOLO v5 TensorRT (`/home/nvidia/models/poster_v5_fp16_960.engine`); the matcher is the fallback.
  - `pose_ekf: drive` (the car drives on the EKF); `amcl_reset_from_ekf: true` in the run scripts.
  - `exit_vote: majority`; exit dock on (`exit_dock_dist 1.2`); answers in the judges' frame (`answer_frame:
    court_corner`, `CLASS, x_cm, y_cm`).
  - `steer_trim −0.07` (the I term starts there); `impact_min_jolt 9`; AMCL `alpha1 0.1`.
- **Car-only scripts (not in git):** `~/maps/start_goto.sh gx gy [sx sy syaw]` (drive to one goal and stop; drive
  tests, needs "go"), `car_control.launch.py`'s reverse throttle (backup `.bak_20261209`).

## Maps and frames (as of 8 Dec 2026)
- **AMCL map (used in runs):** `~/maps/court_ply.yaml` / `.pgm` from the arena scan, arena-centred (0, 0 = court
  centre, +y = front wall). 9 Dec: unreachable pockets (hollow boxes, wall gaps) filled
  (`tools/mapping/fill_map_holes.py`); originals kept as `court_ply.pgm.orig` (laptop `maps/` and car).
- **Map files**
  - `~/maps/arena_premap_BEST.db` → `arena_premap_20261208_1352.db`: 3 laps, 680 nodes. Each change is logged
    in `logs_20261208/best_history.txt` (previous BEST: `arena_premap_20261207_1226_lc3.db`).
  - Backups: `_1352_lap1-2.db`, `_1352_lap1only.db`.
  - **Localise on a copy** (`loc_test_0812.db`). Localisation can write to the database.
- **Map frame:** origin = the camera over the **yellow** zone centre at the start of lap 1, +x up the right wall
  towards the front, +y left.
  - Zones as the map recorded them: yellow (0, 0), blue (8.39, 0.13), green (8.13, 6.55).
  - Red (0, 5.62) is nominal: never visited.
- **The real court is 6.38 × 9.72 m**, from the arena scan; the mission's `arena.py` assumes 7 × 10.
  - Arena-centred frame used by the overlay tools: x right, y towards the front wall.
  - Map → arena (laps 1–2 fit): t = yellow (2.81, −4.325), s 0.989, θ +3.6°, map (x, y) → (−y, x) before
    rotating.
- **Map quality:**
  - Laps 1–2 are consistent with the scan.
  - **Lap 3 (the green side) is rotated ~12° and 8 % short:** green and red are 0.5–1 m off.
  - Lap 1's start area has odometry junk (the path goes through the back wall).
- **Ground truth:** `~/Downloads/Floor.ply`, a Blender scan of the arena in metres.
  - Court interior x 0..6.38, y 0..9.72, +y = front wall; the right wall has a notch at y ≈ 3.9–4.6.
  - `Nofloor.ply` is byte-identical to it.
  - The user's drawing (`~/Downloads/Mobile Robot Map(2).png`) agrees with the scan to ~4 cm; prefer the scan.

## Localisation findings (8 Dec)
- **Cold start (no `initial_pose`):** RTAB-Map stays at the map's last pose (node 680, near blue).
  - `/rtabmap/localization_pose` keeps republishing that pose at ~1 Hz.
  - That republishing is **not** a fix. Check `/rtabmap/info`: `loop_closure_id` / `proximity_detection_id` > 0,
    and `Loop/Visual_inliers` ≥ `Vis/MinInliers` (20).
- **At green, with `initial_pose "8.13 6.55 0 0 0 -1.5708"`:**
  - Place recognition picks the right nodes (647–651, lap 3's green stop) with likelihood ~0.75–0.8.
  - The geometric check gets only 0–6 inliers, so nothing is accepted. Plain walls, and lap 3 only passed
    briefly.
- **Turning the car by hand** caused ZED tracking jumps (pose to map (16, −2)). Turn slowly, or don't.
- **Not yet tested:** yellow (best covered); lowering `Vis/MinInliers`; localising against the PLY scan instead.

## Laptop-side tools
- **Tests:** `cd sar_mission && python3 -m pytest test -q` (384 pass, 1 skipped on 9 Dec). The car runs
  Python 3.8 and numpy 1.24: check syntax with `ast.parse(..., feature_version=(3, 8))`; pass data as JSON, not
  pickles.
- **Recorded runs** (laptop `maps/`): `loc_sessions/<date_time>/` (session.jsonl: frames, EKF / AMCL poses,
  detections, fixes + `frames/*.jpg`) and `logs_20261209/` (the goto / loctest mission logs and car_control logs).
  Use them for offline checks before asking for arena time.
- **`tools/mapping/dump_points.py <db> <poses.txt> <out.npz> [res z_min z_max r_max]`:** run on the car after
  `rtabmap-export --poses --poses_format 11`. Use filters `0.05 -0.15 0.6 2.0` to drop floor marked as obstacle.
- **`tools/mapping/overlay_drawing.py <npz> <drawing.png|scan.ply> <out_dir> [HH:MM:SS=zone …]`:** fits the
  map to the drawing or the scan and renders the overlay.
- **Working data** goes in `~/Desktop/Term 7/Mobile Robotics/maps/` (outside the repo, git-ignored).

## Git
- Repo: this folder. Work on `feature/cone-landmarks` and mirror it to `main` (`git push origin
  feature/cone-landmarks:main`; the team agreed, no PR). Commit or push **only when the user asks**.
- Check `gh auth status` shows **yeyetaut** before pushing.
- Don't commit:
  - `tools/mapping/live_map.png`, `tools/mapping/loc_viz.jpg`, `tools/mapping/loc_viz.dl.jpg`
  - the stray folder `nvidia@10.180.232os2_ws/` (a mistyped scp target from 8 Dec 12:45 that holds an old copy
    of `sar_mission`; ask before deleting it)
  - map databases
- Handoffs go in `.handoffs/`.
