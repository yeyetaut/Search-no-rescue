# Live SLAM + glass wall: what's not done yet (3 Dec 2026)

Branch `feat/live-slam-2026-12-03`. What works and how to run it is in `sar_mission/README.md`
("Live SLAM" and "Known issues"). This page lists only what is **still to do**.

## 1. Not run on the car yet

The second commit on this branch was written after the car left. It passes the unit tests on a laptop
(the pure-Python ones; the full suite needs OpenCV, i.e. the car), but none of it has driven:

| Change | Where | What to check on the car |
|---|---|---|
| Impact detection: forward commanded, was moving, stopped 0.6 s -> stop, mark an obstacle 0.35 m ahead, back off 0.8 m | `mission_node.py` `handle_impact`, `avoidance.py` `StallDetector`, `impact_*` in `mission.yaml` | Does it fire when the car pushes against the glass? It needs the ZED to report "stopped" while pushing; the reflections may make it think it is still moving. Does it fire falsely in normal driving (tight turns, ESC hesitation)? |
| Glass wall margin: `glass_wall: '-y'`, 0.5 m extra virtual-wall margin, search waypoints 3 m away | `arena.py` `wall_insets_for`, `keep_route_off_wall`; `mission.yaml` | Which wall is glass in the challenge arena? `'-y'` = behind the yellow/green zones in the test court |
| A* clipped to the court + run in a background thread | `mission_node.py` `prepare_planner`, `replan` | Fewer "Depth scan stale - stopping" lines? No paths through the glass? |
| `mission.launch.py` Foxy fix (start_zone / start_yaw_deg were ignored) | `launch/mission.launch.py` | Log line "Start zone yellow ..." matches the launch argument |
| `start_x` / `start_y` launch arguments (car not at the zone centre) | both launch files, `mission_node.py` | "Arena frame anchored: ... car at (x, y)" shows the measured spot |

Steps: copy `sar_mission` to the car, `colcon build --symlink-install --packages-select sar_mission`,
`python3 -m pytest test` (expect all to pass), then the glass test below, then a full run.

## 2. Not done at all

1. **Measure the glass effect.** Put the car 3 m from the glass, facing it, and drive slowly straight at it
   with someone ready to stop it. Log the pose (e.g. `ros2 topic echo /zed/zed_node/odom`) and compare the
   distance the car thinks it drove with the real one. This tells us how wrong the pose gets near glass.
2. **Tune the impact thresholds** (`impact_time`, `impact_stopped_speed`, `impact_moving_speed`) from that test.
   An accelerometer (ZED IMU) jolt detector was tried by logging only: 6 m/s^2 fires on normal driving,
   10 m/s^2 missed the glass hit. It is not in the node.
3. **Localisation near plain walls and glass.** The ZED's visual odometry drifted ~40 deg (run 5) and ~4 m
   (run 6). RTAB-Map rejected its own loop closures because they disagreed with the ZED. Not fixed; options:
   loosen RTAB-Map's loop-closure check (`RGBD/OptimizeMaxError`), more texture on the court, a pre-built map
   to localise against (the "both" option: pre-map for planning + live SLAM for the bonus map).
4. **CPU on the Jetson.** RTAB-Map still close to its 1 s budget. `joy_node` burns ~70 % of a core when no
   joystick receiver is plugged in (it was stopped by hand on 3 Dec; plug the receiver in or leave `joy_node`
   out of `car_control.launch.py`). `whoopsie` (crash reporter) needs `sudo systemctl stop whoopsie`.
5. **Floor calibration in the corner fails** (no depth on the shiny floor near the car) and falls back to a
   level camera; low obstacles may be missed. Not looked at.
6. **No targets were out in any test.** Poster detection, target positions on the semantic map and the
   answer file were not tested with live SLAM.
7. **Exit:** no run has reached an exit zone yet (no exit star was out; all runs were stopped before the exit).
8. **Coverage route (`route_mode: coverage`)** isn't used in live mode (needs the whole map up front); live
   mode uses the fixed lane route. A coverage plan on a pre-built map + live SLAM was not built.

## 3. Car state at the end of 3 Dec

- The car has the first commit of this branch (not the second). Backups of earlier versions are in
  `~/sar_mission_backup_1203_1437/` and `~/sar_mission_backup_1203_1538/`.
- Old crash reports were moved from `/var/crash` to `~/crash_backup_1203/`.
- Logs and maps of the runs: `~/sar_reports/` (`live_run4.log` ... `live_run6.log`, `track_run6.csv`,
  `sar_map_*`, `live_map_*.db`).
- Start the ZED with `publish_map_tf:=false` for live SLAM (see `sar_mission/README.md`).
