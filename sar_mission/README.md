# sar_mission – Search and Rescue challenge

One ROS 2 node that searches the arena, recognises the target posters (SAFE / INJURED / HOSTAGE / THREAT),
avoids obstacles, reads the exit star colour and drives out through that exit, within the v2 rules' 10 minutes
(7 x 10 m court, 1.5 m corner zones, 12 standees; full time points for an exit within 5 min).

```
ZED2 ──► depth image ──► depth_scan ─────────► avoidance ──┐
     ──► RGB image ─┬───► detectors (matcher | YOLO) (+ depth) ─► targets ┼─► mission_node ──► /cmd_vel
                    └───► exit_star ───────────────────────┤         │
RTAB-Map (pre-built map) ─► /map ─► coverage route + A* ──┘         └─► report JSON, /sar/markers
                         ─► TF map → zed_camera_link (pose)
```

| Module | Job |
|---|---|
| `arena.py` | arena ↔ map frames, zone positions, fallback lane route |
| `coverage.py` | search route planned on the pre-built map (lanes + gap filling) so the camera sees the whole search area; distance fields for the exit time budget |
| `planner.py` | A* on the pre-built occupancy grid (obstacles inflated by car width) |
| `depth_scan.py` | ZED depth image → 2D obstacle scan; floor plane fitted at startup (tilt-proof) |
| `avoidance.py` | steer towards the path while keeping clear of the scan's obstacles |
| `target_matcher.py` | recognises the 15 target posters (ORB features + homography + verification); the poster's class and corner quad, then position from depth |
| `detectors.py` | one interface over the poster detectors: `matcher` (target_matcher.py) or a trained `yolo` model; YOLO class names → the 4 scored classes |
| `targets.py` | merges repeated sightings into one target (median position, class votes); report |
| `exit_star.py` | our HW4 star detector: coloured 5-pointed star on the SAFE poster, latched after 5 sightings |
| `targets/` | the 15 reference posters (from the HW4 brief's link), downscaled; installed with the package |
| `mission_node.py` | WAIT → SEARCH → EXIT → DONE state machine, ROS I/O |

## Build (on the car)

```bash
cp -r sar_mission ~/ros2_ws/src/
cd ~/ros2_ws && colcon build --symlink-install --packages-select sar_mission
source install/local_setup.bash
```

ZED config (`~/ros2_ws/src/zed-ros2-wrapper/zed_wrapper/config/common.yaml`): no object detection or body
tracking needed (they can be turned off to save the Jetson's GPU). Set `pub_downscale_factor: 1.0` so the RGB
image is full resolution: posters are recognised down to ~130 px tall, i.e. ~1.7 m away at HD720 (about
half that at the default downscale of 2). HD1080 roughly doubles the range if the Jetson keeps up.

### How the search route is planned (`route_mode: coverage`)
The posters are moved after mapping, so the map gives the obstacles, not the targets. When the first
`/map` arrives (the node waits up to `map_wait_timeout` for it), the node plans a route that lets the
camera see the whole 10 × 10 m search area. The camera model: it sees forward ±`camera_fov_deg`/2 out
to `view_range` (set this from the poster range test), and not through obstacles.
1. **Lanes**: back-and-forth lanes along the arena x and y axes at each of `lane_spacings`. Each
   pattern is simulated on the map, with A* detours around boxes.
2. **Gap filling**: greedy moves that cover what the lanes missed, such as the space behind boxes.
   A move is either a straight leg on a 1 m grid or a drive to a spot to look along one heading. Each
   time, the move with the most new area per second is picked.
3. The pattern that fits `search_budget` at `nominal_speed` with the best coverage wins; ties go to
   the fastest. Typical: ~100 m, ~6 min at 0.3 m/s, > 95 % seen.
Check it in rviz (`/sar/markers`, blue line) with motor power off before the first real run.

### When to leave (time budget)
Every second: `elapsed + exit drive distance / speed × exit_safety + exit_margin ≥ mission_time_limit`
→ stop searching and drive to the exit. The distance comes from the map, driving around obstacles. It
goes to the exit colour if the sign has been seen, otherwise to the farthest possible exit. The speed is
the measured average so far (pauses and detours included), capped at `nominal_speed`. The log prints
`Time budget: ... s of search left` every 30 s. **Measure `nominal_speed`**: time the car over 5 m at
`speed`.

### How targets are recognised
The targets are 15 fixed A3 posters, so the node recognises the poster itself instead of reading body
poses (the hostage posters are people tied to chairs, not kneeling, so pose rules would get them wrong).
Each frame: ORB features → match against each poster → RANSAC homography → sanity checks → the matched
region is warped back and compared with the poster (verification). Tested on synthetic views of all 15:
100 % correct at ≥ 160 px tall, and when a poster is too small it is *missed*, never mislabelled.

**Switching to YOLO** (`detector: yolo` in `config/mission.yaml`): set `yolo_model` to the trained weights
(`pip3 install ultralytics` on the car). Class names containing survivor / injured / hostage / threat map
automatically, either 4 classes or one class per poster; anything else needs `yolo_class_map`, otherwise
the node refuses to start. The box becomes the same 4-corner outline as a feature match, so depth, the
exit star reader and the registry are unchanged.

### Detect → localise, per frame
1. **Detect**: posters in the frame, each with a class and a 4-corner outline (`detector`).
2. **Size gate**: drop posters smaller than `min_poster_px`. They are too far away to trust the class.
3. **Depth**: median ZED depth over the middle 40 % of the outline (edges mix in the background).
4. **Pixel → map**: back-project to the camera frame, then TF into the odom/map frame *at the image's
   timestamp* (not "now": perception runs ~0.1–0.4 s behind).
5. **Range gate**: drop posters further than `max_target_range`. Depth error grows with distance².
6. **Merge**: same class within `target_merge_radius` = same target. Position is the **median** of its
   sightings, so one bad depth reading can't move it. The class is a confidence-weighted vote (sightings
   made while moving count `moving_conf_scale`×). Reported after `target_min_observations` sightings.

## 1. Pre-map the arena (once, obstacles in place)

Start with the car in the start zone, where it will start the real run, facing the arena centre.

```bash
ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2
remote_control
ros2 launch car_control car_control.launch.py
ros2 launch zed_wrapper rtabmap.launch.py \
  rgb_topic:=/zed/zed_node/rgb/image_rect_color depth_topic:=/zed/zed_node/depth/depth_registered \
  camera_info_topic:=/zed/zed_node/rgb/camera_info odom_topic:=/zed/zed_node/odom \
  visual_odometry:=false frame_id:=zed_camera_link approx_sync:=true wait_imu_to_init:=true \
  rgbd_sync:=true approx_rgbd_sync:=true imu_topic:=/zed/zed_node/imu/data qos:=0 rviz:=true rtabmapviz:=false
```

Press **O once** (car_control starts in autonomous mode; O toggles to joystick), then drive slowly by joystick: the outer corridor loop both directions, then through the middle, and come back
past the start (loop closures). Ctrl-C RTAB-Map, then **save the map**: `cp ~/.ros/rtabmap.db ~/arena_map.db`
(the next RTAB-Map run deletes `~/.ros/rtabmap.db`).

## 2. Calibrate (once)

Run step 3 below with the **motor power OFF** (the node starts driving as soon as it has odometry and
depth, so the car would move). In rviz use **Publish Point** on each zone centre, the arena
corners, and obstacles: the node prints arena coordinates. Fix `zone_*`, `start_yaw_deg` and, if the
default route runs into things, `custom_route` in `config/mission.yaml`. Measure `camera_height`.

**Floor plane.** At startup the node fits the floor from the first ~10 depth frames, so a ZED tilted a
few degrees no longer sees the far floor as an obstacle. Start the car **still, with open floor in
front** (not facing a wall). Check the log line `Floor calibrated ...: camera X m up, pitch Y deg`.
Put X into `camera_height`, because if the fit fails the node falls back to a level camera at that
height. A pitch of more than about 10° means the mount has moved.

## 3. Run

```bash
ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2
remote_control                                    # then press reset on the Arduino
ros2 launch car_control car_control.launch.py     # motor power ON
ros2 launch zed_wrapper rtabmap.launch.py localization:=true database_path:=$HOME/arena_map.db \
  initial_pose:="0 0 0 0 0 0" <same remaining arguments as step 1>
ros2 launch sar_mission mission.launch.py start_zone:=green start_yaw_deg:=999.0 \
  answer_start_x:=0.0 answer_start_y:=0.0 answer_start_yaw_deg:=0.0
```

On the day, before "go":
- `start_zone` is drawn. `start_yaw_deg` is the car's heading in the arena frame (court centre, x across,
  y along the 10 m length). 999 means facing the court centre.
- `answer_start_*` is the car's start position and heading in the **judges'** world frame, as they give it.
  Use decimals (`90.0`, not `90`). Leave them at 0 to report in the car's own start frame (x forward,
  y left).
- The arena frame is anchored on the car's pose just before it moves, so the pre-built map can come from
  any start spot. Wait until RTAB-Map has localised (the car shows up in the right place in rviz) before
  launching the mission. If the pose jumps while waiting, the node re-anchors and re-plans.

The car drives as soon as the node has odometry and depth. car_control must be in **autonomous** mode: it
starts that way, and each O press toggles it, so press O again if you pressed it an odd number of times
while mapping. Watch `State`, `Drive mode`, `poster "..." -> CLASS`, `saw ... star` and `EXIT SIGN` log lines.
Report: printed at the end, published on `/sar/report`, saved to `~/sar_reports/`. Add `/sar/markers`
(MarkerArray) in rviz to see targets on the map.

**Answer file** (what the judges read): `~/sar_reports/answers.csv` (`answer_file`). It has one
`x, y, CLASS` line per confirmed target, in the judges' world frame, most-seen first, and at most 12 lines.
It is rewritten every 2 s, replaced atomically, and cleared when a run starts (as the restart rule
requires).

**Timing** (s from when the car first moves):
- The search route is planned to fit `search_budget` (240 s), and the car exits when the route is done or
  when all 12 targets and the exit sign are found.
- The time budget forces the exit only if the run goes long, so that the car is in the zone by
  `exit_deadline` (540 s).
- The node stops at `mission_time_limit` (590 s).
- The car counts as in the exit zone when the camera is within `exit_zone_radius` (0.25 m) of the zone
  centre.

Without a map: `pose_source:=odom odom_frame:=odom use_global_planner:=false` (reactive only, drifts).

## Tuning the PIDs (before the first mission run)
There are two loops. Gains can be changed live with `ros2 param set`, so you don't need to restart.
- **Heading PID** (`heading_kp/ki/kd` in `config/mission.yaml`): heading error (rad) → `angular.z`.
  With `heading_kp = steer_gain` and `ki = kd = 0` it behaves exactly like the old P-only steering.
  Debug: `/sar/steer_debug` = [error, P, I, D, steer].
- **Speed PID** (in `car_control_test`, the node `car_control.launch.py` starts; **off** by default):
  ZED odometry speed → throttle 101–105. Reverse and stop stay open-loop.
  Debug: `/car_control/speed_debug` = [target, measured, throttle, P, I, D].
  Parameters: `speed_pid_enabled`, `speed_kp/ki/kd`, `throttle_ff`, `throttle_ff_per_mps`, `throttle_min/max`.
  Use float values for the double parameters (`103.0`, not `103`).

`drive_test` drives without a map or obstacle avoidance and prints a `RESULT` line. Each run is also logged to
`~/sar_reports/drive_test_*.csv`. Use a clear floor and keep the joystick in hand (button 1 = manual).
```bash
ros2 launch car_control car_control.launch.py          # + ZED wrapper + micro-ROS agent as usual
# 1. Speed feedforward: PID off, note the speed at each throttle step (101..105) -> throttle_ff
ros2 run sar_mission drive_test --ros-args -p mode:=speed_step -p speed:=0.5 -p distance:=4.0
# 2. Speed PID: raise speed_kp until the throttle hunts between steps, halve it, then add a little speed_ki
ros2 param set /car_control_node speed_pid_enabled true
ros2 param set /car_control_node speed_kp 4.0
# 3. Heading P: 30 deg steps; raise heading_kp until it oscillates, then use about half of that
ros2 run sar_mission drive_test --ros-args -p mode:=heading_step -p step_deg:=30.0 -p heading_kp:=0.5
# 4. Heading D: add heading_kd until the overshoot is gone
# 5. Heading I: 5 m straight runs; add a small heading_ki until cross_end_m / mean_heading_err_deg ~ 0,
#    then lower steer_deadband (the deadband hides the I term's small corrections)
ros2 run sar_mission drive_test --ros-args -p mode:=straight -p distance:=5.0 -p heading_ki:=0.1
```
Copy the final gains into `config/mission.yaml` and the `declare_parameter` defaults in
`car_control/src/car_control_test.cpp`, then rebuild.

## Tests (no ROS needed)

```bash
cd sar_mission && python3 -m pytest test
```
