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
| `depth_scan.py` | ZED depth image → 2D obstacle scan; floor plane fitted at startup (tilt-proof), saved and re-fitted; obstacle where the floor ends with no depth after it (plain walls) |
| `floor_colour.py` | obstacle where the coloured court floor ends in the RGB image: glass wall and plain walls, no depth or pose needed |
| `avoidance.py` | steer towards the path while keeping clear of the scan's obstacles |
| `target_matcher.py` | recognises the 15 target posters (ORB features + homography + verification); the poster's class and corner quad, then position from depth |
| `detectors.py` | one interface over the poster detectors: `matcher` (target_matcher.py) or a trained `yolo` model; YOLO class names → the 4 scored classes |
| `targets.py` | merges repeated sightings into one target (median position, class votes); report |
| `exit_star.py` | our HW4 star detector: coloured 5-pointed star on the SAFE poster, latched after 5 sightings |
| `targets/` | the 15 reference posters (from the HW4 brief's link), downscaled; installed with the package |
| `mission_node.py` | WAIT → SEARCH → EXIT → DONE state machine, ROS I/O |
| `pose_ekf.py` | EKF for the pose: ZED odometry + gyro + RTAB-Map fixes (`pose_ekf: off / shadow / drive`) |
| `semantic_map.py` | the map with the targets on it, saved for the on-board-SLAM bonus |
| `launch_args.py`, `loop_timing.py`, `tuning.py` | per-run launch arguments, the `Timing:` log line, the heading PID |

**Tools run on the car** (`ros2 run sar_mission <name>`; none of them drives except `drive_test`):

| Tool | For |
|---|---|
| `camera_check` | camera height and tilt from the floor, before mapping |
| `odom_cov` | ZED odometry with a realistic covariance for RTAB-Map (started by `live_slam.launch.py`) |
| `map_watch`, `map_check` | advice while mapping by hand; a saved map's nodes, loop closures and jumps |
| `obstacle_test`, `range_test`, `jolt_watch` | obstacle distances, poster recognition range, impact threshold |
| `tape_test` | ZED distance vs a tape (with and without the region of interest) |
| `check_perception`, `drive_test`, `yolo_export` | detector on live images; driving tests for the PIDs; YOLO to TensorRT |

Other folders: `config/` (`mission.yaml` for every run; `live_slam.yaml`, `premap.yaml` on top; `zed_mapping*.yaml`
for the ZED), `launch/`, `scripts/` (`manual_map.sh`, `zed_roi_check.sh`), `rviz/`, `test/` (no ROS needed).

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
ros2 run sar_mission odom_cov                     # ZED odom with a realistic covariance -> /zed/odom_cov
ros2 launch zed_wrapper rtabmap.launch.py \
  rgb_topic:=/zed/zed_node/rgb/image_rect_color depth_topic:=/zed/zed_node/depth/depth_registered \
  camera_info_topic:=/zed/zed_node/rgb/camera_info odom_topic:=/zed/odom_cov \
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
Put X into `camera_height`. A good fit is saved to `floor_calib_file` (`~/sar_reports/floor_calib.json`)
and used whenever the start-up fit fails (corner start, shiny floor); only with no saved file does it fall
back to a level camera, with a 10 cm obstacle cut-off. While the car stands still (look pauses) it keeps
re-fitting. **Delete the file if the ZED mount is moved.** A pitch of more than about 10° means the mount
has moved. Details: [docs/depth-fixes-2026-12-04](../docs/depth-fixes-2026-12-04/README.md).

## 3. Run

```bash
ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2
remote_control                                    # then press reset on the Arduino
ros2 launch car_control car_control.launch.py     # motor power ON
ros2 run sar_mission odom_cov                     # needed: with the raw ZED odom RTAB-Map can reject relocalisations (7 Dec)
ros2 launch zed_wrapper rtabmap.launch.py localization:=true database_path:=$HOME/arena_map.db \
  initial_pose:="0 0 0 0 0 0" <same remaining arguments as step 1>
# initial_pose = the car's start pose in the MAP frame: "0 0 0 ..." only if it starts where the map started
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

## Live SLAM (no pre-built map; mapping bonus)

RTAB-Map builds a **new map during the run** instead of loading one, so steps 1-2 are not needed. The
scoring sheet gives +5 for a map built on board during the scored run that marks each target's class
and location; a map recorded before the run does not count.

Put the car in its start corner **first**, then start everything, and don't move the car by hand while the
ZED runs (carrying it made the ZED odometry jump 60 m on 3 Dec; restart the ZED after moving the car).

```bash
ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2 publish_map_tf:=false   ros_params_override_path:=$HOME/tune/zed_tune.yaml       # publish_map_tf:=false: RTAB-Map owns map -> odom
remote_control                                    # then press reset on the Arduino
ros2 launch car_control car_control.launch.py     # motor power ON
ros2 launch sar_mission live_slam.launch.py start_zone:=yellow start_yaw_deg:=90.0
```

- `start_yaw_deg`: the car's heading in the arena frame (x across, y along the court). 90 = facing up the court.
- `mission:=false rviz:=true` only builds the map (the car doesn't drive), to check the grid first.
- `camera_height:=0.18` sets the floor height for RTAB-Map's grid (keep it equal to `camera_height` in
  `mission.yaml`).

What changes with `map_mode: live` (`config/live_slam.yaml`, loaded on top of `mission.yaml`):
- The car starts at once on the lane route (`route_mode: lanes`, or `custom_route`): coverage planning
  needs the whole map up front. The live route keeps 2 m from the end walls and uses 2 lanes 3.5 m apart
  (U-turns without reversing).
- Pose comes from TF `map -> zed_camera_link`; the map frame starts at the car's start pose. The map is on
  `/rtabmap/map` (zed_wrapper's rtabmap.launch.py runs RTAB-Map in the `rtabmap` namespace).
- A* runs on what has been mapped so far; unmapped cells are allowed (`unknown_cost: 1.5`), and the depth
  avoidance handles obstacles not yet in the map. Exit distances are rebuilt every 10 s as the map grows.
- **Semantic map** saved to `~/sar_reports/` every 10 s and at the end (also on Ctrl-C):
  `sar_map_<time>.pgm/.yaml` (the grid), `sar_map_<time>_semantic.json` (each target's class, map x, y and
  judges' world x, y), `sar_map_<time>_semantic.png` (map with the targets, start pose and path drawn).
  RTAB-Map's database is kept as `~/sar_reports/live_map_<time>.db`.

Walls (all modes, `mission.yaml`):
- **Virtual court walls** (`virtual_walls`): the court walls, from `court_size` and the car's pose, are added
  to the depth scan, because a plain wall can give the ZED no depth at all. `virtual_end_wall_inset` pulls the
  end walls in further (0.5 m in live mode; off on the final drive into the exit zone).
- **Blocked -> reverse** (`blocked_reverse_after`, `max_blocked_reverses_per_waypoint`): nose to a wall, the
  car backs out at full lock towards the goal side after 1 s instead of sitting there.
- Near a waypoint only the stretch up to it must be clear, so the car still drives into a corner exit zone.

### Live SLAM test results (3 Dec, empty squash court, yellow start)
| Run | Result |
|---|---|
| 4 | Mapped the court well in 3 min; got stuck nose-to-wall at the front wall for 90 s (no reversing yet) |
| 5 | Reversing worked, no wall contact. The ZED position went 2.4 m *through* the plain front wall while the car manoeuvred close to it, heading off ~40 deg, then it got lost and stuck. RTAB-Map rejected its own (correct) loop closures because they disagreed with the ZED odometry |
| 6 | Route kept 2 m from the end walls: no drift at the front wall. **Hit the glass back wall** near the end of the run, driving forwards (see Known issues) |

## Drawn map + AMCL (no RTAB-Map, no pre-mapping drive)
RTAB-Map maps drifted (the ZED odometry jumps near plain walls and the glass) and loop closures failed, so the
court is drawn instead: `court_map/court_drawing.png` (zones and court lines: `court_colours.png`), 1 px = 1 mm, white = free floor, black = walls and the
fixed obstacles, top = front wall (+y), bottom = glass back wall (-y). `png_to_map` turns it into a map_server
map in the arena frame (origin at the court centre), 2.5 cm per cell (280 x 413 px):
```bash
ros2 run sar_mission png_to_map court_map/court_drawing.png --court-size 6.38 9.72 --out court_map/court
```
It checks the drawing's proportions against `--court-size`. Re-run it (and rebuild) whenever the drawing changes.

AMCL (nav2) tracks the car on that map: ZED odometry (`odom -> zed_camera_link`) for the motion, and the mission
node's `/sar/scan` (depth + where the court floor ends, which also catches plain walls and glass) to correct it
against the walls and obstacles. It publishes `map -> odom`; the mission node reads `map -> zed_camera_link` as
with RTAB-Map. The node sends AMCL the start pose (`start_zone` + `start_yaw_deg`), so place the car in that zone
facing that way.
Settings: `config/png_map.yaml` (scan), `config/amcl.yaml` (AMCL). Needs `ros-foxy-nav2-amcl`,
`ros-foxy-nav2-map-server`, `ros-foxy-nav2-lifecycle-manager` (there already with nav2_bringup:
`ros2 pkg list | grep nav2_amcl`). Headings are in the arena frame: 0 deg = +x (towards blue/yellow),
90 = +y (front wall), -90 = facing the back wall.

### Testing it, in this order
Every step: three terminals on the car.
```bash
ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2 publish_map_tf:=false   # AMCL owns map -> odom
ros2 launch car_control car_control.launch.py                                          # controller / manual mode
ros2 launch sar_mission png_map.launch.py drive:=false rviz:=true start_zone:=green start_yaw_deg:=-90.0
```
`drive:=false`: the mission node does everything (floor calibration, scan, poster detection, route) but never
leaves WAIT, so it never drives. Record each test for tuning AMCL afterwards without the car:
`ros2 bag record /tf /tf_static /sar/scan /zed/zed_node/odom /amcl_pose /particlecloud /map`.

1. **Start (car still in the green zone, facing the back wall).** The log says `Initial pose -> AMCL`, then
   `AMCL has the start pose`. `ros2 topic hz /sar/scan` ~ the depth rate. In rviz: the magenta scan lies on the
   black walls/boxes of the map, the blue particle cloud is a tight blob on the car. If the scan sits rotated or
   too short/long: check `start_yaw_deg`, and the camera height/tilt (`camera_check`).
2. **Known points, car pushed by hand.** The court lines are measured on the drawing (arena frame):
   the T (short line x half-court line) **(0.00, -0.60)**, the service boxes' front inner corners **(-1.60, -0.60)**
   and **(1.60, -0.60)**. Put the camera centre over each (plumb line or a ruler), keep still 2 s, read
   `ros2 run tf2_ros tf2_echo map zed_camera_link`. Pass: within 0.15 m. Click the same spot with rviz's
   **Publish Point** to compare by eye. `tf2_echo odom zed_camera_link` is the raw ZED odometry, for comparison.
3. **Drive it by hand**, slowly, 2-3 laps round the obstacles. Include what broke RTAB-Map: driving along a plain
   wall at ~0.5 m, turning near it, passing the glass. Watch rviz: the car stays inside the court, the scan stays on
   the walls, the cloud stays tight (it spreads where AMCL is unsure; note where). Finish on a known point (step 2)
   and back in the start zone: pass within 0.2 m and 5 deg. Lost? **2D Pose Estimate** in rviz re-seeds AMCL.
4. **Patrol on the map, still not driving**: add `params_file:=$(ros2 pkg prefix sar_mission)/share/sar_mission/config/patrol_example.yaml`.
   rviz shows the route as an orange line with numbered waypoints. Edit the points (see below), rebuild, repeat.
5. **Patrol, driving**: the same without `drive:=false`, wheels on the floor, slow `speed`, controller in hand.
   The log says `Reached waypoint N`; the car then drives to the exit zone.

### Setting the patrol waypoints
`custom_route: [x1, y1, x2, y2, ...]` in a params file (`config/patrol_example.yaml` is a 14-point, 26 m loop
checked against the map) replaces the coverage search: the car drives the points in order, with A* around the drawn
obstacles between them, then goes to the exit. To pick points, use rviz's **Publish Point** on the map: the node logs
`Clicked map (x, y) = arena (x, y)` (the same numbers, as the map frame is the arena frame). Keep points and straight
legs >= 0.5 m from obstacles, write every number with a decimal point, and set `waypoint_radius` (0.4 m in the
example) for how close counts as reached. `test/test_png_map.py` checks the example's clearance against the map.

## Known issues

Status after the 3 Dec follow-up: items marked **(code, untested)** are in the code and pass the unit tests,
but have not run on the car yet.

1. **Glass back wall: the car drove into it (3 Dec run 6).** Near the end of the run the car drove forwards
   into the glass back wall while its pose said it was ~4.5 m away (it logged "Blocked ahead" twice while
   facing the wall). The ZED's depth sees *through* glass, and the glass reflects the court, which most likely
   corrupts the visual odometry, so the virtual walls (which depend on the pose) are in the wrong place too.
   The challenge arena has this glass panel.
   - **(code, untested)** `glass_wall` (`mission.yaml`, default `'-y'` = behind the yellow/green zones in the
     test court - **check which wall is glass on the day**): 0.5 m extra virtual-wall margin on it
     (`glass_wall_inset`), and search waypoints keep 3 m from it (`glass_route_margin`).
   - **(code, untested)** Impact detection that needs no pose: forward commanded, the car was moving and then
     stopped for 0.6 s (`impact_*`) -> stop pushing, mark an obstacle 0.35 m ahead (avoided by the scan and A*
     from then on) and back off 0.8 m. Stops at > 70 % steering lock are ignored (the motor stalls at full lock).
   - **(code, untested)** A* only inside the court (`clip_map_to_court`): reflections make "free space" beyond
     the walls.
   - Still to do: drive slowly straight at the glass from a known distance and compare the pose with the real
     distance; tune `impact_time` / `impact_stopped_speed` on the car (does the ZED report "stopped" while the
     car pushes against glass?).
2. **Visual odometry drifts near plain walls** (run 5). The live route keeps 2 m from the end walls; side walls
   with scuff marks track fine. Targets and obstacles on challenge day will add texture.
3. **Jetson CPU load.** RTAB-Map took 1.1-1.7 s per 1 s update (now lighter: half-resolution features), and the
   mission node often logged "Depth scan stale - stopping" (16-63 times per run).
   - **(code, untested)** A* now runs in a background thread, and on a court-clipped grid, so a long plan no
     longer stalls the control loop (it took ~0.9 s on a 16 x 13 m live map).
   - With no joystick receiver plugged in, `joy_node` uses ~70 % of a core retrying the device (plug it in, or
     stop `joy_node`); there is no manual override then. The crash reporter `whoopsie` used a core on old reports
     in `/var/crash`.
4. **Fixed (code, untested):** `mission.launch.py` ignored `start_zone` / `start_yaw_deg` on Foxy (launch-dict
   and `-p` parameters lose to the `sar_mission:` keys in `mission.yaml`). Both launch files now write the
   per-run values to a node-keyed yaml loaded last.
5. **Start position (code, untested):** the arena frame assumed the car stands at the zone centre (0.75 m from
   both walls); on 3 Dec it stood closer to the side wall, shifting the virtual walls by the same amount. Pass
   the measured spot: `start_x:=2.9 start_y:=-4.3` (arena frame, metres) on either launch file.
6. **Floor calibration fails in the corner** (no depth on the shiny floor near the car). **(code, untested, 4 Dec)**
   it now uses the saved calibration and re-fits while stopped; see
   [docs/depth-fixes-2026-12-04](../docs/depth-fixes-2026-12-04/README.md), which also covers plain walls
   (floor-end check) and the glass wall (floor-colour check).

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
