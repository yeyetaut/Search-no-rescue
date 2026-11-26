# sar_mission – Search and Rescue challenge

One ROS 2 node that searches the arena, recognises the target posters (SAFE / INJURED / HOSTAGE / THREAT),
avoids obstacles, reads the exit star colour and drives out through that exit, all within 20 minutes.

```
ZED2 ──► depth image ──► depth_scan ─────────► avoidance ──┐
     ──► RGB image ─┬───► target_matcher (+ depth) ─► targets ┼─► mission_node ──► /cmd_vel
                    └───► exit_star ───────────────────────┤         │
RTAB-Map (pre-built map) ─► /map ─► coverage route + A* ──┘         └─► report JSON, /sar/markers
                         ─► TF map → zed_camera_link (pose)
```

| Module | Job |
|---|---|
| `arena.py` | arena ↔ map frames, zone positions, fallback lane route |
| `coverage.py` | search route planned on the pre-built map (lanes + gap filling) so the camera sees the whole search area; distance fields for the exit time budget |
| `planner.py` | A* on the pre-built occupancy grid (obstacles inflated by car width) |
| `depth_scan.py` | ZED depth image → 2D obstacle scan (floor removed) |
| `avoidance.py` | steer towards the path while keeping clear of the scan's obstacles |
| `target_matcher.py` | recognises the 15 target posters (ORB features + homography + verification); the poster's class and corner quad, then position from depth |
| `targets.py` | merges repeated sightings into one target with a location; report |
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

## 3. Run

```bash
ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2
remote_control                                    # then press reset on the Arduino
ros2 launch car_control car_control.launch.py     # motor power ON
ros2 launch zed_wrapper rtabmap.launch.py localization:=true database_path:=$HOME/arena_map.db \
  initial_pose:="0 0 0 0 0 0" <same remaining arguments as step 1>
ros2 launch sar_mission mission.launch.py start_zone:=green
```

The car drives as soon as the node has odometry and depth. car_control must be in **autonomous** mode: it
starts that way, and each O press toggles it, so press O again if you pressed it an odd number of times
while mapping. Watch `State`, `Drive mode`, `poster "..." -> CLASS`, `saw ... star` and `EXIT SIGN` log lines.
Report: printed at the end, published on `/sar/report`, saved to `~/sar_reports/`. Add `/sar/markers`
(MarkerArray) in rviz to see targets on the map.

Without a map: `pose_source:=odom odom_frame:=odom use_global_planner:=false` (reactive only, drifts).

## Tests (no ROS needed)

```bash
cd sar_mission && python3 -m pytest test
```
