# Next car session: everything in one visit

Everything still open, in the order that wastes the least car time. About **2.5 hours with two people**. Steps 1–5
never move the car. Steps 6–7 do: **say "go" out loud before each one.**

Every terminal on the car: `source ~/tour/env.sh` first (Fast DDS fix). Mark each box as you go and bring the
results back (CSV files, logs, renders, the numbers in step 3).

## 1. Connect, sync, build (15 min)
- [ ] Mac and car on the phone hotspot (not campus Wi-Fi). The car is usually `<subnet>.224`.
      `dscacheutil -q host -a name nvidia-desktop.local` finds it, then ssh to the IP as `nvidia`.
- [ ] Back up the car's copy, then sync this branch's `sar_mission` and build:
  ```
  # car
  cp -r ~/ros2_ws/src/sar_mission ~/sar_mission_backup_$(date +%Y%m%d)
  # Mac, from the repo root
  rsync -av --delete --exclude build --exclude __pycache__ --exclude .pytest_cache \
      sar_mission/ nvidia@<ip>:ros2_ws/src/sar_mission/
  rsync -av tools/mapping/ nvidia@<ip>:premap/
  # car
  cd ~/ros2_ws && colcon build --packages-select sar_mission && source install/setup.bash
  cd src/sar_mission && python3 -m pytest -q test          # expect 207 passed
  ```

## 1b. Does the ZED measure distance right? Region of interest (20 min, controller driving)
The ZED's odometry came out short on the shiny court. Ceiling lights reflected in the floor near the car can fool
its tracking, and the ZED can hide that part of the image from the tracking only.
- [ ] ZED running (normal `zed_mapping.yaml`), then
      `bash $(ros2 pkg prefix sar_mission)/share/sar_mission/scripts/zed_roi_check.sh`. Note the SDK version and
      the VERDICT. If it isn't "supported", skip the `roi` runs below but still do the `noroi` ones.
- [ ] Lay a 5 m tape on the court. `ros2 run sar_mission tape_test --depth-check` (note the %).
- [ ] 3 runs along the tape (down, back, and across the court):
      `ros2 run sar_mission tape_test --tape 5.0 --label noroi`
- [ ] Restart the ZED with `ros_params_override_path:=.../config/zed_mapping_roi.yaml`. `tape_test --depth-check`
      again: the % must **not** drop. If it does, stop: the mask is blanking depth.
- [ ] The same 3 runs with `--label roi`, then `ros2 run sar_mission tape_test --summary`.
- [ ] Use `zed_mapping_roi.yaml` from now on only if `roi` is clearly nearer 1.00. Same ratio every run means a
      scale error, which the EKF can learn. A big spread means the map has to fix it.

## 2. Rebuild the map without the heading drift (car still, ~10 min, runs alone)
- [ ] `bash ~/premap/cut_map.sh`. It prints the cut node and how many seconds of the run it keeps.
- [ ] Copy the three renders to the Mac (small PNGs): `scp nvidia@<ip>:maps/render_{raw,lc3,cut}.png .`
- [ ] Compare them. Pick the one where the right-hand wall near the start box is drawn **once** and the laps line up.
      If it's the cut map: `ln -sfn arena_premap_20261207_cut.db ~/maps/arena_premap_BEST.db`
- [ ] If `cut_map.sh` stops with a message, note it and carry on with `lc3`.

Do step 3 while it runs.

## 3. Tape measurements (10 min)
- [ ] Yellow box centre → the near (bottom) wall: ______ m
- [ ] Yellow box centre → the right-hand wall: ______ m (the map says ~0.5 m, the plan assumed 0.75 m)
- [ ] Court inside size: ______ m × ______ m (rules say 7 × 10)
- [ ] Car body half width, outside of the wheels: ______ m (`car_body_half_width`, now a guessed 0.13)
- [ ] Camera lens → centre of the car: ______ m (the "~0.2 m" in the judges question below)
- [ ] **ZED mount:** look from above. Is it square to the car, or twisted? (On 2 Dec the car drove 8–13° left of
      where the camera pointed.) If you straighten it: delete `~/sar_reports/floor_calib.json`, run
      `ros2 run sar_mission camera_check` on flat floor again, and expect to redo the map (a new controller map
      with **slow turns** is ~20 min).

## 4. Localisation test (car still, motor power OFF, 15 min)
The mission will run on the pre-built map, so this is the one that matters most.
```
ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2 publish_map_tf:=false \
    ros_params_override_path:=$(ros2 pkg prefix sar_mission)/share/sar_mission/config/zed_mapping.yaml
ros2 run sar_mission odom_cov
cp ~/maps/arena_premap_BEST.db ~/maps/loc_test.db        # localisation can write to the db: test on a copy
ros2 launch zed_wrapper rtabmap.launch.py localization:=true database_path:=$HOME/maps/loc_test.db \
  initial_pose:="0 0 0 0 0 0" \
  rgb_topic:=/zed/zed_node/rgb/image_rect_color depth_topic:=/zed/zed_node/depth/depth_registered \
  camera_info_topic:=/zed/zed_node/rgb/camera_info odom_topic:=/zed/odom_cov \
  visual_odometry:=false frame_id:=zed_camera_link approx_sync:=true wait_imu_to_init:=true \
  rgbd_sync:=true approx_rgbd_sync:=true imu_topic:=/zed/zed_node/imu/data qos:=0 rviz:=false rtabmapviz:=false
python3 ~/premap/live_view.py        # + on the Mac: tools/mapping/pull_map.sh <ip>, open live_map.html
```
- [ ] Car on the **yellow box, facing along the right-hand wall** (as when mapping).
- [ ] `odom_cov`'s first line says the std was ~0.0002 and is raised to 0.03 / 0.035.
- [ ] RTAB-Map localises within ~10 s, and the car shows on the map at the yellow box.
- [ ] Carry the car slowly to the middle, then to each other corner zone. At each stop the drawn position matches
      the real one (within ~0.3 m), and RTAB-Map does **not** keep logging `Loop closure ... rejected`.
- [ ] Start again from a **different corner** with `initial_pose` left at 0: does it still find itself? If not,
      the start pose must be given in the map frame on the day (needs the step 3 numbers).
- [ ] Keep the log (`~/maps/logs_<date>/`).

## 5. Static tests (45 min, nothing drives)
Sections 0–3 of [car-tests-2026-12-05](../car-tests-2026-12-05/README.md), as written there:
- [ ] `obstacle_test`: open floor, plain wall, glass, brown box, low box
- [ ] `range_test`: poster range and angle, at least two classes (YOLO if it's ready)
- [ ] `jolt_watch`: normal driving vs gentle bumps (controller driving), then set `impact_min_jolt`

## 5b. Pose EKF data (controller driving, 10 min)
The pose EKF (`sar_mission/pose_ekf.py`) runs in **shadow** mode in every mission run: it logs
`EKF differs from the raw pose by ...` every 5 s but doesn't steer. To tune it, record the sensors (no images, small):
```
ros2 bag record -o ~/maps/ekf_bag_$(date +%H%M) /zed/zed_node/odom /zed/zed_node/imu/data /tf /tf_static /cmd_vel
```
- [ ] With localisation running (step 4), drive by controller: straight lines, slow turns, **one fast spin**
      (the 7 Dec slip), a hard stop, and a short wait standing still. Mark where the car really ends up.
- [ ] Copy the bag to the Mac. The filter gets tuned offline on it; switch `pose_ekf: drive` only if it beats the
      raw pose there.

## 6. Mission with the car on blocks (wheels off the floor) — say "go" (15 min)
The mission drives the wheels as soon as it has odometry and depth. Use the pre-built map (step 4's localisation
running) and `mission.launch.py start_zone:=yellow start_yaw_deg:=90.0`.
- [ ] It waits for RTAB-Map to localise before driving.
- [ ] Steering goes to both locks smoothly (`max_steer` 0.3), and reverse works (`allow_reverse`: needs the
      car_control patch that is only on the car).
- [ ] `Timing:` lines every 10 s: loop ~100 ms, depth fps, no `driving loop fell behind`.
- [ ] `EKF ...` lines every 5 s: no errors, ZED steps mostly ok, gyro bias under ~0.5 deg/s.
- [ ] Note what it does about the exit colour before it has seen the exit sign.

## 7. Driving runs with a spotter — say "go" before each (30 min)
- [ ] Section 4 of car-tests-2026-12-05: slow approach to a plain wall and to the glass; expect a stop ~0.8 m out and
      a reverse.
- [ ] One full mission from the yellow box (`start_yaw_deg:=90.0`). Watch for `Extra search: ...` when the route
      ends, and the exit with the whole car in the zone.
- [ ] A restart: stop it mid-run and relaunch with `time_available:=<s left>`. The deadlines should move earlier.
- [ ] Copy `~/sar_reports/` (answers, semantic map, logs) to the Mac.

## Ask the judges
- [ ] Which point on the car the start coordinates in the answer file refer to (ours = the camera, ~0.2 m ahead of
      the car's centre).
