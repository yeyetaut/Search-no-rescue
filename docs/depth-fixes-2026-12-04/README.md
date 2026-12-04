# Depth fixes and coverage: floor calibration, low obstacles, plain walls, glass wall, poster facings (4 Dec 2026)

Written on the laptop, then tried on the car on 4 Dec during pre-mapping runs (see "On the car, 4 Dec" below).
160 unit tests pass (`python3 -m pytest test`).
The colour check was also run on the ~600 ZED photos from 2–3 Dec (`poster_capture/`, not in Git).

## What was wrong (3 Dec)

| Problem | Why it mattered |
|---|---|
| The start-up floor fit failed on every run (corner start, shiny floor with no depth) and fell back to "camera level" | The obstacle cut-off had to go up to 10 cm, so anything lower was ignored. The photos suggest the ZED may be tilted down by about 4°, which would make "level" well off |
| A plain wall gives the ZED no depth at all (+inf, "no match"), which the scan treats as open space | The car drove into a wall |
| The ZED's depth looks straight through the glass wall, and its reflections corrupt the visual odometry | Run 6: the car hit the glass while its pose said it was about 4.5 m away. The virtual walls depend on that pose, so they were in the wrong place |

## What changed

| Change | Where | Setting (`config/mission.yaml`) |
|---|---|---|
| **Saved floor calibration.** A good start-up fit is written to a file. When the fit fails, the saved one is used, and "level" only if there's no file | `depth_scan.py` (`save_floor`, `load_floor`, `FloorCalibrator(fallback=)`), `mission_node.py` | `floor_calib_file` (delete it if the mount moves) |
| **Re-fit while stopped.** At look pauses, a saved or level plane is replaced after 3 fits that agree, from at least 2 separate stops. A fitted plane is nudged by fits within 3° / 3 cm and left alone by wilder ones (a box in view). Off when `floor_calibration` is false | `FloorRefitter`, `refine_floor_plane`, `maybe_refit_floor` | `floor_refit`, `floor_refit_period` |
| **Lower obstacle cut-off that rises with distance:** 6 cm + 2 cm per metre with a fitted or saved plane, and 10 cm on the level fallback. A small tilt error lifts the far floor in proportion to range, so this lets low things nearby be seen without far floor turning into phantoms | `depth_to_scan(min_height_slope=)` | `obstacle_min_height` 0.06, `obstacle_min_height_slope` 0.02, `obstacle_min_height_uncalibrated` 0.10 |
| **Floor-end check (plain walls).** In each image column, where the textured floor stops short of 3 m and only missing depth follows, there's something there, so put an obstacle at the floor's end. A shiny patch has floor again after it, so it doesn't trigger | `FloorEndCheck`, `floor_end_ranges` | `floor_end_*` |
| **Floor-colour check (glass and plain walls).** The court floor is saturated wood, red lines and coloured mats. Glass, its metal rail, the grey floor behind it, white walls, posters and people are nearly colourless. Walking up each column of the RGB image, the first run of non-floor pixels is where something stands. The floor plane turns that row into a distance. Needs no depth and no pose | `floor_colour.py`, `mission_node.colour_ranges` | `floor_colour_*` |

### Floor-colour check on the 2–3 Dec photos
- Across sessions 1–4, the edge sat on the glass's bottom rail, on the base of the plain walls, and on boxes, posters and people's feet.
- On open floor it gave no edges. The yellow zone mats, red court lines and light glare stay "floor", so the car can still drive into an exit zone.
- The 8 closest edges over all 124 sampled frames were all real objects within about 0.3 m: posters, boxes and the glass.
- **Orange cones count as floor by colour.** The depth scan sees cones, so that's fine.
- **Off the court** (grey concrete: session 1, stop 1 was shot from outside) every column ends at the bumper. The check now switches itself off, with a warning, when the floor right in front of the car isn't court-coloured.
- **Speed (Mac, 1280×720):** colour check 0.6 ms, floor-end check 0.4 ms (its floor geometry is cached per plane and
  only rows that can see floor within 3 m are read; it was 4.7 ms before the review), re-fit while stopped 0.2 ms
  (least squares near the current plane instead of a full RANSAC, which takes 7 ms).

## On the car, 4 Dec (pre-mapping attempts)
| Found | Change | Setting |
|---|---|---|
| The court gives depth on only ~21% of the lower image, so the start-up floor fit fails, or "succeeds" ~5° off (phantom walls 0.4 m ahead) | **Floor tilt from the ZED IMU** (gravity while still, rotated into the depth frame); the height is the median of the floor depth near `camera_height`. A depth fit is only kept if it agrees within 2° / 3 cm | `floor_imu`, `imu_topic`; `floor_from_gravity`, `imu_floor` |
| The camera is tilted **6.2–7.0° up**, ~1° roll, 0.141–0.158 m high (not 4° down; `camera_height` 0.18 in mission.yaml came from a bad fit, 0.15 measured) | The floor-end check runs only on a measured plane (fit, IMU or saved); on the level fallback it made phantoms | — |
| Stalls read as impacts, and the car kept reversing | Off for pre-mapping | `impact_detect: false` in `premap.yaml` |
| Once a plain wall fills the view, the ZED odometry jumps 6–10 m | **Stop when the raw ZED odometry jumps** more than this between two messages | `pose_jump_stop` (0 = off; 0.5 in `premap.yaml`) |
| Depth at 6 Hz | ZED `pub_downscale_factor: 2` (640×360) gives 11–14 Hz | ZED config on the car |

**Not solved:** the ZED odometry under-measures distance on this court, about 2 m short by the far wall, so a self-driven loop
near the far end ends at the wall (twice). `config/premap.yaml` (a fixed mapping loop, loaded with the new
`params_file:=` argument of `live_slam.launch.py`) is kept, but don't self-drive it near the far wall until that's fixed.
Next ideas: joystick mapping with the same RTAB-Map settings, or RTAB-Map's own visual odometry.

## Coverage (4 Dec, same PR)
| Change | Where | Setting |
|---|---|---|
| **Poster facings.** Each spot counts as 8 facings; a look sees a standee only within 60° of its front. Facings into a wall or box don't count. Gap filling stops at the time budget | `coverage.py` (`_Camera`, `facing_blocked`) | `coverage_facing_bins`, `max_view_angle_deg`, `facing_clearance` |
| **Measure the recognition range** instead of guessing 1.5 m: `range_test` uses the mission's detector and its size, depth and range gates | `range_test.py` | sets `view_range`, `max_view_angle_deg` |
| **Live-map coverage.** Plans on the empty court + what's mapped, re-plans every 30 s from the next waypoint without redoing what was seen. Walls to stay off (glass, end walls) are part of the plan, and going back behind the car costs a 3-point turn | `mission_node.plan_coverage_route`, `arena.court_occupancy`, `away_from_wall`, `coverage.clip_lanes` | `live_coverage_replan`, `route_end_wall_margin`, `lane_turn_penalty` |

On a 7×10 m court: 63% of poster fronts seen at a 1.5 m range, 85% at 2.5 m. The range matters more than anything else in the plan.

## What others do (searched 4 Dec)
- **Glass.** Stereolabs says the ZED can't detect glass, and recommends ultrasonic or radar
  ([support article](https://support.stereolabs.com/hc/en-us/articles/4402086483735-Can-the-ZED-stereocameras-detect-glass-doors-or-glass-walls)).
  Research robots add sonar, or use the glass frame and edges or its reflections. The floor-colour check is in
  the "frame and edges" family. It is close to appearance-based obstacle detection (Ulrich & Nourbakhsh, AAAI 2000),
  whose known weaknesses are obstacles that look like the floor and floors that change colour. **Our car has no
  ultrasonic sensor**, so the colour check is the camera-only answer. A front HC-SR04 on the Arduino would be the
  next step if the rules allow it.
- **Plain walls.** Stereolabs staff recommend the **NEURAL** depth mode for textureless surfaces. It costs frame
  rate: on a Jetson Orin NX, 41 → 23 fps in one report; too slow on a Nano. **Leave `depth_texture_conf` at 100**:
  lowering it deletes the wall's depth instead of fixing it
  ([forum](https://community.stereolabs.com/t/neural-plus-point-cloud-curves-on-flat-cardboard-surfaces-static-scene-best-config-to-avoid-it/11601)).
  That replaces the 3 Dec idea of changing it.
- **Odometry drift near glass and plain walls.** There's no tested fix for this setup. The ZED driver's
  `reset_odom_with_loop_closure` resets the pose when RTAB-Map recognises a place
  ([forum](https://community.stereolabs.com/t/visual-inertial-odometry-vio-drift/6281)). More texture helps,
  but we can't add any to the arena.

## Still not solved
- **Glass when the floor colour doesn't end at it.** The check relies on the wood ending at the glass rail. It does in the test court. Check the challenge arena.
- **Position near glass and plain walls.** The visual odometry can still drift there. Any position-based measure (virtual walls, keeping the route 3 m from the glass) is only as good as the pose. The colour and floor-end checks don't need the pose.
- **Real intrinsics, tilt and thresholds** are untested. The distances in the photo test used an assumed focal length.

## To do on the car (in this order)
1. Copy `sar_mission` to the car, then build and test:
   ```
   colcon build --symlink-install --packages-select sar_mission
   python3 -m pytest test
   ```
   This also brings PRs #3–#5, which aren't on the car yet.
2. **Floor calibration.** Put the car still on open floor, facing down the court.
   - Run `docs/tuning-2026-12-03/tools/floor_check.py` and note the pitch, roll and height.
   - Start the mission node once and check that `~/sar_reports/floor_calib.json` gets written.
   - Repeat from the corner start and check the log says `using the saved calibration`.
3. **Floor at the new cut-off.** With the fitted plane, check `what_ahead.py` / `front_check.py` show no obstacles on open floor. If phantoms show up, raise `obstacle_min_height` to 0.08.
4. **Plain wall.** Face a plain wall at 1 m, 2 m and 3 m. The scan should show it at about that range (`floor_end_range` 3 m covers this). If not, try `floor_end_min_rows` 2.
5. **Glass.** Face the glass at 0.5, 1, 2 and 3 m, then drive slowly at it with a spotter. The colour edge should show the glass at about the right range, and avoidance should steer away or stop at `stop_dist`.
6. **Low box** (about 8–10 cm) at 1 m. It should be seen now; it wasn't with the old 10 cm cut-off.
7. **NEURAL depth.** Note the Jetson model and ZED SDK version:
   ```
   cat /etc/nv_tegra_release
   /usr/local/zed/tools/ZED_Diagnostic
   ```
   Then, with RTAB-Map running, compare `depth.depth_mode: NEURAL` against the current mode:
   - `ros2 topic hz /zed/zed_node/depth/depth_registered`
   - "Depth scan stale" lines in the mission log
   - plain-wall depth from step 4

   If NEURAL keeps depth at about 10 Hz or more and the wall gets real depth, use it. Keep the floor-end check as a backup.
8. **Odometry reset on loop closure.** In a live-SLAM run, try the ZED driver's `reset_odom_with_loop_closure: true`
   (check the parameter exists in the car's zed_wrapper version). Drive near the plain front wall, as in run 5,
   and compare the drift.
   In steps 3–5, watch for `floor end check: obstacle ...` / `floor colour check: obstacle ...` lines: these are
   obstacles the depth doesn't see. Right on a wall or the glass, they're doing their job. On open floor they're
   phantoms: note where. For the colour check, lower `floor_colour_sat_min`; for the floor-end check, raise `floor_end_min_rows`.
9. **CPU:** compare the count of "Depth scan stale" lines with the 3 Dec logs. If it went up, set `floor_end_row_step` to 2.
10. **Recognition range.** One poster at a time, tape-measured, car still:
    ```
    ros2 run sar_mission range_test --truth HOSTAGE --dist 1.0 --angle 0     # 1.0-4.0 m in 0.5 m steps
    ros2 run sar_mission range_test --truth HOSTAGE --dist 2.0 --angle 45    # then 30 / 45 / 60 deg
    ros2 run sar_mission range_test --summary --detector yolo
    ```
    Do at least two classes. Put the suggested `view_range` and `max_view_angle_deg` into `mission.yaml`.
11. **Coverage plan time.** Check the `planned in X s` log line at the start, and at each live re-plan. If it
    takes over 2 s, tell whoever's on the code: it blocks depth scans while it runs.
