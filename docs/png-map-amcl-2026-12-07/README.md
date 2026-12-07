# Drawn map + AMCL localisation: what happened (7 Dec 2026)

Branch `feature/png-map-amcl-car` (on top of the code that was on the car: `docs/premap-2026-12-07` + the
exit-star commit). How to run it is in `sar_mission/README.md`, section "Drawn map + AMCL". This page is what
was done, what was found on the car, and what is still open.

## 1. Why

RTAB-Map maps of the squash court drifted: the ZED's visual odometry jumps near the plain walls and the glass,
so a loop closure point lands inside a wall and RTAB-Map rejects it (see `docs/live-slam-2026-12-03`, run 5).
The obstacles are now fixed ("set in stone"), so instead of mapping, the court was **drawn** and the car
localises on the drawing:

- **map_server** serves the drawing as a 2D map
- **nav2 AMCL** tracks the car on it: ZED odometry for the motion, a 2D scan to correct the drift
- the **scan** (`/sar/scan`, from the mission node) = ZED depth + where the coloured court floor ends. Plain
  walls give the ZED no depth and the glass gives wrong depth; the floor-colour edge sees both

## 2. What was built

| Piece | Where |
|---|---|
| The drawing: B&W (white = floor, black = walls + obstacles) and the coloured layout (zones, court lines). 1 px = 1 mm, court **6.38 x 9.72 m** (measured), top = front wall, bottom = glass back wall | `sar_mission/court_map/court_drawing.png`, `court_colours.png` |
| Converter: drawing -> map_server map, 2.5 cm cells (280 x 413), in the arena frame (origin = court centre), checks the proportions | `sar_mission/png_map.py`, `ros2 run sar_mission png_to_map` -> `court_map/court.pgm/.yaml` |
| Mission node: publishes `/sar/scan` (LaserScan), sends AMCL the start pose (`/initialpose`) from `start_zone` + `start_yaw_deg`, map frame = arena frame (`map_is_arena`), `drive:=false` (localisation test, never drives), the route drawn in rviz with numbered waypoints | `mission_node.py`, `depth_scan.py` (`uniform_scan`) |
| Zones from the drawing: green front-left, blue front-right, red back-left, yellow back-right, **0.76 x 1.07 m** (rectangles now supported, also in the exit check `car_inside_zone`) | `arena.py`, `config/mission.yaml` |
| Launch + settings | `launch/png_map.launch.py`, `config/amcl.yaml`, `config/png_map.yaml`, `rviz/localization.rviz` |
| Patrol: `custom_route` waypoints, a 14-point 26 m loop checked against the map (>= 0.45 m from obstacles) | `config/patrol_example.yaml` |
| One command for the test: clean build, ZED, camera check, Arduino link, car_control, AMCL, rviz, bag | `scripts/amcl_test.sh <zone> <heading_deg> [test\|patrol\|run]` |
| Tests (no ROS): converter, scan resampling, zones, patrol clearance; 215 pass on the laptop and on the car | `test/test_png_map.py` |

Backups of the original: branch `backup/sar-mission-rtabmap` (identical to what was on the car), on the car
`~/sar_mission_backups/sar_mission_20261207_145749`.

## 3. On the car

| What | Result |
|---|---|
| Install + build | OK after clearing `build/sar_mission` and `install/sar_mission` (stale `--symlink-install` links into the moved old package made colcon fail). `amcl_test.sh` now always does this |
| Tests on the car | 215 pass |
| map_server + AMCL + lifecycle on Foxy | come up, AMCL loads the 280 x 413 map |
| **rviz crashed** ("double free or corruption") a second after start | the camera **Image** display in `localization.rviz` (found by removing one display at a time on the car). Removed, rviz stays up |
| Mission node got **no camera data** (`depth none`) | ZED / agent / car_control had been started by hand **without** `~/tour/env.sh` while the car's Wi-Fi changed network; new nodes couldn't see them. Restarted everything through `amcl_test.sh` (which sources `env.sh`): depth 8/s |
| **Localisation, car still** (yellow zone, facing blue, `start_yaw_deg 90`) | `AMCL has the start pose: (2.85, -4.31, 87 deg)`, 4 cm / 3 deg from the zone centre; floor calibration 0.150 m, 7.1 deg up |
| **Localisation, driven by hand** | near the **right** wall (blue/yellow side) it tracked; turning **left to face the far left wall**, the estimate (and the magenta scan) snapped back towards the right wall |
| Patrol (car drives itself) | **not run yet** |

### The snapping
Facing the far wall (~6 m), the scan has few points and the far ones are coarse (the floor-colour edge was used
out to 3.5 m: ~0.3 m per mask row there; plain walls give little depth). AMCL was set to distrust the ZED's
heading (rotation noise 0.3) and to treat scan points as precise (sigma 0.15 m), so it rotated its estimate to
fit those few points onto the wall it knew best, the near right one.

**Fix pushed, NOT tested yet** (commit `1ce6574`): rotation noise 0.3 -> 0.05 (keep the ZED heading through a
turn), sigma_hit 0.15 -> 0.25 m, z_rand 0.5, 40 beams, floor-colour scan only out to 2.5 m. The car's Wi-Fi
dropped before it could be copied over. To install:
```bash
cd ~/ros2_ws/src/sar_mission/config
wget -O amcl.yaml https://raw.githubusercontent.com/yeyetaut/Search-no-rescue/1ce657461d11bd4fab58b04860a6f1c659612cf6/sar_mission/config/amcl.yaml
wget -O png_map.yaml https://raw.githubusercontent.com/yeyetaut/Search-no-rescue/1ce657461d11bd4fab58b04860a6f1c659612cf6/sar_mission/config/png_map.yaml
```
(or `git pull` the branch and copy `sar_mission` to `~/ros2_ws/src`).

## 4. Next, in order

1. **Repeat the turn that failed** with the new settings: `amcl_test.sh yellow 90 test`, near the right wall
   turn left to face the left wall. Pass: the car axis in rviz turns left with the car and stays there.
   If it still snaps: read that run's bag (`~/sar_reports/amcl_<time>/bag`): ZED heading vs `/amcl_pose`
   heading over time, and the scan while facing the far wall. Next things to try: only let AMCL update when
   enough beams hit (skip near-empty scans), or raise `update_min_d`/`update_min_a` further.
2. **Full hand-driven laps**: along a plain wall at ~0.5 m, past the glass, back to a known point. The court
   lines are measured on the drawing: the T **(0.00, -0.60)**, service-box front inner corners **(+-1.60, -0.60)**.
   Pass: within 0.15-0.2 m (`ros2 run tf2_ros tf2_echo map zed_camera_link`).
3. **Patrol** (`amcl_test.sh yellow 90 patrol`): unplug keyboard/mouse, clear the court, controller in hand,
   O = AUTO. The car drives the 14 waypoints, then heads for an exit zone (Ctrl-C after waypoint 13 to skip).
4. Then a full mission run (`run` mode).

## 5. Notes for whoever is on the car

- **Always** start ROS through `amcl_test.sh` or `source ~/tour/env.sh` in every terminal: without it, nodes
  started before and after a Wi-Fi change can't see each other.
- The car's address changes with the network (172.20.10.3 on the phone hotspot, 10.171.54.224 on 7 Dec
  afternoon); `hostname -I` on the car. The Wi-Fi dropped repeatedly; keep it near the hotspot.
- rviz: `localization.rviz` has no camera image on purpose (it crashed rviz2). Use `rqt_image_view` for the camera.
- The old `feature/png-map-amcl` branch on GitHub is an outdated first attempt (built on older code); use
  `feature/png-map-amcl-car`.
