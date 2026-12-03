# Search and Rescue – plan

Challenge: Week 13 (early Dec 2026), 30% of grade. Rules from the v2 scoring sheet (27 Nov 2026), which replaces
the original brief: a 7 × 10 m court (squash court) with four 1.5 m corner zones, 3–5 obstacles and 12 cardboard
standee targets, all placed on the day. In ≤ 10 min: find, classify (SAFE / INJURED / HOSTAGE / THREAT) and
locate the targets (within 0.75 m), bump as little as possible, read the exit star and drive into that zone.
Full time points for an exit within 5 min. **Our plan: exit within 5 min.**

## Approach
- **Pre-map** the court with RTAB-Map (ZED2); run in **localization** mode → drift-free pose. (Trade-off: no +5
  on-board SLAM bonus, but a reliable pose for the 0.75 m position tolerance.)
- **Global path**: A* on the map's occupancy grid. **Local**: depth-camera obstacle avoidance. The day's
  obstacles aren't on the map, so this is the main avoidance, not a backup.
- **Search route: stop and look.** The camera shakes while driving, so the car classifies only while stopped.
  The route is a set of viewpoints on the map (stop, look one way), picked greedily by new area per second of
  driving + stopping, until the search time for a 5-min exit is used up. Drive fast between viewpoints.
- **Adaptive stops** (no fixed pause):
  1. *Settle*: wait until the ZED IMU gyro is below a threshold, cap ~1 s.
  2. *Look*: one detection on the first still frame; nothing in view → leave now.
  3. *Confirm*: target in view → stay until confirmed (`target_min_observations`), cap ~2–3 s.
  - Run perception faster while stopped, pause it while driving.
  - Skip a viewpoint whose area is already seen and targets confirmed. A target seen while driving gets its own
    stop only if its class isn't confirmed.
  - Behind schedule → shorten the confirm cap and drop the lowest-value viewpoints.
- **Exit timing**: leave when elapsed + exit drive time × 1.5 + margin reaches the limit, aiming for ~5 min,
  hard stop under 10 min.
- **Targets**: currently the poster matcher (ORB + homography + verification against `targets/`, class from the
  filename), located with ZED depth. **Waiting on the TAs**: are the standees the same pictures, and does matching
  count as "hardcoded classes"? Backup: pose-based classifier (ZED body tracking / keypoints + angle rules).
- **Exit**: the coloured 5-pointed star on one target → our HW4 star detector (`exit_star.py`), latched after
  5 sightings → drive to that colour's zone. Keep `fallback_exit_color: ''` (a set colour = hardcoded exit).
- **Answer file**: (x, y, class) per target, in the start-zone frame, written on board.
- Code: `sar_mission/` (see its README). 40 passing unit tests, perception tested on the real poster images;
  ROS node untested on car. **Changed for v2 (3 Dec)**:
  - 7 × 10 court, zones, search area (≥ 1 m from zones), timing (exit deadline 540 s, stop 590 s).
  - Answer file in the judges' world frame.
  - Arena frame anchored on the start pose.
  - The car's heading-PID code (2 Dec) is merged in.

  **Still open**: viewpoint-only route, adaptive stops, speed PID (car_control).

## Unknowns to check (in this order)
1. **TA answers** on the standees and on matching vs "hardcoded classes" (decides the classifier).
2. **Recognition range on the real camera** (sets the camera model, so how many viewpoints the route needs).
   Synthetic tests say ~130 px tall = ~1.7 m at HD720 with `pub_downscale_factor: 1.0` for the poster matcher.
3. ~~Exit sign~~ settled: the star on a target; detector already works on all 4 colours.
4. ~~Reporting~~ settled by v2: on-board answer file, start-zone frame.
5. Does `car_control` **reverse** with negative `linear.x`? Is `angular.z` proportional steering?
6. RTAB-Map `/map` topic name and whether it publishes the 2D grid in localization mode.
7. ZED wrapper topic names and whether `pub_downscale_factor` / HD1080 (and body tracking, if used) run fast
   enough on the Jetson.
8. Does the camera's pitching while driving make `depth_scan.py` see the floor as an obstacle?

## Test sequence on the car
0. **Speed**: time the car over 5 m at `speed: 0.5` → `nominal_speed`. Then find the **fastest bump-free speed**
   between viewpoints.
1. **Settle time**: drive at that speed, stop, log the ZED gyro → time until still (settle threshold and cap).
2. **Time to confirm**: car still, motor power OFF, a target at 1, 2 and 3 m → `-> CLASS` lines with the right
   class and a sensible position? Time until confirmed (confirm cap) and the max distance (camera model range).
3. Hold the star target in view → `EXIT SIGN: colour ...` in the log.
4. Wheels off the ground: start node, check steering direction (`angular.z` > 0 = left) and stop on Ctrl-C.
5. Depth avoidance alone (`use_global_planner:=false`) in a corridor of boxes, including while braking hard.
6. Pre-map a small area, calibrate with Publish Point, run one viewpoint, then the full route.
7. Full timed rehearsal against the 5-min target; tune speed, stop caps, viewpoint count.

## Timeline (suggested)
| When | Goal |
|---|---|
| This week | TA answers; steps 0–4: speed, settle, confirm time, range, steering |
| Next week | v2 config + viewpoint route + adaptive stops in code; steps 5–6 |
| Week 13 | Full rehearsals, tuning, challenge |
