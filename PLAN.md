# Search and Rescue – plan

Challenge: Week 13 (early Dec 2026), 30% of grade. 20 × 20 m arena, obstacles in place, start in a coloured
corner zone. In ≤ 20 min: find & classify targets (SAFE / INJURED / HOSTAGE / THREAT) with locations,
bump as few obstacles as possible, read the exit sign colour and drive out through that exit.

## Approach
- **Pre-map** the arena with RTAB-Map (ZED2) from the start spot; run in **localization** mode → drift-free pose.
- **Global path**: A* on the map's occupancy grid; **local**: depth-camera obstacle avoidance as backup.
- **Search route**: posters are moved after mapping, so the route is planned on the map for camera
  coverage: lanes + greedy gap filling (`coverage.py`). **Exit timing**: leave when elapsed + exit drive
  time (from the map, at the measured speed) × 1.5 + 60 s hits 19.5 min.
- **Targets**: the 15 targets are fixed A3 posters (`targets/`, from the HW4 brief's link) → recognise the
  poster itself (ORB + homography + verification), locate it with ZED depth; sightings merged into located targets.
  No body tracking: the hostage posters are people tied to chairs, which pose rules would call INJURED.
- **Exit**: the coloured 5-pointed star on the SAFE poster → our HW4 star detector (`exit_star.py`), latched
  after 5 sightings → drive to that colour's zone.
- Code: `sar_mission/` (see its README). 40 passing unit tests, perception tested on the real poster images;
  ROS node untested on car.

## Unknowns to check (in this order)
1. **Poster recognition range on the real camera** (print lighting, glare, ZED resolution). Synthetic tests
   say ~130 px tall = ~1.7 m at HD720 with `pub_downscale_factor: 1.0`. If too short: HD1080, or drive closer.
2. ~~Exit sign~~ settled: the star on the SAFE poster; detector already works on all 4 colours.
3. How must targets be **reported** (live on screen? file? to the TAs?) and in what coordinates?
4. Does `car_control` **reverse** with negative `linear.x`? Is `angular.z` proportional steering?
5. RTAB-Map `/map` topic name and whether it publishes the 2D grid in localization mode.
6. ZED wrapper topic names and whether `pub_downscale_factor` / HD1080 run fast enough on the Jetson.

## Test sequence on the car
0. **Measure speed**: time the car over 5 m at `speed: 0.5` → `nominal_speed` in `mission.yaml`.
1. Print a few posters (A3). Node running with motor power OFF: hold each poster at 1, 1.5, 2, 3 m →
   `poster "..." -> CLASS` lines with the right class and a sensible position? Note the max distance.
2. Hold the star survivor poster in view → `EXIT SIGN: colour ...` in the log.
3. Wheels off the ground: start node, check steering direction (`angular.z` > 0 = left) and stop on Ctrl-C.
4. Depth avoidance alone (`use_global_planner:=false`) in a corridor of boxes.
5. Pre-map a small area, calibrate with Publish Point, run one waypoint, then the full route.
6. Full timed rehearsal; tune `speed`, `search_time_limit`, route.

## Timeline (suggested)
| When | Goal |
|---|---|
| This week | Steps 1–3: perception verified on real targets, steering checked |
| Next week | Steps 4–5: pre-map, avoidance, planner on the car |
| Week 13 | Full rehearsals, tuning, challenge |
