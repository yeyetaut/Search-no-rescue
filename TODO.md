# TODO: localisation (from the 9 Dec 2026 arena test)

Session: `maps/loc_sessions/20261209_141514/` (outside the repo). 10 min, driven with the controller from green
facing red. Report: `python3 tools/mapping/loc_report.py <session> --skyline --draw`. It writes `report.png`, plus
`skyline/*.jpg` with the observed line in green and the expected line in red.

## Results

| | |
|---|---|
| Localised OK | 79 % of the time; "lost" 19 % (9 times, each recovered in 2–23 s, once "gave up, kept best hypothesis") |
| Fused position vs AMCL | median 9 cm, p90 59 cm, max 265 cm |
| Fused heading vs AMCL | median 6.9°, p90 25.5° |
| EKF position sd | median 17 cm, p90 26 cm |
| AMCL resets | 14, all from heading > 15° off (the log line only prints the distance) |
| Cone fixes | 15 of 16 used, 30 cm median off the EKF (p90 87 cm) |
| Skyline fixes | 0 of 5 used |
| Columns matching at the fused pose | median 3 % (simulation: ~40 % at the true pose) |
| Posters | 1,758 detections into 23 targets (duplicates; no `posters_expected.json` to score them) |
| Control loop | every 100–105 ms, worst < 0.3 s (CPU split works) |

## 1. Skyline observation fails on real frames (top priority)
- The expected line (red, from the map) sits on the real wall–floor junction, so the map and the pose are fine.
- The observed line (green, `skyline.observe` / `wall_mask`) is 20–60 px up the wall, and jumps to the ceiling at
  the far (glass) end.
  - Cause: `wall_mask` wants bright grey pixels (`grey_sat 14`, `min_val 130`). The bottom 20–40 cm of the real wall
    is shadowed and tinted by the wooden floor's reflection.
  - The rendered walls in simulation were evenly lit, so this never showed up there.
- Knock-on: observed above expected in every column, so `occluded()` excludes them all. The result is "no verdict"
  (39/84 checks) or LOST (9). The LOST episodes were false alarms.
- [ ] Retune the observation offline on the 170 saved frames and the fused poses. Ideas:
  - detect the wooden floor (orange hue) from the bottom up instead of the white wall;
  - a per-column brightness threshold relative to the upper wall;
  - mark columns invalid where the floor runs to the far glass wall.
- [ ] Target: match at the fused pose from 3 % to ~40 %, and skyline fixes accepted.
- [ ] Until fixed: keep `pose_ekf: shadow`. In `drive` the false LOSTs would make the car stop and look around
  about once a minute.

## 2. AMCL vs EKF heading
- [ ] 14 AMCL resets, all from heading disagreements > 15°, mostly while turning. Check against the frames which
  one was right.
- [ ] Make the reset log line print the heading difference as well as the distance.
- [ ] At the start both poses ran outside the court along the left wall (x ≈ −3.7, wall at −3.19). Look at why.

## 3. Cones
- [ ] Cone fixes are 30 cm median / 87 cm p90 off the EKF.
  - The cones were NOT moved (user, 9 Dec), so the error is in the range.
- [ ] First drive test (9 Dec, `goto1.log`):
  - At the green start, `cone_l` (−2.05, 0.92) is 3.49 m away at +12.6°. zone_fix measured 2.84 m at +11°: the
    right cone and bearing, but 0.65 m short (the tip said 2.82 m, the base 3.21 m).
  - Range from an image row is very pitch-sensitive far away. At 3.5 m the cone base is only ~2.4° below the
    horizon, so 0.5° of pitch error gives ~25 % range error.
  - The fix was accepted at the start (EKF sd 0.24) and moved the EKF 0.6 m. The "sure" EKF then reset AMCL 0.5 m
    forward, and the car steered from the wrong pose into the HOSTAGE standee.
  - To do:
    - range-dependent cone sd (∝ d², or only use cones < ~2 m);
    - gate the first fixes;
    - prefer the stereo depth of the cone when it has one.
  - Drive tests now run with `amcl_reset_from_ekf: false` (`~/maps/start_goto.sh`).
- [ ] Reverse was refused ("0.0 m clear behind") right after that. Probably the wrong pose put the bumper near the
  back wall; check `reverse_room` with the logged raw pose.
- [ ] `stop_after_route`: a skipped (stuck) waypoint ends the run as "route done". Fine for tests, but say so in
  the log.

## 4. Posters
- [ ] Fill in `~/maps/posters_expected.json` on the car. Arena frame, metres, from the court centre:
  - x across the 6.38 m width;
  - y towards the front wall;
  - entries like `{"class": "SAFE", "x": .., "y": ..}`.
- [ ] 23 targets for ~12 standees: look at merging duplicates (e.g. 5 SAFE targets around (0, −3)).
- [ ] **Snap recognised posters to the nearest obstacle or wall** in the map (user's request, 9 Dec).
  - On this session's 23 targets vs the arena scan height map (cells > 10 cm):
    - 11 already within 0.1 m;
    - 7 at 0.15–0.5 m;
    - 5 at 0.5–1.1 m;
    - 1 outside the court: THREAT at x +3.39, wall at 3.19.
  - Plan:
    - Snap along the viewing ray, not to the nearest point. Depth error is mostly along the ray.
    - From the mean `seen_from` point through the target, find the first mapped obstacle within ±0.5 m of the
      estimated range.
    - Put the poster just in front of its face (~3 cm).
    - No obstacle within reach: leave it. It's a free-standing standee.
    - Clamp anything outside the court back inside.
  - Keep the raw position too (report both in `loc_report`), and test on this session.
  - Interaction: a poster snapped to a wall or mapped obstacle must NOT also become a learned standee board in the
    skyline map, since it's already in it.
  - Then merge targets of the same class that snap to the same face (should fix some duplicates).
- [ ] **One target per poster design** (user, 9 Dec: every poster has a unique design; today the same poster
  became several targets).
  - Now: YOLO gives only the class (4 classes), and SAFE also gets the star colour. Targets merge by class and
    position only (`targets.py`, merge_radius 0.6 m), so a pose or depth error of > 0.6 m makes a new target.
  - Plan:
    - Identify the exact design of each YOLO box by feature matching the crop against the 15 reference images in
      `sar_mission/targets/`. The matcher detector's code does this already.
    - Run it in the detector process (a few ms a crop), and store the design on the detection.
    - Targets keyed by design: a confident design match always merges into that design's target, whatever the
      distance, and the target position becomes the weighted mean / best view.
    - Unsure match: fall back to class + position as now.
    - Log the design-ID confidence so wrong IDs show up.
  - Test offline first: run the design ID on the boxes in this session's saved frames (`det` records + `frames/`);
    check that one physical poster always gets the same design and that the 23 targets collapse to the real number.
  - Check with the team whether each of the 15 designs appears at most once in the arena (12 standees).

## 5. Car setup notes
- [ ] The Arduino wasn't on USB after the reboot until the cable was reseated. When it appears, micro_ros_agent
  gets errno 13 (port permissions not set yet) and exits: restart the agent, then press RESET.
- [ ] `polkitd` uses ~50 % of a core: NetworkManager makes ~50 permission checks a second for `gnome-shell` and
  `gsd-sharing`.
  - Closing `gsd-sharing` halved it.
  - To keep it off after reboots:
    `mkdir -p ~/.config/autostart && cp /etc/xdg/autostart/org.gnome.SettingsDaemon.Sharing.desktop ~/.config/autostart/ && echo Hidden=true >> ~/.config/autostart/org.gnome.SettingsDaemon.Sharing.desktop`
  - Don't leave the Settings app open on the car.
- [ ] Floor: the start-up depth fit failed both times (a standee in front / it disagreed with the IMU). The IMU
  fallback gave 0.144–0.146 m high, 6.8–7.2° up, roll +0.4–1.4°, so the mount is fine.

## 6. Goal-drive tests (9 Dec, `~/maps/start_goto.sh x y`, logs `goto1-3.log`)
- Drive 1: stopped after 7 s. A bad far cone fix plus the EKF's AMCL reset put the pose 0.5 m ahead, the car
  steered at the HOSTAGE standee, then "no room to reverse". → `amcl_reset_from_ekf: false` for drive tests.
- Drive 2: 3 false "impacts" (5.1–5.7 m/s² jolts while stopping, first one confirmed false by the user). Each
  marked a fake obstacle on the path and backed off at full lock; looped, then stuck. →
  `impact_min_jolt: 8.0` in the drive-test params (two later stops at 6.0 / 7.5 correctly not impacts).
- Drive 3: **reached the goal** (1.0, −2.2), 8 m path, but in 107 s (≈30 s if smooth). Changes:
  - inflation 0.35 → 0.4 (0.5 closes the corridor at the green start);
  - recognised standees block A* (`standee_block_radius` 0.2);
  - reverse throttle ff 95, range 96–94 (`car_control.launch.py`, backup `.bak_20261209`). Reverses now work
    ("lined up after 0.5 m", "reversed 1.1 m").
- [ ] Back-and-forth around the goal (overshot to (1.43, −1.61), came back, three-point turns). The goal radius is
  0.3 m with a 1.5 m turning circle; try `waypoint_radius` 0.5, or slow down near the goal.
- [ ] 12 × "Drive mode: blocked" and several "depth scan stale – stopping"; the control loop fell behind (266–280
  ms) a few times. Find what blocked it (standees? floor-colour phantom obstacles at −50°?).
- [ ] The jolt threshold for the real run: 2.5 gives false impacts on hard stops; 8 may miss soft bumps. Measure
  real bumps vs stops.
- After drive 3 (user: "the reverse is too much and it's in a circle"):
  - `reverse_steer_frac` 0.6 (reverse at 0.6 × max_steer instead of full lock);
  - `max_reverse_dist` 1.2 → 0.7, `impact_reverse_dist` 0.8 → 0.5;
  - car_control `rev_throttle_fast` back to 95 (keeps the stronger 95 start).
- [ ] Untested on the car: the gentler reverse above.
- Drive 4: the car never moved (motor power was off); "stuck" after 5 s, run over.
- Drive 5: the car moved 1.4 m, but "stuck (no progress)" at 7 s. Progress was judged on AMCL, which lagged
  0.3–0.5 m behind at the start (the ESC also takes 1–2.6 s to start). Drive 1 was the same.
  → `check_stuck` now measures progress on the raw ZED odometry (`zed_pose`).
- Drive 6 (with that fix): failed at the start again.
  - It veered left (heading −90° → −63° in 7 s) towards the HOSTAGE standee at about (−2.0, 3.0).
  - Then "avoid" → "blocked" → reversed 1.2 m (asked for ≤ 0.7) → blocked again → no room to reverse in the
    corner → stuck → DONE at 22 s.
  - The log shows the right wall (0.8 m at −44…−50°, floor-colour / floor-end checks) and then the standee
    (0.35 m at +25…+34°).
  - The green-start corridor is tight: wall 0.38 m to the right, standee ~0.8 m ahead-left. The reactive
    avoidance uses `car_half_width` 0.30, while the real half width is ~0.13.
  - [ ] Next test: start clear of that corridor. Move the standee for the test, or start at another pose /
    heading (`start_goto.sh gx gy sx sy syaw`).
  - [ ] Look at why the avoidance steers left (towards the standee) rather than straight down the planned path.
  - [ ] Check `car_half_width` / `clear_dist` vs the real car.
  - [ ] Reverse overshoot: asked ≤ 0.7 m, reversed 1.2 m.
- After drive 6 the user drove by hand to the back (glass) wall. AMCL put the car at y −5.5, 0.6 m outside the
  court (wall at −4.86). AMCL is weakest at the glass end.
- Car-only (not in git): `~/maps/start_goto.sh` (drive-test params: stop_after_route, amcl_reset_from_ekf false,
  impact_min_jolt 8, waypoint_radius 0.3) and car_control's reverse throttle in `car_control.launch.py`.

## Later
- [ ] Switch to `pose_ekf: drive` once the skyline works; then a driving test (only after "go").
- [ ] Team sync / PR for `feature/cone-landmarks` (not merged to main).
