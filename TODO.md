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

## 1. Skyline observation on real frames (top priority)
- The expected line (from the map) sits on the real wall–floor junction, so the map and the camera calibration
  are fine.
  - A pitch / height sweep on the frames confirmed it: ±1° or ±1.5 cm is worse.
- Old problem: the observed line sat 20–60 px up the wall, because `wall_mask` (`grey_sat 14`, `min_val 130`) missed
  the shadowed, floor-tinted bottom of the real walls. Every column then looked "occluded", giving false LOSTs.
- **Done 9 Dec (offline, on the 170 frames of session 20261209_141514):**
  - `observe()` now takes the wall base as where the **wooden floor** starts (`floor_mask`: orange, S ≥ 80). It
    falls back to the end of the wall mask where no floor is seen.
  - `wall_mask` thresholds are now 60 / 90.
  - Result: verdicts on 145/170 frames (was 32). Median columns matching at the fused pose 0.30 (was 0.00).
  - `search()` no longer tries poses inside walls or obstacles. It had found "fixes" outside the court, where
    every column counts as occluded and costs little. All 6 fixes were 0.56 m / 12° off, on the edge of the search
    box.
  - `skyline_ok` now refuses results where > 50 % of the columns are explained away as unmapped things.
  - Skyline LOST now needs < 5 % matching (was 15 %) for 5 checks in a row (was 3).
- **Still weak:** at the fused pose the median match is 0.30; at 1 m / 15° off it is 0.16. That's not enough to
  tell right from wrong reliably.
  - On the recorded run the search now gives no fixes at all, rather than wrong ones.
  - Mostly "not distinct" or "mostly occluded" (people, standees, cones in view).
  - The 3 px tolerance is small next to the ~10 px scatter of real wall bases.
- **Checked on all 10 sessions of 9 Dec (offline, 116 frames where the EKF and AMCL agree, search started 0.3 m /
  8° off):** 1 fix in 464 tries, and it was wrong.
  - 377 refused as "mostly explained away as unmapped things": at 14 cm camera height the clutter (people, shoes,
    boxes, standees, cones) covers most of the wall base.
  - At the reference pose, only 15 % of wall-base columns match within 3 px; the rest scatter ±30 px.
  - Changing the occlusion rule doesn't rescue it: "flipped" 1 fix, "only standing-vs-wall" 7 fixes, 1 right.
  - **Verdict: the skyline position search is not usable on real frames.** Keep it as a "lost" check at most.
- **Tried: heading from a straight wall base** (scratchpad `wallline.py`):
  - Method: the wall-base points go onto the floor, then a RANSAC line (≥ 1 m long, < 3.5 m away). The court walls
    run along x / y, which gives the heading. Kept only if a tall map wall is right behind the line.
  - Renders (true pose known): a line in about 20 % of frames; error median 0°, 83–86 % within 4°, 2–3 % over 10°.
  - Real frames: a line in 62 of ~630 frames. It reads **+5.5° (median) more than the EKF/AMCL heading, even when
    those two agree**. Camera roll ±3° doesn't explain it.
  - **Explained (9 Dec night, from the runs): the wall line itself is biased, not the camera or AMCL.**
    - Clean cone bearings vs the bearing predicted from AMCL's pose: median −0.2°, IQR ±2° (n 36), so AMCL's
      heading is right. A camera yaw would cancel anyway (AMCL and the image both use `zed_camera_link`).
    - The wall-line error grows as the wall gets close (−7.6° under 0.45 m, −2.6° beyond 1.2 m): a floor-plane /
      projection error (≈ 2.2° of line angle per 1° of pitch), not a yaw offset.
    - Not used. No arena check needed.
- [ ] Not tried: masking people (YOLO person class). It won't save the position search: the clutter is mostly
  not people.
- [ ] Until it gives fixes: keep `pose_ekf: shadow`.
- [ ] Not tested on the car yet (deploy, then a hand-driven localisation run).

## 2. AMCL vs EKF heading
- **Checked 9 Dec.** I drew both poses' predicted cones and walls on the camera frame nearest each of the 14
  resets, and judged which matched the real cones:
  - AMCL right 4×, EKF right 3×, unclear 4×. One was a position reset.
  - So the heading resets were coin flips.
  - Both were often ~10° off.
- **Done:**
  - AMCL is no longer reset on heading alone (`amcl_reset_max_yaw: 0`); position resets (> 0.5 m) stay.
  - The reset log line prints the heading gap too.
- **Report fix:** the "AMCL" copied into the dashboard records is the last `/amcl_pose` message.
  - AMCL publishes only after enough movement, up to 6–12 s apart while turning.
  - `loc_report.py` now compares at each AMCL update instead. Position p90 34 cm (was shown as 59 cm); the heading
    gap p90 25° is real.
- [x] Why the EKF heading drifts from AMCL by 15–25° (found 9 Dec night, from the goto logs):
  - Standing runs learned a gyro bias of −0.1 deg/s and stayed within ±0.15. In every driving run (goto3/5/6) the bias
    jumped to +1.3..+1.6 deg/s about 10 s in, at the first full-lock reverse: AMCL fixes 13–17° off the gyro heading,
    all the same way (AMCL's heading between its updates is the ZED's, which slips in tight turns), were absorbed as
    "gyro bias", and that bias then turned the EKF heading for the next 30–40 s.
  - Fixed: pose fixes (AMCL, landmarks) no longer change the gyro bias (it is learned standing still only); the bias
    is capped at ±0.5 deg/s; a fix's heading counts less while turning (std + |yaw rate| × 0.3 s).
    Replay of that reverse: bias max 0.92 → 0.09 deg/s (true −0.10). `test/test_heading_bias.py`.
  - AMCL's own heading (checked on cone bearings): median error 2° after small turns, 4.5° after turns > 20°. So
    the 13–17° gaps were mostly the EKF's bias, not AMCL. `alpha1` 0.05 → **0.1** (`amcl.yaml`); not 0.15 (the
    7 Dec snapping). [ ] Watch for snapping in the next run.
- [x] "Both poses outside the left wall": not at the start (every session starts at x −2.82..−2.87). It came later:
  - goto3 (150–200 s) and goto6 (end): the EKF ran 58–125° off the raw pose and gated every AMCL fix (70–90 in a
    row); AMCL fixes never count towards "lost", so it never came back.
  - Fixed (`landmark_fusion.py`, `_amcl_gated`): 5 gated AMCL fixes in a row over ≥ 3 s that agree with each other
    widen the EKF and take the fix (logged as "forced").
  - AMCL itself was 0.2–0.3 m outside only during the hand-drive to the glass back wall.
  - The x −3.4..−3.9 values in zone_fix lines are rejected red-mat candidates ("cut off"), not poses.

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
  - **Done 9 Dec (offline):** `cone_fix_std()` makes cone fixes less trusted with range. Position sd is
    hypot(0.10, 0.05·r²) for 2+ cones, or hypot(0.25, 0.05·r²) for 1 cone; the heading sd uses the same far-cone
    error over the cones' spacing. That is 0.11 m at 1 m and 0.61 m at 3.5 m. The drive-1 fix would now move the
    EKF ~6 cm instead of 0.6 m.
  - **Done 9 Dec night (offline):**
    - A cone further than 2.5 m is not used while the EKF is sure (sd < 0.3 m) and not lost (`cone_far_range`,
      `cone_far_min_sd`). That covers the start, where the pose is known.
    - Stereo depth for the cone distance (`cone_depth: true`, off by default): the median depth on the cone's axis
      20–60 % up, put on the floor, plus the body radius. Used only within 35 % of the image-row distance; then the
      sd is 3 cm + 3 %. Synthetic test: within 3 cm at 2.5 and 3.4 m.
    - [ ] On the car: turn on `cone_depth`, check zone_fix's CPU and the "stereo" distances in the CONES lines.
  - [ ] Check the new sd on the car (the zone_fix log prints it).
  - Drive tests now run with `amcl_reset_from_ekf: false` (`~/maps/start_goto.sh`).
- [x] Reverse was refused ("0.0 m clear behind") right after that (checked 9 Dec night on the logged poses):
  - At the green start (goto4, goto6 #2) it was right: the bumper was 8 cm from the back wall.
  - Next to the HOSTAGE box (goto1, goto6 #1) it was the check: 0.1 m cells, ±3 cells, so it needed ~0.4 m, not
    `rear_clearance` 0.25; the bumper was 0.48–0.68 m from the box, and AMCL lagging 0.1–0.2 m made it "0.0".
    Fixed: `rear_point_clear` uses the static map's distance transform (`clearance_lookup`, 2.5 cm).
- [x] `stop_after_route`: the end message now names the skipped waypoints ("route ended ... 1 of 1 waypoints
  SKIPPED: 0 stuck"); the search route's end message too.

## 4. Posters
- [ ] Fill in `~/maps/posters_expected.json` on the car. Arena frame, metres, from the court centre:
  - x across the 6.38 m width;
  - y towards the front wall;
  - entries like `{"class": "SAFE", "x": .., "y": ..}`.
- [x] **Done 9 Dec (offline), not tested on the car:** design ID and snapping, below.
  - `poster_designs.py`: YOLO boxes of HOSTAGE / INJURED / THREAT get their design (template match against the
    references, in the detector process). SAFE designs come from the star colour, as before.
    - On the 63 recorded boxes it named 7 of the 20 non-SAFE boxes ≥ 40 px tall, all correct by eye. The rest
      (oblique, blurred, cut off) stay unnamed rather than guessed.
    - SAFE "no sign" is never named: a missed star isn't proof of no star.
    - Designs named after a bare class get a " 1" ('Threat' → 'Threat 1').
  - `targets.py`: one target per design.
    - A named sighting merges into its design's target within 1.5 m (`design_merge_radius`), and never into
      another design's target.
    - `distinct()` drops a second target of a design and keeps close targets of different designs.
    - Unnamed sightings merge by class and position as before.
  - Snapping (`snap_along_ray`, `target_snap`, `target_snap_max_shift` 0.5): reported and answer positions move
    along the median line of sight onto the nearest wall / obstacle face of the static map, 5 cm in front of it.
    The sightings are kept; the report adds `design` and `snapped` (m moved).
  - [ ] Check on the car: the poster log lines show the design; count targets vs standees.
  - [x] Clamping (9 Dec night): a target still inside a wall / box / off the court after snapping moves to the
    nearest free point (≤ 1 m). Snapping no longer slides a point deep in a wall far along it (shallow views): at
    most `target_snap_max_shift` back, now 0.35 (was 0.5, from the simulation).
  - [ ] Not done: excluding snapped posters from the skyline's learned standee boards (skyline isn't used).
- [x] 23 targets for ~12 standees: same-class targets within 0.75 m count once (`target_same_class_radius`);
  different designs are never merged. Replay of the 14:15 session's 1317 sightings: 20 → 13 distinct targets
  (SAFE 202/22, THREAT 205/102, INJURED 48/17, SAFE 217/77/27 merged). The 3–4-sighting ones left are noise.
- [x] **Snap recognised posters to the nearest obstacle or wall** in the map (user's request, 9 Dec).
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
- [x] **One target per poster design** (user, 9 Dec: every poster has a unique design; today the same poster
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
- [x] Back-and-forth around the goal (radius 0.3): within 0.8 m at 84 s, 0.5 m at 92.9 s, 0.3 m at 107 s. The run's
  `waypoint_radius` 0.8 (mission.yaml) would have ended at 84 s; `start_goto.sh` already uses 0.5. No change.
- [x] "blocked" / "stale" (checked 9 Dec night):
  - Of 519 floor-check obstacles, 451 were within 0.2 m of a map wall / box and 13 on known standees: real. The
    "phantom at −45…−50°" at the green start is the right wall, 0.4 m away.
  - goto3 49–59 s: a real SAFE standee 0.8 m ahead; the mode flipped clear ↔ blocked 9× in 10 s and every clear
    tick restarted the 1 s blocked timer, so the blocked reverse never came. Fixed: the timer restarts only after
    0.5 s clear (`blocked_clear_after`).
  - Stale: depth took up to 300–470 ms while YOLO ran: 18 stops at the 0.5 s limit. Now 0.8 s (`scan_max_age`).
  - Control loop: every 100–108 ms, worst 130–300 ms; posters 90–330 ms (worst 615) in their own process.
- [x] Jolt threshold: the 5 forward stops logged jolted 5.1–7.5 with nothing within 0.46 m: all false. Default
  and `start_run.sh` now 9.0. [ ] Still no real bump measured: log one gentle bump on purpose (needs "go").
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
  - Offline, 9 Dec:
    - The A* path was fine: straight down x −2.74, then diagonal, 0.74 m from the standee.
    - A simulation of the start (kinematic car + `choose_command` + the court map + the standee + virtual walls)
      did NOT reproduce the veer. It did show `car_half_width` 0.30 is too wide for this corridor: with a 0.15 m
      start-pose error toward the wall, the virtual wall falls inside the corridor and the car is 'blocked' at
      t = 0; a +5° heading error ended 'blocked' too.
    - **Changed `car_half_width` 0.30 → 0.20.** That reached the goal in 6 of 7 simulated pose-error cases (not
      +10° heading).
  - `goto6.log` (car `~/maps/logs_20261209/`), read 9 Dec:
    - The veer happened in **"Drive mode: clear"** (91.7–95.1 s), i.e. path following, not the avoidance. AMCL
      went (−2.82, 4.33, −90°) → (−2.64, 3.53, −78°). "avoid" only at 95.1, "blocked" at 95.8.
    - From the start the floor-colour / floor-end checks saw a phantom 0.8 m at −44…−50° (the right wall area).
    - A cone fix at 92.5 s moved the EKF 0.21 m (sd 0.13); the car steers on AMCL, so it didn't steer from it.
    - While reversing, the EKF's gyro-bias estimate ran from +0.02 to +1.6 deg/s and the EKF ended 18° off the
      raw pose: a likely source of the 15–25° EKF heading drift (section 2).
  - [x] The veer (checked 9 Dec night, A* + PID rebuilt from the logs): every green start (drives 1, 2, 5, 6)
    turned 27–35° left in ~2 s starting ~1 m out. AMCL and the gyro agree, so it really turned. The rebuilt PID
    asked for +0.05..+0.07 LEFT while the car stood still for ~2 s (the I term wound up), then right (−0.08..−0.18)
    while it kept turning left: a physical left pull the I term had not learned yet (straight needs ~0.07 right,
    3 Dec), possibly with the front wheels leaving the mat at y 3.955.
    Fixed: the I term starts at `steer_trim` −0.07 and is not learned while standing; a `steer_debug` log line
    every 0.5 s (error, P / I / D, steer sent, speed). [ ] Check on the next drive from the green start.
  - [x] Reverse overshoot (asked ≤ 0.7 m, reversed 1.2 m): the distance was measured on AMCL's pose. Now it's on
    the ZED odometry (`odom_xy()`, also used by the stuck check).
- After drive 6 the user drove by hand to the back (glass) wall. AMCL put the car at y −5.5, 0.6 m outside the
  court (wall at −4.86). AMCL is weakest at the glass end.
- Car-only (not in git): `~/maps/start_goto.sh` (drive-test params: stop_after_route, amcl_reset_from_ekf false,
  impact_min_jolt 8, waypoint_radius 0.3) and car_control's reverse throttle in `car_control.launch.py`.

## 7. CPU / GPU (9 Dec evening, car in the lab, all static)
Tools (`tools/car/`): `bench_perf.py` (per-stage ms on live ZED frames), `bench_topics.py` (CPU to just receive
each topic), `cpu_ab.sh <label> <zed yaml>` (whole static stack, Timing lines + top), `prof_run.sh` (same, with
`SAR_PROFILE_S`: cProfile of the mission's main / control / perception threads, `sar_mission/profiling.py`).
Both scripts put `~/sar_reports/floor_calib.json` back on exit: a static start off the court saves its own IMU floor
over it (it happened once tonight; restored to the goto6 arena value, the lab one kept as `floor_calib.lab_*.json`).
- **The code itself is fast:** depth → scan with all checks 17 ms a frame; YOLO 48 ms (letterbox 11, TensorRT 21,
  full-frame stars 14). The GPU is mostly idle (GR3D 0–28 %): nothing to gain there.
- **The cost was Python overhead in the mission process (one GIL):**
  - Receiving a message in rclpy (Foxy) costs the receiving thread ~1.5 ms (IMU), 4 ms (odom), 13.5 ms (an
    image). Raw (serialized) subscriptions and Fast DDS shared memory don't help: it's in the main thread.
  - **rclpy's logger looks up its caller with `inspect` on every call, throttled or not: ~2.3 ms a call idle,
    ~15 ms under load.** That was 70 % of the control loop's time, plus lock waits in the ROS thread.
- **Done:**
  - `fast_log.py`: `FastLogMixin` on MissionNode and ZoneFix. Same lines and throttling; a throttled call is
    22 µs instead of 2,333 µs.
  - ZED IMU 200 → 100 Hz (`sensors_pub_rate` in `zed_mapping*.yaml`): the mission received 190 IMU msgs/s.
  - `OPENBLAS_NUM_THREADS=1` (mission, zone_fix): a 3×3 `inv` took 1.4 ms under load.
  - EKF update: one inverse instead of solve + inv; `blind_fraction` on every other pixel.
- **Result (same static stack, `cpu_ab.sh`):** mission process 190 % → 86 % CPU; depth processing 42–44 → 20–29 ms a
  frame, 7.3–8.1 → 7.4–9.3 frames/s; control loop CPU 20 s → 4 s per 90 s; posters 122–153 → 109–124 ms.
- Tried and dropped: images at 10 Hz (saves CPU but the mission then got only 4–6 depth frames/s).
- `gsd-sharing` hidden from autostart (`~/.config/autostart/…Sharing.desktop`, Hidden=true) and stopped: polkitd
  47 % → 25 %. The rest is GNOME itself; running the Jetson without the desktop would need sudo.
- **Localising faster (same evening):**
  - Skyline search (`skyline.py`): the wall-base row once for all poses, image rows only where a ray meets an
    object, a padded height grid with one flat index, no rays for poses inside walls. Same results on 20 recorded
    searches (max difference 0); on the car 1,258 → 652 ms a search alone, 1.8–2.4 → 0.6–1.0 s inside zone_fix.
  - zone_fix's skyline thread runs every `skyline_period` from the start of a round (it slept 2 s after the work:
    while lost, ~4 s a round). zone_fix CPU 64–71 % → 42 %.
  - Start-up: the poster detector loads in the background (WAIT won't start the run before it is ready), and
    `floor_calib_timeout` 10 → 4 s (the depth fit failed on the court at every start today; the IMU is used).
    Launch → AMCL start pose 30–38 s → 15 s; → ready to run ~38 s → ~22 s (the detector is now the slowest part).
  - zone_fix's main thread is 74 % idle: cone / mat checks could run faster than `period: 0.5`, but then 3
    nearly identical frames would "agree" sooner. Try it in the arena (with a larger `agree_n`).
- [ ] Not yet measured in a DRIVING run: compare the Timing line with drive 6 (control 101 ms, depth 5.6/s at
  159 ms).
- [ ] Left: the main thread still spends ~30 % of a core receiving messages (Foxy's floor). Next steps if needed:
  depth → scan in its own process (like the poster detector); start-up floor RANSAC (150 ms a try, loops `np.cross`).

## 8. Map holes, poses inside boxes, snapping simulation (9 Dec night)
- `court_ply.pgm` had 38 free pockets the car can't reach: 12 inside boxes (their outlines are hollow), gaps in the
  wall lines, a 7.5 cm strip inside the right wall. AMCL could put the car inside a box, and with `pose_ekf: shadow`
  the car drives on that pose (the team saw it get stuck at a box).
  - Fixed: `fill_enclosed()` (planner.py) fills them when the mission loads the map; the map file is filled too
    (`tools/mapping/fill_map_holes.py`, original kept as `court_ply.pgm.orig`, laptop and car).
  - An AMCL pose >= 5 cm inside a wall or box is not a fix; AMCL is reset out (to the EKF if sure, else the nearest
    free point). zone_fix candidates inside a box are dropped. Not seen in a run yet: look for
    "inside a wall or box" in the log.
  - The skyline height map has no pockets inside boxes; its only one is the right-wall strip: left as is.
- Snapping simulation (Blender scan + 12 A3 posters on boxes / walls / standees, 424-frame drive, the mission's own
  maths and registry, depth and AMCL errors added; scripts in the session scratchpad, not in the repo):
  - Helps most with a consistent depth error: depth 10 % long or short, wall / box posters 0.16-0.21 -> 0.10-0.12 m
    median. With random errors only it barely matters (averaged out). A perfect reading ends 4-6 cm out (`offset`).
  - Box pile: the poster rests on its bulge ~0.24 m in front of the map outline, so it snaps ~0.18 m into the pile.
  - A standee < 0.5 m in front of a wall is pulled onto the wall when depth reads long (Blue Star: within 0.5 m
    100 -> 84 %). `target_snap_max_shift` 0.35 would reduce it (and help walls less).
  - Shallow views (~25 deg to a wall, from 2 m): a reading behind the wall slides ~0.45 m along it. Two fallbacks
    tried (snap straight onto the face; no snap) both made small boxes worse: not kept.
  - The feature matcher at 640x360 reads posters only up to ~0.9 m; YOLO doesn't work on the flat renders.

## Later
- [ ] Switch to `pose_ekf: drive` once the skyline works; then a driving test (only after "go").
- [x] Team sync: `main` = `feature/cone-landmarks` (fast-forwarded on 9 Dec at the user's request, no PR).
