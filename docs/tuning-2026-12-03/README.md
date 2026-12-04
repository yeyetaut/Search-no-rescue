# Speed PID, reverse, turns and driving around: 3 Dec 2026

**Result.**
- **Forward speed:** car_control's speed PID holds a 0.5 m/s target at **0.49 m/s**, using throttle 104–105.
- **Reverse speed:** a new reverse PID holds a −0.3 m/s target at **0.30–0.40 m/s**.
- **Turns:** at full steering (`max_steer` 0.2) the car turns in a circle of **1.4–1.7 m radius**. That is the main limit on driving around: a waypoint closer than that, off to the side, can't be reached going forward, so the car circles it. This PR adds 3-point turns and lane spacing that accounts for the turning circle, and raises `max_steer` to 0.3. **None of this has run on the car yet.**

**Before the car is used again:**
1. Copy this `sar_mission` to the car and run `colcon build --packages-select sar_mission`. The car still has the version from before this PR.
2. `max_steer` is now 0.3, which is ±37 servo units instead of ±30. **Check it on the stand.** At full left and full right the wheels must not hit the stop and the servo must not buzz. If they do, set it back to 0.25 or 0.2.
3. Measure the turning radius at the new `max_steer` and put it in `turn_radius`. Measure the distance from the camera to the rear bumper and put it in `car_rear_offset` (currently a guess of 0.45 m).
4. **A plain wall is not seen** (see [Problems found](#problems-found)). The car hit a wall today. Keep a spotter next to it.

---

## What changed on the car (not in this repo)

`car_control` lives only on the car. `tools/patch_cc.py` is the exact patch applied to `~/ros2_ws/src/car_control/src/car_control_test.cpp`. The backups on the car are `~/car_control_test.cpp.bak_20261203` and `~/car_control.launch.py.bak_20261203`.

| File | Setting | Before | Now | Why |
|---|---|---|---|---|
| `car_control.launch.py` | `speed_pid_enabled` | false | **true** | The speed PID was never on |
| | `speed_kp` / `speed_ki` | – | **2.0 / 1.0** | Speed from 0.43 to 0.49 m/s, with no stalls |
| | `throttle_ff`, `throttle_min`, `throttle_max` | – | **104.0, 104, 105** | 104 stalls from a standstill; 105 runs at about 0.5 m/s. Only 2 forward values are usable, so the PID switches between them |
| | `rev_speed_kp` / `rev_speed_ki` / `rev_throttle_ff` | – | **2.0 / 1.0 / 96.0** | New reverse PID |
| `car_control_test.cpp` | reverse | open loop | **PID on backward speed, throttle 95–97** | Never sends 100 while reversing, because that would restart the Arduino's brake → reverse sequence. Holds 96 until the car really moves |
| | integral | always running | **only while moving** (> 0.05 m/s) | The 1–3 s start-up delay wound the integral up |
| `~/tune/zed_tune.yaml` | `pos_tracking.area_memory` | true | **false** | With it on, tracking kept going to SEARCHING and odometry jumped up to 1 m and 10° |

The forward throttle can't go above 105: car_control clamps it, and the course spec limits it too.

---

## Measurements

### Speed
| Test | Result |
|---|---|
| Forward, target 0.5 m/s, 2.5 m | Settles at 0.494 m/s (−1.2 %). Starts moving after about 1 s and reaches speed after 1.7 s. The 40 % "overshoot" in the log is odometry noise: single samples jump between 0.2 and 0.7 m/s |
| Reverse, target −0.3 m/s | Real speed −0.21 to −0.40 m/s. It starts moving **1.0–3.2 s** after the command (the ESC's brake → reverse delay). Heading drifts 1–5° over 1–2 m with the steering centred |

### Heading (30° step at 0.5 m/s, `tools/sp.sh heading_step`)
| Settings | Overshoot | Error left at the end |
|---|---|---|
| kp 0.5, ki 0.3, i_limit 0.15 (the 2 Dec values) | 9.5° | 8.8° |
| kp 0.5, ki 0.3, i_limit 0.3, **i_zone 0.15** | 4.6° | 2.7° |
| kp 0.8, ki 0.3, kd 0.1, i_limit 0.3, i_zone 0.15 | 6.6° | 2.3° (settled at 6.6 s) |

There is only one run of each, and the last run ended with an odometry jump. `mission.yaml` keeps **kp 0.5, kd 0** with the new `i_limit` 0.3 and `i_zone` 0.15. The kp 0.8 / kd 0.1 setting hasn't been shown to be better.

`i_zone` (new in `HeadingPID`): the integral only runs while the heading error is below 0.15 rad (about 9°). A turn can't wind it up, which is what caused the overshoot. On straight driving it learns the steering trim, and the trim is now kept across waypoints and stop-and-look pauses (`soft_reset()`).

### Turning circle (`tools/square_test.py`, 1.8 × 1.5 m rectangle of waypoints, log in `logs/`)
- Got to 3 of 4 corners, 16.8 m in 35 s, average 0.48 m/s.
- At full steering, the radius was **1.4–1.7 m** and the turn rate 15–20°/s, measured over 5 turns.
- Corner 1 sat 1.5 m to the side of the car, about the size of the turning circle. The car went past it and drove a full loop. That 1.5 m side took 17 s.

---

## Code changes in this PR (`sar_mission`)

| Change | Where |
|---|---|
| **3-point turn.** If the point the car steers at is more than 60° off the nose and inside the full-lock circle, it reverses with the wheels turned the other way. It stops once a forward turn reaches the point, or after 1.2 m. At most 3 per waypoint. Time spent reversing doesn't count towards the waypoint timeout | `mission_node.py`, `avoidance.py` (`turn_center`, `arc_pose`, `reverse_turn_side`, `reverse_turn_done`) |
| **No rear camera,** so before and during reversing the rear bumper's path is checked against the court walls and the pre-built map (`rear_clearance` 0.25 m). It needs at least 0.3 m of room to start | `mission_node.py` (`reverse_room`) |
| **Getting unstuck** now reverses 0.5 m by distance. The old 1.5 s was shorter than the ESC's reverse delay, so the car probably never moved | `mission_node.py` |
| **Lane spacing vs the turning circle.** The planner uses the real lane gap; lanes are spread evenly, so asking for 3.0 m across 6.6 m gives 2.2 m. A lane change narrower than 2 × `turn_radius` costs `lane_turn_penalty` (10 s). With `allow_reverse` off, only gaps the car can U-turn in are used. A 3.5 m option was added | `coverage.py` (`lane_layout`) |
| Config: `max_steer` 0.3, `allow_reverse` true, `turn_radius` 1.5, `reverse_speed` 0.3, `reverse_startup_s` 3.0, `car_rear_offset` 0.45, `lane_spacings` [1.5, 2.0, 2.5, 3.5] | `config/mission.yaml` |

`allow_reverse: true` **needs the patched car_control** described above. On any other car_control, set it to false.

Tests: 87 pass (`python3 -m pytest test`). They include a simulated car with today's 1.5 m turning circle. Without the 3-point turn it circles a waypoint 1.5 m to its side forever. With it, it reaches the waypoint in under 15 s.

---

## Problems found
- **Plain walls.** The car drove into a wall. A test standing still found nothing within 2 m in the depth image after it was moved away, so the plain wall most likely gives no depth at all. The new "blind view" check (stop when ≥ 50 % of the centre of the depth image is invalid; a clear scene has 0–4 %) stopped the car at 0.55 m from something in the rectangle run. Whether it catches that wall is untested. Raising the ZED's `depth.depth_texture_conf` (live setting, currently 100) may give the wall real depth or mark it invalid. Also untested. **4 Dec: don't.** Stereolabs advise keeping it at 100; lowering it removes the wall's depth. Try the NEURAL depth mode instead (see [depth-fixes-2026-12-04](../depth-fixes-2026-12-04/README.md)).
- **The floor fit fell back to "level"** on every run today. That's harmless so far, because the camera really is close to level.
- **The motor stalls at full lock** at throttle 104, which slows the turns.

---

## Tools (`tools/`, run on the car from `~/tune/`)
| File | What it does |
|---|---|
| `sp.sh <mode> [-p ...]` | Checks joystick mode and other `/cmd_vel` publishers, runs one `drive_test` (`dt.py` from the 2 Dec tools) with the safety stop on, then prints a summary and the speed log |
| `bg.sh "<cmd>"` | Runs a command detached, so a dropped hotspot doesn't kill a run halfway |
| `spdlog.py <s> <csv>` | Logs car_control's `speed_debug` and the steer/throttle sent to the Arduino |
| `rev_test.py <v> <m> <s>` | Reverses with the steering centred until the distance or time is reached |
| `square_test.py [a b speed loops]` | Rectangle of waypoints, steered like the mission (heading PID and steering filter) |
| `patch_cc.py <cpp>` | The car_control reverse-PID patch (see above) |
| `odom_check.py`, `trk_status.py` | Odometry rate and jumps, ZED tracking status |
| `floor_check.py`, `front_check.py`, `front_log.py`, `what_ahead.py`, `centre_depth.py`, `invalid_frac.py` | What the depth image sees ahead: floor fit, phantom obstacles, share of invalid depth |
