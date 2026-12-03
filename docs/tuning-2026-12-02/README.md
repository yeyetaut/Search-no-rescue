# Steering trim and heading PID tuning: 2 Dec 2026

**Result.** With the steering centred, the car curves **left** about 14° per metre. The earlier notes said it veers about 20° right; that was wrong. A steering trim of 92 plus a PI heading controller (kp 0.5, ki 0.3, I-limit 0.15) holds the heading to within 0.1–0.6° on a 3 m straight. A 30° turn overshoots by 6.8°. These values are now saved on the car.

**Before the car is used again:**
1. In the last two runs the car drove 8–13° left of where the ZED said it was pointing. The ZED has most likely **twisted on its mount**. Straighten it, tighten it, then do one 3 m straight run to check (see [Rerunning the tests](#rerunning-the-tests)).
2. While the car drives, **depth frames stop for over 1 s at a time** (see [Problems found](#problems-found)). The obstacle avoidance depends on these frames.
3. The `sar_mission` code on the car is **newer than this repo** (see [Code on the car vs this repo](#code-on-the-car-vs-this-repo)).

---

## What changed on the car

Backups of both files are next to them, named `*.bak_20261202`. The full diff is in [`config-changes.diff`](config-changes.diff).

| File | Setting | Before | Now | Why |
|---|---|---|---|---|
| `car_control/launch/car_control.launch.py` | `steer_center` | 97 (code default) | **92** | 97 curves left about 14°/m |
| `sar_mission/config/mission.yaml` | `heading_ki` | 0.0 | **0.3** | P alone leaves about 3° of steady error |
| | `heading_i_limit` | 0.5 | **0.15** | Caps the I part at 0.045. With 0.5 it built up to 0.12 in a turn |
| | `steer_deadband` | 0.04 | **0.0** | 0.04 in `angular.z` is about 7 servo units, more than the whole correction this car needs |
| | `camera_height` | 0.25 ("MEASURE") | **0.15** | Measured by fitting a plane to the floor in the depth image |

`heading_kp` is still 0.5, `heading_kd` still 0, and the steering filter is unchanged (`steer_alpha` 0.4, `steer_hold_time` 0.5). The launch file is a symlink into `install/`, so the change applies on the next launch. `mission.yaml` was edited in `src/` and copied to `install/`.

The repo's own `sar_mission/config/mission.yaml` is **not** changed in this PR. See [Code on the car vs this repo](#code-on-the-car-vs-this-repo).

---

## Why the 1 Dec attempt didn't fix it

The logs from 1 Dec (`~/pid_run/`, `~/sar_reports/` on the car) show:

- **Only speed tests were run** (3 × `speed_step`). The heading PID was never tuned, and `heading_ki` was 0, so it was P only.
- **`car_control`'s speed PID was off.** `speed_pid_enabled` defaults to false and the launch file doesn't set it. Its log says "speed PID disabled (open-loop throttle)".
- **The deadband threw away the corrections.** In the 14:51 run the car drifted 4.6° left. kp 0.5 × 0.08 rad = 0.04, exactly the deadband, so the steering stayed at 0 for the whole run.
- **In the 14:30 run, the steering had no effect.** The heading drifted left at a steady -0.06 rad/s while the steering command grew from 0 to -0.16. That run was also much faster than the others (0.36 m/s). Both fit the car being in **joystick mode**, where an odd number of presses on button 1 / O makes it ignore `/cmd_vel`. This is a guess from the logs, not confirmed. Today we confirmed that the wiring and sign are correct (next section).

---

## Measurements

The setup for all runs:
- **Speed and distance:** `speed` 0.6 (open-loop throttle 105) on a flat indoor floor, runs of 3 m.
- **Heading and position:** from ZED visual-inertial odometry.
- **Run ends:** after 3 m or 15 s.
- **Depth safety stop:** turned off from 16:17 onwards, with a person standing by (see the problems section).

Sign convention: heading error is target minus current, and a **negative error means the car turned left**. A positive cross value means the car is left of the starting line.

### 1. Steering check (stationary, throttle on brake)

| `angular.z` | Servo value received by the Arduino | Front wheels |
|---|---|---|
| 0 | 97 | straight |
| +0.2 | 127 | left ✔ |
| −0.2 | 67 | right ✔ |

The steering responds, the sign is correct, and the wheels look straight at 97.

### 2. Does the ZED heading match reality?

With the steering at 97 and the PID off, the car drove 2.56 m. **The ZED recorded 35.9° left and 1.03 m left of the line. The person watching saw "left, about 1 m".** So ZED heading is good enough to steer with.

### 3. Runs

| Time | Run | Settings | Distance | End off line | Heading | Log |
|---|---|---|---|---|---|---|
| 16:04 | straight | trim 97, PID off | 2.56 m* | **+1.03 m** | −35.9° at end (about −14°/m) | `…_160420` |
| 16:17 | straight | trim 94, PID off | 2.96 m | +0.23 m | −18.5° at end (about −6.2°/m) | `…_161717` |
| 16:18 | straight | trim 92, PID off | 3.00 m | +0.48 m | −17.4° at end (about −5.8°/m) | `…_161836` |
| 16:20 | straight | trim 92, **P** kp 0.5 | 2.90 m | +0.055 m | about −3° steady (mean −1.6°) | `…_162000` |
| 16:21 | straight | trim 92, **PI** kp 0.5 ki 0.3, I-limit 0.5 | 2.97 m | +0.12 m | **−0.1° at end, mean −0.6°**. I part settled at −0.024 | `…_162103` |
| 16:23 | 30° left turn | PI, I-limit 0.5, 6 s | n/a | n/a | Reached +22° in 6 s. **I part built up to 0.12** | `heading_step_…_162345` |
| 16:25 | 30° left turn | PI, **I-limit 0.15**, 9 s | n/a | n/a | Reached 30° at 6 s, **6.8° overshoot**, recovering when the run ended | `heading_step_…_162523` |
| 16:27 | straight | PI + mission filter | n/a | n/a | **Invalid**: see note | `…_162717` |
| 16:31 | straight | PI + mission filter, ZED tracking reset first | 2.96 m | +0.42 m | within ±2.6°, mean −0.4° | `…_163126` |

\* Stopped by the depth safety stop at an obstacle 0.69 m ahead.

The other logs in [`logs/`](logs/) are runs that stopped early or never moved:

| Log | What happened |
|---|---|
| `…_155522` | False obstacle at 0.44 m, after 4 cm |
| `…_155936`, `…_160557`, `…_161538` | "no depth" safety stops |
| `…_161023` | No commands reached `car_control` (the ROS discovery problem) |
| `heading_step_…_162313` | A stationary software check |

Notes:
- **The trim is non-linear.** 97→94 reduced the drift by 7.8°/m, but 94→92 only reduced it by 0.4°/m. The servo seems to have play around centre, so trim alone can't make the car straight; the I part handles what's left.
- **P only vs PI.** P only settles where the P correction exactly balances the pull, leaving about 3° of error. The I part removes it and settles at about −0.024 (a slight right steer).
- **Overshoot comes from the I part building up in turns.** The PID's anti-windup only stops the I part growing while the steering is at full lock. Once the P part drops below full lock, the I part grows again. Capping the integral at 0.15 limits the I part to 0.045 (twice what holding straight needs). The mission resets the PID at every new waypoint (`mission_node.py`, `heading_pid.reset()`), so build-up doesn't carry from one leg to the next.
- **The 16:27 run is invalid.** The ZED said the car moved 1.8 m sideways while going slightly *backwards*, then 3.6 m sideways in total while its heading stayed within 6°. A car can't do that. Before this run the ZED's position had drifted to about (10.6, 4.1) m, and its pitch reading had moved from −9.8° to +6.3°. The tracking was reset before the 16:31 run.
- **16:31: the heading held, but the car still went 42 cm left.** A heading within ±2.6° explains at most about 14 cm over 3 m. The car moved about 8–13° left of the camera's heading. Runs before the turn tests didn't show this (P only: 5.5 cm), so the **ZED has most likely twisted on its mount** during the turn tests. If it has, the PID keeps the *camera* straight while the car drives at an angle. It would also rotate every target position the car reports (about 0.4 m off at 3 m away, against a 0.75 m tolerance).

---

## Problems found

| Problem | Effect | Status |
|---|---|---|
| **`whoopsie` (Ubuntu crash reporter) using about 90% of a CPU core** since boot, retrying uploads of old rtabmap/rqt crash reports in `/var/crash` | Slows everything, including the ZED | **Fixed**: `sudo systemctl disable --now whoopsie`, permanent |
| **`camera_height` was 0.25 m; it's about 0.15 m** | The depth-to-scan step mis-estimates floor height: one run stopped for a false obstacle at 0.44 m | **Fixed** in the car's `mission.yaml`. The camera is also tilted, not level: about 10° by the ZED IMU. The floor fit disagreed and only matched 15% of points, so treat it as rough |
| **Depth frames drop while driving.** On its own the depth topic runs at about 10 Hz (gaps up to 0.47 s). Inside `drive_test` only about half the frames arrived, with gaps of 1.2 s. When the motor runs, gaps go over 1 s | The depth safety stop fires falsely. **The mission's camera-depth avoidance has the same blind spots** | **Open.** Half-resolution depth with object detection off (`tools/zed.sh`) improved it: 13 Hz, gaps up to 0.20 s on its own, up to 0.87 s inside `drive_test`. It still dropped out while driving |
| **ROS nodes stopped finding each other** after SSH sessions were killed in the middle of restarting the ZED. Fresh nodes couldn't see any other node, while the old daemon still listed them all | Commands silently never reached `car_control`, so the car didn't move | **Fixed** by stopping every ROS process by PID, `ros2 daemon stop`, `rm /dev/shm/fastrtps_*`, then restarting. Avoid `pkill -f <pattern>` over SSH when the command text contains the same pattern: it kills its own session |
| **Slow start and uneven speed.** At `speed` 0.6 the car takes 2–3 s to start moving, then its speed varies from about 0.1 to 1.1 m/s | Time and distance estimates are unreliable | **Open.** `car_control` has a speed PID that has never been switched on (`speed_pid_enabled:=true`, gains `speed_kp/ki/kd`) |

### Suggested fixes for the open items

- **Depth dropouts:**
  - Make the ZED's lighter settings permanent: `general.pub_downscale_factor: 2.0`, plus object detection off if nothing uses it.
  - Move the depth-to-scan step from Python to C++ with `depthimage_to_laserscan` (already installed). Its output `/scan` is also the input slam_toolbox needs for live mapping.
- **Speed:** tune the speed PID with `drive_test mode:=speed_step`. The `/car_control/speed_debug` topic shows the PID terms.

---

## Code on the car vs this repo

The car's `~/ros2_ws/src/sar_mission` is ahead of `main` on GitHub:

| File | Car vs repo |
|---|---|
| `avoidance.py` | Different: the car's version has the `HeadingPID` class |
| `mission_node.py` | Different: the car's version uses the heading PID |
| `targets.py` | Different |
| `drive_test.py`, `tuning.py` | On the car only |
| `config/mission.yaml` | Different: the car's has the heading PID settings |
| `detectors.py` | Laptop only (uncommitted) |

The car's `car_control_test.cpp` (with the speed PID and the `steer_center` setting) isn't in any repo. Someone who knows which version is current should merge these; this PR deliberately leaves them alone.

---

## Rerunning the tests

The scripts used today are in [`tools/`](tools/) (also on the car in `~/tune/`):

| Script | What it does |
|---|---|
| `run.sh <mode> [-p …]` | Checks the car isn't in joystick mode and that nothing else publishes `/cmd_vel`, then runs `drive_test` (3 m, 15 s, speed 0.6, steering filter off) and prints a summary |
| `dt.py` | `drive_test` with a 1.0 s depth staleness limit instead of 0.5 s |
| `zed.sh` + `zed_override.yaml` | Starts the ZED with half-resolution depth and object detection off |
| `steer_check.py` | Steers left, centre and right with the throttle on brake (no motion) |
| `link_check.py` | Checks that `/cmd_vel` reaches the Arduino (no motion) |
| `rate.py` | Measures the depth frame rate and the gaps between frames |
| `floor_fit.py` | Estimates camera height and tilt from the floor in the depth image |

To check the car after fixing the ZED mount, put it on the floor with 4 m clear and someone standing by, then run:

```bash
~/tune/run.sh straight -p heading_kp:=0.5 -p heading_ki:=0.3 -p heading_i_limit:=0.15 \
  -p steer_alpha:=0.4 -p steer_hold_time:=0.5 -p safety_stop:=false
```

A good result is "End off line" under about 0.15 m. If the ZED's tracking has drifted, reset it first: `ros2 service call /zed/zed_node/reset_pos_tracking std_srvs/srv/Trigger`.

After rebooting the car: start `micro_ros_agent`, then press the Arduino RESET button, then start `car_control` and the ZED.
