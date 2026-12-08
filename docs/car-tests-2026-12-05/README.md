# Car tests still to do (5 Dec 2026)

These are what's left of the 4 Dec test list (`docs/depth-fixes-2026-12-04`).
**Nothing here drives the car**: you place it by hand, and a tool measures and records.
Budget about 45 minutes with two people, one placing things and one at the car's keyboard.
Everything runs in a terminal on the car (`source ~/tour/env.sh` first).

The results go into two CSV files: `~/sar_reports/obstacle_tests.csv` and `~/sar_reports/range_test.csv`.
Bring them back, because the settings get tuned from them.

## 0. Set up
1. Update the code on the car (main branch) and build it. Part A of `docs/manual-mapping-2026-12-04/Manual_Mapping_Guide.pdf` has the steps.
2. Start the ZED with the run settings:
   ```
   ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2 publish_map_tf:=false \
       ros_params_override_path:=$(ros2 pkg prefix sar_mission)/share/sar_mission/config/zed_mapping.yaml
   ```
3. Put the car on open floor and run `ros2 run sar_mission camera_check`. It should say `Camera check OK`.
   Note the height and the pitch.

## 1. Obstacle checks: `obstacle_test`
Point the car **straight** at the thing. Measure **along the floor from the point under the camera lens**,
not the bumper, to the foot of the thing. Then run:
```
ros2 run sar_mission obstacle_test --what <wall|glass|box|lowbox|open> --dist <m>
```
Each run takes about 3 s and prints the nearest obstacle straight ahead seen by:
- **depth**: the depth image
- **floor end**: where the textured floor stops
- **floor colour**: where the court colour stops
- **combined**: the nearest of the three, which is what the mission acts on

It then gives a verdict:

| Verdict | Meaning |
|---|---|
| PASS | Combined is within 0.15 m or 15 % of the tape, whichever is bigger |
| MISS | Not seen, or seen too far away: the car would hit it |
| EARLY | Seen too close: the car stops early (safe, but wastes space) |
| PHANTOM | Open floor reads as an obstacle |

| # | Set-up | Commands | What it answers |
|---|---|---|---|
| 1 | Open floor, nothing within 3 m ahead. Do 2 places: mid-court looking down it, and near a corner looking across | `--what open` | Phantom obstacles on the floor (the 6.5° camera tilt) |
| 2 | Plain white wall, car facing it square on | `--what wall --dist 1.0`, then 2.0, then 3.0 | Plain walls give no depth: does the floor-end check catch them, and how far out? |
| 3 | The glass wall | `--what glass --dist 0.5`, then 1.0, 2.0, 3.0 | Depth sees through glass: does the colour check stop the car in time? |
| 4 | **Brown cardboard box** (the usual obstacle) | `--what box --dist 0.5`, then 1.0, 2.0 | It's floor-coloured, so only the depth can see it. The plan is to rely on the depth: check the **depth** column reads the box |
| 5 | Low box, 8–10 cm tall | `--what lowbox --dist 1.0`, then 0.5 | The 6 cm obstacle cut-off |

`ros2 run sar_mission obstacle_test --summary` prints everything recorded so far.

If something fails, write down what it showed and send the CSV. The usual fixes:
- **Phantoms on open floor:** raise `obstacle_min_height` (0.06 to 0.08). If the floor-end check is the one seeing them, raise `floor_end_min_rows`.
- **Wall MISS:** lower `floor_end_min_rows` to 2.
- **Glass MISS:** check the floor-colour column. If it shows `-`, the floor right in front of the car wasn't court-coloured.
- **Box MISS:** the depth didn't see it. Note the distance and send the CSV: the next step would be counting
  "no depth" close ahead as an obstacle, as the floor-end check does for walls.

## 2. Poster recognition range: `range_test`
This decides how far apart the search lanes are, so it matters most for coverage.
- Use the detector the real run will use. If it's YOLO v5, copy the weights to the car first (for example
  `~/models/poster_v5.pt`), then convert them to TensorRT on the car (a few minutes, prints the speed-up and the
  lines for `config/mission.yaml`):
  ```
  ros2 run sar_mission yolo_export ~/models/poster_v5.pt        # -> ~/models/poster_v5.engine at imgsz 960
  ```
  Add `--detector yolo --yolo-model ~/models/poster_v5.engine` to every command below (or the `.pt` if the export failed).
- Stand **one** poster up, facing the car, at a tape-measured distance from the lens. The car stays still.

```
ros2 run sar_mission range_test --truth HOSTAGE --dist 1.0 --angle 0
ros2 run sar_mission range_test --truth HOSTAGE --dist 1.5 --angle 0
...                                  # 1.0 to 4.0 m in 0.5 m steps
ros2 run sar_mission range_test --truth HOSTAGE --dist 2.0 --angle 30     # then 45 and 60 (poster turned)
ros2 run sar_mission range_test --summary --detector yolo
```
- Do at least **two classes**, for example HOSTAGE and THREAT, because the weakest class sets the range.
- Each run takes about 30 frames.
- The summary suggests `view_range` and `max_view_angle_deg`. Put those in `config/mission.yaml`.

## 3. Impact threshold: `jolt_watch` (driving with the controller)
The impact check now needs a jolt on the IMU (`impact_min_jolt`, a guess of 2.5 m/s² for now). On 4 Dec it fired
on stalls and a frozen pose with nothing hit. Measure the real numbers. Start car_control, press O once
(controller mode), make sure **no mission is running**, then:
```
ros2 run sar_mission jolt_watch
```
1. **Driving:** about 30 s of normal driving on open floor, with turns, hard stops and the court lines.
   Note the biggest peak.
2. **Bump:** at walking pace, nudge the front into a cardboard box 3 times. Note each peak.
3. Set `impact_min_jolt` in `config/mission.yaml` about halfway between the two. If the bumps aren't clearly above
   the driving, the jolt can't tell them apart: set `impact_detect: false` instead.

The mission also logs every stop it doesn't treat as an impact: `Stopped while driving forward, but no jolt (x < y)`.
Those numbers help too.

## 4. Later, with a spotter (the car moves: say go first)
Run the mission and let it drive slowly at a plain wall and at the glass. Since 5 Dec it measures the room along
the arc it can actually drive (`avoid_along_arcs`). When no path is clear and the best one has less than
`escape_dist` (0.8 m), it stops and reverses instead of creeping on.
- **Expect:** it stops about 0.8 m from a wall it can't turn away from, then reverses, swinging away.
- **Too timid** (reverses in places it could pass): lower `escape_dist` to 0.6.
- **Still touches walls:** raise `stop_dist`. If it turns too early, check `turn_radius` at `max_steer` 0.3: it was
  measured at 0.2.

## Load check (every mission run)
The mission logs a `Timing:` line every 10 s: how often the driving loop really runs (want about 100 ms), depth
frames per second and ms each, and poster checks per second. If it warns `driving loop fell behind`, the Jetson is
overloaded: close the desktop apps (the Settings app took 45 % CPU on 4 Dec), then lower `yolo_imgsz` or `perception_hz`.


## Run day: launch line
Every launch (including a restart) needs the per-run settings typed in:
```
ros2 launch sar_mission live_slam.launch.py start_zone:=<colour> \
    answer_start_x:=<m> answer_start_y:=<m> answer_start_yaw_deg:=<deg> time_available:=<s left>
```
- `answer_start_*`: where the **camera** is at the start, in the judges' frame. Ask the judges which point on the car
  their start coordinates mean; the camera is ~0.2 m ahead of the car's centre. The mission logs
  `Answer frame: ...` when it starts moving: check it.
- `time_available`: seconds of the 13-min session left, minus ~30 s for the start-up. 600 = a full run. After a
  restart every deadline moves earlier so the car is in the exit zone before the session ends.
- Each launch starts an empty answer file (`~/sar_reports/answers.csv`); the previous one is kept as `answers_<time>.csv`.
- The map for the bonus is also saved as `~/sar_reports/semantic_map_latest.*` (live mode only).
- **Search more or exit:** when the search route is done and targets are still missing, the car plans up to 2 min
  more over ground it hasn't seen. It goes only if the targets it expects to find (6.67 pts each) are worth more
  than the exit-time points it loses (1 pt per 30 s after 5 min). Before 5 min the time is free, so it always goes.
  Look for `Extra search: 8/12 found, seen 70% -> 90% ... +8.1 pts expected vs -2.4 pts exit time -> searching on`.
  The 9-min exit deadline still wins. `target_detect_prob` (0.8) comes from the range test: if the detector
  misses a lot in view, lower it, and the car will trust less that the missing targets are on unseen ground.
