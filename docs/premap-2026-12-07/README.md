# Pre-map driven with the controller (7 Dec 2026)

The arena was mapped by hand with the controller, following [manual-mapping-2026-12-04](../manual-mapping-2026-12-04/README.md),
while a laptop showed the map live and gave driving directions.
**It worked:** 76 m in 17 min, 860 map nodes, **0 tracking jumps**, depth 11–14 Hz. On 4 Dec every self-driving
attempt lost tracking at the far wall.

![map at the end of the run](images/live_map_end_of_run.png)

## What was run
The steps were the same as `scripts/manual_map.sh`, but run one at a time over ssh, because the script waits for Enter
on the car.

1. **CPU:** Ubuntu's `whoopsie` crash reporter used a whole core and pulled depth down to 2–6 Hz. It is now masked on the
   car (`sudo systemctl mask --now whoopsie`), so it stays off after reboots. Depth then ran at 11.5 Hz.
2. **Camera check** on a flat, matte floor next to the court. Any flat, level surface works; matte gives more floor depth
   than the shiny court. Result: height **0.147 m**, pitch 7.2° up, roll 1.3°, the same as on 4 Dec.
3. **Car moved to the yellow start box**, then ZED tracking reset so the map origin is the start box:
   ```
   ros2 service call /zed/zed_node/reset_pos_tracking std_srvs/srv/Trigger
   ros2 service call /zed/zed_node/reset_odometry std_srvs/srv/Trigger
   ```
4. micro-ROS agent, then Arduino RESET, then car_control. The O button switched car_control to MANUAL mode as it started.
5. `live_slam.launch.py mission:=false rviz:=false camera_height:=0.147 database_path:=~/maps/arena_premap_20261207_1226.db`
6. The user drove two laps plus a pass around the middle obstacle. It was stopped with Ctrl-C (SIGINT to the launch),
   and RTAB-Map saved the database (719 MB).

## Live map on the laptop ([`tools/mapping/`](../../tools/mapping/))
rviz on the Jetson costs CPU, and the car's screen rides on the car. Instead:
- **`live_view.py`** (on the car) writes `~/maps/live_map.png` every 2 s. The picture shows the RTAB-Map grid
  (`/rtabmap/map`, subscribed TRANSIENT_LOCAL because RTAB-Map latches it), the path, the car and the start.
  It also shows map_watch's status line, and its advice (STOP / TURN SLOWER / TRACKING JUMP) as a red banner.
  - The pose is the ZED odometry (30 Hz) plus RTAB-Map's map→odom correction, which it listens for for a moment every 2 s.
    A normal TF listener decodes the ZED's 200 Hz IMU TF and cost 40 % CPU. This version costs about 15 %.
- **`pull_map.sh <car-ip>`** (on the laptop) copies the picture over every 1.5 s, and **`live_map.html`** displays it,
  reloading on its own.

## Loop closures: why there were none, and the fix
map_watch showed **0 loop closures** the whole run. RTAB-Map *did* recognise revisited places (211 times), but it
rejected every one:
```
maximum graph error ratio of 31.36 (edge 311->312, abs error=0.0235 m, stddev=0.000403)
The maximum error ratio parameter "RGBD/OptimizeMaxError" is 3.000000 of std deviation.
```
The ZED publishes its odometry with a standard deviation of about **0.2 mm and 0.1 mrad per step**, so any correction
looks impossible. Even if a closure were accepted, these over-confident odometry links would barely bend the map.

**Careful:** `map_check` reports "139 loop closures" for this database. Those are links to the previous node, made while
the car stood still, not revisits. Count only links between nodes ≥ 30 apart.

**Offline fix**, used for the map we kept (run on a copy):
```
cp arena_premap_20261207_1226_raw.db arena_premap_20261207_1226_lc3.db
python3 tools/mapping/fix_odom_covariance.py arena_premap_20261207_1226_lc3.db 0.03 0.035
rtabmap-detectMoreLoopClosures --uinfo -r 2.5 -a 45 -i 3 arena_premap_20261207_1226_lc3.db
```
| odometry std per step | search radius | closures added | rejected | revisits joined |
|---|---|---|---|---|
| 1 cm / 0.6° | 1 m | 117 | – | within laps only, none back to the start |
| 1 cm / 0.6° | 2.5 m | 110 more | 383 | end of the run ↔ 2nd lap |
| **3 cm / 2°** | 2.5 m | **253** | 98 | laps and end of the run ↔ earlier laps |

With 1 cm, single steps came out 8–11 cm off after optimisation: the ZED under-measures distance on this court.

`tools/mapping/render_db.py` draws a database from each node's stored local grid at the optimised poses
(`rtabmap-export --poses` first). Raw (left) vs 3 cm loop-closed (right). The laps line up more tightly on the right:

<img src="images/render_raw.png" width="45%"> <img src="images/render_lc3.png" width="45%">

## Files on the car (`~/maps/`, not in git: 720 MB each)
| file | what |
|---|---|
| `arena_premap_BEST.db` | symlink to `arena_premap_20261207_1226_lc3.db`, **the map to use** |
| `arena_premap_20261207_1226_raw.db` | the original as recorded (same as `arena_premap_20261207_1226.db`) |
| `arena_premap_20261207_1226_lc.db`, `_lc1.db` | the 1 cm trials |
| `logs_20261207/` | zed, agent, car, map (RTAB-Map + map_watch), live_view, detectMoreLoopClosures logs |

## Fixed in code (not yet run on the car)
- **`odom_cov` node** (`sar_mission/odom_cov.py`): republishes `/zed/zed_node/odom` as `/zed/odom_cov` with 3 cm / 2° per
  node. `live_slam.launch.py` starts it and feeds RTAB-Map from it. The README's hand-run RTAB-Map commands, mapping
  and **localisation**, now start it too. The mission node and map_watch still read the raw ZED odometry.
  On the car, check the node's first log line ("covariance std was [...0.0002...], now [0.03, ...]"), and that
  RTAB-Map no longer logs "Loop closure ... rejected" for small errors.
- **`map_check`** counts only links between nodes ≥ 30 apart as loop closures.

### Why closures were accepted before and not now
The 26 Nov map (`maps/arena_map.db` on the laptop) has the same over-confident odometry (0.37 mm per link) and still
34 accepted loop closures. The tiny covariance only blocks a correction when the real error is above ~1 mm per link
(3 × 0.37 mm). On 26 Nov it evidently wasn't. On 7 Dec a 20 m lap on the shiny court built up ~1 m, so it was.
Both maps store the ZED's message value on every link, which confirms that RTAB-Map takes the link covariance from the
odometry message, so `odom_cov` changes what it uses.

**Localisation needs this most:** each relocalisation (~1 Hz) is checked against the odometry since the last one.
Several cm per link of real error would get most corrections rejected, leaving the mission on raw ZED odometry.
That is the 4 Dec situation, where waypoints ended up at the far wall.

**Trade-off:** a looser covariance also weakens the check against *false* matches, and the court's corners look
alike. In localisation that's still safe: the chain between corrections is short, so a wrong-corner match needs
metres per link. In mapping, a false match between nodes minutes apart spreads over hundreds of links and could
pass. Check each new map's drawing for warping, and raise `Vis/MinInliers` (default 20) if it appears.

## Heading drift at the end of the run
After the 190°/s and 168°/s spins near the start (12:34:50), the right-hand wall is drawn again at about 30° near the
start box, so the ZED heading slipped. Everything mapped after that is rotated, and the loop-closed `_lc3.db` most
likely still holds some of it. **`tools/mapping/cut_map.sh`** (run on the car) rebuilds the map from the nodes before the first
fast spin, applies the same covariance fix and loop-closure search, and draws `render_cut.png`. It leaves
`arena_premap_BEST.db` alone. It is untested end to end, because the car wasn't available.

## Still to do
All of these are in the ordered checklist [next-car-session](../next-car-session/README.md).

1. Run `tools/mapping/cut_map.sh` on the car and compare `render_cut.png` with `render_lc3.png`. Point `arena_premap_BEST.db`
   at the better one.
2. **Localisation test** with that map: car on the yellow box, `odom_cov` running, RTAB-Map in localisation mode.
   Check that it localises and that the pose matches where the car really is.
3. **Start pose:** on 7 Dec the car started at the yellow box (bottom-right corner zone) facing straight along the
   right-hand wall. That is `start_zone:=yellow start_yaw_deg:=90.0`, not the default 999 (facing the centre = 123° from
   yellow), which would rotate the virtual walls and routes by 33°.
4. **Measure with a tape:** the yellow box's distance to the near and right-hand walls (the map shows the right wall
   ~0.5 m away, not 0.75 m), and the court's real size. Then check the map's scale, and that `virtual_walls` match
   the real walls. The map also has the car ~1 m *behind* the box near the end. That is probably drift: it was
   already 0.76 m behind at 12:33, after 21 m with no accepted loop closure.
5. **`initial_pose` for localisation** (README step 3) is the start pose *in the map frame*. `"0 0 0 0 0 0"` is only
   right when starting where the map started: the yellow box, facing along the right-hand wall. The start zone is
   drawn on the day. From another corner, give that corner's pose in the map frame, which needs the measured court.
6. Next mapping: **turn slowly**, especially near the start.
