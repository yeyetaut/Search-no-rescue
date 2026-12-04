# Pre-mapping by hand with the controller (4 Dec 2026)

The self-driving mapping loop (`config/premap.yaml`) ended at the far wall twice. The ZED odometry under-measures
distance on this court, so its waypoints sit about 2 m further out than it thinks. A person driving can see the walls.
This is the same RTAB-Map setup as the self-driving run: the tuned grid, half-resolution features and a camera height of 0.15 m.
Only the driving is different.

**Nothing in `sar_mission` drives the car in this mode.** `mission:=false` leaves out the mission node.
`map_watch` only reads topics and logs advice.

## Start (on the car, every terminal: `source ~/tour/env.sh`)
1. **ZED** with half-resolution depth, no object detection and no area memory. On the car, that's `~/premap/up.sh zed`,
   which uses `~/premap/zed_premap.yaml`. Depth should run at 11–14 Hz.
2. **micro-ROS agent**, then press the Arduino **RESET**.
3. **car_control**: `ros2 launch car_control car_control.launch.py`. It starts in autonomous mode. **Press O
   once** to switch to the controller (each press toggles it).
4. Put the car in the yellow zone, still, facing the centre.
5. **Mapping:**
   ```
   ros2 launch sar_mission live_slam.launch.py mission:=false \
       database_path:=~/maps/arena_premap_$(date +%Y%m%d_%H%M).db
   ```
   Wait for `Watching the mapping run` and the first status line before moving.

## Driving
- **Stop for about 2 s every metre or so.** `map_watch` says `STOP` after 1.5 m without one. Still frames make
  sharp map nodes; frames taken while moving are blurred and their depth and colour don't line up.
- **Turn slowly** (under about 45°/s; it says `TURN SLOWER`). Fast turns lose tracking.
- **Keep about 1 m from the plain walls and don't point the camera straight at one up close.** If it says
  `TRACKING JUMP`, stop, back away until the view has texture again, and drive back over ground that's already mapped.
- **Route:** go round the court about 1.5 m in from the walls, then down the middle. Then **come back to the start
  and face the same way as at the start**. Seeing a place again is what gives loop closures, and they correct the drift.
  The status line counts them.
- About 3–5 minutes is enough.

## Stop and keep the map
Ctrl-C the mapping launch (or send SIGINT to its process group). RTAB-Map writes the database on exit, so don't
kill it with -9. Then press O again, or stop car_control.

## Use it
The database is the pre-built map. The real run loads it in RTAB-Map localization mode (`localization:=true
database_path:=...`), as in `sar_mission/README.md`. Check it first in rtabmap-databaseViewer: the trajectory should match the
court (about 7 × 10 m) with no jumps, and there should be at least one loop closure.
