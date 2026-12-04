# Pre-mapping by hand with the controller (4 Dec 2026)

The self-driving mapping loop (`config/premap.yaml`) ended at the far wall twice. The ZED odometry under-measures
distance on this court, so its waypoints sit about 2 m further out than it thinks. A person driving can see the walls.

**Nothing here drives the car.** The mission node isn't started, and the tools only read topics.

## One command (on the car)
```
bash ~/ros2_ws/src/sar_mission/scripts/manual_map.sh
```
Run it from a terminal on the car's desktop, so rviz opens on that screen (or over ssh: rviz then opens on the car's
desktop, or is skipped if there isn't one). It walks you through:

1. **Camera** with the mapping settings (`config/zed_mapping.yaml`): half-resolution depth, no object detection and no area
   memory. Depth runs at 11–14 Hz instead of about 6 Hz.
2. **Camera check** (`camera_check`), with the car still in the start zone facing open floor. The script stops and says
   what to fix if something is wrong.
   - The **tilt** comes from the ZED IMU (gravity), because the shiny court gives too little depth to fit the floor.
     On 4 Dec it was 6.2–7.0° up and about 1° roll.
   - The **height** is measured from the floor depth along gravity. On 4 Dec it was 0.141–0.158 m.
   - The **depth rate** should be at least 8 Hz.

   RTAB-Map is then started with that measured height, which it uses to tell floor (up to 5 cm above it) from obstacles.
   It gets the tilt itself from the ZED's gravity-aligned tracking (the 3 Dec map's nodes carry the ~9° camera pitch).
3. **Car**: the micro-ROS agent starts, then you press the Arduino RESET. car_control starts, then you **press O once**
   on the controller and check that the wheels answer.
4. **Mapping**: RTAB-Map with the tuned grid settings and a fresh database `~/maps/arena_premap_<date>.db`.
   - **rviz** (`rviz/mapping.rviz`) shows the grid being built, the corrected path, the car and the camera image.
   - **map_watch** advice is printed in the terminal.
5. **Ctrl-C** when you're back at the start. The map is saved, everything is stopped, and `map_check` checks the
   database. Logs are in `~/maps/logs_<date>/`.

## Driving
- **Stop for about 2 s every metre or so.** map_watch says `STOP` after 1.5 m without one. Still frames make sharp
  map nodes; frames taken while moving are blurred and their depth and colour don't line up.
- **Turn slowly**, under about 45°/s (`TURN SLOWER`).
- **Keep about 1 m from the plain walls, and don't point the camera straight at one up close.** If it says
  `TRACKING JUMP`, stop, back away until the view has texture again, and drive back over ground that's already mapped.
- **Route:**
  - Go round the court about 1.5 m in from the walls, then down the middle.
  - **Come back to the start and face the same way as at the start.** Seeing a place again gives loop closures,
    and they correct the drift. In rviz the path jumps into place when one happens.
  - About 3–5 minutes is enough.

## Is the map good?
`map_check` (`ros2 run sar_mission map_check <db>`) reports nodes, distance driven, the size of the area, the
fastest move between nodes and the loop closures. A move faster than the car can drive means tracking was lost.
The 1 Dec and 3 Dec maps both pass. Then look at it in `rtabmap-databaseViewer`. The real run loads it in RTAB-Map
localization mode (`localization:=true database_path:=...`), as in `sar_mission/README.md`.

## Not tested yet
This hasn't run on the car yet (written 4 Dec after the car was shut down). The rviz config and the script's
prompts are untested. If rviz slows the depth below about 8 Hz (watch the map_watch status line), close it: the map
doesn't need it.
