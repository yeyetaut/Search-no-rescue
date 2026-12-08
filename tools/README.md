# Tools outside the ROS package

Scripts used on the laptop or copied to the car (`rsync -av tools/mapping/ nvidia@<ip>:premap/`). They are not
installed by `colcon build`. Tools that are part of a run live in the package (`sar_mission/`, `ros2 run sar_mission ...`).

## `mapping/`: watching, repairing and drawing RTAB-Map maps
| File | Where | What |
|---|---|---|
| `live_view.py` | car | writes `~/maps/live_map.png` every 2 s: the map being built, the car's path, map_watch's advice. Much lighter than rviz on the Jetson |
| `pull_map.sh` + `live_map.html` | laptop | copy that picture over every 1.5 s and show it in a browser |
| `fix_odom_covariance.py` | car | give a saved map's odometry links a realistic uncertainty, so `rtabmap-detectMoreLoopClosures` can close loops (7 Dec) |
| `render_db.py` | car | draw a map database from its stored local grids at the optimised poses |
| `cut_map.sh` | car | rebuild the 7 Dec map from the part before the heading drift (file names are the 7 Dec ones) |

Background and results: [docs/premap-2026-12-07](../docs/premap-2026-12-07/README.md).
