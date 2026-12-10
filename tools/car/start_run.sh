source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/tour/env.sh
# COMPETITION RUN (9 Dec): the full mission, driving. Same stack and settings as the 9 Dec goal drives
# (start_goto.sh), without the single goal: AMCL on the filled arena scan map, landmark fusion (zone_fix fuse),
# YOLO v5 TensorRT posters, loc_viz recording.
# Start first: start_zed.sh, start_agent.sh (then Arduino RESET), start_car.sh. Never start this before "go".
#   start_run.sh <zone> [yaw_deg]     zone: green | blue | yellow | red; yaw default 999 = facing the court centre
#   10 Dec: leave the yaw at its default (facing the court centre). Runs 1-2 (yellow yaw 90, blue yaw -90) faced
#   along the wall from the corner and reversed / turned 7 times in the first 22 s; the heading drifted from there.
#   STOP a run: bash ~/premap/stop_car.sh FIRST (the mission node ignores SIGINT), then kill -TERM -<pgid> (the
#   setsid process group), never single nodes: 10 Dec a SIGINT / Ctrl-C reached only map_server, AMCL and the
#   lifecycle manager and left the mission driving with no map (twice).
# Optional env: START_X / START_Y (the camera's real start position, arena frame, m; default = the zone centre),
#   ANSWER_X / ANSWER_Y / ANSWER_YAW: only for answer_frame: start. Since 11 Dec the default answer_frame is
#   court_corner: ~/sar_reports/answers.csv = 'CLASS, x_cm, y_cm', origin the red corner, x to yellow, y to green.
#   TIME_AVAILABLE: s of the 13-min session left at this launch (default 600); after a restart give the real rest.
#   DON'T relaunch anything after the scored run: each launch moves answers.csv aside and starts an empty one.
ZONE=${1:?start zone: green|blue|yellow|red}; YAW=${2:-999.0}
Y=$HOME/maps/run_params.yaml
cat > $Y <<EOT
sar_mission:
  ros__parameters:
    perception_in_wait: true
    detector: yolo
    yolo_model: /home/nvidia/models/poster_v5_fp16_960.engine
    amcl_reset_from_ekf: true     # 10 Dec 16:20 (user OK): re-seed a wrong AMCL from the sure EKF (r14yellow_161212)
    amcl_reset_inside_obstacle: true
    impact_min_jolt: 9.0
    time_available: ${TIME_AVAILABLE:-600.0}   # s of the session left (restart: TIME_AVAILABLE=420 ...); png_map.launch.py has no such arg
EOT
mkdir -p ~/maps/logs_$(date +%Y%m%d)
echo "params: $Y; zone $ZONE yaw $YAW start (${START_X:-999.0}, ${START_Y:-999.0}) answer (${ANSWER_X:-0.0}, ${ANSWER_Y:-0.0}, ${ANSWER_YAW:-0.0})"
exec ros2 launch sar_mission png_map.launch.py drive:=true rviz:=false map:=$HOME/maps/court_ply.yaml camera_height:=0.147 \
  start_zone:=$ZONE start_yaw_deg:=$YAW start_x:=${START_X:-999.0} start_y:=${START_Y:-999.0} \
  answer_start_x:=${ANSWER_X:-0.0} answer_start_y:=${ANSWER_Y:-0.0} answer_start_yaw_deg:=${ANSWER_YAW:-0.0} \
  zone_fix:=fuse params_file:=$Y viz:=true
