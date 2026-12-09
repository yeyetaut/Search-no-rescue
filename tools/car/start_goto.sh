source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/tour/env.sh
# Drive test (9 Dec): drive to ONE goal point (arena frame, m) and stop. A* around the map's obstacles, pose = AMCL
# (pose_ekf shadow), landmark fusion + posters + loc_viz recording as in start_loc_test.sh.
# Args: goal_x goal_y [start_x start_y start_yaw_deg]   (start default: green, facing red)
GX=$(printf '%.3f' "${1:?goal x}"); GY=$(printf '%.3f' "${2:?goal y}")
Y=$HOME/maps/goto_params.yaml
cat > $Y <<EOT
sar_mission:
  ros__parameters:
    perception_in_wait: true
    detector: yolo
    yolo_model: /home/nvidia/models/poster_v5_fp16_960.engine
    custom_route: [$GX, $GY]
    stop_after_route: true
    extra_search: false
    waypoint_radius: 0.5
    waypoint_timeout: 90.0
    amcl_reset_from_ekf: false
    impact_min_jolt: 8.0
EOT
exec ros2 launch sar_mission png_map.launch.py drive:=true rviz:=false map:=$HOME/maps/court_ply.yaml camera_height:=0.147 start_zone:=green start_x:=${3:--2.81} start_y:=${4:-4.325} start_yaw_deg:=${5:--90.0} zone_fix:=fuse params_file:=$Y viz:=true
