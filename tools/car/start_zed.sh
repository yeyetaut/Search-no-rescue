source /opt/ros/foxy/setup.bash
source ~/ros2_ws/install/setup.bash
source ~/tour/env.sh
SHARE=$(ros2 pkg prefix sar_mission)/share/sar_mission
exec ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2 publish_map_tf:=false ros_params_override_path:=$SHARE/config/zed_mapping.yaml
