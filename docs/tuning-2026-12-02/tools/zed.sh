#!/bin/bash
source ~/pid_run/env.sh
exec ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2 ros_params_override_path:=/home/nvidia/tune/zed_override.yaml
