source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/tour/env.sh
# Localisation test with landmark fusion (zone_fix fuse) + poster recognition (YOLO v5 TensorRT) in WAIT.
# The mission node never drives (drive:=false). Args: x y yaw_deg (arena frame, the car's camera)
exec ros2 launch sar_mission png_map.launch.py drive:=false rviz:=false map:=$HOME/maps/court_ply.yaml camera_height:=0.147 start_zone:=green start_x:=${1:--2.81} start_y:=${2:-4.33} start_yaw_deg:=${3:--90.0} zone_fix:=fuse params_file:=$HOME/maps/loc_yolo.yaml viz:=true
