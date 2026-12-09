source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/tour/env.sh
# AMCL on the arena scan map, main code in ~/ros2_ws (not the old ~/amcl_ws overlay). Mission node in WAIT.
# Args: x y yaw_deg zone_fix(off|log|reset)
exec ros2 launch sar_mission png_map.launch.py drive:=false rviz:=false map:=$HOME/maps/court_ply.yaml camera_height:=0.147 start_zone:=green start_x:=${1:--2.81} start_y:=${2:-4.33} start_yaw_deg:=${3:--90.0} zone_fix:=${4:-log}
