source /opt/ros/foxy/setup.bash
source ~/ros2_ws/install/setup.bash
source ~/tour/env.sh
exec ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyACM0
