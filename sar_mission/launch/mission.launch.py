import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_config = os.path.join(get_package_share_directory('sar_mission'), 'config', 'mission.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=default_config),
        DeclareLaunchArgument('start_zone', default_value='green'),
        Node(
            package='sar_mission',
            executable='mission',
            name='sar_mission',
            output='screen',
            parameters=[LaunchConfiguration('config'), {'start_zone': LaunchConfiguration('start_zone')}],
        ),
    ])
