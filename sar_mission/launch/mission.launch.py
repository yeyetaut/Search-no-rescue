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
        DeclareLaunchArgument('start_yaw_deg', default_value='999.0'),       # arena heading; 999 = face centre
        # the judges' world frame for the answer file: car start position + heading in it (use decimals)
        DeclareLaunchArgument('answer_start_x', default_value='0.0'),
        DeclareLaunchArgument('answer_start_y', default_value='0.0'),
        DeclareLaunchArgument('answer_start_yaw_deg', default_value='0.0'),
        Node(
            package='sar_mission',
            executable='mission',
            name='sar_mission',
            output='screen',
            parameters=[LaunchConfiguration('config'), {
                'start_zone': LaunchConfiguration('start_zone'),
                'start_yaw_deg': LaunchConfiguration('start_yaw_deg'),
                'answer_start_x': LaunchConfiguration('answer_start_x'),
                'answer_start_y': LaunchConfiguration('answer_start_y'),
                'answer_start_yaw_deg': LaunchConfiguration('answer_start_yaw_deg'),
            }],
        ),
    ])
