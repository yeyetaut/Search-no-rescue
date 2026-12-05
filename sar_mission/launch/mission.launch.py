import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from sar_mission.launch_args import RUN_ARGS, run_params, run_params_file

def launch_setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    params = run_params(get)
    return [Node(
        package='sar_mission',
        executable='mission',
        name='sar_mission',
        output='screen',
        parameters=[get('config'), run_params_file(params)],
    )]


def generate_launch_description():
    default_config = os.path.join(get_package_share_directory('sar_mission'), 'config', 'mission.yaml')
    return LaunchDescription(
        [DeclareLaunchArgument('config', default_value=default_config)]
        + [DeclareLaunchArgument(k, default_value=d, description=desc) for k, (d, desc) in RUN_ARGS.items()]
        + [OpaqueFunction(function=launch_setup)])
