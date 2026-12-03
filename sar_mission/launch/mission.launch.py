import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Per-run settings. Strings stay strings; the rest are floats (use decimals on the command line).
RUN_ARGS = {
    'start_zone': ('green', 'red | blue | green | yellow'),
    'start_yaw_deg': ('999.0', 'car heading in the arena frame (deg); 999 = facing the court centre'),
    'start_x': ('999.0', "car's real start position in the arena frame (m); 999 = the start zone's centre"),
    'start_y': ('999.0', ''),
    # the judges' world frame for the answer file: car start position + heading in it
    'answer_start_x': ('0.0', ''),
    'answer_start_y': ('0.0', ''),
    'answer_start_yaw_deg': ('0.0', ''),
}


def run_params_file(params: dict) -> str:
    """Per-run settings as a yaml file keyed by the node's name, loaded after mission.yaml.

    On Foxy a launch dict (or -p) is applied as '/**' and loses to the 'sar_mission:' entries in
    mission.yaml, so start_zone etc. were silently ignored (found 3 Dec). A file with the same node key,
    loaded last, wins.
    """
    path = os.path.join(tempfile.gettempdir(), f'sar_mission_run_{os.getpid()}.yaml')
    lines = ['sar_mission:', '  ros__parameters:']
    for k, v in params.items():
        lines.append(f"    {k}: '{v}'" if isinstance(v, str) else f'    {k}: {v!r}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return path


def launch_setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    params = {k: (get(k) if k == 'start_zone' else float(get(k))) for k in RUN_ARGS}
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
