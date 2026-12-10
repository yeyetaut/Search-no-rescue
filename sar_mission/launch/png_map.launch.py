"""Run on the team's drawn court map, localised by AMCL: no RTAB-Map, no pre-mapping drive.

map_server serves court_map/court.yaml (made from the B&W drawing by png_to_map); AMCL tracks the car on it
from the ZED odometry (odom -> zed_camera_link) and the mission node's scan (/sar/scan: depth + where the
court floor ends), and publishes map -> odom. The map frame is the arena frame, and the mission node tells
AMCL the start pose (start_zone + start_yaw_deg), so the car must stand in that zone facing that way.

Start the camera and the car first. The ZED must not publish map -> odom itself (AMCL does):
  ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2 publish_map_tf:=false
  remote_control                                  # micro-ROS agent, then reset the Arduino
  ros2 launch car_control car_control.launch.py
  ros2 launch sar_mission png_map.launch.py start_zone:=green start_yaw_deg:=-90.0

Localisation test, driving by hand with the controller (the mission node never leaves WAIT):
  ros2 launch sar_mission png_map.launch.py drive:=false rviz:=true start_zone:=green start_yaw_deg:=-90.0
zone_fix:=log|reset adds the zone-mat landmarks (zone_fix.py); map:=~/maps/court_ply.yaml is the arena scan map.
zone_fix:=fuse (8 Dec): mats, cones and the skyline go to the mission node's pose EKF (landmark_fusion.py), which
also takes AMCL's pose, notices when it is lost, and resets AMCL when it is sure and AMCL is > 0.5 m off.
"""

import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Per-run mission settings (as mission.launch.py). Strings stay strings; the rest are floats.
RUN_ARGS = {
    'start_zone': ('green', 'red | blue | green | yellow'),
    'start_yaw_deg': ('999.0', 'car heading in the arena frame (deg); 999 = facing the court centre'),
    'start_x': ('999.0', "car's real start position in the arena frame (m); 999 = the start zone's centre"),
    'start_y': ('999.0', ''),
    'answer_start_x': ('0.0', "the judges' world frame for the answer file: car start position + heading in it"),
    'answer_start_y': ('0.0', ''),
    'answer_start_yaw_deg': ('0.0', ''),
}


def params_file(node: str, params: dict, tag: str) -> str:
    """Settings as a yaml file keyed by the node's name, loaded last (on Foxy a launch dict is applied as
    '/**' and loses to the node's own entries in the config files)."""
    path = os.path.join(tempfile.gettempdir(), f'{node}_{tag}_{os.getpid()}.yaml')
    lines = [f'{node}:', '  ros__parameters:']
    for k, v in params.items():
        lines.append(f"    {k}: '{v}'" if isinstance(v, str) else f'    {k}: {v!r}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return path


def launch_setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    share = get_package_share_directory('sar_mission')
    amcl_yaml = os.path.join(share, 'config', 'amcl.yaml')
    run = {k: (get(k) if k == 'start_zone' else float(get(k))) for k in RUN_ARGS}
    run['drive'] = get('drive').lower() == 'true'
    if get('camera_height'):
        run['camera_height'] = float(get('camera_height'))
    return [
        # respawn: 10 Dec runs 1 and 2, a Ctrl-C reached map_server, AMCL and the lifecycle manager but not the
        # mission; AMCL came back and waited for a map forever. zone_fix configures + activates a respawned map_server
        # (the lifecycle manager only does its startup once).
        Node(package='nav2_map_server', executable='map_server', name='map_server', output='screen',
             parameters=[amcl_yaml, params_file('map_server', {'yaml_filename': os.path.expanduser(get('map'))},
                                                'map')],
             respawn=True, respawn_delay=2.0),
        # respawn: nav2 Foxy's AMCL can die on a pf_update_resample assertion (8 Dec, after a reset from a lost
        # state). The new process comes up unconfigured: zone_fix (if running) configures + activates it and gives it
        # its last confident pose.
        Node(package='nav2_amcl', executable='amcl', name='amcl', output='screen', parameters=[amcl_yaml],
             respawn=True, respawn_delay=2.0),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_localization', output='screen', parameters=[amcl_yaml]),
        Node(package='sar_mission', executable='mission', name='sar_mission', output='screen',
             parameters=[os.path.join(share, 'config', 'mission.yaml'),
                         os.path.join(share, 'config', 'png_map.yaml'),
                         *([os.path.expanduser(get('params_file'))] if get('params_file') else []),
                         params_file('sar_mission', run, 'run')]),
        Node(package='sar_mission', executable='zone_fix', name='zone_fix', output='screen',
             parameters=[{'mode': get('zone_fix'),
                          **({'camera_height': float(get('camera_height'))} if get('camera_height') else {})}],
             condition=IfCondition(str(get('zone_fix') in ('log', 'reset', 'fuse')))),
        Node(package='sar_mission', executable='loc_viz', name='loc_viz', output='screen',
             condition=IfCondition(get('viz'))),
        Node(package='rviz2', executable='rviz2', name='rviz2',
             arguments=['-d', os.path.join(share, 'rviz', 'localization.rviz')],
             condition=IfCondition(get('rviz'))),
    ]


def generate_launch_description():
    default_map = os.path.join(get_package_share_directory('sar_mission'), 'court_map', 'court.yaml')
    return LaunchDescription(
        [DeclareLaunchArgument('map', default_value=default_map, description='map_server YAML (png_to_map)'),
         DeclareLaunchArgument('drive', default_value='true',
                               description='false: localise only, the mission node never drives (hand driving)'),
         DeclareLaunchArgument('rviz', default_value='false'),
         DeclareLaunchArgument('viz', default_value='false',
                               description='loc_viz.py: ~/maps/loc_viz.jpg (localisation + posters) for the laptop'),
         DeclareLaunchArgument('zone_fix', default_value='off',
                               description='landmarks (zone_fix.py): off | log | reset | fuse (into the EKF)'),
         DeclareLaunchArgument('camera_height', default_value='',
                               description="ZED lens height (m); '' = camera_height in mission.yaml"),
         DeclareLaunchArgument('params_file', default_value='',
                               description='extra mission parameters loaded last')]
        + [DeclareLaunchArgument(k, default_value=d, description=desc) for k, (d, desc) in RUN_ARGS.items()]
        + [OpaqueFunction(function=launch_setup)])
