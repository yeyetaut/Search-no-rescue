"""Live SLAM run: no pre-built map needed.

RTAB-Map builds a new map during the run (fresh database each time) from the ZED2 depth + odometry, and
publishes /map plus TF map -> odom. The mission node drives on that map (A* over what is mapped so far,
depth-camera avoidance for the rest) and saves the semantic map (grid + each target's class and
location) to ~/sar_reports every few seconds and at the end, for the mapping bonus.

Start the camera and the car first, as for a normal run:
  ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2
  remote_control                                  # micro-ROS agent, then reset the Arduino
  ros2 launch car_control car_control.launch.py
  ros2 launch sar_mission live_slam.launch.py start_zone:=green start_yaw_deg:=90.0

Mapping by hand with the controller (the car's code never drives): run scripts/manual_map.sh, which starts
everything, checks the camera and runs
  ros2 launch sar_mission live_slam.launch.py mission:=false rviz:=true camera_height:=<measured> database_path:=...
map_watch logs when to stop, turn slower or back off from a wall; rviz shows the map being built
(config rviz/mapping.rviz). See docs/manual-mapping-2026-12-04.

Pre-mapping drive (the car drives a fixed loop, the database becomes the pre-built map): see config/premap.yaml.
"""

import os
import tempfile
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def rtabmap_args(camera_height: float) -> str:
    """RTAB-Map parameters for mapping a flat indoor arena with the ZED only (no LiDAR).

    Grid heights are relative to frame_id (zed_camera_link), so the floor is at -camera_height.
    """
    floor = -camera_height
    return ' '.join([
        '--delete_db_on_start',                          # a fresh map every run (the bonus rule)
        '--Reg/Force3DoF true',                          # flat floor: x, y, yaw only
        '--Grid/FromDepth true',                         # 2D occupancy grid from the ZED depth image
        '--Grid/RangeMax 4.0',                           # ZED depth past ~4 m is too noisy for the grid
        '--Grid/RayTracing true',                        # mark the space up to an obstacle as free
        f'--Grid/MaxGroundHeight {floor + 0.05:.2f}',    # up to 5 cm above the floor = floor
        f'--Grid/MaxObstacleHeight {floor + 1.0:.2f}',   # ignore things more than 1 m above the floor
        '--RGBD/LinearUpdate 0.05',                      # add map nodes often: the car is slow
        '--RGBD/AngularUpdate 0.05',
        # lighter on the Jetson: updates took 1.1-1.7 s against the 1 s rate (3 Dec), which also starved
        # the ZED's own tracking. Half-resolution features, fewer of them.
        '--Mem/ImagePreDecimation 2',
        '--Kp/MaxFeatures 400',
        '--Vis/MaxFeatures 600',
    ])


def run_params_file(params: dict) -> str:
    """Per-run settings as a yaml file keyed by the node's name, loaded last.

    On Foxy a launch dict (or -p) is applied as '/**' and loses to the 'sar_mission:' entries in
    mission.yaml, so start_zone etc. were silently ignored. A file with the same node key, loaded
    after mission.yaml, wins.
    """
    path = os.path.join(tempfile.gettempdir(), f'sar_mission_run_{os.getpid()}.yaml')
    lines = ['sar_mission:', '  ros__parameters:']
    for k, v in params.items():
        lines.append(f"    {k}: {v!r}" if not isinstance(v, str) else f"    {k}: '{v}'")
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return path


def launch_setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    db = os.path.expanduser(get('database_path'))
    os.makedirs(os.path.dirname(db), exist_ok=True)
    zed_rtabmap = os.path.join(get_package_share_directory('zed_wrapper'), 'launch', 'rtabmap.launch.py')
    share = get_package_share_directory('sar_mission')
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(zed_rtabmap),
            launch_arguments={
                'localization': 'false',                 # SLAM: build the map, don't load one
                'database_path': db,
                'rtabmap_args': rtabmap_args(float(get('camera_height'))),
                'rgb_topic': '/zed/zed_node/rgb/image_rect_color',
                'depth_topic': '/zed/zed_node/depth/depth_registered',
                'camera_info_topic': '/zed/zed_node/rgb/camera_info',
                'odom_topic': '/zed/zed_node/odom',
                'visual_odometry': 'false',              # ZED visual-inertial odometry is better than RTAB-Map's
                'frame_id': 'zed_camera_link',
                'approx_sync': 'true',
                'wait_imu_to_init': 'true',
                'rgbd_sync': 'true',
                'approx_rgbd_sync': 'true',
                'imu_topic': '/zed/zed_node/imu/data',
                'qos': '0',
                'rviz': 'false',                         # our own view below (map, path, camera)
                'rtabmapviz': 'false',
            }.items()),
        Node(
            package='sar_mission',
            executable='mission',
            name='sar_mission',
            output='screen',
            condition=IfCondition(get('mission')),
            parameters=[os.path.join(share, 'config', 'mission.yaml'),
                        os.path.join(share, 'config', 'live_slam.yaml'),
                        *([os.path.expanduser(get('params_file'))] if get('params_file') else []),
                        run_params_file({'start_zone': get('start_zone'),
                                         'start_yaw_deg': float(get('start_yaw_deg')),
                                         'start_x': float(get('start_x')),
                                         'start_y': float(get('start_y'))})],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', os.path.join(share, 'rviz', 'mapping.rviz')],
            condition=IfCondition(get('rviz')),
        ),
        Node(                                           # hand-driven mapping: advice only, never drives
            package='sar_mission',
            executable='map_watch',
            name='map_watch',
            output='screen',
            condition=UnlessCondition(get('mission')),
        ),
    ]


def generate_launch_description():
    stamp = time.strftime('%Y%m%d_%H%M%S')
    return LaunchDescription([
        DeclareLaunchArgument('start_zone', default_value='green'),
        DeclareLaunchArgument('start_x', default_value='999.0',
                              description="car's real start position in the arena frame (m); 999 = zone centre"),
        DeclareLaunchArgument('start_y', default_value='999.0'),
        DeclareLaunchArgument('start_yaw_deg', default_value='999.0',
                              description='car heading in the arena frame (deg); 999 = facing the court centre'),
        DeclareLaunchArgument('mission', default_value='true', description='start the mission node (the car drives)'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('params_file', default_value='',
                              description='extra mission parameters loaded last, e.g. config/premap.yaml'),
        DeclareLaunchArgument('camera_height', default_value='0.15', description='ZED lens height above the floor (m), as camera_height in mission.yaml'),
        DeclareLaunchArgument('database_path', default_value=f'~/sar_reports/live_map_{stamp}.db',
                              description='RTAB-Map database for this run (kept as proof of the on-board map)'),
        OpaqueFunction(function=launch_setup),
    ])
