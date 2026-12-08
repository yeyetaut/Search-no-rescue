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

Localisation in a pre-built map (8 Dec): localization:=true database_path:=<a COPY of the map> loads the map instead
of wiping it and only localises in it (RTAB-Map's Mem/IncrementalMemory false). Use the same odom_source as the map
was built with. initial_pose:="x y z roll pitch yaw" (map frame) sets where it starts; empty = the map's last pose,
until it recognises the place.
"""

import os
import time

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from sar_mission.launch_args import RUN_ARGS, run_params, run_params_file


def rtabmap_args(camera_height: float, closure_max_error: float = 3.0, priors: bool = False,
                 fresh_db: bool = True) -> str:
    """RTAB-Map parameters for mapping a flat indoor arena with the ZED only (no LiDAR).

    Grid heights are relative to frame_id (zed_camera_link), so the floor is at -camera_height.
    closure_max_error: RGBD/OptimizeMaxError, how many standard deviations a loop closure may stretch the graph
    before it is thrown out as wrong. RTAB-Map's 3 rejected most closures while driving on 8 Dec (0.5 m of drift
    against ~5 cm per node); they were accepted only when the car stood still. priors: use pose priors (the corner
    zones sent by ref_point) in the graph optimisation. fresh_db False: add to an existing database (a new session that
    RTAB-Map joins to the old one when it recognises a place, e.g. a second lap started from the same start box).
    """
    floor = -camera_height
    return ' '.join([
        *(['--delete_db_on_start'] if fresh_db else []),  # a fresh map every run (the bonus rule); never when localising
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
        f'--RGBD/OptimizeMaxError {closure_max_error:g}',
        *(['--Optimizer/PriorsIgnored false'] if priors else []),
    ])


def launch_setup(context):
    get = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    db = os.path.expanduser(get('database_path'))
    os.makedirs(os.path.dirname(db), exist_ok=True)
    zed_rtabmap = os.path.join(get_package_share_directory('zed_wrapper'), 'launch', 'rtabmap.launch.py')
    share = get_package_share_directory('sar_mission')
    ekf = get('odom_source') == 'ekf'
    localization = get('localization').lower() == 'true'
    if get('odom_source') not in ('zed', 'ekf'):
        raise RuntimeError(f"odom_source must be zed or ekf, not {get('odom_source')!r}")
    return [
        Node(                                           # /zed/zed_node/odom -> /zed/odom_cov (3 cm / 2 deg per node)
            package='sar_mission',
            executable='odom_cov',
            name='odom_cov',
            output='screen',
            condition=UnlessCondition(str(ekf)),
        ),
        Node(                                           # ZED odometry + gyro -> EKF -> /ekf/odom (8 Dec)
            package='sar_mission',
            executable='ekf_odom',
            name='ekf_odom',
            output='screen',
            parameters=[{'zed_scale': float(get('zed_scale'))}],
            condition=IfCondition(str(ekf)),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(zed_rtabmap),
            launch_arguments={
                # SLAM builds the map; localization loads database_path and only localises in it
                'localization': str(localization).lower(),
                'database_path': db,
                **({'initial_pose': get('initial_pose')} if localization and get('initial_pose') else {}),
                'rtabmap_args': rtabmap_args(float(get('camera_height')), float(get('closure_max_error')),
                                             get('priors').lower() == 'true',
                                             get('fresh_db').lower() == 'true' and not localization),
                'rgb_topic': '/zed/zed_node/rgb/image_rect_color',
                'depth_topic': '/zed/zed_node/depth/depth_registered',
                'camera_info_topic': '/zed/zed_node/rgb/camera_info',
                # the ZED odometry with a realistic covariance (odom_cov above). The ZED's own ~0.2 mm made RTAB-Map
                # reject every loop closure on 7 Dec (docs/premap-2026-12-07)
                'odom_topic': '/ekf/odom' if ekf else '/zed/odom_cov',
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
                        run_params_file(run_params(get))],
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
        *[DeclareLaunchArgument(k, default_value=d, description=desc) for k, (d, desc) in RUN_ARGS.items()],
        # Ctrl-C: give RTAB-Map time to write the database. ros2 launch escalates to SIGTERM after 5 s by default,
        # which can cut a long map short (the launch's processes read these two settings when stopping)
        DeclareLaunchArgument('sigterm_timeout', default_value='30'),
        DeclareLaunchArgument('sigkill_timeout', default_value='30'),
        DeclareLaunchArgument('mission', default_value='true', description='start the mission node (the car drives)'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('params_file', default_value='',
                              description='extra mission parameters loaded last, e.g. config/premap.yaml'),
        DeclareLaunchArgument('camera_height', default_value='0.15', description='ZED lens height above the floor (m), as camera_height in mission.yaml'),
        DeclareLaunchArgument('database_path', default_value=f'~/sar_reports/live_map_{stamp}.db',
                              description='RTAB-Map database for this run (kept as proof of the on-board map)'),
        DeclareLaunchArgument('odom_source', default_value='zed',
                              description='zed: the ZED odometry (via odom_cov); ekf: the pose EKF, ZED + gyro (ekf_odom)'),
        DeclareLaunchArgument('zed_scale', default_value='1.0', description='ekf only: ZED distance scale'),
        DeclareLaunchArgument('closure_max_error', default_value='3.0',
                              description='RGBD/OptimizeMaxError (std devs); 8 lets closures through while driving'),
        DeclareLaunchArgument('fresh_db', default_value='true',
                              description='false: continue an existing database_path (another lap, a new session)'),
        DeclareLaunchArgument('localization', default_value='false',
                              description='true: load database_path (use a copy) and localise in it, no new map'),
        DeclareLaunchArgument('initial_pose', default_value='',
                              description='localization only: "x y z roll pitch yaw" in the map frame; '
                                          'empty = the map\'s last pose until a place is recognised'),
        DeclareLaunchArgument('priors', default_value='false',
                              description='true: corner-zone fixes from ref_point pin the map to the court'),
        OpaqueFunction(function=launch_setup),
    ])
