from glob import glob
from setuptools import setup

package_name = 'sar_mission'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.npz')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
        ('share/' + package_name + '/scripts', glob('scripts/*.sh')),
        ('share/' + package_name + '/targets', glob('targets/*.jpg')),  # reference posters
        ('share/' + package_name + '/court_map', glob('court_map/*')),   # drawn court map (png_map.launch.py)
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='SAR group',
    maintainer_email='todo@example.com',
    description='Search and Rescue challenge: autonomous search, target classification and exit.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={'console_scripts': [
        'mission = sar_mission.mission_node:main',
        'zone_fix = sar_mission.zone_fix:main',
        'loc_viz = sar_mission.loc_viz:main',
        'check_perception = sar_mission.check_perception:main',
        'drive_test = sar_mission.drive_test:main',
        'range_test = sar_mission.range_test:main',
        'map_watch = sar_mission.map_watch:main',
        'camera_check = sar_mission.camera_check:main',
        'map_check = sar_mission.map_check:main',
        'odom_cov = sar_mission.odom_cov:main',
        'tape_test = sar_mission.tape_test:main',
        'ekf_odom = sar_mission.ekf_odom:main',
        'ref_point = sar_mission.ref_point:main',
        'obstacle_test = sar_mission.obstacle_test:main',
        'jolt_watch = sar_mission.jolt_watch:main',
        'yolo_export = sar_mission.yolo_export:main',
        'png_to_map = sar_mission.png_map:main',
    ]},
)
