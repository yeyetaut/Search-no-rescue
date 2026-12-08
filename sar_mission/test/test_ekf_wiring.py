"""The pose EKF's wiring in mission_node (on_odom, on_imu, step_ekf, lookup), run without ROS: the ROS modules are
stubbed and the node's methods are called on a bare object. Run from the package folder: python3 -m pytest test"""

import math
import sys
import time
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest


def _stub_ros():
    if 'rclpy' in sys.modules and not getattr(sys.modules['rclpy'], '_sar_stub', False):
        return                                            # real ROS (on the car): nothing to stub

    class Anything:
        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return Anything()

        def __call__(self, *a, **k):
            return Anything()

    names = {
        'rclpy': [], 'rclpy.duration': ['Duration'], 'rclpy.node': ['Node'], 'rclpy.time': ['Time'],
        'rclpy.qos': ['DurabilityPolicy', 'QoSProfile', 'ReliabilityPolicy', 'qos_profile_sensor_data'],
        'ament_index_python': [], 'ament_index_python.packages': ['get_package_share_directory'],
        'cv_bridge': ['CvBridge'], 'geometry_msgs': [], 'geometry_msgs.msg': ['Point', 'PointStamped', 'Twist'],
        'nav_msgs': [], 'nav_msgs.msg': ['OccupancyGrid', 'Odometry'],
        'sensor_msgs': [], 'sensor_msgs.msg': ['CameraInfo', 'Image', 'Imu'],
        'rcl_interfaces': [], 'rcl_interfaces.msg': ['SetParametersResult'],
        'std_msgs': [], 'std_msgs.msg': ['Float32MultiArray', 'String'],
        'tf2_ros': ['Buffer', 'TransformListener'],
        'visualization_msgs': [], 'visualization_msgs.msg': ['Marker', 'MarkerArray'],
    }
    for mod, attrs in names.items():
        m = types.ModuleType(mod)
        m._sar_stub = True
        for a in attrs:
            setattr(m, a, type(a, (Anything,), {}))
        # any other name the node imports later (e.g. PoseWithCovarianceStamped) is a stand-in class too
        m.__getattr__ = lambda name: type(name, (Anything,), {})
        sys.modules[mod] = m


_stub_ros()
from sar_mission import mission_node as mn            # noqa: E402
from sar_mission.pose_ekf import PoseFusion            # noqa: E402

M = mn.MissionNode


class Log:
    def __init__(self):
        self.lines = []

    def info(self, m, **k):
        self.lines.append(('info', m))

    def warn(self, m, **k):
        self.lines.append(('warn', m))

    def error(self, m, **k):
        self.lines.append(('error', m))


def quat(yaw):
    return NS(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def odom_msg(t, x, y, yaw):
    return NS(header=NS(stamp=NS(sec=int(t), nanosec=int(round((t % 1) * 1e9)))),
              pose=NS(pose=NS(position=NS(x=x, y=y, z=0.0), orientation=quat(yaw))))


def imu_msg(t, wz):
    return NS(header=NS(stamp=NS(sec=int(t), nanosec=int(round((t % 1) * 1e9))), frame_id='zed_imu_link'),
              linear_acceleration=NS(x=0.0, y=0.0, z=9.81), angular_velocity=NS(x=0.0, y=0.0, z=wz))


class TFBuf:
    """map -> odom and map -> camera, settable."""
    def __init__(self):
        self.map_odom = (0.0, 0.0, 0.0)
        self.cam = (0.0, 0.0, 0.0)

    def lookup_transform(self, target, source, when, *a):
        p = self.map_odom if source == 'odom' else self.cam
        return NS(transform=NS(translation=NS(x=p[0], y=p[1], z=0.2), rotation=quat(p[2])))


def bare(mode='drive', pose_source='tf'):
    n = M.__new__(M)
    log = Log()
    n.get_logger = lambda: log
    n.log = log
    n.pose_ekf, n.pose_source, n.odom_frame, n.base_frame = mode, pose_source, 'map', 'zed_camera_link'
    n.ekf_odom_frame, n.ekf_log_period = 'odom', 5.0
    n.fusion = PoseFusion(hold_after=1.0)
    n.raw_pose = n.pose = n.pose_corr = n.last_odom_rx = None
    n.last_ekf_log = 0.0
    n.pose_jump_stop, n.jump_ref, n.odom_jump = 0.0, None, None
    n.state = 'SEARCH'
    n.tf_buffer = TFBuf()
    n.imu_acc, n.imu_frame = [], ''
    n.impact_detect, n.impact_min_jolt, n.floor = False, 0.0, None
    return n


def drive(n, seconds, v=0.5, t0=0.0, zed_slip=0.0):
    """The car drives straight (+x in the map) at v; the ZED reports it (its heading slipping by zed_slip rad/s);
    the control tick runs every 0.1 s."""
    steps = int(seconds * 30)
    for k in range(1, steps + 1):
        t = t0 + k / 30
        for j in range(7):
            M.on_imu(n, imu_msg(t - j / 200, 0.0))
        zyaw = zed_slip * (t - t0)
        M.on_odom(n, odom_msg(t, v * t, 0.0, zyaw))
        n.tf_buffer.cam = (v * t, 0.0, zyaw)          # without the EKF the mission sees the ZED's (slipped) pose
        if k % 3 == 0:
            M.update_pose_from_tf(n)
            M.step_ekf(n)
    return t0 + steps / 30


def test_shadow_mode_leaves_the_pose_alone_and_logs():
    n = bare('shadow')
    M.update_pose_from_tf(n)
    drive(n, 6.0)
    assert n.pose == n.raw_pose                       # the car still drives on the raw pose
    assert n.pose_corr is None
    assert any('EKF differs from the raw pose' in m for _, m in n.log.lines)


def test_drive_mode_uses_the_filter_and_keeps_targets_consistent():
    n = bare('drive')
    M.update_pose_from_tf(n)
    drive(n, 3.0, zed_slip=math.radians(-10))         # ZED heading creeps 10 deg/s; the gyro says straight
    assert abs(math.degrees(n.pose[2])) < 3.0         # the filter holds the heading...
    assert abs(math.degrees(n.raw_pose[2])) > 25      # ...the raw pose has slipped ~30 deg
    # a point 1 m ahead of the camera, looked up through TF, lands where the filter says the camera looks
    R = mn.quat_to_matrix(quat(n.raw_pose[2]))
    t = np.array([n.raw_pose[0], n.raw_pose[1], 0.2])
    R2, t2 = mn.apply_correction(n.pose_corr, R, t)
    ahead = R2 @ np.array([1.0, 0.0, 0.0]) + t2
    assert ahead[:2] == pytest.approx([n.pose[0] + math.cos(n.pose[2]), n.pose[1] + math.sin(n.pose[2])], abs=1e-6)


def test_drive_mode_holds_when_the_zed_goes_quiet_and_shadow_never_does():
    for mode, expect in (('drive', False), ('shadow', True)):
        n = bare(mode)
        M.update_pose_from_tf(n)
        drive(n, 1.0)
        n.last_odom_rx = time.monotonic() - 1.0       # no odometry for a second
        assert M.step_ekf(n) is expect


def test_rtabmap_relocalisation_reaches_the_filter():
    n = bare('drive')
    M.update_pose_from_tf(n)
    t = drive(n, 1.0)
    n.tf_buffer.map_odom = (0.4, -0.2, 0.0)           # RTAB-Map relocalised: map -> odom moved
    n.tf_buffer.cam = (0.5 * t + 0.4, -0.2, 0.0)
    M.update_pose_from_tf(n)
    M.step_ekf(n)
    assert n.fusion.ekf.stats.loc_ok == 1
    assert n.pose[0] > 0.5 * t + 0.05                 # pulled towards the fix (part of the way)


def test_a_filter_error_falls_back_to_the_raw_pose():
    n = bare('drive')
    M.update_pose_from_tf(n)
    drive(n, 1.0)
    n.fusion.summary = None                           # break it
    n.last_ekf_log = -1e9
    assert M.step_ekf(n) is True
    assert n.pose == n.raw_pose and n.pose_corr is None
    assert any(k == 'error' and 'raw pose' in m for k, m in n.log.lines)
