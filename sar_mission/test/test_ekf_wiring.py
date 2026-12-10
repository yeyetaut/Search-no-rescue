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
    n.lm = None
    return n


class Pub:
    def __init__(self):
        self.msgs = []

    def publish(self, m):
        self.msgs.append(m)


def bare_lm(mode='shadow'):
    """A bare node with landmark fusion on (as __init__ sets it up with landmarks: true)."""
    from sar_mission.landmark_fusion import LandmarkFusion
    n = bare(mode)
    n.lm = LandmarkFusion(n.fusion.ekf)
    n.fusion.followers = lambda: [h.ekf for h in n.lm.hyps]
    n.hm = None
    n.amcl_reset, n.amcl_reset_interval, n.last_amcl_reset, n.amcl_reset_max_yaw = True, 5.0, 0.0, 0.0
    n.amcl_reset_inside = True
    n.amcl_reset_jump_yaw, n.amcl_reset_agree_yaw, n.amcl_reset_jump_window, n.amcl_yaw_agree_t = 0.0, 10.0, 5.0, -1e9
    n.lost_look_around, n.lost_wait, n.lost_creep_time, n.lost_creep_speed = True, 4.0, 1.0, 0.6
    n.lost_phase, n.lm_logged, n.last_fstate = None, 0, 0.0
    n.initial_pose_pub, n.fstate_pub, n.fused_pose_pub = Pub(), Pub(), Pub()
    n.get_clock = lambda: NS(now=lambda: NS(to_msg=lambda: None))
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


# ---------------------------------------------------------------- landmark fusion (8 Dec)
def test_landmarks_amcl_relocalisation_is_a_fix_and_state_is_published():
    n = bare_lm('drive')
    M.update_pose_from_tf(n)
    t = drive(n, 1.0)
    n.tf_buffer.map_odom = (0.3, -0.1, 0.0)
    n.tf_buffer.cam = (0.5 * t + 0.3, -0.1, 0.0)
    M.update_pose_from_tf(n)
    M.step_ekf(n)
    assert n.lm.stats['accepted'] >= 1 and n.fusion.ekf.stats.loc_ok == 0     # through the fusion, not on_map_correction
    assert n.pose[0] > 0.5 * t + 0.05
    assert n.fstate_pub.msgs and not n.initial_pose_pub.msgs                  # AMCL close: no reset


def test_landmark_fix_message_moves_the_filter():
    from sar_mission.landmark_fusion import Fix, fix_to_json
    n = bare_lm('drive')
    M.update_pose_from_tf(n)
    drive(n, 1.0)
    p, used = n.fusion.ekf.pose, n.lm.stats['accepted']
    # a cone fix from an image 0.5 s old (the car drove 0.25 m since): 0.1 m to the left of where the car was then
    fix = Fix(n.fusion.ekf.t - 0.5, 'cones', [(p[0] - 0.25, p[1] + 0.1, p[2])])
    M.on_landmark_fix(n, NS(data=fix_to_json(fix, 'cone_l, cone_r')))
    assert n.lm.stats['accepted'] == used + 1
    assert n.fusion.ekf.pose[1] - p[1] > 0.03 and abs(n.fusion.ekf.pose[0] - p[0]) < 0.05   # carried forward
    assert any('LANDMARK cones cone_l, cone_r' in m for _, m in n.log.lines)


def test_amcl_far_from_a_sure_ekf_is_reset():
    n = bare_lm('shadow')
    M.update_pose_from_tf(n)
    t = drive(n, 1.0)
    n.fusion.ekf.P[:3, :3] = np.diag([0.05 ** 2, 0.05 ** 2, math.radians(2) ** 2])
    n.tf_buffer.map_odom = (0.0, 1.2, 0.0)                  # AMCL jumps 1.2 m sideways
    n.tf_buffer.cam = (0.5 * t, 1.2, 0.0)
    M.update_pose_from_tf(n)
    M.step_ekf(n)
    assert len(n.initial_pose_pub.msgs) == 1
    assert any('resetting AMCL' in m for _, m in n.log.lines)
    M.step_ekf(n)
    assert len(n.initial_pose_pub.msgs) == 1                # rate-limited


def test_lost_in_drive_mode_stops_then_creeps_only_when_clear():
    n = bare_lm('drive')
    M.update_pose_from_tf(n)
    drive(n, 1.0)
    n.lm._go_lost(n.fusion.ekf.t, 'test')
    sent = []
    n.send = lambda v, s: sent.append((v, s))
    n.avoid = NS(stop_dist=0.45, max_steer=0.2)
    n.wp_start, n.progress_ref = 0.0, None
    angles = np.radians(np.linspace(-45, 45, 31))
    n.scan = (np.full(31, 3.0), angles, time.monotonic())
    now = time.monotonic()
    M.look_around(n, now)
    assert sent[-1] == (0.0, 0.0) and n.lost_phase[0] == 'wait'
    n.scan = (n.scan[0], angles, now + 4.1)
    M.look_around(n, now + 4.1)                             # waited: way ahead clear -> creep on an arc
    assert sent[-1] == (0.6, 0.2) and n.lost_phase[0] == 'creep'
    M.look_around(n, now + 5.2)                             # creep over -> stand and look again
    assert sent[-1] == (0.0, 0.0) and n.lost_phase[0] == 'wait'
    n.scan = (np.full(31, 0.5), angles, now + 9.3)         # something close ahead
    M.look_around(n, now + 9.3)
    assert sent[-1] == (0.0, 0.0) and n.lost_phase[0] == 'wait'


def test_amcl_pose_is_chained_in_3d():
    """map -> odom with a roll (AMCL against a tilted camera link): the fix must match TF's 3D chain."""
    n = bare_lm('shadow')
    roll = math.radians(-3.0)
    q_roll_yaw = NS(x=math.sin(roll / 2) * math.cos(0.3), y=-math.sin(roll / 2) * math.sin(0.3),
                    z=math.cos(roll / 2) * math.sin(0.3), w=math.cos(roll / 2) * math.cos(0.3))   # yaw 0.6, roll -3
    R1 = mn.quat_to_matrix(q_roll_yaw)
    t1 = np.array([1.0, -2.0, 0.0])
    zed_t = np.array([-0.68, 1.69, 0.18])
    n.zed_pose3 = (zed_t, quat(2.6))
    n.zed_pose = (zed_t[0], zed_t[1], 2.6)
    n.raw_pose = (0.0, 0.0, 0.0)
    n.fusion.ekf.init((0.0, 0.0, 0.0), 0.0)
    got = []
    n.landmark_tick = lambda corr, fix: got.append(fix)
    n.tf_buffer.lookup_transform = lambda *a, **k: NS(transform=NS(translation=NS(x=t1[0], y=t1[1], z=t1[2]),
                                                                   rotation=q_roll_yaw))
    M.step_ekf(n)
    want = R1 @ zed_t + t1
    R = R1 @ mn.quat_to_matrix(quat(2.6))
    assert got and got[0][:2] == pytest.approx(want[:2], abs=1e-9)
    assert got[0][2] == pytest.approx(math.atan2(R[1, 0], R[0, 0]), abs=1e-9)


def test_reverse_distance_and_stuck_progress_use_the_zed_odometry():
    """9 Dec drives: on AMCL's (late, stepwise) pose a 0.7 m reverse became 1.2 m and a moving car was 'stuck'."""
    n = NS(zed_pose=(5.0, 5.0, 0.0), pose=(0.0, 0.0, 0.0))
    assert M.odom_xy(n) == (5.0, 5.0)
    n.zed_pose = None
    assert M.odom_xy(n) == (0.0, 0.0)
    sent = []
    n = NS(zed_pose=(0.0, 0.0, 0.0), pose=(1.0, 1.0, 0.0), reversing=dict(t0=0.0, start=(0.0, 0.0), wheel=1, side=0,
           dist=0.7, deadline=100.0), reverse_speed=0.3, avoid=NS(max_steer=0.3), reverse_steer_frac=0.6, reverse_coast=0.2, reverse_max_step=0.35,
           get_logger=lambda: Log(), wp_start=0.0, progress_ref=None, steer_filter=NS(reset=lambda: None),
           heading_pid=NS(soft_reset=lambda: None), send=lambda v, s: sent.append((v, s)),
           reverse_room=lambda wheel, d: 1.0)
    n.odom_xy = lambda: M.odom_xy(n)
    n.pose = (5.0, 5.0, 0.0)                       # AMCL jumped far: must not end the reverse
    n.zed_pose = (-0.3, 0.0, 0.0)
    M.continue_reverse(n, 1.0, None, (0.0, 0.0))
    assert n.reversing is not None and sent[-1][0] < 0
    n.zed_pose = (-0.45, 0.0, 0.0)
    M.continue_reverse(n, 1.5, None, (0.0, 0.0))
    assert n.reversing is not None
    n.zed_pose = (-0.52, 0.0, 0.0)                 # 0.7 asked - 0.2 coast: stop here, the car rolls on to ~0.7
    M.continue_reverse(n, 2.0, None, (0.0, 0.0))
    assert n.reversing is None and sent[-1] == (0.0, 0.0)


def test_reverse_ignores_an_odometry_jump():
    """10 Dec run_120323: a ZED jump made a 0.3 m reverse 'reversed 2.7 m' in 0.1 s; a jump must not count."""
    import types
    NS = types.SimpleNamespace
    sent = []

    class Log:
        def info(self, *a, **k): pass
        def warn(self, *a, **k): pass

    n = NS(zed_pose=(0.0, 0.0, 0.0), pose=(1.0, 1.0, 0.0), reversing=dict(t0=0.0, start=(0.0, 0.0), wheel=1, side=0,
           dist=0.5, deadline=100.0, blind=True), reverse_speed=0.3, avoid=NS(max_steer=0.3), reverse_steer_frac=0.6,
           reverse_coast=0.2, reverse_max_step=0.25, get_logger=lambda: Log(), wp_start=0.0, progress_ref=None,
           steer_filter=NS(reset=lambda: None), heading_pid=NS(soft_reset=lambda: None),
           send=lambda v, s: sent.append((v, s)), reverse_room=lambda wheel, d: 0.0)
    n.odom_xy = lambda: M.odom_xy(n)
    n.zed_pose = (-2.7, 0.0, 0.0)                  # jump
    M.continue_reverse(n, 0.1, None, (0.0, 0.0))
    assert n.reversing is not None and sent[-1][0] < 0
    for k in range(1, 5):                          # then 0.1 m per tick from there
        n.zed_pose = (-2.7 - 0.1 * k, 0.0, 0.0)
        M.continue_reverse(n, 0.1 + 0.1 * k, None, (0.0, 0.0))
    assert n.reversing is None                     # 0.4 m >= 0.5 - 0.2 coast (3 steps would be 0.2999...)
