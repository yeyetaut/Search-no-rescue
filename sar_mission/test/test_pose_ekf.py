"""Pose EKF (sar_mission/pose_ekf.py) on simulated drives with the failures seen on the car. No ROS.
Run from the package folder: python3 -m pytest test"""

import math

import numpy as np
import pytest

from sar_mission.pose_ekf import PoseEKF, apply_correction, correction, odom_step, vertical_rate, wrap

ODOM_HZ, IMU_HZ = 30, 200
CAM_AHEAD = 0.25            # camera ahead of the rear axle: it slides sideways in turns


def simulate(segments, gyro_bias=0.003, slip=None, jump=None, scale=1.0, seed=0, fixes=None, ekf=None):
    """Drive `segments` [(seconds, speed, yaw_rate)], feeding the EKF as the mission does: at each ZED odometry
    message, predict, update with the mean gyro since the last message, update with the ZED step.
    slip=(t0, t1, rad): the ZED heading drifts by `rad` between t0 and t1 (fast-spin slip).
    jump=(t, dx, dy): the ZED pose jumps once.  scale: ZED distance scale (0.85 = 15 % short).
    fixes: {t: pose or 'truth'}: absolute (RTAB-Map) poses applied at those times.
    Returns (ekf, true pose, ZED pose, log of (t, ekf pose, true pose))."""
    rng = np.random.default_rng(seed)
    ekf = ekf or PoseEKF()
    true = [0.0, 0.0, 0.0]
    zed = [0.0, 0.0, 0.0]
    t, dt = 0.0, 1.0 / IMU_HZ
    gyro, last_odom, prev_zed = [], 0.0, tuple(zed)
    if not ekf.initialised:
        ekf.init(tuple(true), 0.0)
    fixes = dict(fixes or {})
    log = []
    jumped = False
    for dur, v, w in segments:
        for _ in range(int(round(dur * IMU_HZ))):
            # truth: the camera point moves with (v, w * CAM_AHEAD) in the car frame
            c, s = math.cos(true[2]), math.sin(true[2])
            vy = w * CAM_AHEAD
            true[0] += (c * v - s * vy) * dt
            true[1] += (s * v + c * vy) * dt
            true[2] = wrap(true[2] + w * dt)
            # ZED: scaled distance, optional heading slip
            zw = w
            if slip and slip[0] <= t < slip[1]:
                zw += slip[2] / (slip[1] - slip[0])
            zc, zs = math.cos(zed[2]), math.sin(zed[2])
            zed[0] += scale * (zc * v - zs * vy) * dt
            zed[1] += scale * (zs * v + zc * vy) * dt
            zed[2] = wrap(zed[2] + zw * dt)
            gyro.append(w + gyro_bias + rng.normal(0, 0.02))
            t += dt
            if jump and not jumped and t >= jump[0]:
                zed[0] += jump[1]
                zed[1] += jump[2]
                jumped = True
            if t - last_odom >= 1.0 / ODOM_HZ - 1e-9:
                odt = t - last_odom
                ekf.predict(t)
                ekf.update_gyro(float(np.mean(gyro)), len(gyro))
                ekf.update_odom(*odom_step(prev_zed, tuple(zed), odt), t)
                gyro, last_odom, prev_zed = [], t, tuple(zed)
                for ft in [k for k in fixes if k <= t]:
                    f = fixes.pop(ft)
                    ekf.update_pose(tuple(true) if f == 'truth' else f)
                log.append((t, ekf.pose, tuple(true)))
    return ekf, tuple(true), tuple(zed), log


def err(a, b):
    return math.dist(a[:2], b[:2]), abs(math.degrees(wrap(a[2] - b[2])))


def test_follows_a_clean_drive():
    ekf, true, zed, _ = simulate([(1, 0, 0), (4, 0.5, 0), (3, 0.5, 0.4), (3, 0.5, -0.3)])
    d, a = err(ekf.pose, true)
    assert d < 0.05 and a < 1.0
    assert ekf.stats.odom_rejected == 0


def test_gyro_bias_is_learned_while_standing_still():
    ekf, *_ = simulate([(10, 0, 0)], gyro_bias=0.01)
    assert ekf.s[6] == pytest.approx(0.01, abs=0.002)
    assert abs(math.degrees(ekf.pose[2])) < 0.5          # no heading creep from the bias


def test_1_heading_slip_in_a_fast_spin_is_not_followed():
    """7 Dec: two spins at ~190 deg/s, the ZED heading slipped ~30 deg. The gyro keeps the heading."""
    segs = [(2, 0, 0), (2, 0.3, 3.3), (1, 0.3, 0), (2, 0.3, -2.9), (3, 0.5, 0)]
    ekf, true, zed, _ = simulate(segs, slip=(2.2, 4.0, math.radians(30)))
    assert err(zed, true)[1] > 25                         # the raw ZED is ~30 deg off
    d, a = err(ekf.pose, true)
    assert a < 2.0 and d < 0.2                            # measured: 0.4 deg, 0.09 m


def test_2_tracking_jump_is_rejected_and_driving_goes_on():
    """3-4 Dec: the ZED pose jumped up to 1 m in one message. The filter drops that step and keeps the track."""
    ekf, true, zed, log = simulate([(1, 0, 0), (6, 0.5, 0.1)], jump=(3.0, 1.0, -0.4))
    assert err(zed, true)[0] > 1.0
    d, a = err(ekf.pose, true)
    assert d < 0.08 and a < 1.0
    assert ekf.stats.odom_rejected >= 1 and ekf.stats.odom_resyncs == 0
    # the estimate never jumped either
    steps = [math.dist(a[1][:2], b[1][:2]) for a, b in zip(log, log[1:])]
    assert max(steps) < 0.05


def test_3_map_correction_is_blended_in_not_jumped():
    """The filter is 0.3 m off (ZED drift). RTAB-Map fixes at 1 Hz pull it back over a few seconds."""
    ekf = PoseEKF()
    ekf.init((0.0, 0.0, 0.0), 0.0)
    ekf.P[:3, :3] = np.diag([0.05 ** 2, 0.05 ** 2, math.radians(1) ** 2])      # settled, confident
    ekf.s[0] = 0.3                                                            # but 0.3 m off in x
    ekf, true, _, log = simulate([(8, 0, 0)], fixes={k + 0.5: 'truth' for k in range(8)}, ekf=ekf)
    first = next(p for t, p, _ in log if t > 0.5)
    assert 0.05 < first[0] < 0.25                        # the first fix moves it part of the way
    assert abs(ekf.pose[0]) < 0.06                       # ... and after a few it's there
    steps = [math.dist(a[1][:2], b[1][:2]) for a, b in zip(log, log[1:])]
    assert max(steps) < 0.2


def test_first_fix_after_start_is_taken_whole():
    """At start-up the filter knows nothing about the map: RTAB-Map's first relocalisation sets the pose."""
    ekf = PoseEKF()
    ekf.init((0.0, 0.0, 0.0), 0.0)
    assert ekf.update_pose((2.0, 1.0, math.radians(90))) == 'accepted'
    d, a = err(ekf.pose, (2.0, 1.0, math.radians(90)))
    assert d < 0.03 and a < 1.0


def test_a_wild_fix_is_rejected_but_a_repeated_one_wins():
    ekf = PoseEKF()
    ekf.init((0.0, 0.0, 0.0), 0.0)
    ekf.P[:3, :3] = np.diag([0.05 ** 2, 0.05 ** 2, math.radians(1) ** 2])
    assert ekf.update_pose((3.0, 0.0, 0.0)) == 'rejected'          # wrong-corner match: ignored
    assert ekf.pose[0] == pytest.approx(0.0)
    assert ekf.update_pose((0.0, 0.0, 0.0)) == 'accepted'          # a normal one resets the count
    assert ekf.update_pose((3.0, 0.0, 0.0)) == 'rejected'
    assert ekf.update_pose((3.05, 0.0, 0.0)) == 'rejected'
    assert ekf.update_pose((2.95, 0.0, 0.0)) == 'forced'           # 3 agreeing: the map wins
    assert ekf.pose[0] == pytest.approx(3.0, abs=0.1)


def test_zed_distance_error_is_corrected_only_by_the_map():
    """Shiny court: the ZED under-measures distance by 15 %. No encoders, so the filter can't see that alone;
    RTAB-Map fixes bring it back."""
    segs = [(1, 0, 0), (10, 0.5, 0)]
    alone, true, *_ = simulate(segs, scale=0.85)
    assert err(alone.pose, true)[0] > 0.6
    fixed, true, *_ = simulate(segs, scale=0.85, fixes={k + 0.5: 'truth' for k in range(1, 11)})
    assert err(fixed.pose, true)[0] < 0.15


def test_hard_stop_is_followed_not_rejected():
    ekf, true, _, _ = simulate([(1, 0, 0), (3, 0.6, 0), (2, 0, 0)])
    assert err(ekf.pose, true)[0] < 0.05
    assert abs(ekf.s[3]) < 0.05


def test_odom_step_is_in_the_car_frame():
    vx, vy, w = odom_step((1.0, 1.0, math.pi / 2), (1.0, 1.5, math.pi / 2 + 0.1), 0.5)
    assert (vx, vy, w) == pytest.approx((1.0, 0.0, 0.2))


def test_correction_maps_source_onto_target_and_applies_to_points():
    src, tgt = (1.0, 2.0, 0.3), (1.4, 1.7, 0.5)
    C = correction(tgt, src)
    R = np.array([[math.cos(src[2]), -math.sin(src[2]), 0], [math.sin(src[2]), math.cos(src[2]), 0], [0, 0, 1]])
    R2, t2 = apply_correction(C, R, np.array([src[0], src[1], 0.4]))
    assert t2 == pytest.approx([tgt[0], tgt[1], 0.4])
    assert math.atan2(R2[1, 0], R2[0, 0]) == pytest.approx(tgt[2])


def test_vertical_rate_with_the_camera_pitched_up():
    pitch = math.radians(7.2)
    up = (-math.sin(pitch) * 9.81, 0.0, math.cos(pitch) * 9.81)        # gravity seen by a camera tilted up
    gyro = (-math.sin(pitch) * 1.0, 0.0, math.cos(pitch) * 1.0)       # 1 rad/s about the true vertical
    assert vertical_rate(gyro, up) == pytest.approx(1.0)
    assert vertical_rate((0.0, 0.0, 0.5), (0, 0, 0)) == 0.5


# ---- PoseFusion: the glue the mission node calls


def test_fusion_starts_at_the_mission_pose_and_tracks_the_zed():
    from sar_mission.pose_ekf import PoseFusion
    f = PoseFusion()
    f.on_odom(0.0, (5.0, 5.0, 0.0), None)                 # no mission pose yet: wait
    assert not f.ekf.initialised
    f.on_odom(0.0, (5.0, 5.0, 0.0), (1.0, 2.0, math.pi / 2))       # map pose differs from the ZED's odom frame
    for k in range(1, 31):                                 # 1 s forward at 0.5 m/s in the ZED frame (+x)
        t = k / 30
        for j in range(7):
            f.on_imu(t - j / 200, (0, 0, 0), (0, 0, 9.81))
        f.on_odom(t, (5.0 + 0.5 * t, 5.0, 0.0), None)
    x, y, yaw = f.ekf.pose
    assert (x, y) == pytest.approx((1.0, 2.5), abs=0.03)   # moved +y in the map: it faces +y there
    assert f.up == pytest.approx((0, 0, 9.81))
    assert not f.lost()


def test_fusion_takes_a_fix_only_when_map_to_odom_changes():
    from sar_mission.pose_ekf import PoseFusion
    f = PoseFusion()
    f.on_odom(0.0, (0, 0, 0), (0.0, 0.0, 0.0))
    assert f.on_map_correction((0, 0, 0), (0.0, 0.0, 0.0)) == ''          # first sighting: nothing to do
    assert f.on_map_correction((0, 0, 0), (0.0, 0.0, 0.0)) == ''          # unchanged
    assert f.on_map_correction((0.5, 0.2, 0.1), (0.5, 0.2, 0.1)) == 'accepted'
    assert f.ekf.pose == pytest.approx((0.5, 0.2, 0.1), abs=0.02)         # first fix after start: taken whole


def test_fusion_reports_lost_after_a_second_of_rejected_zed():
    from sar_mission.pose_ekf import PoseFusion
    f = PoseFusion(hold_after=1.0)
    f.on_odom(0.0, (0, 0, 0), (0.0, 0.0, 0.0))
    for k in range(1, 40):                                # the ZED jumps 1 m every message: garbage
        f.on_odom(k / 30, (float(k % 2) * 1.0, 0.0, 0.0), None)
    assert f.lost()
    assert 'rejected' in f.summary((0.0, 0.0, 0.0))
