"""Gyro bias vs heading fixes (9 Dec goal drives: the EKF's bias ran to +1.3..+1.6 deg/s within seconds of starting,
at a full-lock reverse, while standing tests learned -0.1 deg/s; its heading then ran 10-30 deg off AMCL)."""

import math

import numpy as np
import pytest

from sar_mission.pose_ekf import B, W, YAW, PoseEKF


def test_a_pose_fix_never_moves_the_gyro_bias():
    e = PoseEKF()
    e.init((0.0, 0.0, 0.0), 0.0)
    e.P[YAW, B] = e.P[B, YAW] = 0.5 * math.sqrt(e.P[YAW, YAW] * e.P[B, B])     # heading and bias correlated
    e.s[B] = math.radians(-0.1)
    ok, _ = e.pose_fix((0.0, 0.0, math.radians(15)), np.diag([0.1 ** 2, 0.1 ** 2, math.radians(3) ** 2]))
    assert ok and e.s[B] == pytest.approx(math.radians(-0.1))
    assert e.s[YAW] > math.radians(5)                                           # the heading itself moved


def test_the_bias_is_capped():
    e = PoseEKF()
    e.init((0.0, 0.0, 0.0), 0.0)
    for k in range(1, 60):                       # a gyro reading 3 deg/s while the ZED says it stands still
        e.predict(k / 30)
        e.update_gyro(math.radians(3.0), 7)
        e.update_odom(0.0, 0.0, 0.0, k / 30)
    assert abs(e.s[B]) <= e.p.max_bias + 1e-12


def test_a_fix_while_turning_moves_the_heading_less():
    def pulled(rate):
        e = PoseEKF()
        e.init((0.0, 0.0, 0.0), 0.0)
        e.P[YAW, YAW] = math.radians(3) ** 2
        e.s[W] = rate
        e.update_pose((0.0, 0.0, math.radians(10)))
        return math.degrees(e.s[YAW])
    assert pulled(math.radians(40)) < 0.5 * pulled(0.0)


def goal_drive(stand=2.0, turn=8.0, after=10.0, b0=math.radians(-0.1), w_turn=math.radians(30),
               slip_rate=math.radians(2.5)):
    """Stand, reverse at full lock, drive straight. Fixes at 2 Hz carry a heading slip that grows while turning
    (AMCL's heading is the ZED's between its updates). -> (max |bias| estimate, final bias estimate) in deg/s."""
    e = PoseEKF()
    e.init((0.0, 0.0, 0.0), 0.0)
    dt, x, y, yaw, slip, biases = 1 / 30, 0.0, 0.0, 0.0, 0.0, []
    for k in range(1, int((stand + turn + after) * 30)):
        t = k * dt
        turning = stand <= t < stand + turn
        v, w = (0.0, 0.0) if t < stand else ((-0.4, w_turn) if turning else (0.5, 0.0))
        yaw += w * dt
        x, y = x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt
        slip += slip_rate * dt if turning else 0.0
        e.predict(t)
        e.update_gyro(w + b0, 7)
        e.update_odom(v, 0.0, w + (slip_rate if turning else 0.0), t)
        if k % 15 == 0 and t >= 1.0:
            e.update_pose((x, y, yaw + slip))
        biases.append(math.degrees(e.s[B]))
    return max(abs(b) for b in biases), biases[-1]


def test_goal_drive_reverse_does_not_corrupt_the_bias():
    worst, last = goal_drive()
    assert worst < 0.3 and last == pytest.approx(-0.1, abs=0.1)     # the old filter: 0.92 deg/s
