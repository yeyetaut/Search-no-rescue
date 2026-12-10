"""10 Dec arena runs: the gyro bias is frozen once the run starts, and a respawned AMCL is put at the EKF's live pose."""

import json
import math

import pytest

from sar_mission.landmark_fusion import Hypothesis, LandmarkFusion
from sar_mission.pose_ekf import B, PoseEKF

from sar_mission.zone_landmarks import revive_pose


def stall(e, t0, seconds, gyro_deg_s):
    """The ZED says the car stands still while the gyro sees it turn (a stall, moving off, a frozen ZED pose)."""
    n = int(seconds * 30)
    for k in range(1, n + 1):
        t = t0 + k / 30
        e.predict(t)
        e.update_gyro(math.radians(gyro_deg_s), 7)
        e.update_odom(0.0, 0.0, 0.0, t)
    return t0 + n / 30


def parked(bias_deg_s):
    """An EKF that learned bias_deg_s standing on the start mat for 30 s."""
    e = PoseEKF()
    e.init((0.0, 0.0, 0.0), 0.0)
    return e, stall(e, 0.0, 30.0, bias_deg_s)


def test_standing_still_learns_the_bias():
    e, _ = parked(0.05)
    assert math.degrees(e.s[B]) == pytest.approx(0.05, abs=0.01)


def test_without_the_freeze_a_stall_drags_the_bias_away():
    e, t = parked(0.05)
    stall(e, t, 20.0, -2.0)
    assert math.degrees(e.s[B]) < -0.3                       # what the 10 Dec runs showed (-0.34 .. -0.50)


def test_frozen_bias_survives_stalls_and_fixes():
    e, t = parked(0.05)
    e.freeze_bias()
    b = e.s[B]
    t = stall(e, t, 60.0, -2.0)
    e.update_pose((0.3, 0.2, math.radians(20)))
    for k in range(1, 300):                                  # driving: gyro and odometry
        e.predict(t + k / 30)
        e.update_gyro(math.radians(10.0), 7)
        e.update_odom(0.5, 0.0, math.radians(10.0), t + k / 30)
    assert e.s[B] == b


def test_frozen_bias_does_not_random_walk():
    e, t = parked(0.05)
    e.freeze_bias()
    pbb = e.P[B, B]
    e.predict(t + 60.0)
    assert e.P[B, B] <= pbb + 1e-15


def test_unfreeze_learns_again():
    e, t = parked(0.05)
    e.freeze_bias()
    e.freeze_bias(False)
    stall(e, t, 20.0, -2.0)
    assert math.degrees(e.s[B]) < -0.3


def test_adopting_a_hypothesis_keeps_the_frozen_bias():
    e, t = parked(0.05)
    e.freeze_bias()
    f = LandmarkFusion(e)
    h = PoseEKF()
    h.init((1.0, 1.0, 0.5), t)
    h.s[B] = math.radians(-0.5)                              # learned before the freeze
    f.lost_since = t - 2.0
    f._adopt(Hypothesis(h, 0.0, 'test'), t, 'recovered')
    assert e.s[0] == pytest.approx(1.0)                      # the hypothesis' pose is taken
    assert math.degrees(e.s[B]) == pytest.approx(0.05, abs=0.01)   # but not its bias


# ---- zone_fix: where a respawned AMCL is put (zone_landmarks.revive_pose, written on the car 10 Dec 11:57)
YELLOW_LAST_GOOD = (-2.14, -2.87, -1.25, 0.0)          # yellow run: the last confident AMCL pose, ~35 s old


def test_revive_uses_the_live_ekf_pose():
    st = json.loads(json.dumps(dict(pose=[1.5, -4.1, -1.1], std=0.16, yaw_std=0.05, state='ok')))
    pose, src = revive_pose(st, 0.5, YELLOW_LAST_GOOD, 0.3, 0.1)
    assert pose[:3] == pytest.approx((1.5, -4.1, -1.1))
    assert pose[4] == pytest.approx(0.16)
    assert 'EKF' in src


@pytest.mark.parametrize('state,age', [('lost', 0.5), ('ok', 5.0)])
def test_revive_falls_back_when_the_ekf_is_lost_or_silent(state, age):
    st = dict(pose=[1.5, -4.1, -1.1], std=0.16, state=state)
    pose, src = revive_pose(st, age, YELLOW_LAST_GOOD, 0.3, 0.1)
    assert pose[:2] == pytest.approx((-2.14, -2.87))
    assert pose[2] == pytest.approx(-1.25 + 0.3)             # heading carried on by the odometry
    assert 'AMCL' in src


def test_revive_with_nothing_to_go_on():
    assert revive_pose(None, 0.0, None, None, 0.1)[0] is None


def test_skyline_lost_off_never_goes_lost():
    """10 Dec tour_123213: skyline matched ~0 % at the true pose; with skyline_lost False it must not go lost."""
    import numpy as np
    from sar_mission.landmark_fusion import LandmarkFusion, LostParams
    from test_landmark_fusion import tracking_ekf
    for flag in (False, True):
        f = LandmarkFusion(tracking_ekf(), LostParams(skyline_lost=flag))
        for i in range(10):
            f.skyline_mismatch(lambda poses: np.zeros(len(poses)), float(i))
        assert f.lost is flag


# ---- 10 Dec tour_150912: AMCL + map_server respawned while the EKF was 'unsure' and off the court at (-0.57, -8.36);
# reviving there made the car's pose jump 7.37 m. AMCL's own last pose (3 s old) was on the court.
def _on_court(x, y):
    return abs(x) <= 3.29 and abs(y) <= 4.96


def test_revive_never_uses_an_ekf_pose_off_the_court():
    st = dict(pose=[-0.57, -8.36, -0.97], std=1.44, state='unsure')
    last_amcl = (1.29, -2.22, -0.37, 0.66, 3.0, 0.1)
    pose, src = revive_pose(st, 0.5, YELLOW_LAST_GOOD, 0.3, 0.1, last_amcl=last_amcl, on_court=_on_court)
    assert pose[:2] == pytest.approx((1.29, -2.22)) and 'last AMCL' in src
    assert pose[2] == pytest.approx(-0.37 + 0.2)                # turned by the odometry since
    assert pose[4] == pytest.approx(0.66)
    # 'ok' but off the court: not used either
    pose, src = revive_pose(dict(st, state='ok'), 0.5, YELLOW_LAST_GOOD, 0.3, 0.1, last_amcl=last_amcl,
                            on_court=_on_court)
    assert 'last AMCL' in src


def test_revive_order_sure_ekf_then_recent_amcl_then_unsure_ekf_then_last_good():
    sure = dict(pose=[1.5, -4.1, -1.1], std=0.16, state='ok')
    unsure = dict(sure, state='unsure')
    recent, old = (0.5, 0.5, 0.0, 0.4, 2.0, 0.3), (0.5, 0.5, 0.0, 0.4, 30.0, 0.3)
    kw = dict(on_court=_on_court)
    assert 'EKF ok' in revive_pose(sure, 0.5, YELLOW_LAST_GOOD, 0.3, 0.1, last_amcl=recent, **kw)[1]
    assert 'last AMCL' in revive_pose(unsure, 0.5, YELLOW_LAST_GOOD, 0.3, 0.1, last_amcl=recent, **kw)[1]
    assert 'EKF unsure' in revive_pose(unsure, 0.5, YELLOW_LAST_GOOD, 0.3, 0.1, last_amcl=old, **kw)[1]
    off = (5.0, 0.5, 0.0, 0.4, 2.0, 0.3)                         # AMCL itself off the court
    assert 'last confident' in revive_pose(None, 0.0, YELLOW_LAST_GOOD, 0.3, 0.1, last_amcl=off, **kw)[1]
