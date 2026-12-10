"""10 Dec r14yellow_160920: AMCL's heading jumped 37 deg away from the EKF's in 2 s during a turn; the car then stood
still 40 s, AMCL never updated, and the poster gate skipped every sighting. AMCL is now reset to a sure EKF when its
heading jumps (the two agreed < 5 s ago); a gap that grows slowly (EKF drift, the 9 Dec coin flips) still doesn't."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from sar_mission.landmark_fusion import LandmarkFusion, amcl_heading_jump
from sar_mission.pose_ekf import PoseEKF

SESSIONS = Path(__file__).resolve().parents[3] / 'maps' / 'loc_sessions'
D = math.radians


def lm_at(pose, pos_sd=0.1, yaw_sd=3.0):
    e = PoseEKF()
    e.init(pose, 0.0)
    e.P[:3, :3] = np.diag([pos_sd ** 2, pos_sd ** 2, D(yaw_sd) ** 2])
    return LandmarkFusion(e)


def test_sudden_gap_resets_to_the_ekf():
    lm = lm_at((2.54, -3.15, D(115)))
    r = amcl_heading_jump(lm, (3.05, -3.18, D(86)), agreed_t=13.0, t=15.7, max_yaw=D(20))
    assert r is not None and math.dist(r[:2], (2.54, -3.15)) < 1e-6 and abs(r[2] - D(115)) < 1e-6


def test_no_reset_when_close_old_agreement_unsure_or_lost():
    amcl = (3.05, -3.18, D(86))
    assert amcl_heading_jump(lm_at((2.5, -3.1, D(100))), amcl, 13.0, 15.0, D(20)) is None     # 14 deg: fine
    assert amcl_heading_jump(lm_at((2.5, -3.1, D(115))), amcl, 5.0, 15.0, D(20)) is None      # slow drift
    assert amcl_heading_jump(lm_at((2.5, -3.1, D(115)), pos_sd=0.3), amcl, 13.0, 15.0, D(20)) is None
    assert amcl_heading_jump(lm_at((2.5, -3.1, D(115)), yaw_sd=12), amcl, 13.0, 15.0, D(20)) is None
    lm = lm_at((2.5, -3.1, D(115)))
    lm.go_lost(14.0, 'test')
    assert amcl_heading_jump(lm, amcl, 13.0, 15.0, D(20)) is None
    assert amcl_heading_jump(lm_at((2.5, -3.1, D(115))), amcl, 13.0, 15.0, 0.0) is None       # off


def test_wraps_across_180():
    lm = lm_at((0.0, 0.0, D(175)))
    assert amcl_heading_jump(lm, (0.0, 0.0, D(-178)), 0.0, 1.0, D(20)) is None                # 7 deg apart


def replay(name):
    f = SESSIONS / name / 'session.jsonl'
    if not f.exists():
        pytest.skip(f'{name} not on this machine')
    st = [r for r in map(json.loads, f.read_text().splitlines()) if r.get('type') == 'state' and r.get('amcl')]
    t0, agree, last, fires = st[0]['t'], -1e9, -1e9, []
    for r in st:
        p, a, t = r['pose'], r['amcl'], r['t']
        lm = lm_at(tuple(p), r['std'], math.degrees(r.get('yaw_std', 1.0)))
        if r['state'] == 'lost':
            lm.go_lost(t, 'log')
        if abs((p[2] - a[2] + math.pi) % (2 * math.pi) - math.pi) < D(10):
            agree = t
        if t - last >= 10.0 and amcl_heading_jump(lm, tuple(a[:3]), agree, t, D(20)) is not None:
            last = t
            fires.append(round(t - t0, 1))
    return fires


def test_replay_160920_resets_the_jump_that_hid_the_posters():
    assert replay('20261210_160938') == [15.7]


def test_replay_161212_only_at_amcl_jumps_never_on_the_bad_ekf():
    fires = replay('20261210_161226')
    assert fires and all(f < 120 for f in fires), fires       # the EKF left the court at ~188 s: never trusted there


# ---------------------------------------------------------------- wired into landmark_tick (mission node)
def _jump_node():
    from test_ekf_wiring import M, bare_lm, drive
    n = bare_lm('drive')
    n.amcl_reset_jump_yaw, n.amcl_reset_agree_yaw, n.amcl_reset_jump_window = 20.0, 10.0, 5.0
    n.amcl_yaw_agree_t = -1e9
    M.update_pose_from_tf(n)
    t = drive(n, 1.0)
    n.fusion.ekf.P[:3, :3] = np.diag([0.05 ** 2, 0.05 ** 2, D(2) ** 2])
    return M, n, t


def _amcl_turns(M, n, t, deg):
    c, s = math.cos(D(deg)), math.sin(D(deg))
    n.tf_buffer.map_odom = (0.0, 0.0, D(deg))              # AMCL's heading swings `deg` about the origin
    n.tf_buffer.cam = (c * 0.5 * t, s * 0.5 * t, D(deg))     # (the car 0.5 m out: ~0.26 m of position, < 0.5 m)
    M.update_pose_from_tf(n)
    M.step_ekf(n)


def test_node_resets_amcl_after_a_heading_jump():
    M, n, t = _jump_node()
    assert n.fusion.ekf.t - n.amcl_yaw_agree_t < 0.5           # they agreed while driving
    _amcl_turns(M, n, t, 30)
    assert len(n.initial_pose_pub.msgs) == 1
    assert any('resetting AMCL' in m and 'heading jumped' in m for _, m in n.log.lines)


def test_node_leaves_an_old_heading_gap_alone():
    M, n, t = _jump_node()
    n.amcl_reset_agree_yaw = -1.0                              # pretend they haven't agreed for a long time
    n.amcl_yaw_agree_t = n.fusion.ekf.t - 6.0
    _amcl_turns(M, n, t, 30)
    assert not n.initial_pose_pub.msgs
