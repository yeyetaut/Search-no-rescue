"""10 Dec: a single cone's bearing corrects the EKF heading (before, a one-cone fix only moved the position, taking
the heading as given). r14yellow_161212: the heading 120 sightings imply was 2.9 deg (median) from the EKF's while
AMCL agreed, and sided with the EKF in 52 of 52 when AMCL was >= 20 deg off."""
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sar_mission.cone_landmarks import DEFAULT_CONES
from sar_mission.landmark_fusion import Fix, LandmarkFusion, compose, relative
from sar_mission.pose_ekf import PoseEKF

D = math.radians
SESSIONS = Path(__file__).resolve().parents[3] / 'maps' / 'loc_sessions'
CONE = (1.71, -2.01)                                     # cone_br


def lm_at(pose, pos_sd=0.1, yaw_sd=8.0, t=0.0):
    e = PoseEKF()
    e.init(pose, t)
    e.P[:3, :3] = np.diag([pos_sd ** 2, pos_sd ** 2, D(yaw_sd) ** 2])
    lm = LandmarkFusion(e)
    lm.hist.add(t, pose)
    return lm


def sighting(true_pose, cone=CONE):
    r = relative(true_pose, (cone[0], cone[1], 0.0))
    return r[0], r[1]


def test_bearing_pulls_a_wrong_heading_towards_the_truth():
    true = (2.5, -3.8, D(100))
    fwd, left = sighting(true)
    lm = lm_at((2.5, -3.8, D(108)))                      # heading 8 deg off, position right
    res, dyaw = lm.cone_heading(0.0, CONE, fwd, left, D(2), D(20))
    assert res == 'accepted' and -D(8.5) < dyaw < -D(6)  # most of the way back (EKF yaw sd 8 >> bearing sd 2)
    assert lm.ekf.pose[:2] == (2.5, -3.8)                # heading only


def test_unsure_position_near_cone_counts_less():
    true = (1.71, -2.81, D(90))                          # cone 0.8 m ahead
    fwd, left = sighting(true)
    sure = lm_at((1.71, -2.81, D(98)), pos_sd=0.05)
    unsure = lm_at((1.71, -2.81, D(98)), pos_sd=0.4)
    _, d_sure = sure.cone_heading(0.0, CONE, fwd, left, D(2), D(20))
    _, d_unsure = unsure.cone_heading(0.0, CONE, fwd, left, D(2), D(20))
    assert abs(d_unsure) < 0.5 * abs(d_sure)


def test_implied_heading_far_off_is_gated_and_lost_is_skipped():
    fwd, left = sighting((2.5, -3.8, D(100)))
    lm = lm_at((2.5, -3.8, D(130)))                      # 30 deg off: wrong cone / wrong position, don't trust it
    assert lm.cone_heading(0.0, CONE, fwd, left, D(2), D(20)) == ('gated', 0.0)
    assert abs(lm.ekf.pose[2] - D(130)) < 1e-9
    lm.go_lost(0.0, 'test')
    assert lm.cone_heading(0.0, CONE, fwd, left, D(2), D(20))[0] == 'lost'


def test_sighting_is_carried_forward_by_the_motion_since_the_image():
    true_then = (2.5, -3.8, D(100))
    fwd, left = sighting(true_then)
    lm = lm_at(true_then, yaw_sd=8.0, t=0.0)
    now = compose(true_then, (0.3, 0.0, D(15)))          # drove 0.3 m and turned 15 deg since the image
    lm.ekf.s[0], lm.ekf.s[1], lm.ekf.s[2] = now
    lm.hist.add(0.4, now)
    res, dyaw = lm.cone_heading(0.0, CONE, fwd, left, D(2), D(20))
    assert res == 'accepted' and abs(dyaw) < D(0.2)      # consistent: nothing to correct


# ---------------------------------------------------------------- the node
def test_node_one_cone_fix_corrects_heading_then_position():
    from test_ekf_wiring import M, bare_lm, drive
    from sar_mission.landmark_fusion import fix_to_json
    n = bare_lm('drive')
    n.cone_heading, n.cone_bearing_std, n.cone_heading_max_gap = True, D(2), D(20)
    n.cone_map = {'cone_x': (3.0, 1.0)}
    n.map_occupied = None
    M.update_pose_from_tf(n)
    drive(n, 1.0)
    e = n.fusion.ekf
    e.P[:3, :3] = np.diag([0.05 ** 2, 0.05 ** 2, D(8) ** 2])
    truth = e.pose
    e.s[2] += D(6)                                       # the EKF's heading drifted 6 deg
    n.lm.hist.add(e.t, e.pose)
    fwd, left = sighting(truth, (3.0, 1.0))
    wrong = e.pose                                       # zone_fix built the candidate with the drifted heading
    c, s = math.cos(wrong[2]), math.sin(wrong[2])
    cand = (3.0 - (c * fwd - s * left), 1.0 - (s * fwd + c * left), wrong[2])
    M.on_landmark_fix(n, NS(data=fix_to_json(Fix(e.t, 'cone', [cand]), 'cone_x')))
    assert abs(e.pose[2] - truth[2]) < D(2)              # heading back
    assert math.dist(e.pose[:2], truth[:2]) < 0.05       # and the position not dragged off by the wrong heading
    assert any('cone_x heading: accepted' in m for _, m in n.log.lines)


# ---------------------------------------------------------------- 10 Dec replay
def test_replay_161212_cone_headings_agree_with_the_ekf_and_reject_amcls_mirror():
    f = SESSIONS / '20261210_161226' / 'session.jsonl'
    if not f.exists():
        pytest.skip('10 Dec session not on this machine')
    rows = [json.loads(s) for s in f.read_text().splitlines()]
    acc = gated = 0
    for r in rows:
        if r.get('type') != 'result' or r.get('kind') != 'cone':
            continue
        cone = DEFAULT_CONES[r['note']]
        px, py, pyaw = r['poses'][0]
        c, s = math.cos(pyaw), math.sin(pyaw)
        fwd, left = c * (cone[0] - px) + s * (cone[1] - py), -s * (cone[0] - px) + c * (cone[1] - py)
        b = r['before']
        lm = lm_at(tuple(b), pos_sd=max(0.05, r['std']), yaw_sd=5.0)
        res, _ = lm.cone_heading(0.0, cone, fwd, left, D(2), D(20))
        acc += res == 'accepted'
        gated += res == 'gated'
    assert acc >= 100 and gated <= 0.15 * (acc + gated), (acc, gated)
