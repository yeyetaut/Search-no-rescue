"""landmark_fusion: late fixes carried forward, gating, lost detection, multi-hypothesis recovery (8 Dec 2026)."""
import math

import numpy as np

from sar_mission.landmark_fusion import (Fix, LandmarkFusion, PoseHistory, amcl_reset_needed, compose,
                                         relative)
from sar_mission.pose_ekf import X, Y, YAW, PoseEKF


def tracking_ekf(pose=(0.0, 0.0, 0.0), pos_std=0.05, yaw_std=math.radians(2)):
    e = PoseEKF()
    e.init(pose, 0.0)
    e.P[X, X] = e.P[Y, Y] = pos_std ** 2
    e.P[YAW, YAW] = yaw_std ** 2
    return e


def drive(f: LandmarkFusion, t0: float, t1: float, vx: float = 0.3, dt: float = 0.1) -> float:
    t = t0
    while t < t1 - 1e-9:
        t += dt
        f.motion(lambda e: (e.predict(t), e.update_gyro(0.0, 3), e.update_odom(vx, 0.0, 0.0, t)))
        f.tick(t)
    return t


def test_relative_compose_roundtrip():
    a, b = (1.0, 2.0, 0.7), (-0.5, 3.0, -2.0)
    c = compose(a, relative(a, b))
    assert np.allclose(c, b)


def test_history_carries_a_late_fix_forward():
    h = PoseHistory()
    for i in range(21):
        h.add(i * 0.1, (0.3 * i * 0.1, 0.0, 0.0))                  # 0.3 m/s along x for 2 s
    # the image at t = 0.5 showed the car at (1.0, 1.0) heading +y; since then it moved 0.45 m forward
    now = h.carry((1.0, 1.0, math.pi / 2), 0.5)
    assert np.allclose(now, (1.0, 1.45, math.pi / 2), atol=1e-6)
    assert h.carry((0, 0, 0), -10.0) is None                      # older than the history


def test_close_fix_accepted_far_fix_gated():
    f = LandmarkFusion(tracking_ekf())
    t = drive(f, 0.0, 1.0)
    before = f.pose()
    assert f.fix(Fix(t, 'cones', [(before[0] + 0.08, before[1] - 0.05, before[2])]), t) == 'accepted'
    assert math.dist(f.pose()[:2], before[:2]) > 0.03
    p = f.pose()
    assert f.fix(Fix(t, 'skyline', [(p[0] + 1.5, p[1], p[2])]), t) == 'gated'
    assert f.pose() == p and not f.lost


def test_ambiguous_fix_takes_the_candidate_that_fits():
    f = LandmarkFusion(tracking_ekf((1.0, 1.0, 0.0)))
    t = drive(f, 0.0, 0.5, vx=0.0)
    r = f.fix(Fix(t, 'cones', [(-2.0, 3.0, 1.0), (1.05, 1.02, 0.01)]), t)
    assert r == 'accepted' and math.dist(f.pose()[:2], (1.0, 1.0)) < 0.06


def test_agreeing_rejections_mean_lost_then_recover_there():
    f = LandmarkFusion(tracking_ekf())         # the EKF thinks (0, 0); the car is really at (0, 1), both driving +x
    t, results = 0.0, []
    for _ in range(8):
        t = drive(f, t, t + 0.5)
        results.append(f.fix(Fix(t, 'cones', [(0.3 * t, 1.0, 0.0)]), t))
    assert results[:2] == ['gated', 'gated'] and f.stats['lost'] == 1
    assert f.stats['recovered'] == 1 and not f.lost
    assert math.dist(f.pose()[:2], (0.3 * t, 1.0)) < 0.1


def test_skyline_mismatch_run_means_lost_and_scores_pick_the_hypothesis():
    f = LandmarkFusion(tracking_ekf())
    t = drive(f, 0.0, 0.5, vx=0.0)
    truth = np.array([1.2, -0.4, 0.3])

    def scorer(P):                         # an image that matches only at the true pose (inlier fraction)
        d = np.hypot(P[:, 0] - truth[0], P[:, 1] - truth[1]) + np.abs(P[:, 2] - truth[2])
        return np.clip(0.5 - 0.6 * d, 0.02, 1.0)

    n = f.p.mismatch_n
    states = [f.skyline_mismatch(scorer, t + i) for i in range(n)]
    assert states[-2] != 'lost' and states[-1] == 'lost' and f.lost
    # two candidate poses from an ambiguous fix (one true, one 2 m away)
    f.fix(Fix(t + 3, 'cones', [tuple(truth), (truth[0] - 2.0, truth[1], truth[2])]), t + 3)
    f.skyline_mismatch(scorer, t + 4)
    assert f.lost                          # skyline scores alone don't confirm a hypothesis
    f.fix(Fix(t + 5, 'cones', [tuple(truth), (truth[0] - 2.0, truth[1], truth[2])]), t + 5)
    for i in range(4):
        if not f.lost:
            break
        f.skyline_mismatch(scorer, t + 6 + i)
    assert not f.lost and math.dist(f.pose()[:2], truth[:2]) < 0.05


def test_event_widens_the_spread_so_the_next_fix_is_taken():
    f = LandmarkFusion(tracking_ekf())
    t = drive(f, 0.0, 0.5, vx=0.0)
    p = f.pose()
    assert f.fix(Fix(t, 'cones', [(p[0] + 0.9, p[1], p[2])]), t) == 'gated'
    f.event('ZED tracking jump', t)
    assert f.fix(Fix(t, 'cones', [(p[0] + 0.9, p[1], p[2])]), t) == 'accepted'
    assert abs(f.pose()[0] - (p[0] + 0.9)) < 0.1


def test_amcl_reset_only_when_sure_and_far():
    f = LandmarkFusion(tracking_ekf((0.0, 0.0, 0.0), pos_std=0.05))
    assert amcl_reset_needed(f, (0.1, 0.0, 0.0)) is None                       # close: leave AMCL alone
    assert amcl_reset_needed(f, (1.0, 0.0, 0.0)) is not None                   # far and the EKF is sure
    assert amcl_reset_needed(f, (0.0, 0.0, 0.5)) is None                       # heading alone: not by default
    assert amcl_reset_needed(f, (0.0, 0.0, 0.5), max_yaw=math.radians(15)) is not None
    f.ekf.P[X, X] = 0.5 ** 2
    assert amcl_reset_needed(f, (1.0, 0.0, 0.0)) is None                       # the EKF is unsure itself


def test_amcl_disagreeing_never_makes_it_lost():
    f = LandmarkFusion(tracking_ekf())
    t = 0.0
    for _ in range(6):
        t = drive(f, t, t + 0.5)
        e = f.ekf.pose
        assert f.fix(Fix(t, 'amcl', [(e[0], e[1] + 1.5, e[2])]), t) == 'gated'   # (1 m is 4 sd of AMCL's 0.25: in the gate)
    assert not f.lost


def test_messages_roundtrip():
    from sar_mission.depth_scan import FloorPlane
    from sar_mission.landmark_fusion import (fix_from_json, fix_to_json, obs_from_json, obs_to_json, state_to_json)
    from sar_mission.skyline import SkylineObs
    fx, note = fix_from_json(fix_to_json(Fix(12.5, 'cones', [(1.0, 2.0, 0.5), (-1.0, 0.0, 3.0)], 0.1), 'cone_l'))
    assert fx.kind == 'cones' and fx.poses[1] == (-1.0, 0.0, 3.0) and fx.pos_std == 0.1 and note == 'cone_l'
    obs = SkylineObs(np.array([10.0, 20.0]), np.array([0.3, 0.2]), np.array([True, False]), np.array([150.0, np.nan]))
    t, o2, K, fl = obs_from_json(obs_to_json(3.0, obs, [1, 0, 2, 0, 1, 3, 0, 0, 1], FloorPlane.level(0.15)))
    assert t == 3.0 and o2.up.tolist() == [True, False] and np.isnan(o2.row[1]) and fl.height == 0.15
    import json
    d = json.loads(state_to_json(LandmarkFusion(tracking_ekf()), 1.0))
    assert d['state'] == 'ok' and d['hyps'] == []


def test_pose_fusion_feeds_followers():
    from sar_mission.pose_ekf import PoseFusion
    pf = PoseFusion()
    other = tracking_ekf((5.0, 5.0, 0.0))
    pf.followers = lambda: [other]
    pf.on_odom(0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    for i in range(1, 11):
        pf.on_odom(i * 0.1, (0.03 * i, 0.0, 0.0), None)
    assert other.pose[0] > 5.0 and abs(other.pose[0] - 5.0 - pf.ekf.pose[0]) < 0.05


def test_a_run_of_agreeing_amcl_fixes_breaks_an_ekf_lockout():
    """9 Dec goto3 / goto6: the EKF ran away and gated every AMCL fix for minutes. Agreeing AMCL fixes in a row over
    >= 3 s now pull it back (widen + take the fix); scattered ones don't."""
    f = LandmarkFusion(tracking_ekf())
    t, res = 0.0, []
    for _ in range(8):
        t = drive(f, t, t + 1.0)
        e = f.ekf.pose
        res.append(f.fix(Fix(t, 'amcl', [(e[0], e[1] + 1.5, e[2])]), t))
        if res[-1] == 'forced':
            break
    assert res[-1] == 'forced' and res[:-1] == ['gated'] * (len(res) - 1) and len(res) == 5
    assert abs(f.ekf.pose[1] - 1.5) < 0.3 and not f.lost
    g = LandmarkFusion(tracking_ekf())
    t = 0.0
    for i in range(10):
        t = drive(g, t, t + 1.0)
        e = g.ekf.pose
        assert g.fix(Fix(t, 'amcl', [(e[0], e[1] + (1.5 if i % 2 else -1.5), e[2])]), t) != 'forced'


def _lost_fusion():
    from sar_mission.landmark_fusion import LandmarkFusion
    from sar_mission.pose_ekf import PoseEKF
    e = PoseEKF()
    e.init((0.0, 0.0, 0.0), 0.0)
    fu = LandmarkFusion(e)
    fu.tick(0.0)
    fu._go_lost(0.0, 'test')
    return fu


def test_amcl_agreeing_with_itself_does_not_recover():
    """10 Dec run_120323: two AMCL fixes 0.3 s apart, car standing still, 'recovered' a wrong pose in 1.4 s."""
    from sar_mission.landmark_fusion import Fix
    fu = _lost_fusion()
    for k in range(6):                             # 1.5 s of AMCL at (3, 0), the car still
        t = 0.3 * k
        fu.tick(t)
        fu.fix(Fix(t, 'amcl', [(3.0, 0.0, 0.0)]), t)
    assert fu.lost


def test_amcl_sliding_while_still_does_not_recover():
    from sar_mission.landmark_fusion import Fix
    fu = _lost_fusion()
    for k in range(25):                            # 7.5 s, AMCL slides 1.5 m, the car still
        t = 0.3 * k
        fu.tick(t)
        fu.fix(Fix(t, 'amcl', [(3.0 + 0.06 * k, 0.0, 0.0)]), t)
    assert fu.lost


def test_amcl_steady_for_a_while_recovers():
    from sar_mission.landmark_fusion import Fix
    fu = _lost_fusion()
    t = 0.0
    while fu.lost and t < 10.0:
        fu.tick(t)
        fu.fix(Fix(t, 'amcl', [(3.0, 0.0, 0.0)]), t)
        t += 0.3
    assert not fu.lost and 5.0 <= t < 7.0          # after indep_time, not at the second fix
