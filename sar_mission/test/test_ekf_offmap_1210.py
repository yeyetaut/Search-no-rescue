"""10 Dec tour_r14yellow_161212: while the car reversed against the back wall, ZED odometry carried the landmark EKF
5-6 m through it to (-6, -7) in ~10 s and it stayed there (state 'unsure') for the last 400 s of the run. The car can't
be inside a wall or off the court, so an EKF pose there for ekf_offmap_time s now makes the landmarks LOST (drive mode:
stop and look around), and that impossible pose is not kept as a hypothesis."""
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from test_ekf_wiring import M, Log                       # noqa: F401 - stubs ROS on the laptop
from sar_mission.landmark_fusion import LandmarkFusion
from sar_mission.mission_node import occupied_lookup
from sar_mission.pose_ekf import PoseEKF

MAPS = Path(__file__).resolve().parents[3] / 'maps'
SESSION = MAPS / 'loc_sessions' / '20261210_161226' / 'session.jsonl'


def box_map(x, y):
    """A 6.38 x 9.72 court (centred) with one 1 x 1 m box at (1, 1)."""
    return abs(x) >= 3.19 or abs(y) >= 4.86 or (0.5 <= x <= 1.5 and 0.5 <= y <= 1.5)


def fusion_at(pose):
    e = PoseEKF()
    e.init(pose, 0.0)
    e.P[:3, :3] = np.diag([0.05 ** 2, 0.05 ** 2, math.radians(2) ** 2])
    return LandmarkFusion(e)


def guard_node(lm, occ=box_map, arena=True, hold=0.5, depth=0.20, state='SEARCH'):
    n = M.__new__(M)
    log = Log()
    n.get_logger = lambda: log
    n.lm, n.map_occupied, n.map_is_arena = lm, occ, arena
    n.court_w, n.court_l = 6.38, 9.72
    n.ekf_offmap_time, n.ekf_offmap_depth, n.ekf_offmap_since = hold, depth, None
    n.state, n.pose_ekf = state, 'drive'
    return n, log


def test_on_the_floor_never_fires():
    lm = fusion_at((0.0, 0.0, 0.0))
    n, _ = guard_node(lm)
    for k in range(50):
        n.check_ekf_on_floor(k * 0.1)
    assert not lm.lost


def test_touching_a_face_is_not_inside():
    lm = fusion_at((0.6, 1.0, 0.0))            # 10 cm into the box: map error / bumper on it, not through it
    n, _ = guard_node(lm)
    for k in range(20):
        n.check_ekf_on_floor(k * 0.1)
    assert not lm.lost


def test_inside_a_box_for_hold_goes_lost_and_drops_the_pose():
    lm = fusion_at((1.0, 1.0, 0.0))
    n, log = guard_node(lm)
    n.check_ekf_on_floor(10.0)
    n.check_ekf_on_floor(10.3)
    assert not lm.lost                           # not yet: a brief excursion (a fix about to pull it back) is fine
    n.check_ekf_on_floor(10.5)
    assert lm.lost and lm.hyps == []             # the impossible pose is not a hypothesis
    assert 'inside a wall / box or off the court' in lm.lost_why
    assert any(k == 'warn' and 'stopping to look around' in m for k, m in log.lines)


def test_brief_excursion_resets_the_timer():
    lm = fusion_at((1.0, 1.0, 0.0))
    n, _ = guard_node(lm)
    n.check_ekf_on_floor(0.0)
    n.check_ekf_on_floor(0.4)
    lm.ekf.s[0], lm.ekf.s[1] = 0.0, 0.0          # a fix pulled it back onto the floor
    n.check_ekf_on_floor(0.45)
    lm.ekf.s[0], lm.ekf.s[1] = 1.0, 1.0
    n.check_ekf_on_floor(0.5)
    n.check_ekf_on_floor(0.9)
    assert not lm.lost
    n.check_ekf_on_floor(1.0)
    assert lm.lost


def test_off_the_court_counts_only_on_an_arena_map():
    lm = fusion_at((-6.0, -7.0, 0.0))            # where the 10 Dec EKF ended up
    free = lambda x, y: False                    # noqa: E731 - the map itself is free / unknown out there
    n, _ = guard_node(lm, occ=free, arena=True)
    n.check_ekf_on_floor(0.0)
    n.check_ekf_on_floor(0.6)
    assert lm.lost
    lm = fusion_at((-6.0, -7.0, 0.0))
    n, _ = guard_node(lm, occ=free, arena=False)  # unknown frame: can't tell where the court is
    n.check_ekf_on_floor(0.0)
    n.check_ekf_on_floor(0.6)
    assert not lm.lost


def test_off_when_disabled_waiting_or_already_lost():
    for kw in (dict(hold=0.0), dict(state='WAIT'), dict(occ=None)):
        lm = fusion_at((1.0, 1.0, 0.0))
        n, _ = guard_node(lm, **kw)
        n.check_ekf_on_floor(0.0)
        n.check_ekf_on_floor(1.0)
        assert not lm.lost, kw
    lm = fusion_at((1.0, 1.0, 0.0))
    lm.go_lost(0.0, 'already')
    hyps = list(lm.hyps)
    n, _ = guard_node(lm)
    n.check_ekf_on_floor(0.0)
    n.check_ekf_on_floor(1.0)
    assert lm.lost_why == 'already' and lm.hyps == hyps


def test_a_fix_after_the_guard_spawns_a_hypothesis_and_recovers():
    """Lost with no hypotheses must still work: the next fixes start new ones and the filter recovers."""
    from sar_mission.landmark_fusion import Fix
    lm = fusion_at((1.0, 1.0, 0.0))
    lm.go_lost(0.0, 'test', keep_ekf=False)
    t, res = 0.0, ''
    for _ in range(10):
        t += 1.0
        lm.tick(t)
        res = lm.fix(Fix(t, 'cone', [(0.0, -2.0, 0.0)], 0.1, math.radians(5)), t)
        if res == 'recovered':
            break
    assert res == 'recovered' and not lm.lost
    assert math.dist(lm.pose()[:2], (0.0, -2.0)) < 0.05


def court_map():
    """occupied(x, y) on the run's AMCL map (maps/court_ply.pgm), as the mission node builds it."""
    pgm = MAPS / 'court_ply.pgm'
    if not pgm.exists():
        pytest.skip('maps/court_ply.pgm not on this machine')
    raw = pgm.read_bytes()
    parts, i = [], 0
    while len(parts) < 4:                        # P5 header: magic, width, height, maxval
        while raw[i:i + 1].isspace():
            i += 1
        j = i
        while not raw[j:j + 1].isspace():
            j += 1
        parts.append(raw[i:j])
        i = j
    w, h = int(parts[1]), int(parts[2])
    img = np.frombuffer(raw[i + 1:i + 1 + w * h], np.uint8).reshape(h, w)
    occ = (255 - img.astype(float)) / 255.0
    data = np.where(occ > 0.65, 100, np.where(occ < 0.196, 0, -1))[::-1]   # trinary, row 0 = bottom
    info = NS(width=w, height=h, resolution=0.025, origin=NS(position=NS(x=-3.69, y=-5.36)))
    return occupied_lookup(NS(info=info, data=data.ravel().tolist()))


def test_replay_10dec_r14yellow_fires_when_the_ekf_leaves_the_court():
    if not SESSION.exists():
        pytest.skip('10 Dec session log not on this machine')
    rows = [json.loads(s) for s in SESSION.read_text().splitlines() if '"type": "state"' in s]
    rows = [r for r in rows if r.get('type') == 'state']
    t0 = rows[0]['t']
    lm = NS(lost=False, ekf=NS(pose=(0.0, 0.0, 0.0), t=0.0), go_lost=None)
    fired = []

    def go_lost(t, why, keep_ekf=True):
        fired.append(t - t0)
        lm.lost = True
    lm.go_lost = go_lost
    n, _ = guard_node(lm, occ=court_map())
    for r in rows:
        lm.ekf.pose, lm.ekf.t = tuple(r['pose']), r['t']
        n.check_ekf_on_floor(r['t'])
        if fired:
            break
    assert fired, 'the guard never fired'
    # the EKF crossed the back wall line at 187.9 s and was 5-6 m out by 193 s. Nothing before that: not the stops and
    # box passes at 0-165 s, nor the 10 cm box touch at 133 s (sd 0.38, a fix pulled it out at 139 s)
    assert 188.0 < fired[0] < 191.0, fired
