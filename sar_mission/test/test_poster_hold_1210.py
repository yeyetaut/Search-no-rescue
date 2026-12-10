"""10 Dec: while AMCL's and the EKF's headings disagree, poster sightings are HELD (relative to the car, with the ZED
odometry pose then) and placed once the headings agree again, re-anchored by the odometry since. Too old (time or
distance driven) -> dropped, as the gate did before."""
import math
import threading
import time
from types import SimpleNamespace as NS

import numpy as np

from test_ekf_wiring import M, Log                       # noqa: F401 - stubs ROS on the laptop
from sar_mission.landmark_fusion import compose, relative

D = math.radians


class Reg:
    def __init__(self):
        self.added = []

    def add(self, label, conf, x, y, t, poster='', map_x=None, map_y=None, seen_from=None, map_seen_from=None):
        self.added.append(dict(label=label, x=map_x, y=map_y, seen=map_seen_from, poster=poster))
        return NS(id=len(self.added), n_obs=1)


def hold_node(hold_s=20.0, hold_dist=2.0):
    n = M.__new__(M)
    log = Log()
    n.get_logger = lambda: log
    n.log = log
    n.poster_yaw_gate, n.poster_yaw_hold = D(20), 1.0
    n.loc_yaw_gap, n.loc_yaw_bad_until, n.posters_yaw_gated = (0.0, -1e9), -1e9, 0
    n.poster_hold_s, n.poster_hold_dist = hold_s, hold_dist
    n.held_posters, n.posters_held, n.posters_released, n.posters_hold_expired = [], 0, 0, 0
    n.fusion, n.lm, n.poster_pose, n.pose_ekf = object(), None, 'amcl', 'shadow'
    n.registry, n.registry_lock = Reg(), threading.Lock()
    n.arena = NS(odom_to_arena=lambda x, y: (x, y, 0.0))
    n.dist_travelled, n.t0 = 0.0, time.monotonic()
    return n


def shut(n):
    n.note_loc_yaw_gap(D(40), 0.0)


def agree(n):
    n.note_loc_yaw_gap(0.0, 0.0)
    n.loc_yaw_bad_until = -1e9                       # the 1 s hold is over


def test_held_sighting_lands_on_the_true_poster_after_the_frame_is_fixed():
    poster = (1.0, 3.0)
    E = (0.3, -0.2, D(25))                           # the placement frame is 25 deg (and a bit) wrong while held
    G = (5.0, -2.0, D(40))                           # the ZED odometry frame: anything
    car_then = (1.0, 1.0, D(90))
    car_now = compose(car_then, (1.0, 0.2, D(10)))   # drove 1 m and turned before the headings agreed
    n = hold_node()
    shut(n)
    n.pose, n.zed_pose = compose(E, car_then), compose(G, car_then)
    pos_wrong = compose(E, (poster[0], poster[1], 0.0))
    n.hold_poster('THREAT', 0.8, np.array([pos_wrong[0], pos_wrong[1], 0.5]), n.pose, 'THREAT')
    n.release_held_posters()
    assert not n.registry.added and len(n.held_posters) == 1          # still disagreeing: held
    n.pose, n.zed_pose, n.dist_travelled = car_now, compose(G, car_now), 1.0
    agree(n)
    n.release_held_posters()
    (a,) = n.registry.added
    assert math.dist((a['x'], a['y']), poster) < 1e-6
    assert math.dist(a['seen'], car_then[:2]) < 1e-6
    assert not n.held_posters and n.posters_released == 1
    assert any('placed now that AMCL and EKF headings agree' in m for _, m in n.log.lines)


def test_held_sightings_expire_by_time_and_by_distance():
    n = hold_node(hold_s=20.0, hold_dist=2.0)
    shut(n)
    n.pose, n.zed_pose = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    n.hold_poster('THREAT', 0.8, np.array([2.0, 0.0, 0.5]), n.pose, 'a')
    n.hold_poster('HOSTAGE', 0.8, np.array([2.0, 1.0, 0.5]), n.pose, 'b')
    n.held_posters[0]['t'] -= 21.0                   # too old
    n.dist_travelled = 0.5
    n.release_held_posters()
    assert [h['poster'] for h in n.held_posters] == ['b'] and n.posters_hold_expired == 1
    n.dist_travelled = 2.6                           # drove 2.1 m since 'b': odometry no longer trusted for it
    agree(n)
    n.release_held_posters()
    assert not n.registry.added and not n.held_posters and n.posters_hold_expired == 2


def test_not_released_while_lost():
    n = hold_node()
    shut(n)
    n.pose, n.zed_pose = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    n.hold_poster('THREAT', 0.8, np.array([2.0, 0.0, 0.5]), n.pose, 'a')
    n.lm = NS(lost=True, pose=lambda: (0.0, 0.0, 0.0))
    agree(n)
    n.release_held_posters()
    assert not n.registry.added and len(n.held_posters) == 1


def test_hold_is_capped():
    n = hold_node()
    n.pose, n.zed_pose = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    for k in range(65):
        n.hold_poster('THREAT', 0.8, np.array([2.0, 0.0, 0.5]), n.pose, str(k))
    assert len(n.held_posters) == 60 and n.held_posters[0]['poster'] == '5'


def _frame_node(hold_s):
    n = hold_node(hold_s=hold_s)
    n.depth, n.K = np.full((480, 640), 2.0, np.float32), (500.0, 500.0, 320.0, 240.0)
    n.pose, n.zed_pose, n.raw_pose = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # optical -> map, car facing +x
    n.lookup = lambda *a: (R, np.zeros(3))
    n.speed_est, n.still_speed, n.moving_conf_scale = 0.0, 0.05, 0.5
    n.min_poster_px, n.max_target_range = 40, 4.0
    n.exit_color, n.start_zone = 'blue', 'yellow'
    return n


def _match():
    q = np.array([[300.0, 200.0], [340.0, 200.0], [340.0, 280.0], [300.0, 280.0]])
    return NS(label='THREAT', name='THREAT', score=0.9, inliers=0, quad=q, center=(320.0, 240.0), height_px=80.0)


def test_gated_frame_holds_then_places_the_sighting_2m_ahead():
    n = _frame_node(20.0)
    shut(n)
    rows = [dict(note='', map=None, dist=None)]
    n._process_matches(NS(header=NS(frame_id='cam', stamp=None)), 640, [_match()], {}, [], rows)
    assert rows[0]['note'].startswith('held') and len(n.held_posters) == 1 and not n.registry.added
    agree(n)
    n.release_held_posters()
    (a,) = n.registry.added
    assert math.dist((a['x'], a['y']), (2.0, 0.0)) < 1e-6


def test_hold_off_skips_as_before():
    n = _frame_node(0.0)
    shut(n)
    rows = [dict(note='', map=None, dist=None)]
    n._process_matches(NS(header=NS(frame_id='cam', stamp=None)), 640, [_match()], {}, [], rows)
    assert 'heading' in rows[0]['note'] and not rows[0]['note'].startswith('held')
    assert n.posters_yaw_gated == 1 and not n.held_posters


def test_drive_mode_places_with_the_ekf_pose_not_the_tick_old_self_pose():
    n = hold_node()
    n.pose_ekf = 'drive'
    n.fusion = NS(ekf=NS(initialised=True, pose=(1.0, 2.0, D(30))))
    n.pose = (0.9, 2.0, D(28))                       # last tick's
    assert n.poster_place_pose() == (1.0, 2.0, D(30))
    n.lm = NS(lost=False, pose=lambda: (1.1, 2.1, D(31)))
    assert n.poster_place_pose() == (1.1, 2.1, D(31))
