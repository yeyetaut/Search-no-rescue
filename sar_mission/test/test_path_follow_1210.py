"""10 Dec: following a planned path (smooth tours, turning-radius aware) forwards and in reverse. The node is driven
against a kinematic car with the radii measured that day (forward 1.4 m at full lock, reverse 1.3 m at 0.6 lock)."""
import math

import numpy as np
import pytest

from test_ekf_wiring import M, Log                       # noqa: F401 - stubs ROS on the laptop
from sar_mission.arena import ArenaFrame
from sar_mission.avoidance import AvoidParams
from sar_mission.path_follow import (edge_dirs, load_path, pursuit_curvature, segments, steer_fraction)

ANG = np.linspace(-0.7, 0.7, 71).astype(np.float32)
R_FWD, R_REV, FRAC, MAX_STEER = 1.4, 1.3, 0.6, 0.3


def arc(x, y, h, length, curv, step=0.15):
    """Points along an arc (curv 1/m, + = left) driven forwards from (x, y, heading h)."""
    out, s = [], 0.0
    while s < length - 1e-9:
        ds = min(step, length - s)
        if abs(curv) < 1e-9:
            x, y = x + ds * math.cos(h), y + ds * math.sin(h)
        else:
            nh = h + curv * ds
            x += (math.sin(nh) - math.sin(h)) / curv
            y -= (math.cos(nh) - math.cos(h)) / curv
            h = nh
        s += ds
        out.append((x, y, h))
    return out


def reverse_arc(x, y, h, length, curv, step=0.15):
    """Backing up: the car keeps heading h(+turn) while moving backwards; curv = curvature of the motion."""
    pts = arc(x, y, h + math.pi, length, curv, step)
    return [(px, py, ph - math.pi) for px, py, ph in pts]


def flat(points, stops):
    f = []
    for k, (x, y, h) in enumerate(points):
        f += [x, y, math.degrees(h), 1 if k in stops else 0]
    return f


def three_leg_path():
    """Forward 1.5 m, forward left arc (R 2), stop A at its end; reverse right-curving 1.2 m to stop B (cusp);
    forward again 1.5 m to stop C."""
    p = [(0.0, 0.0, 0.0)]
    p += arc(*p[-1], 1.5, 0.0)
    p += arc(*p[-1], 1.2, 0.5)
    a = len(p) - 1
    p += reverse_arc(*p[-1], 1.2, -0.4)
    b = len(p) - 1
    p += arc(*p[-1], 1.5, 0.3)
    c = len(p) - 1
    return p, (a, b, c)


def test_load_path_merges_duplicates_and_keeps_the_stop_flag():
    pts = load_path([0, 0, 0, 0, 1, 0, 0, 0, 1.005, 0, 0, 1, 2, 0, 0, 0])
    assert len(pts) == 3 and pts[1][3] == 1
    assert load_path([0, 0, 0]) == [] and load_path([0.0]) == []


def test_directions_come_from_the_geometry_not_the_labels():
    p, (a, b, c) = three_leg_path()
    d = edge_dirs([(x, y, h, 0) for x, y, h in p])
    assert all(v == 1 for v in d[:a]) and all(v == -1 for v in d[a:b]) and all(v == 1 for v in d[b:])
    segs = segments([(x, y, h, 0) for x, y, h in p])
    assert [(s0, s1, dd) for s0, s1, dd in segs] == [(0, a, 1), (a, b, -1), (b, len(p) - 1, 1)]


def test_pursuit_signs_forward_and_reverse():
    # forwards, target ahead-left -> turn left, wheels left
    k = pursuit_curvature((0, 0), 0.0, 1, (1.0, 0.3))
    assert k > 0 and steer_fraction(k, 1, R_FWD, R_REV, FRAC) > 0
    # backing up (car faces +x), target behind and to +y: looking backwards +y is on the right -> the motion turns
    # right (k < 0) -> wheels LEFT (backing with the wheels left swings the rear towards +y)
    k = pursuit_curvature((0, 0), 0.0, -1, (-1.0, 0.3))
    assert k < 0 and steer_fraction(k, -1, R_FWD, R_REV, FRAC) > 0


def sim_node(points, stops, start=(0.0, 0.0, 0.0)):
    n = M.__new__(M)
    log = Log()
    n.get_logger = lambda: log
    n.log = log
    n.state = 'SEARCH'
    n.arena = ArenaFrame((0.0, 0.0), 0.0)
    n.pose = start
    n.scan = (np.full(ANG.shape, np.inf, np.float32), ANG, 0.0)
    n.avoid = AvoidParams(half_width=0.2, max_steer=MAX_STEER, speed=0.5, turn_radius=R_FWD)
    n.turn_radius, n.reverse_turn_radius, n.reverse_steer_frac = R_FWD, R_REV, FRAC
    n.path_pts = load_path(flat(points, stops))
    n.path_segs = segments(n.path_pts)
    n.path_stop_idx = [i for i, p in enumerate(n.path_pts) if p[3] > 0]
    n.route = [(n.path_pts[i][0], n.path_pts[i][1]) for i in n.path_stop_idx]
    n.path_mode, n.wp_index = True, 0
    n.path_lookahead, n.path_lookahead_rev, n.path_max_offset, n.path_start_offset = 0.45, 0.35, 0.6, 1.0
    n.path_stop_tol, n.path_stop_range, n.path_blocked_time, n.path_stuck_time = 0.25, 0.35, 1.5, 5.0
    n.path_speed, n.path_cusp_pause, n.path_trim = 0.5, 0.5, 0.0
    n.path_i, n.path_seg, n.path_st, n.path_resume = 0, 0, {}, False
    n.path_odom_key, n.path_odom, n.path_log_t = None, [], 0.0
    n.wp_dwell, n.wp_timeout, n.wp_start, n.reverse_startup, n.reverse_speed = 0.5, 90.0, 0.0, 1.0, 0.3
    n.speed_est, n.still_speed, n.path_min_speed = 0.0, 0.05, 0.12
    n.reached = []
    n.fallbacks = []

    n.clock = 0.0

    def next_waypoint(skipped=''):
        n.reached.append((n.wp_index, tuple(n.pose)))
        n.wp_index += 1
        n.wp_start = n.clock                     # as reset_goal_state does on the car
    n.next_waypoint = next_waypoint
    n.reset_goal_state = lambda: setattr(n, 'wp_start', n.clock)
    n.replan = lambda: None
    real_fallback = M.path_fallback

    def fallback(why):
        n.fallbacks.append(why)
        real_fallback(n, why)
    n.path_fallback = fallback
    n.sent = []
    n.send = lambda v, s: n.sent.append((v, s))
    return n


def drive(n, seconds=90.0, dt=0.1, speed=0.35):
    """Kinematic car: forward curvature = steer_frac / R_FWD; reverse motion curvature = -steer_frac/(R_REV*FRAC)."""
    t = n.clock
    end = t + seconds
    while t < end and n.wp_index < len(n.route) and n.path_mode:
        n.clock = t
        M.follow_path(n, t)
        v, s = n.sent[-1]
        f = s / MAX_STEER
        x, y, h = n.pose
        if v > 0:
            k, mh = f / R_FWD, h
        elif v < 0:
            k, mh = -f / (R_REV * FRAC), h + math.pi
        else:
            k, mh = 0.0, h
        sp = speed if v != 0 else 0.0
        x, y = x + sp * dt * math.cos(mh), y + sp * dt * math.sin(mh)
        n.pose = (x, y, h + k * sp * dt)
        n.speed_est = sp
        t += dt
    n.clock = t
    return t


def test_follows_a_path_with_a_reversing_leg_and_reaches_every_stop():
    p, stops = three_leg_path()
    n = sim_node(p, stops)
    t = drive(n)
    assert n.fallbacks == []
    assert [i for i, _ in n.reached] == [0, 1, 2], n.log.lines[-10:]
    for (_, pose), s in zip(n.reached, stops):
        assert math.dist(pose[:2], p[s][:2]) < 0.3
    assert any(v < 0 for v, _ in n.sent) and t < 60
    assert any('cusp' in m for _, m in n.log.lines)


def test_starting_half_a_metre_off_still_joins_the_path():
    p, stops = three_leg_path()
    n = sim_node(p, stops, start=(-0.3, 0.4, 0.2))
    drive(n)
    assert n.fallbacks == [] and len(n.reached) == 3


def test_blocked_ahead_falls_back_to_astar_for_that_leg():
    p, stops = three_leg_path()
    n = sim_node(p, stops)
    n.scan = (np.full(ANG.shape, 0.25, np.float32), ANG, 0.0)
    drive(n, seconds=5.0)
    assert n.fallbacks and 'blocked' in n.fallbacks[0]
    assert not n.path_mode and n.path_resume and n.wp_index == 0


def test_off_the_path_falls_back():
    p, stops = three_leg_path()
    n = sim_node(p, stops, start=(0.0, 1.5, 0.0))
    drive(n, seconds=1.0)
    assert n.fallbacks and 'off the path' in n.fallbacks[0]


def test_resume_after_an_astar_leg_continues_from_that_stop():
    p, stops = three_leg_path()
    n = sim_node(p, stops)
    n.path_mode, n.path_resume, n.wp_index = False, True, 0
    n.reverse_turns_used = n.blocked_reverses = n.blind_reverses = n.forward_escapes = n.shuffles = 0
    n.forward_seg = n.aligning = n.blocked_since = n.progress_ref = n.plan = None
    n.look_pause, n.wp_skipped = 0, ()
    n.maybe_replan_live_coverage = lambda: None
    n.relocate_route_waypoints = lambda: None
    del n.next_waypoint                          # the real one
    del n.reset_goal_state
    M.next_waypoint(n)
    assert n.path_mode and n.wp_index == 1 and n.path_i == n.path_stop_idx[0]
    assert n.path_segs[n.path_seg][2] == -1      # the stop is the cusp: the segment leaving it reverses


def test_a_long_leg_with_cusps_gets_more_time_than_waypoint_timeout():
    p, stops = three_leg_path()
    n = sim_node(p, stops)
    n.wp_timeout = 10.0
    assert n.path_leg_timeout(1) > 10.0 + 1.2 / 0.12                     # 1.2 m reverse leg after a cusp
    assert n.path_leg_timeout(0) == pytest.approx(10.0 + 2.7 / 0.12, rel=0.05)
