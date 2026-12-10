"""10 Dec tour runs: waypoint headings (turn to face each vantage point's heading), forward escape when blocked with no
room behind (run 2, after C1: 2 waypoints skipped in 7 s), and waypoints moved out of a learned standee's A* disc
(run 3: R1 0.41 m from the INJURED standee -> 'No path to waypoint 8')."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from test_ekf_wiring import M, Log                       # noqa: F401 - stubs ROS on the laptop
from sar_mission.arena import ArenaFrame, wrap_angle
from sar_mission.avoidance import AvoidParams, arc_pose
from sar_mission.planner import GridPlanner

pytest.importorskip('cv2')

ANG = np.linspace(-0.7, 0.7, 71).astype(np.float32)


def driving_node(ranges=None, room=1.0):
    n = M.__new__(M)
    log = Log()
    n.get_logger = lambda: log
    n.log = log
    n.state = 'SEARCH'
    n.arena = ArenaFrame((0.0, 0.0), 0.0)
    n.pose, n.zed_pose = (0.0, 0.0, 0.0), None
    r = np.full(ANG.shape, np.inf, np.float32) if ranges is None else ranges
    n.scan = (r, ANG, 0.0)
    n.hit_points, n.virtual_walls = [], False
    n.avoid = AvoidParams(half_width=0.2, max_steer=0.3, speed=0.5, turn_radius=1.5)
    n.turn_radius, n.reverse_steer_frac, n.reverse_turn_radius = 1.5, 0.6, 2.5   # 2.5 = the old turn_radius/frac
    n.wp_heading_tol, n.wp_heading_timeout, n.wp_dwell = math.radians(15), 60.0, 0.0
    n.pause_until = n.last_pause = 0.0
    n.align_fwd_dist = n.align_rev_dist = 0.35
    n.forward_escape, n.forward_escape_dist, n.forward_arc_margin, n.max_forward_escapes = True, 0.35, 0.2, 2
    n.forward_escapes, n.forward_seg, n.aligning, n.reversing = 0, None, None, None
    n.shuffles, n.max_shuffles, n.shuffle_dist, n.shuffle_min_room = 0, 8, 0.2, 0.1
    n.last_stuck_skip, n.stuck_skip_min_move, n.wedged_skip_interval = None, 0.3, 20.0
    n.reverse_startup, n.reverse_speed, n.reverse_coast, n.reverse_max_step = 3.0, 0.3, 0.0, 0.25
    n.reloc_settle, n.reloc_hold_until = 0.0, 0.0           # 10 Dec settle hold off unless a test sets it
    n.allow_reverse = True
    n.reverse_room = lambda wheel, d, clearance=None: min(d, room)
    n.wp_start, n.progress_ref, n.wp_index = 0.0, None, 0
    n.steer_filter, n.heading_pid = NS(reset=lambda: None), NS(soft_reset=lambda: None)
    n.sent, n.advanced = [], []
    n.send = lambda v, s: n.sent.append((v, s))
    n.next_waypoint = lambda skipped='': n.advanced.append(skipped)
    return n


def simulate(n, ticks=600, dt=0.1):
    """Move the pose along the last command (forward radius turn_radius, reverse turn_radius / frac) and tick."""
    for k in range(ticks):
        if n.advanced:
            return k
        M.align_step(n, k * dt)
        v, s = n.sent[-1]
        if v and s:
            side = 1 if s > 0 else -1
            rad = n.turn_radius if v > 0 else n.reverse_turn_radius
            n.pose = arc_pose(*n.pose, rad, side, math.copysign(0.3 * dt, v))
    return None


@pytest.mark.parametrize('target_deg', [90.0, -100.0, 170.0])
def test_turns_to_the_waypoint_heading_near_the_spot(target_deg):
    n = driving_node()
    M.start_align(n, 0.0, math.radians(target_deg))
    k = simulate(n)
    assert k is not None and n.advanced == ['']                       # done, not 'skipped'
    assert abs(wrap_angle(math.radians(target_deg) - n.pose[2])) <= math.radians(15) + 0.05
    assert math.hypot(n.pose[0], n.pose[1]) < 1.6                     # a K-turn, not a 1.5 m orbit away
    if abs(target_deg) > 60:
        assert any(v < 0 for v, _ in n.sent) and any(v > 0 for v, _ in n.sent)   # both arcs used


def test_already_facing_goes_on_at_once():
    n = driving_node()
    M.start_align(n, 0.0, math.radians(10))
    M.align_step(n, 0.1)
    assert n.advanced == [''] and all(v == 0 for v, _ in n.sent)


def test_dwells_still_facing_the_heading_then_goes_on_without_a_second_pause():
    n = driving_node()
    n.wp_dwell = 1.5
    M.start_align(n, 0.0, math.radians(5))
    M.align_step(n, 0.1)                                   # facing already: dwell starts
    assert n.advanced == [] and any('dwell at waypoint 0' in m for _, m in n.log.lines)
    for k in range(2, 16):                                 # 0.2 .. 1.5 s: standing still
        M.align_step(n, k * 0.1)
        assert n.sent[-1] == (0.0, 0.0) and n.advanced == []
    M.align_step(n, 1.7)
    assert n.advanced == [''] and n.aligning is None and n.pause_until == pytest.approx(1.7)


def test_no_room_either_way_gives_up_on_the_heading():
    n = driving_node(ranges=np.full(ANG.shape, 0.15, np.float32), room=0.0)
    M.start_align(n, 0.0, math.radians(120))
    M.align_step(n, 0.1)
    assert n.advanced == [''] and any('no room to turn' in m for _, m in n.log.lines)


def test_exit_while_turning_drops_the_turn_without_skipping_a_waypoint():
    n = driving_node()
    M.start_align(n, 0.0, math.radians(120))
    n.state = 'EXIT'
    M.align_step(n, 0.1)
    assert n.aligning is None and n.advanced == []


def pinned_ranges():
    """Run 2 frame 1796877967: a cone close at the front-right, something 0.7 m straight ahead ('blocked' = no heading
    free for escape_dist 0.8 m), the left forward arc free for ~0.6 m."""
    r = np.full(ANG.shape, np.inf, np.float32)
    r[ANG < -0.6] = 0.35
    r[np.abs(ANG) < 0.05] = 0.7
    return r


def test_stuck_with_no_room_behind_escapes_forward_to_the_open_side_then_skips():
    n = driving_node(ranges=pinned_ranges(), room=0.0)
    n.odom_xy = lambda: tuple(n.pose[:2])
    n.stuck_time, n.stuck_reverse_dist, n.blind_reverse_dist = 5.0, 0.5, 0.35
    n.blocked_reverses, n.max_blocked_reverses, n.blind_reverses, n.max_blind_reverses = 0, 4, 0, 2
    n.state, n.route, n.lm, n.court_w, n.court_l = 'SEARCH', [(5.0, 0.0)], None, 6.38, 9.72
    r, a = n.scan[0], n.scan[1]
    n.progress_ref = (0.0, 0.0, 0.0)
    assert M.check_stuck(n, 6.0, 0.0, 0.0, 0.0, r, a)
    assert n.forward_seg is not None and n.forward_seg['side'] == 1 and n.advanced == []
    assert n.sent[-1][0] > 0 and n.sent[-1][1] > 0                    # forward, full lock left
    n.forward_seg = None
    n.progress_ref = (6.0, 0.0, 0.0)
    assert M.check_stuck(n, 12.0, 0.0, 0.0, 0.0, r, a) and n.forward_escapes == 2
    n.forward_seg = None
    n.progress_ref = (12.0, 0.0, 0.0)
    assert M.check_stuck(n, 18.0, 0.0, 0.0, 0.0, r, a)
    assert n.advanced == ['stuck']                                    # escapes used up: skipped as before


def test_forward_arc_stops_on_distance_and_when_the_arc_closes():
    n = driving_node()
    n.odom_xy = lambda: tuple(n.pose[:2])
    assert M.start_forward_arc(n, 0.0, n.scan[0], ANG, 1, 0.35, 'test')
    for k in range(1, 40):
        n.pose = arc_pose(*n.pose, 1.5, 1, 0.05)
        M.continue_forward(n, k * 0.1)
        if n.forward_seg is None:
            break
    assert n.forward_seg is None and n.sent[-1] == (0.0, 0.0)
    assert any('Forward arc done: moved' in m for _, m in n.log.lines)
    n = driving_node()
    n.odom_xy = lambda: tuple(n.pose[:2])
    assert M.start_forward_arc(n, 0.0, n.scan[0], ANG, 1, 0.35, 'test')
    n.scan = (np.full(ANG.shape, 0.1, np.float32), ANG, 0.0)          # someone steps in front
    M.continue_forward(n, 0.1)
    assert n.forward_seg is None and any('arc blocked' in m for _, m in n.log.lines)


# ---- A3: waypoint inside a learned standee's A* disc
def court_planner(standees=(), res=0.05, inflation=0.4, block_r=0.2):
    w, h = int(round(6.38 / res)) + 2, int(round(9.72 / res)) + 2
    grid = np.zeros((h, w), np.int8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 100           # the court walls
    pl = GridPlanner(grid.ravel().tolist(), w, h, res, (-3.19 - res, -4.86 - res), inflation, 0.1)
    rad = block_r + inflation
    for sx, sy in standees:                                             # as prepare_planner does
        ys, xs = np.mgrid[0:pl.h, 0:pl.w]
        cx, cy = pl.origin[0] + (xs + 0.5) * pl.res, pl.origin[1] + (ys + 0.5) * pl.res
        pl.blocked |= np.hypot(cx - sx, cy - sy) <= rad
    return pl


def relocating_node(pl, route, headings, pose=(0.0, 0.0, 0.0)):
    n = M.__new__(M)
    log = Log()
    n.get_logger = lambda: log
    n.log = log
    n.planner, n.wp_relocate_max, n.state = pl, 1.0, 'SEARCH'
    n.route, n.wp_index, n.wp_headings = list(route), 0, dict(headings)
    n.arena, n.pose, n.plan = ArenaFrame((0.0, 0.0), 0.0), pose, ('old',)
    n.replanned = []
    n.replan = lambda: n.replanned.append(1)
    n.plan_busy = False
    n.aligning, n.wp_radius = None, 0.5
    return n


def test_waypoint_in_a_standee_disc_moves_to_a_reachable_free_cell_and_keeps_its_heading():
    r1, other = (2.29, 4.19), (-1.29, 4.28)
    pl = court_planner(standees=[(2.0, 3.9)])
    assert not pl.is_free_point(r1)
    n = relocating_node(pl, [r1, other], {r1: math.radians(-100), other: math.radians(-90)}, pose=(1.0, 0.0, 0.0))
    M.relocate_route_waypoints(n)
    new = n.route[0]
    assert new != r1 and pl.is_free_point(new) and math.dist(new, r1) <= 1.0
    assert n.wp_headings[new] == pytest.approx(math.radians(-100)) and r1 not in n.wp_headings
    assert n.route[1] == other                                          # free waypoints untouched
    assert pl.plan((1.0, 0.0), new) is not None                          # A* gets there now
    assert n.plan is None and n.replanned                               # the current goal changed: re-plan
    assert any('moved' in m and 'heading kept' in m for _, m in n.log.lines)


def test_free_waypoints_and_other_states_are_left_alone():
    pl = court_planner()
    n = relocating_node(pl, [(0.0, 1.0), (1.0, 1.0)], {})
    M.relocate_route_waypoints(n)
    assert n.route == [(0.0, 1.0), (1.0, 1.0)] and n.plan == ('old',)
    pl = court_planner(standees=[(0.0, 1.0)])
    n = relocating_node(pl, [(0.0, 1.0)], {})
    n.state = 'EXIT'                                                    # exit zone centres are never moved
    M.relocate_route_waypoints(n)
    assert n.route == [(0.0, 1.0)]


def test_reached_waypoint_is_not_moved_while_turning_or_dwelling_on_it():
    # 10 Dec run 6: C1 moved 0.10 m mid-turn -> 'No path to waypoint 5' from 0.1 m away
    r1, other = (2.29, 4.19), (-1.29, 4.28)
    pl = court_planner(standees=[(2.0, 3.9)])
    n = relocating_node(pl, [r1, other], {r1: 0.0, other: 0.0}, pose=(2.29, 4.1, 0.0))
    M.relocate_route_waypoints(n)
    assert n.route[0] == r1 and n.plan == ('old',)                      # reached: left alone
    n = relocating_node(pl, [r1, other], {r1: 0.0, other: 0.0}, pose=(1.0, 0.0, 0.0))
    n.aligning = dict(target=0.0)
    M.relocate_route_waypoints(n)
    assert n.route[0] == r1                                             # turning to its heading: left alone


def test_shuffle_reverses_with_less_bumper_clearance():
    """10 Dec smooth_yellow_140034: nose on a standee, bumper 0.28 m from a box. rear_clearance 0.25 allowed no
    reverse at all; the shuffle's own clearance (0.12) lets it back up 0.1-0.2 m."""
    import math as _m
    from test_map_holes import court_with_hollow_box, grid_msg
    from sar_mission import mission_node as mn
    clear = mn.clearance_lookup(grid_msg(court_with_hollow_box()))   # box face at y 1.7
    n = M.__new__(M)
    n.map_clearance, n.rear_clearance, n.planner = clear, 0.25, None
    n.court_w, n.court_l = 10.0, 10.0
    n.arena = NS(odom_to_arena=lambda x, y: (0.0, 0.0, 0.0))
    n.turn_radius, n.reverse_steer_frac, n.car_rear_offset, n.reverse_turn_radius = 1.5, 0.6, 0.45, 2.5
    n.pose = (2.0, 1.42 - 0.45 + 0.0, -_m.pi / 2)        # facing -y, bumper at y 1.42: 0.28 m from the box
    assert M.reverse_room(n, 1, 0.2) == 0.0               # normal clearance: not even 0.1 m
    assert M.reverse_room(n, 1, 0.2, 0.12) >= 0.1         # shuffle clearance: some room


def test_relocalising_gives_the_waypoint_manoeuvres_back():
    """route_yellow_135558: all 3 three-point turns at waypoint 1 were spent while AMCL was 1.7 m off; after the
    correction (goal behind the car) none were left. A pose jump now resets them and drops the plan."""
    n = driving_node()
    n.reloc_dist, n.reloc_yaw, n.reloc_ref, n.wp_index = 0.6, math.radians(35), None, 1
    n.pose = (2.04, -0.91, math.radians(129))
    n.check_relocalised()
    n.reverse_turns_used, n.blocked_reverses, n.shuffles, n.plan = 3, 2, 4, ['old path']
    n.blind_reverses = n.forward_escapes = 1
    n.blocked_since = n.progress_ref = 1.0
    n.pose = (2.06, -0.90, math.radians(131))          # normal driving: nothing reset
    n.check_relocalised()
    assert n.reverse_turns_used == 3 and n.plan == ['old path']
    n.pose = (0.11, -2.17, math.radians(-113))         # the AMCL correction
    n.check_relocalised()
    assert (n.reverse_turns_used, n.blocked_reverses, n.shuffles, n.blind_reverses, n.forward_escapes) == (0,) * 5
    assert n.plan is None and n.progress_ref is None and n.blocked_since is None
    assert any('relocalised' in m for _, m in n.log.lines)
    n.reverse_turns_used = 2
    n.pose = (0.11, -2.17, math.radians(-60))          # a 53 deg yaw-only jump counts too
    n.check_relocalised()
    assert n.reverse_turns_used == 0


def test_a_pose_jump_holds_the_car_still_and_drops_the_manoeuvre_in_progress():
    """tour_150912: four 0.6-0.7 m AMCL jumps next to three standees, each mid-manoeuvre (a reverse planned on the old
    pose backs into what is really there). Now: stand still relocalise_settle_s, drop the reverse / arc / turn."""
    import time as _t
    n = driving_node()
    n.reloc_dist, n.reloc_yaw, n.reloc_ref, n.wp_index, n.reloc_settle = 0.6, math.radians(35), None, 3, 1.0
    n.pose = (1.9, -1.3, 0.0)
    n.check_relocalised()
    n.reversing, n.forward_seg, n.aligning = {'d': 0.4}, {'d': 0.3}, {'yaw': 0.0}
    n.pose = (1.2, -1.0, 0.3)                            # 0.76 m jump
    n.check_relocalised()
    assert n.reversing is None and n.forward_seg is None and n.aligning is None
    assert n.reloc_hold_until > _t.monotonic() + 0.5
    n.scan_max_age, n.path_mode, n.wp_start, n.progress_ref = 1.0, False, 0.0, 1.0
    n.scan = (n.scan[0], n.scan[1], _t.monotonic())
    sent = []
    n.send = lambda v, w: sent.append((v, w))
    n.follow_route()
    assert sent == [(0.0, 0.0)] and n.progress_ref is None and n.wp_start == 0.1
    n.reloc_settle, n.reversing = 0.0, {'d': 0.4}          # off: the old behaviour
    n.pose = (1.9, -1.3, 0.0)
    n.check_relocalised()
    assert n.reversing == {'d': 0.4}
