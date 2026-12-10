"""Unit tests for the ROS-free modules. Run from the package folder: python3 -m pytest test"""

import math

import numpy as np
import pytest

from sar_mission.arena import (ArenaFrame, DEFAULT_ZONE_CENTERS, exit_route, in_court, in_target_area,
                               search_route, to_local)
from sar_mission.avoidance import AvoidParams, choose_command
from sar_mission.depth_scan import depth_to_scan
from sar_mission.targets import HOSTAGE, INJURED, SAFE, THREAT, TargetRegistry


# ---------------------------------------------------------------- arena
def test_v2_zone_centres_are_in_the_corners_of_a_7x10_court():
    assert DEFAULT_ZONE_CENTERS == {'red': (-2.75, 4.25), 'blue': (2.75, 4.25),
                                    'green': (-2.75, -4.25), 'yellow': (2.75, -4.25)}


def test_arena_frame_round_trip_and_start_heading():
    f = ArenaFrame.from_start_zone(DEFAULT_ZONE_CENTERS['green'])       # (-2.75, -4.25), faces centre
    assert math.isclose(f.syaw, math.atan2(4.25, 2.75))
    ax, ay, ayaw = f.odom_to_arena(1.0, 0.0, 0.0)                       # drive 1 m forward
    assert ax == pytest.approx(-2.75 + math.cos(f.syaw)) and ay == pytest.approx(-4.25 + math.sin(f.syaw))
    ox, oy = f.arena_to_odom(ax, ay)
    assert ox == pytest.approx(1.0) and abs(oy) < 1e-9


def test_arena_frame_anchored_on_a_map_pose():
    """Pre-built map recorded elsewhere: the car's map pose at the start is (3, 1, 90 deg)."""
    f = ArenaFrame.from_start_zone((-2.75, -4.25), math.radians(90), odom_pose=(3.0, 1.0, math.radians(90)))
    assert f.odom_to_arena(3.0, 1.0)[:2] == pytest.approx((-2.75, -4.25))
    ax, ay, ayaw = f.odom_to_arena(3.0, 2.0, math.radians(90))          # 1 m ahead of the car in the map
    assert (ax, ay) == pytest.approx((-2.75, -3.25)) and ayaw == pytest.approx(math.radians(90))
    assert f.arena_to_odom(ax, ay) == pytest.approx((3.0, 2.0))


def test_target_area_keeps_targets_off_zones_and_inside_the_court():
    assert in_target_area(0.0, 0.0)
    assert not in_target_area(-2.75, -4.25)                             # in the green zone
    assert not in_target_area(-1.5, -3.0, zone_clearance=1.0)           # 0.5 m from the zone corner
    assert in_target_area(0.0, -4.5, zone_clearance=1.0)                # mid end wall: 1.5 m from zones
    assert not in_target_area(3.6, 0.0) and not in_court(0.0, 5.2)      # outside the walls
    xs = np.array([0.0, -2.75])
    assert list(in_target_area(xs, np.array([0.0, -4.25]))) == [True, False]   # works on arrays


def test_search_route_starts_at_nearest_corner_and_covers_lanes():
    route = search_route(DEFAULT_ZONE_CENTERS['yellow'])                 # bottom-right
    assert route[0] == (2.0, -3.5) and route[4] == (2.0, -3.5)          # closed loop, inside the court
    lane_xs = [p[0] for p in route[5:]]
    assert lane_xs == [1.75, 1.75, 0.0, 0.0, -1.75, -1.75]              # nearest lane first
    assert route[5][1] == -3.0                                         # starts on its own side
    assert all(in_court(x, y, margin=0.5) for x, y in route)


def test_exit_route_goes_via_loop_corner():
    assert exit_route((0, 0), (2.75, 4.25)) == [(2.0, 3.5), (2.75, 4.25)]
    assert exit_route((2.6, 4.0), (2.75, 4.25)) == [(2.75, 4.25)]


def test_to_local_and_answer_frame():
    start = (3.0, 1.0, math.radians(90))                                # car's map pose when it first moved
    assert to_local(start, 3.0, 3.0) == pytest.approx((2.0, 0.0))       # 2 m straight ahead
    assert to_local(start, 2.0, 1.0) == pytest.approx((0.0, 1.0))       # 1 m to its left
    world = ArenaFrame((0.75, 0.75), math.radians(90))                  # judges: start (0.75, 0.75), facing +y
    assert world.odom_to_arena(2.0, 0.0)[:2] == pytest.approx((0.75, 2.75))


# ---------------------------------------------------------------- depth -> scan
def test_depth_scan_ignores_floor_and_finds_wall():
    h, w, fx, cx, cy, cam_h = 120, 160, 100.0, 80.0, 60.0, 0.25
    rows = np.arange(h)[:, None].repeat(w, 1).astype(np.float32)
    with np.errstate(divide='ignore'):
        floor = np.where(rows > cy, cam_h * fx / (rows - cy), np.inf)   # depth of floor pixels
    depth = floor.astype(np.float32)
    ranges, angles = depth_to_scan(depth, fx, fx, cx, cy, cam_h, row_step=1, col_step=4)
    assert np.all(np.isinf(ranges)), 'floor alone must not be an obstacle'

    depth[:, 70:90] = np.minimum(depth[:, 70:90], 2.0)                  # wall 2 m ahead, centre
    ranges, angles = depth_to_scan(depth, fx, fx, cx, cy, cam_h, row_step=1, col_step=4)
    centre = np.argmin(np.abs(angles))
    assert ranges[centre] == pytest.approx(2.0, abs=0.05)
    assert np.isinf(ranges[0]) and np.isinf(ranges[-1])


# ---------------------------------------------------------------- avoidance
def _scan_with_obstacle(dist, angle_deg, width_deg=10):
    angles = np.radians(np.arange(-45, 46, 1.0))
    ranges = np.full(angles.shape, np.inf)
    mask = np.abs(np.degrees(angles) - angle_deg) <= width_deg / 2
    ranges[mask] = dist
    return ranges, angles


def test_avoid_goes_straight_when_clear():
    v, steer, mode, _ = choose_command(0.0, *_scan_with_obstacle(np.inf, 0))
    assert (v, steer, mode) == (0.3, 0.0, 'clear')


def test_avoid_steers_around_obstacle_ahead():
    v, steer, mode, heading = choose_command(0.0, *_scan_with_obstacle(0.9, 0, width_deg=16))
    assert mode == 'avoid' and v > 0 and steer != 0.0 and abs(heading) > math.radians(10)


def test_avoid_stops_when_boxed_in():
    angles = np.radians(np.arange(-45, 46, 1.0))
    v, steer, mode, _ = choose_command(0.0, np.full(angles.shape, 0.3), angles)
    assert (v, mode) == (0.0, 'blocked')


def test_steering_limited_and_sign_follows_goal():
    _, steer, _, _ = choose_command(math.radians(90), *_scan_with_obstacle(np.inf, 0))
    assert steer == pytest.approx(AvoidParams().max_steer)             # goal hard left -> full left
    _, steer, _, _ = choose_command(math.radians(-20), *_scan_with_obstacle(np.inf, 0))
    assert steer < 0


# ---------------------------------------------------------------- target registry
def test_registry_merges_same_class_but_not_different_classes():
    reg = TargetRegistry(merge_radius=0.6, min_obs=3)
    for i in range(3):
        reg.add(HOSTAGE, 0.9, 1.0 + 0.05 * i, 1.0, t=i, poster='Hostage 2')
        reg.add(THREAT, 0.8, 1.3, 1.0 + 0.05 * i, t=i, poster='Threat 4')    # 0.3 m away: separate
        reg.add(SAFE, 0.9, -3.0, 2.0, t=i)
    reg.add(INJURED, 0.8, 0.0, -2.0, t=5)                                 # seen once: not confirmed
    rep = reg.report()
    assert {r['class'] for r in rep} == {HOSTAGE, THREAT, SAFE}
    assert len(reg.targets) == 4
    assert next(r for r in rep if r['class'] == THREAT)['poster'] == 'Threat 4'


def test_registry_position_is_median_so_one_bad_depth_does_not_move_it():
    reg = TargetRegistry(merge_radius=0.6, min_obs=3)
    for x in (2.00, 2.05, 1.95, 2.02):
        reg.add(HOSTAGE, 0.9, x, 3.0, t=0, map_x=x, map_y=3.0)
    reg.add(HOSTAGE, 0.9, 2.55, 3.0, t=1, map_x=2.55, map_y=3.0)      # bad depth, still within merge radius
    (r,) = reg.report()
    assert r['x'] == pytest.approx(2.02, abs=0.01)       # a mean would be 2.11
    assert r['map_x'] == pytest.approx(2.02, abs=0.01)
    assert r['observations'] == 5


# ---------------------------------------------------------------- global planner
from sar_mission.planner import GridPlanner, lookahead_point  # noqa: E402


def _grid_with_wall():
    """10 x 10 m map at 0.05 m, origin (-5, -5); wall at x = 0 from y = -5 to y = 3 (gap at the top)."""
    res, n = 0.05, 200
    g = np.zeros((n, n), np.int16)
    col = int(5.0 / res)
    g[: int(8.0 / res), col - 2:col + 2] = 100
    return GridPlanner(g.ravel().tolist(), n, n, res, (-5.0, -5.0), inflation_radius=0.35, plan_resolution=0.1)


def test_planner_goes_around_wall():
    pl = _grid_with_wall()
    path = pl.plan((-3.0, -3.0), (3.0, -3.0))
    assert path is not None
    assert max(p[1] for p in path) > 3.0                       # had to go over the top of the wall
    assert all(pl.is_free_point(p) for p in path)
    assert math.dist(path[-1], (3.0, -3.0)) < 0.15


def test_planner_snaps_goal_out_of_obstacle_and_fails_when_enclosed():
    pl = _grid_with_wall()
    path = pl.plan((-3.0, 0.0), (0.0, 0.0))                  # goal on the wall
    assert path is not None and pl.is_free_point(path[-1])
    res, n = 0.05, 100
    g = np.zeros((n, n), np.int16)
    g[30:70, 30] = g[30:70, 70] = 100
    g[30, 30:71] = g[70, 30:71] = 100                         # closed box
    boxed = GridPlanner(g.ravel().tolist(), n, n, res, (0.0, 0.0), inflation_radius=0.1)
    assert boxed.plan((2.5, 2.5), (0.5, 0.5)) is None


def test_lookahead_point_skips_passed_points():
    path = [(float(i), 0.0) for i in range(6)]
    assert lookahead_point(path, (2.1, 0.2), 1.5) == (4.0, 0.0)
    assert lookahead_point(path, (4.9, 0.0), 1.5) == (5.0, 0.0)


def test_depth_scan_min_points_rejects_speckle():
    h, w, fx, cx, cy, cam_h = 120, 160, 100.0, 80.0, 60.0, 0.25
    depth = np.full((h, w), np.nan, np.float32)
    depth[55, 80] = 1.0                                                # single noisy pixel at camera height
    depth[40:70, 20:30] = 2.0                                          # real obstacle, many pixels
    r1, a = depth_to_scan(depth, fx, fx, cx, cy, cam_h, row_step=1, col_step=1, min_points=1)
    r3, _ = depth_to_scan(depth, fx, fx, cx, cy, cam_h, row_step=1, col_step=1, min_points=3)
    assert np.isfinite(r1[80]) and np.isinf(r3[80])                    # speckle removed
    assert np.isfinite(r3[25])                                         # real obstacle kept


def test_steering_filter_kills_zigzag():
    from sar_mission.avoidance import SteeringFilter
    f = SteeringFilter(alpha=0.4, deadband=0.04, hold_time=0.5)
    noisy = [0.03, -0.03, 0.02, -0.02, 0.03]                         # small errors around straight
    assert all(f(s, t * 0.1) == 0.0 for t, s in enumerate(noisy))
    f = SteeringFilter(alpha=1.0, deadband=0.04, hold_time=0.5)
    assert f(0.2, 0.0) == 0.2
    assert f(-0.2, 0.1) == 0.2                                        # flip too soon -> held
    assert f(-0.2, 0.7) == -0.2                                       # after hold time -> allowed


# ---------------------------------------------------------------- heading PID
from sar_mission.avoidance import HeadingPID  # noqa: E402
from sar_mission.tuning import heading_step_metrics, speed_step_metrics, straight_metrics  # noqa: E402


def test_heading_pid_p_only_matches_old_steer_gain():
    pid = HeadingPID(kp=0.5, max_out=0.2)
    for k, err in enumerate([0.0, 0.1, -0.3, 0.9, -2.0]):
        _, old, _, _ = choose_command(err, *_scan_with_obstacle(np.inf, 0))
        if abs(err) <= math.radians(AvoidParams().candidate_span_deg):
            assert pid(err, 0.1 * k) == pytest.approx(old)


def _simulate(pid, steer_offset=0.0, yaw0=0.0, target=0.0, v=0.5, wheelbase=0.5, dt=0.1, steps=300):
    """Kinematic bicycle at constant speed; the servo trim adds `steer_offset` to every command.
    angular.z -> steering angle as car_control does it at low speed: atan(wheelbase * wz / 0.1)."""
    yaw, errs = yaw0, []
    for k in range(steps):
        err = wrap = math.atan2(math.sin(target - yaw), math.cos(target - yaw))
        wz = pid(wrap, k * dt)
        delta = math.atan(wheelbase * wz / 0.1) * 0.5 + steer_offset   # real wheels turn less than commanded
        yaw += v / wheelbase * math.tan(delta) * dt
        errs.append(err)
    return errs


def test_heading_pid_integral_removes_steering_trim_drift():
    offset = math.radians(2.0)
    p_only = _simulate(HeadingPID(kp=0.3, max_out=0.2), steer_offset=offset)
    with_i = _simulate(HeadingPID(kp=0.3, ki=0.15, max_out=0.2), steer_offset=offset)
    assert abs(p_only[-1]) > math.radians(1.0)          # P alone leaves a steady heading error
    assert abs(with_i[-1]) < math.radians(0.2)          # the integral removes it


def test_heading_pid_derivative_reduces_overshoot():
    step = math.radians(40)
    no_d = _simulate(HeadingPID(kp=1.0, max_out=0.2), target=step, steps=150)
    with_d = _simulate(HeadingPID(kp=1.0, kd=0.3, max_out=0.2), target=step, steps=150)
    assert max(-e for e in with_d) < max(-e for e in no_d)


def test_heading_pid_anti_windup_and_limits():
    pid = HeadingPID(kp=0.5, ki=1.0, max_out=0.2, i_limit=10.0)
    for k in range(50):                                 # big error, output saturated the whole time
        assert pid(1.5, 0.1 * k) == pytest.approx(0.2)
    assert pid.integral == pytest.approx(0.0)           # integral did not wind up
    pid2 = HeadingPID(kp=0.0, ki=1.0, max_out=10.0, i_limit=0.3)
    for k in range(50):
        pid2(1.0, 0.1 * k)
    assert pid2.integral == pytest.approx(0.3)          # clamp


def test_heading_pid_no_derivative_kick_after_reset_or_gap():
    pid = HeadingPID(kp=0.0, kd=1.0, max_out=10.0)
    pid(0.0, 0.0)
    pid(0.0, 0.1)
    pid.reset()
    assert pid(1.0, 0.2) == 0.0                         # first sample after reset: no D
    pid(0.0, 0.3)
    assert pid(1.0, 5.0) == 0.0                         # long gap (> max_dt) resets too


def test_drive_test_metrics():
    step = math.radians(30)
    samples = [(0.1 * k, step * math.exp(-0.5 * k) * math.cos(0.8 * k)) for k in range(60)]
    m = heading_step_metrics(samples, step)
    assert m['overshoot_deg'] > 0 and m['settle_s'] is not None and m['steady_err_deg'] < 1.0
    s = straight_metrics([(0.0, 0.0, 0.0), (1.0, 0.01, 0.1), (2.0, 0.02, -0.2)])
    assert s['cross_max_m'] == pytest.approx(0.2) and s['cross_end_m'] == pytest.approx(-0.2)
    v = speed_step_metrics([(0.1 * k, min(0.55, 0.1 * k)) for k in range(50)], 0.5)
    assert v['rise_s'] == pytest.approx(0.5) and v['overshoot_pct'] == pytest.approx(10.0)


def test_registry_answers_most_seen_first_capped_and_in_world_frame():
    reg = TargetRegistry(merge_radius=0.6, min_obs=2)
    for i in range(14):                                             # 14 targets 1 m apart, i+2 sightings each
        for _ in range(i + 2):
            reg.add(SAFE if i % 2 else THREAT, 0.9, float(i), 0.0, 0.0, map_x=float(i), map_y=0.0)
    reg.add(HOSTAGE, 0.9, 50.0, 0.0, 0.0, map_x=50.0, map_y=0.0)      # seen once: not confirmed
    rows = reg.answers(lambda mx, my: (mx + 10.0, my - 1.0), max_n=12)
    assert len(rows) == 12                                          # only the first 12 entries count
    assert rows[0] == (23.0, -1.0, SAFE)                            # most-seen first (target 13: 15 sightings)
    assert all(r[2] != HOSTAGE for r in rows)


def test_heading_pid_i_zone_stops_turn_windup_and_keeps_trim():
    """30 deg step on a car that needs a steady right trim: the i_zone PID overshoots less and still
    removes the steady error; soft_reset keeps the learned trim."""
    step, offset = math.radians(30), -0.06
    plain = _simulate(HeadingPID(kp=0.5, ki=0.3, max_out=0.2, i_limit=0.3), steer_offset=offset, target=step, steps=200)
    zoned_pid = HeadingPID(kp=0.5, ki=0.3, max_out=0.2, i_limit=0.3, i_zone=0.15)
    zoned = _simulate(zoned_pid, steer_offset=offset, target=step, steps=200)
    assert -min(zoned) < -min(plain)                                   # less overshoot past the target
    assert abs(zoned[-1]) < math.radians(1.0)                          # trim learned: no steady error
    trim = zoned_pid.integral
    zoned_pid.soft_reset()
    assert zoned_pid.integral == trim and zoned_pid.prev_t is None
    old = HeadingPID(kp=0.5, ki=0.3)                                   # i_zone = inf: soft_reset = full reset
    old.integral = 0.1
    old.soft_reset()
    assert old.integral == 0.0


# ---------------------------------------------------------------- turning circle / 3-point turns
from sar_mission.avoidance import arc_pose, reverse_turn_done, reverse_turn_side, turn_center  # noqa: E402


def test_arc_pose_geometry():
    x, y, yaw = arc_pose(0, 0, 0, 1.5, +1, 1.5 * math.pi / 2)        # quarter circle left
    assert (x, y) == pytest.approx((1.5, 1.5)) and yaw == pytest.approx(math.pi / 2)
    assert turn_center(0, 0, 0, 1.5, -1) == pytest.approx((0, -1.5))
    back = arc_pose(*arc_pose(0, 0, 0.3, 1.5, -1, -0.8), 1.5, -1, 0.8)  # reverse then forward = same pose
    assert back == pytest.approx((0, 0, 0.3), abs=1e-9)


def test_reverse_turn_side():
    R = 1.5
    assert reverse_turn_side(0, 0, 0, 0.0, 1.5, R) == 1       # 90 deg left, at the circle centre
    assert reverse_turn_side(0, 0, 0, 0.0, -1.0, R) == -1
    assert reverse_turn_side(0, 0, 0, 3.0, 0.5, R) == 0       # ahead: a forward turn is fine
    assert reverse_turn_side(0, 0, 0, -5.0, 0.0, R) == 0      # far behind: a forward U-turn reaches it
    assert reverse_turn_side(0, 0, 0, 0.0, 4.0, R) == 0       # left, but outside the circle


def _drive_to(goal, three_point, R=1.5, wp_radius=0.8, t_max=60.0, dt=0.1):
    """Kinematic car: full-lock circle R, 0.5 m/s forward, 0.3 m/s reverse. Returns time to reach or None."""
    x, y, yaw, t, rev = 0.0, 0.0, 0.0, 0.0, None
    while t < t_max:
        if math.dist((x, y), goal) < wp_radius:
            return t
        if rev is None and three_point:
            side = reverse_turn_side(x, y, yaw, *goal, R)
            if side:
                rev = (side, x, y)
        if rev is not None:
            x, y, yaw = arc_pose(x, y, yaw, R, -rev[0], -0.3 * dt)
            if reverse_turn_done(x, y, yaw, *goal, R, rev[0]) or math.dist((x, y), rev[1:]) > 1.2:
                rev = None
        else:
            b = math.atan2(math.sin(math.atan2(goal[1] - y, goal[0] - x) - yaw),
                           math.cos(math.atan2(goal[1] - y, goal[0] - x) - yaw))
            steer = max(-1.0, min(1.0, b / 0.3))                     # fraction of full lock
            if abs(steer) < 1e-6:
                x, y = x + 0.5 * dt * math.cos(yaw), y + 0.5 * dt * math.sin(yaw)
            else:
                x, y, yaw = arc_pose(x, y, yaw, R / abs(steer), 1 if steer > 0 else -1, 0.5 * dt)
        t += dt
    return None


def test_three_point_turn_stops_orbiting_a_close_waypoint():
    # 3 Dec on the car: waypoint 1.5 m to the side, turning radius ~1.5 m -> it looped the whole circle
    assert _drive_to((0.0, 1.5), three_point=False) is None
    t = _drive_to((0.0, 1.5), three_point=True)
    assert t is not None and t < 15.0
    assert _drive_to((-0.5, -1.2), three_point=True) is not None     # behind-right too
    assert _drive_to((4.0, 0.5), three_point=True) == _drive_to((4.0, 0.5), three_point=False)  # no reverse


# ---------------------------------------------------------------- virtual walls + blocked reversing (3 Dec)
def test_court_wall_ranges_from_the_centre():
    from sar_mission.arena import court_wall_ranges
    # at the centre of a 7 x 10 court facing +y (along the court): ahead 5 m, left/right 3.5 m, behind 5 m
    r = court_wall_ranges(0.0, 0.0, math.pi / 2, [0.0, math.pi / 2, -math.pi / 2, math.pi], 7.0, 10.0)
    assert np.allclose(r, [5.0, 3.5, 3.5, 5.0], atol=1e-5)
    # diagonal beam hits the nearer wall; inset pulls the walls in
    r = court_wall_ranges(3.0, 0.0, 0.0, [0.0], 7.0, 10.0, inset=0.2)
    assert math.isclose(float(r[0]), 0.3, abs_tol=1e-5)


def test_virtual_wall_blocks_when_depth_sees_nothing():
    """A plain wall 0.4 m ahead gives the ZED no depth (+inf); the virtual wall still stops the car."""
    from sar_mission.arena import court_wall_ranges
    angles = np.radians(np.linspace(-45, 45, 91)).astype(np.float32)
    depth = np.full(angles.shape, np.inf, dtype=np.float32)
    walls = court_wall_ranges(0.0, 4.6, math.pi / 2, angles, 7.0, 10.0)      # 0.4 m from the front wall
    v, _, mode, _ = choose_command(0.0, np.minimum(depth, walls), angles, AvoidParams())
    assert mode == 'blocked' and v == 0.0
    v, _, mode, _ = choose_command(0.0, depth, angles, AvoidParams())        # depth alone: drives on
    assert mode == 'clear' and v > 0


def test_blocked_turn_side_prefers_goal_then_open_side():
    from sar_mission.avoidance import blocked_turn_side
    angles = np.radians(np.linspace(-45, 45, 91)).astype(np.float32)
    ranges = np.where(angles < 0, 3.0, 0.4).astype(np.float32)               # open on the right
    assert blocked_turn_side(math.radians(60), ranges, angles) == 1           # goal clearly left: swing left
    assert blocked_turn_side(math.radians(-60), ranges, angles) == -1
    assert blocked_turn_side(0.0, ranges, angles) == -1                       # goal ahead: open side (right)
    assert blocked_turn_side(0.0, ranges[::-1].copy(), angles) == 1


def test_short_clearance_near_the_waypoint_lets_the_car_into_a_corner_zone():
    """Zone centre 0.75 m from two walls: with clear_dist cut to (distance to goal + stop_dist) the car
    keeps heading into the zone instead of swerving away."""
    import dataclasses
    from sar_mission.arena import court_wall_ranges
    angles = np.radians(np.linspace(-45, 45, 91)).astype(np.float32)
    x, y, yaw, gx, gy = 2.75, 3.85, math.pi / 2, 2.75, 4.25                   # 0.4 m short of the zone centre
    walls = court_wall_ranges(x, y, yaw, angles, 7.0, 10.0)
    full = AvoidParams()
    _, _, mode, _ = choose_command(0.0, walls, angles, full)
    assert mode != 'clear'                                                    # full clear_dist: swerves
    near = dataclasses.replace(full, clear_dist=math.dist((x, y), (gx, gy)) + full.stop_dist)
    _, _, mode, _ = choose_command(0.0, walls, angles, near)
    assert mode == 'clear'


def test_end_wall_inset_moves_only_the_end_walls():
    from sar_mission.arena import court_wall_ranges
    r = court_wall_ranges(0.0, 0.0, math.pi / 2, [0.0, math.pi / 2], 7.0, 10.0, end_inset=0.5)
    assert np.allclose(r, [4.5, 3.5], atol=1e-5)          # end wall 0.5 m closer, side wall unchanged


def test_live_route_keeps_two_metres_from_the_end_walls():
    from sar_mission.arena import search_route
    route = search_route((2.75, -4.25), (2.0, 3.0), (-1.75, 1.75), 2.5)
    assert max(abs(y) for _, y in route) <= 3.0 + 1e-9      # end walls at +-5 m
    xs = sorted({x for x, _ in route[5:]})
    assert xs == [-1.75, 1.75]                              # lanes 3.5 m apart: U-turn without reversing


# ---------------------------------------------------------------- glass wall helpers (WIP, not wired into the node yet)
def test_glass_wall_inset_and_route_margin():
    from sar_mission.arena import court_wall_ranges, keep_route_off_wall, wall_insets_for
    ins = wall_insets_for('-y', 0.5)
    r = court_wall_ranges(0.0, 0.0, -math.pi / 2, [0.0], 7.0, 10.0, wall_insets=ins)   # facing the -y wall
    assert math.isclose(float(r[0]), 4.5, abs_tol=1e-5)
    route = keep_route_off_wall([(2.0, -3.0), (-2.0, -3.0), (-2.0, 3.0)], '-y', 3.0, 7.0, 10.0)
    assert route == [(2.0, -2.0), (-2.0, -2.0), (-2.0, 3.0)]


def test_stall_detector_impact_and_no_start():
    from sar_mission.avoidance import StallDetector
    d = StallDetector()
    assert d.update(0.0, True, 0.3) is None                 # starting off (a reading this early doesn't count)
    assert d.update(0.6, True, 0.3) is None                 # moving
    assert d.update(1.0, True, 0.0) is None                 # just stopped
    assert d.update(1.7, True, 0.0) == 'impact'             # stopped 0.7 s while commanded forward
    d.reset()
    assert d.update(0.0, True, 0.0) is None
    assert d.update(2.6, True, 0.0) == 'no start'
    assert d.update(3.0, False, 0.0) is None                # pause/reverse resets


def test_obstacle_ranges_hits_remembered_point():
    from sar_mission.avoidance import obstacle_ranges
    r = obstacle_ranges(0.0, 0.0, 0.0, [0.0, math.pi / 2], [(1.0, 0.0)], 0.3)
    assert math.isclose(float(r[0]), 0.7, abs_tol=1e-5) and math.isinf(float(r[1]))


# ---------------------------------------------------------------- 5 Dec: room along the arc the car drives
def _wall_ahead(dist, fov_deg=50):
    angles = np.radians(np.arange(-fov_deg, fov_deg + 1, 1.0))
    return dist / np.cos(angles), angles


def test_arcs_match_straight_corridors_at_radius_zero():
    from sar_mission.avoidance import heading_clearance, path_clearance
    rng = np.random.default_rng(3)
    a = np.radians(np.arange(-45, 46, 1.0))
    for _ in range(50):
        r = rng.uniform(0.3, 4, a.shape)
        r[rng.random(a.shape) < 0.6] = np.inf
        hs = np.radians(np.arange(-50, 51, 5.0))
        pc = path_clearance(r, a, hs, 0.3, 0.0, max_len=6.0, step=0.02)
        hc = np.array([heading_clearance(r, a, h, 0.3) for h in hs])
        hc[hc > 6] = np.inf
        assert np.allclose(np.nan_to_num(pc, posinf=99), np.nan_to_num(hc, posinf=99), atol=1e-6)


def test_box_ahead_can_not_be_dodged_inside_the_turning_circle():
    from sar_mission.avoidance import path_clearance
    ranges, angles = _scan_with_obstacle(0.9, 0, width_deg=16)
    hs = np.radians([-40, 40])
    # a straight corridor 40 deg off misses the box, but the 1.5 m arc there is only 0.26 m to the side at 0.9 m
    assert np.isinf(path_clearance(ranges, angles, hs, 0.3, 0.0)).all()
    assert (path_clearance(ranges, angles, hs, 0.3, 1.5) < 0.9).all()


def test_wall_close_ahead_reverses_instead_of_creeping_on():
    ranges, angles = _wall_ahead(0.6)
    old = AvoidParams()
    v, _, mode, _ = choose_command(math.radians(30), ranges, angles, old)
    assert mode == 'avoid' and v > 0                                   # 4 Dec: drove on into the wall
    new = AvoidParams(turn_radius=1.5, escape_dist=0.8)
    v, _, mode, _ = choose_command(math.radians(30), ranges, angles, new)
    assert (v, mode) == (0.0, 'blocked')


def test_arcs_still_drive_normally_in_the_open_and_along_a_side_wall():
    new = AvoidParams(turn_radius=1.5, escape_dist=0.8)
    v, steer, mode, _ = choose_command(0.0, *_scan_with_obstacle(np.inf, 0), new)
    assert (v, steer, mode) == (0.3, 0.0, 'clear')
    angles = np.radians(np.arange(-50, 51, 1.0))
    side = np.where(angles > 0, 1.0 / np.maximum(np.sin(angles), 1e-3), np.inf)     # wall 1 m to the left
    v, _, mode, _ = choose_command(0.0, side, angles, new)
    assert mode == 'clear' and v > 0
    ranges, angles = _wall_ahead(2.0)
    v, _, mode, _ = choose_command(0.0, ranges, angles, new)           # far wall: keep going for now
    assert v > 0


def test_obstacle_on_one_side_steers_the_other_way_along_a_clear_arc():
    new = AvoidParams(turn_radius=1.5, escape_dist=0.8)
    ranges, angles = _scan_with_obstacle(1.2, 15, width_deg=30)        # box ahead-left
    v, steer, mode, heading = choose_command(math.radians(10), ranges, angles, new)
    assert v > 0 and heading < 0


def test_jolt_meter_sees_a_crash_but_not_a_stall_or_vibration():
    from sar_mission.avoidance import JoltMeter
    rng = np.random.default_rng(1)
    hz, g = 400, np.array([0.0, 9.81, 0.0])

    def run(decel):            # 2 s driving with vibration, then the car stops with `decel(t)` m/s^2
        m = JoltMeter()
        for i in range(int(3 * hz)):
            t = i / hz
            a = g + rng.normal(0, 0.8, 3) + np.array([0.0, 0.0, -decel(t - 2.0)])
            m.add(t, *a)
        return m.peak(3.0, 1.5)

    crash = run(lambda t: 6.0 if 0 <= t < 0.05 else 0.0)        # 0.3 m/s -> 0 in 0.05 s
    stall = run(lambda t: 0.6 if 0 <= t < 0.5 else 0.0)         # 0.3 m/s -> 0 in 0.5 s
    assert crash > 2.5 > stall
    assert JoltMeter().peak(0.0, 1.0) is None


def test_blind_reverse_only_when_the_pose_is_untrusted():
    """10 Dec runs 1-2: with a wrong pose the map put a wall behind the car and it never backed out."""
    from sar_mission.avoidance import blind_reverse_allowed
    assert blind_reverse_allowed(0.0, pose_trusted=False, used=0, max_used=2)
    assert not blind_reverse_allowed(0.0, pose_trusted=True, used=0, max_used=2)    # trust the map's wall
    assert not blind_reverse_allowed(0.0, pose_trusted=False, used=2, max_used=2)   # limit per waypoint
    assert not blind_reverse_allowed(0.5, pose_trusted=False, used=0, max_used=2)   # room: a normal reverse
