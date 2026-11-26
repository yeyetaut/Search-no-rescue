"""Unit tests for the ROS-free modules. Run from the package folder: python3 -m pytest test"""

import math

import numpy as np
import pytest

from sar_mission.arena import ArenaFrame, DEFAULT_ZONE_CENTERS, exit_route, search_route
from sar_mission.avoidance import AvoidParams, choose_command
from sar_mission.depth_scan import depth_to_scan
from sar_mission.targets import HOSTAGE, INJURED, SAFE, THREAT, TargetRegistry


# ---------------------------------------------------------------- arena
def test_arena_frame_round_trip_and_start_heading():
    f = ArenaFrame.from_start_zone(DEFAULT_ZONE_CENTERS['green'])       # (-8.5, -8.5), faces centre
    assert math.isclose(f.syaw, math.radians(45))
    ax, ay, ayaw = f.odom_to_arena(math.sqrt(2), 0.0, 0.0)              # drive 1.41 m forward
    assert (round(ax, 6), round(ay, 6)) == (-7.5, -7.5)
    ox, oy = f.arena_to_odom(ax, ay)
    assert math.isclose(ox, math.sqrt(2)) and abs(oy) < 1e-9


def test_search_route_starts_at_nearest_corner_and_covers_lanes():
    route = search_route(DEFAULT_ZONE_CENTERS['yellow'])                 # bottom-right
    assert route[0] == (6.5, -6.5) and route[4] == (6.5, -6.5)          # closed loop
    lane_xs = [p[0] for p in route[5:]]
    assert lane_xs == [2.5, 2.5, 0.0, 0.0, -2.5, -2.5]                  # nearest lane first
    assert route[5][1] == -4.0                                         # starts on its own side


def test_exit_route_goes_via_corridor_corner():
    assert exit_route((0, 0), (8.5, 8.5)) == [(6.5, 6.5), (8.5, 8.5)]
    assert exit_route((8.0, 8.0), (8.5, 8.5)) == [(8.5, 8.5)]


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
