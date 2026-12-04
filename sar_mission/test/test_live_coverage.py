"""Live-map coverage (4 Dec): plan on the known empty court, re-plan mid-run without redoing what was seen.
Run from the package folder: python3 -m pytest test"""

import math

import numpy as np

from sar_mission.arena import (ArenaFrame, away_from_wall, court_occupancy, in_court, in_target_area,
                               overlay_occupied, zone_centers)
from sar_mission.coverage import CoverageParams, clip_lanes, plan_coverage
from sar_mission.planner import GridPlanner

W, L = 7.0, 10.0
ZONES = zone_centers(W, L, 1.5)


def frame(odom_pose=(0.0, 0.0, 0.0)):
    zone = ZONES['yellow'] if 'yellow' in ZONES else next(iter(ZONES.values()))
    return ArenaFrame.from_start_zone(zone, None, odom_pose)


def court_planner(arena, extra=None):
    grid, w, h, origin = court_occupancy(arena, W, L, 0.05)
    if extra is not None:
        overlay_occupied(grid, origin, 0.05, *extra)
    return GridPlanner(grid.ravel().tolist(), w, h, 0.05, origin, 0.35, 0.1)


def areas(arena):
    def wrap(test):
        return lambda X, Y: test(*arena.odom_to_arena(X, Y)[:2])
    return (wrap(lambda ax, ay: in_target_area(ax, ay, W, L, 1.5, 0.8, 0.2)),
            wrap(lambda ax, ay: in_court(ax, ay, W, L, 0.4)))


def test_court_grid_is_free_inside_and_walled_outside_in_any_frame():
    for pose in [(0.0, 0.0, 0.0), (1.3, -0.7, 0.6)]:
        a = frame(pose)
        pl = court_planner(a)
        assert pl.is_free_point(a.arena_to_odom(0.0, 0.0))
        assert pl.is_free_point(a.arena_to_odom(2.5, -3.5))
        assert not pl.is_free_point(a.arena_to_odom(3.7, 0.0))        # beyond the side wall
        assert not pl.is_free_point(a.arena_to_odom(0.0, 5.2))        # beyond the end wall


def test_live_map_obstacles_are_overlaid():
    a = frame()
    box = a.arena_to_odom(0.0, 1.0)
    res, n = 0.05, 400
    origin = (box[0] - 10.0, box[1] - 10.0)
    live = np.full((n, n), -1, np.int16)                                # mostly unknown
    r, c = int((box[1] - origin[1]) / res), int((box[0] - origin[0]) / res)
    live[r - 6:r + 6, c - 6:c + 6] = 100                               # a 0.6 m box
    pl = court_planner(a, (live.ravel().tolist(), n, n, res, origin))
    assert not pl.is_free_point(box)
    assert pl.is_free_point(a.arena_to_odom(0.0, -2.0))                # unknown elsewhere stays free


def test_court_plan_covers_and_replan_skips_what_was_seen():
    a = frame()
    pl = court_planner(a)
    target, drive = areas(a)
    start = a.arena_to_odom(*next(iter(ZONES.values())))
    p = CoverageParams(view_range=2.0, facing_bins=8, search_budget_s=240, speed=0.3, turn_radius=1.5,
                       lane_spacings=(2.0, 2.5, 3.5), lane_overrun=0.0)
    plan = plan_coverage(pl, start, 0.0, target, drive, p, lane_angle=-a.theta)
    assert plan.viewpoints and plan.est_time_s <= 240 + 1e-6 and plan.covered_fraction > 0.4

    # half-way: the car drove the first lanes; re-plan the rest from its position with what it saw
    pts = plan.waypoints()
    done = pts[:len(pts) // 2]
    seen = [(x0, y0, math.atan2(y1 - y0, x1 - x0)) for (x0, y0), (x1, y1) in zip([start] + done[:-1], done)]
    fresh = plan_coverage(pl, done[-1], seen[-1][2], target, drive, p, lane_angle=-a.theta, use_lanes=False)
    again = plan_coverage(pl, done[-1], seen[-1][2], target, drive, p, lane_angle=-a.theta, seen=seen,
                          use_lanes=False)
    assert again.est_time_s <= 240 + 1e-6
    assert again.covered_fraction >= fresh.covered_fraction - 1e-9    # counts what was already seen
    assert again.viewpoints[0].gain_m2 <= fresh.viewpoints[0].gain_m2 + 1e-9


def test_away_from_wall_mask():
    ax, ay = np.array([0.0, 0.0, 0.0, 3.0]), np.array([-4.9, 2.9, 3.1, 0.0])
    assert list(away_from_wall(ax, ay, '+y', 2.0, W, L)) == [True, True, False, True]
    assert list(away_from_wall(ax, ay, '-y', 2.0, W, L)) == [False, True, True, True]
    assert away_from_wall(ax, ay, '', 2.0, W, L).all() and away_from_wall(ax, ay, '+x', 0.0, W, L).all()


def test_clip_lanes_keeps_the_drivable_part():
    ok = lambda X, Y: np.abs(np.asarray(Y)) <= 3.0
    out = clip_lanes([(0.0, -5.0), (0.0, 5.0), (1.0, 4.0), (1.0, 4.5)], ok)
    assert len(out) == 2                                               # second lane is all outside: dropped
    assert abs(out[0][1] + 3.0) < 0.11 and abs(out[1][1] - 3.0) < 0.11


def test_route_respects_the_end_wall_margin_in_the_plan_itself():
    a = frame()
    pl = court_planner(a)
    target, _ = areas(a)
    drive = lambda X, Y: (lambda ax, ay: in_court(ax, ay, W, L, 0.4) & away_from_wall(ax, ay, '-y', 2.0, W, L)
                          & away_from_wall(ax, ay, '+y', 2.0, W, L))(*a.odom_to_arena(X, Y)[:2])
    start = a.arena_to_odom(0.0, 0.0)
    p = CoverageParams(view_range=2.0, facing_bins=8, search_budget_s=240, speed=0.3, turn_radius=1.5,
                       lane_spacings=(2.0, 2.5, 3.5), lane_overrun=0.0)
    for lanes in (True, False):
        plan = plan_coverage(pl, start, 0.0, target, drive, p, lane_angle=-a.theta, use_lanes=lanes)
        ys = [a.odom_to_arena(v.x, v.y)[1] for v in plan.viewpoints]
        assert ys and max(abs(y) for y in ys) <= L / 2 - 2.0 + 0.15
