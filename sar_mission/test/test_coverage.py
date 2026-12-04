"""Coverage planner + exit time budget. Run from the package folder: python3 -m pytest test"""

import math
import time

import numpy as np
import pytest

from sar_mission.coverage import (CoverageGrid, CoverageParams, _Camera, distance_field, exit_time_needed,
                                  field_distance, lane_waypoints, plan_coverage)
from sar_mission.planner import GridPlanner

RES = 0.05
ORIGIN = (-10.5, -10.5)


def make_map(boxes=(), size=21.0):
    """Occupancy grid (RTAB-Map style, 0.05 m) of a walled arena centred on 0 with square boxes."""
    n = int(size / RES)
    g = np.zeros((n, n), np.int16)

    def fill(x0, y0, x1, y1):
        c0, c1 = int((x0 - ORIGIN[0]) / RES), int((x1 - ORIGIN[0]) / RES)
        r0, r1 = int((y0 - ORIGIN[1]) / RES), int((y1 - ORIGIN[1]) / RES)
        g[max(r0, 0):r1, max(c0, 0):c1] = 100

    fill(-10.5, -10.5, 10.5, -10.0)
    fill(-10.5, 10.0, 10.5, 10.5)
    fill(-10.5, -10.5, -10.0, 10.5)
    fill(10.0, -10.5, 10.5, 10.5)
    for x0, y0, x1, y1 in boxes:
        fill(x0, y0, x1, y1)
    return GridPlanner(g.ravel().tolist(), n, n, RES, ORIGIN)


def square(h):
    return lambda X, Y: (np.abs(X) <= h) & (np.abs(Y) <= h)


BOXES = [(x - 0.4, y - 0.4, x + 0.4, y + 0.4) for x, y in [(-3, 2), (2, 3), (3, -2), (-2, -3), (0, 0), (4, 4)]]


def path_is_drivable(planner, pts):
    return all(planner.is_free_point(p) or planner.plan(p, p) is not None for p in pts)


# ---------------------------------------------------------------- camera model
def test_camera_sees_forward_only_and_not_through_walls():
    pl = make_map(boxes=[(1.0, -1.0, 1.2, 1.0)])          # thin wall 1 m in front of (0, 0)
    g = CoverageGrid(pl, 0.2)
    region = square(3.0)(g.X, g.Y) & ~g.occ
    idx = np.full(region.shape, -1, int)
    idx[region] = np.arange(region.sum())
    cam = _Camera(g, idx, CoverageParams(view_range=2.0))
    xs = g.X[region]
    ys = g.Y[region]

    ahead = cam.visible(g.to_cell((-0.5, 0.0)), 0.0)        # looking +x towards the wall
    assert len(ahead) > 0
    assert (xs[ahead] > -0.5).all()                         # nothing behind the camera
    shadow = np.abs(ys[ahead]) < 0.8                        # straight behind the wall (it spans y -1..1)
    assert (xs[ahead][shadow] < 1.0).all()                  # nothing seen through it
    behind = cam.visible(g.to_cell((-0.5, 0.0)), math.pi)   # looking -x
    assert (xs[behind] < -0.5).all()
    assert abs(ys[ahead]).max() <= 2.0


def test_distance_field_goes_around_wall():
    pl = make_map(boxes=[(-0.1, -4.0, 0.1, 4.0)])           # wall from y=-4 to 4 at x=0
    g = CoverageGrid(pl, 0.2)
    D = distance_field(g.free, g.to_cell((-2.0, 0.0)), g.res)
    d = field_distance(g, D, (2.0, 0.0))
    assert d is not None and d > 2 * math.hypot(2.0, 4.3) - 0.5   # must go round an end of the wall
    assert field_distance(g, D, (-2.0, 1.0)) < 1.5


def test_lane_waypoints_start_near_start_and_alternate():
    xy = np.array([[x, y] for x in np.linspace(-5, 5, 21) for y in np.linspace(-5, 5, 21)])
    wps = lane_waypoints(xy, (-8.5, -8.5), 0.0, 2.0, 1.0)
    assert len(wps) == 10                                    # 5 lanes x 2 ends
    assert wps[0] == (-6.0, -4.0) and wps[1] == (6.0, -4.0)   # nearest lane, nearest end first
    assert wps[2][0] == 6.0 and wps[3][0] == -6.0             # then back the other way
    ys = sorted({round(p[1], 6) for p in wps})
    assert np.allclose(np.diff(ys), 2.0)


# ---------------------------------------------------------------- planner
def test_coverage_empty_arena_sees_everything_quickly():
    pl = make_map()
    t = time.time()
    plan = plan_coverage(pl, (-8.5, -8.5), math.radians(45), square(5.0), square(7.0), CoverageParams())
    assert time.time() - t < 10.0
    assert plan.covered_fraction >= 0.95
    assert plan.est_time_s <= CoverageParams().search_budget_s
    assert all(pl.is_free_point(w) for w in plan.waypoints())


def test_coverage_with_boxes_stays_clear_and_covers():
    pl = make_map(BOXES)
    plan = plan_coverage(pl, (-8.5, -8.5), math.radians(45), square(5.0), square(7.0), CoverageParams())
    assert plan.covered_fraction >= 0.95
    for w in plan.waypoints():
        assert abs(w[0]) <= 7.5 and abs(w[1]) <= 7.5
    # every leg can be driven
    pos = (-8.5, -8.5)
    for w in plan.waypoints():
        assert pl.plan(pos, w) is not None
        pos = w


def test_gap_filling_adds_coverage_lanes_miss():
    # Sparse lanes + a long wall: the lanes alone leave holes, gap filling must close most of them
    pl = make_map([(-5.0, -0.1, 3.5, 0.1)])
    lanes_only = plan_coverage(pl, (-8.5, -8.5), math.radians(45), square(5.0), square(7.0),
                               CoverageParams(lane_spacings=(2.5,), max_viewpoints=0))
    filled = plan_coverage(pl, (-8.5, -8.5), math.radians(45), square(5.0), square(7.0),
                           CoverageParams(lane_spacings=(2.5,)))
    assert lanes_only.covered_fraction < 0.9
    assert filled.covered_fraction >= 0.93
    assert len(filled.viewpoints) > len(lanes_only.viewpoints)


def test_short_budget_picks_a_cheaper_pattern():
    pl = make_map()
    roomy = plan_coverage(pl, (-8.5, -8.5), 0.0, square(5.0), square(7.0), CoverageParams(search_budget_s=2000))
    tight = plan_coverage(pl, (-8.5, -8.5), 0.0, square(5.0), square(7.0), CoverageParams(search_budget_s=300))
    assert tight.est_time_s <= roomy.est_time_s
    assert tight.est_time_s <= 300 or tight.est_time_s == min(tight.est_time_s, roomy.est_time_s)


def test_value_first_ordering():
    """Coverage rises steeply early on: half the area well before half the route."""
    pl = make_map(BOXES)
    plan = plan_coverage(pl, (-8.5, -8.5), math.radians(45), square(5.0), square(7.0), CoverageParams())
    run = 0.0
    for v in plan.viewpoints:
        run += v.travel_m
        if v.covered_fraction >= 0.5:
            break
    assert run <= 0.65 * plan.length_m


def test_empty_region_gives_empty_plan():
    pl = make_map()
    plan = plan_coverage(pl, (0, 0), 0.0, lambda X, Y: np.zeros(X.shape, bool), square(7.0))
    assert plan.viewpoints == [] and plan.covered_fraction == 1.0


# ---------------------------------------------------------------- exit time budget
def test_exit_time_needed():
    assert math.isclose(exit_time_needed(15.0, 0.3, 1.5, 60.0), 15 / 0.3 * 1.5 + 60)
    assert exit_time_needed(15.0, 0.0) < 1e6                 # speed floor, no division by zero
    # 20 m away at 0.2 m/s -> 210 s reserve -> must leave by t = 1170 - 210 = 960 s
    need = exit_time_needed(20.0, 0.2)
    assert 959 < 1170 - need < 961


def test_lane_gaps_respect_the_turning_circle():
    from sar_mission.coverage import lane_layout
    pts = np.stack(np.meshgrid(np.arange(-5, 5.01, 0.2), np.arange(-5, 5.01, 0.2)), -1).reshape(-1, 2)
    n, real = lane_layout(pts, 0.0, 2.5)
    assert n == 4 and abs(real - 2.5) < 1e-9
    n, real = lane_layout(pts, 0.0, 3.5)
    assert n == 3 and abs(real - 10 / 3) < 1e-9
    pl = make_map()
    no_rev = CoverageParams(lane_spacings=(2.5, 3.5), max_viewpoints=0, turn_radius=1.5, reverse_turns=False,
                            search_budget_s=5000)
    plan = plan_coverage(pl, (-8.5, -8.5), 0.0, square(5.0), square(7.0), no_rev)
    assert len(plan.viewpoints) == 6                      # 3 lanes (3.3 m apart), never the 4-lane 2.5 m pattern
    only_tight = CoverageParams(lane_spacings=(2.5,), max_viewpoints=0, turn_radius=1.5, reverse_turns=False)
    assert plan_coverage(pl, (-8.5, -8.5), 0.0, square(5.0), square(7.0), only_tight) is not None   # fallback
    free = CoverageParams(lane_spacings=(2.5,), max_viewpoints=0, search_budget_s=5000)
    costed = CoverageParams(lane_spacings=(2.5,), max_viewpoints=0, search_budget_s=5000, turn_radius=1.5,
                            turn_penalty_s=10.0)
    t0 = plan_coverage(pl, (-8.5, -8.5), 0.0, square(5.0), square(7.0), free).est_time_s
    t1 = plan_coverage(pl, (-8.5, -8.5), 0.0, square(5.0), square(7.0), costed).est_time_s
    assert abs(t1 - t0 - 30.0) < 1e-6                      # 3 lane changes x 10 s


# ---------------------------------------------------------------- poster facing (4 Dec)
def test_a_look_only_covers_facings_whose_front_it_sees():
    from sar_mission.coverage import CoverageGrid
    pl = make_map()
    g = CoverageGrid(pl, 0.2)
    region = (np.abs(g.X) <= 3) & (np.abs(g.Y) <= 3)
    idx = np.full(region.shape, -1, int)
    idx[region] = np.arange(region.sum())
    cam = _Camera(g, idx, CoverageParams(view_range=2.0, facing_bins=8, max_view_angle_deg=60))
    pairs = cam.visible(g.to_cell((-1.0, 0.0)), 0.0)                # looking along +x
    ahead = idx[g.to_cell((0.0, 0.0))]                               # cell 1 m straight ahead
    bins = sorted(pairs[pairs // 8 == ahead] % 8)
    assert bins == [3, 4, 5]                                         # facings 135/180/225 deg: towards the camera


def test_facings_into_a_wall_are_not_counted():
    from sar_mission.coverage import CoverageGrid, facing_blocked
    pl = make_map([(1.0, -3.0, 1.4, 3.0)])                           # wall along y at x = 1.0..1.4
    g = CoverageGrid(pl, 0.2)
    region = (np.abs(g.X) <= 3) & (np.abs(g.Y) <= 3) & ~g.occ
    blk = facing_blocked(g, region, 8, 0.4).reshape(-1, 8)
    i = np.full(region.shape, -1, int)
    i[region] = np.arange(region.sum())
    next_to_wall = i[g.to_cell((0.7, 0.0))]                          # 0.3 m from the wall
    assert next_to_wall >= 0
    assert blk[next_to_wall, 0] and not blk[next_to_wall, 4]         # facing +x (into the wall) blocked, -x not
    assert not blk[i[g.to_cell((-2.0, 0.0))]].any()                  # open floor: nothing blocked


def test_facing_aware_plan_sees_more_poster_fronts_within_budget():
    from sar_mission.coverage import evaluate_plan
    pl = make_map(BOXES)
    region, drive = square(4.0), square(6.0)
    facing = CoverageParams(facing_bins=8, search_budget_s=400)
    blind = CoverageParams(facing_bins=1, search_budget_s=400)
    p_f = plan_coverage(pl, (-8.5, -8.5), math.radians(45), region, drive, facing)
    p_b = plan_coverage(pl, (-8.5, -8.5), math.radians(45), region, drive, blind)
    assert p_f.est_time_s <= 400 + 1e-6
    f_score = evaluate_plan(pl, (-8.5, -8.5), region, p_f, facing)
    b_score = evaluate_plan(pl, (-8.5, -8.5), region, p_b, facing)
    assert f_score > b_score
    # the planner's estimate holds up: it never claims more than the replay sees (it doesn't count what's seen
    # while driving to a jump), and isn't far below it
    assert p_f.covered_fraction - 0.01 <= f_score <= p_f.covered_fraction + 0.1
    assert p_f.est_time_s > 0.95 * 400                                 # min_gain doesn't stop it early


def test_min_gain_means_the_same_with_facings():
    from sar_mission.coverage import _Setup
    pl = make_map(BOXES)
    for nb in (1, 8):
        S = _Setup(pl, square(4.0), CoverageParams(facing_bins=nb))
        cell, h = S.g.to_cell((0.0, -3.0)), math.pi / 2
        seen_cells = len(set(S.cam.visible(cell, h) // nb))
        credit = len(S.cam.visible(cell, h)) * S.cam.pair_area
        assert credit == pytest.approx(seen_cells * S.g.res ** 2, rel=0.25)   # one look ~ its cells' area


def test_gap_filling_stops_at_the_budget():
    pl = make_map(BOXES)
    lanes = plan_coverage(pl, (-8.5, -8.5), 0.0, square(5.0), square(7.0),
                          CoverageParams(lane_spacings=(2.0,), max_viewpoints=0, facing_bins=8))
    budget = lanes.est_time_s + 30.0
    plan = plan_coverage(pl, (-8.5, -8.5), 0.0, square(5.0), square(7.0),
                         CoverageParams(lane_spacings=(2.0,), facing_bins=8, search_budget_s=budget))
    assert plan.est_time_s <= budget + 1e-6
    assert len(plan.viewpoints) > len(lanes.viewpoints)              # used the 30 s it had
