"""Search more or exit: points expected from more search vs exit-time points it costs (v2 rules)."""

import pytest

from sar_mission.coverage import (CoverageParams, expected_new_targets, extra_search_budget, extra_search_cost,
                                  plan_coverage, time_points_lost)
from test_coverage import make_map, square


def test_time_points_free_before_5_min_then_1_per_30_s():
    assert time_points_lost(100.0, 150.0) == pytest.approx(0.0)          # still arrives by 300 s
    assert time_points_lost(200.0, 160.0) == pytest.approx(60 / 30)       # 60 s past 5 min
    assert time_points_lost(400.0, 90.0) == pytest.approx(3.0)
    assert time_points_lost(400.0, 0.0) == pytest.approx(0.0)


def test_expected_targets_all_unseen_vs_mostly_seen():
    # nothing seen yet: a stretch that sees half the area finds half the missing targets x detect prob
    assert expected_new_targets(4, 0.0, 0.5, 0.8) == pytest.approx(4 * 0.5 * 0.8)
    # 95 % already seen and a perfect detector: the missing targets must be in the last 5 %
    assert expected_new_targets(4, 0.95, 1.0, 1.0) == pytest.approx(4.0)
    # imperfect detector: some of the missing targets were in view and missed, so less to expect
    n = expected_new_targets(4, 0.95, 1.0, 0.8)
    assert 0.5 < n < 4 * 0.8
    assert expected_new_targets(0, 0.0, 1.0) == 0.0
    assert expected_new_targets(3, 0.5, 0.5) == 0.0                       # no new ground, nothing expected


def decide(missing, seen_before, seen_after, arrive_now, extra_s, pd=0.8):
    gain = 6.67 * expected_new_targets(missing, seen_before, seen_after, pd)
    return gain - time_points_lost(arrive_now, extra_s) >= 0.5


def test_decisions():
    assert decide(4, 0.6, 0.8, 200.0, 100.0)            # before 5 min: free, search on
    assert decide(4, 0.6, 0.8, 360.0, 100.0)            # 4 missing, lots unseen: worth ~3 pts per minute
    assert not decide(1, 0.97, 0.98, 400.0, 120.0)      # 1 missing, almost all seen: not worth 4 pts of time


def test_gap_fill_reports_what_was_already_seen():
    pl = make_map()
    region, drive = square(3.0), square(3.5)
    p = CoverageParams(view_range=1.5, search_budget_s=60.0, facing_bins=1)
    seen = [(x, -2.5, 0.0) for x in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0)]
    plan = plan_coverage(pl, (2.5, -2.5), 0.0, region, drive, p, seen=seen, use_lanes=False)
    assert 0.0 < plan.start_fraction < plan.covered_fraction <= 1.0


# ---- code review 7 Dec: the decision's budget and cost


def test_budget_stops_at_search_time_limit():
    """t=430, exit needs 40 s, deadline 540: 70 s by the exit budget, but the loop exits at 480 -> 50 s."""
    assert extra_search_budget(430.0, 120.0, 540.0, 40.0, 480.0) == pytest.approx(50.0)
    assert extra_search_budget(100.0, 120.0, 540.0, 40.0, 480.0) == pytest.approx(120.0)     # a full chunk


def test_cost_counts_the_longer_exit_drive_after_the_stretch():
    """Route done near the exit at t=330: a 100 s stretch that ends 35 s further from the exit costs 135 s."""
    near = extra_search_cost(330.0, 100.0, exit_now_s=10.0, exit_after_s=10.0)
    far = extra_search_cost(330.0, 100.0, exit_now_s=10.0, exit_after_s=45.0)
    assert near == pytest.approx(100 / 30) and far == pytest.approx(135 / 30)
    # ending closer to the exit never counts as a gain beyond the stretch itself
    assert extra_search_cost(100.0, 50.0, exit_now_s=60.0, exit_after_s=0.0) == pytest.approx(0.0)


def test_cost_uses_the_session_clock_after_a_restart():
    """Restart with 400 s left (200 s already used): launch t=150 is session 350 s, past the 5-min mark."""
    assert extra_search_cost(150.0, 100.0, 20.0, 20.0) == pytest.approx(0.0)              # wrongly 'free'
    assert extra_search_cost(150.0, 100.0, 20.0, 20.0, time_shift=200.0) == pytest.approx(100 / 30)
