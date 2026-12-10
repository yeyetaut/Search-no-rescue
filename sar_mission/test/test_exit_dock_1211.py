"""Exit dock (11 Dec 2026): straight in along the mat's long side; docked only with every wheel on the mat."""
import math

import numpy as np

from sar_mission.arena import car_inside_zone, dock_heading, dock_point, exit_arrived, exit_route
from sar_mission.planner import GridPlanner, segment_clear

ZONE_SIZE = (0.76, 1.07)
YELLOW, GREEN = (2.81, -4.325), (-2.81, 4.325)


def test_route_has_staging_point_on_the_mat_axis():
    r = exit_route((0.0, 0.0), YELLOW, (1.69, 3.36), dock_dist=1.2)
    assert r[-1] == YELLOW and r[-2] == (2.81, -3.125)
    assert dock_point(GREEN, 1.2) == (-2.81, 3.125)
    assert dock_heading(YELLOW) == -math.pi / 2 and dock_heading(GREEN) == math.pi / 2
    assert exit_route((0.0, 0.0), YELLOW, (1.69, 3.36)) == [(1.69, -3.36), YELLOW]   # dock off: as before


def test_docked_needs_whole_car_inside_and_near_centre():
    args = (ZONE_SIZE, 0.30, 0.15, 0.08, 0.15)
    assert exit_arrived(2.81, -4.325, -math.pi / 2, YELLOW, *args)           # camera on the centre, straight in
    assert exit_arrived(2.81, -4.20, -math.pi / 2, YELLOW, *args)            # 12.5 cm short: still fine
    assert not exit_arrived(2.81, -3.95, -math.pi / 2, YELLOW, *args)        # rear hanging off the mat
    assert not exit_arrived(2.60, -4.325, -math.pi / 4, YELLOW, *args)       # old diagonal end: corner off


def test_docked_pose_survives_10cm_pose_error():
    # if the car thinks it is docked, a 10 cm error any way still leaves the whole car on the mat (margin 0)
    for x, y in [(2.81, -4.325), (2.81, -4.20), (2.70, -4.40)]:
        if not exit_arrived(x, y, -math.pi / 2, YELLOW, ZONE_SIZE, 0.30, 0.15, 0.08, 0.15):
            continue
        for dx, dy in [(0.07, 0.07), (-0.07, 0.07), (0.07, -0.07), (-0.07, -0.07), (0.1, 0), (0, 0.1), (-0.1, 0), (0, -0.1)]:
            assert car_inside_zone(x + dx, y + dy, -math.pi / 2, YELLOW, ZONE_SIZE, 0.30, 0.15, margin=0.0)


def test_segment_clear_ignores_inflation_but_not_obstacles():
    grid = np.zeros((100, 80), dtype=np.int16)        # 4 x 5 m at 0.05, origin (0, 0)
    grid[:, 60:] = 100                                 # wall from x = 3.0
    pl = GridPlanner(grid.ravel().tolist(), 80, 100, 0.05, (0.0, 0.0), inflation_radius=0.4)
    a, b = (2.62, 3.0), (2.62, 1.0)                    # 0.38 m from the wall: inside the inflation
    assert not pl.is_free_point(b)
    assert segment_clear(pl, a, b, 0.18)
    assert not segment_clear(pl, a, b, 0.45)
    assert not segment_clear(pl, (2.9, 3.0), (2.9, 1.0), 0.18)
