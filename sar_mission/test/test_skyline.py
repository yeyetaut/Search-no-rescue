"""Skyline / wall-base fix (skyline.py): observation on a drawn frame, expected rows, search, gates (8 Dec 2026).
The end-to-end accuracy test is on renders of the arena scan: tools/mapping/synth_skyline_test.py."""
import json
import math
import os

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

from sar_mission.depth_scan import FloorPlane  # noqa: E402
from sar_mission.skyline import (WALL_H, HeightMap, expected, load_heightmap, observe, search,  # noqa: E402
                                 SkylineObs, skyline_ok, wall_sides)
from sar_mission.zone_landmarks import horizon_row  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), 'data')
K = json.load(open(os.path.join(DATA, 'zone_green_20261208_info.json')))['info']['K']
FLOOR = FloorPlane.from_dict(json.load(open(os.path.join(DATA, 'floor_calib_20261208.json'))))


def box_court():
    """A 4 x 6 m court (5 cm cells) with a 0.4 m box, 0.6 m tall, at (1.0, 1.0)."""
    res, hx, hy = 0.05, 2.0, 3.0
    x0, y0 = -hx - 0.3, -hy - 0.3
    nx, ny = int(round((2 * hx + 0.6) / res)), int(round((2 * hy + 0.6) / res))
    cx = x0 + (np.arange(nx) + 0.5) * res
    cy = y0 + (np.arange(ny) + 0.5) * res
    H = np.zeros((ny, nx), np.float32)
    H[(np.abs(cx)[None, :] > hx) | (np.abs(cy)[:, None] > hy)] = WALL_H
    H[(np.abs(cx - 1.0)[None, :] < 0.2) & (np.abs(cy - 1.0)[:, None] < 0.2)] = 0.6
    return HeightMap(H, res, x0, y0)


def test_expected_box_and_walls():
    hm = box_court()
    pose = np.array([[0.0, 0.0, math.radians(45)]])              # looking straight at the box, 1.4 m away
    bearing = np.radians(np.array([0.0, 30.0]))
    up, row = expected(hm, pose, bearing, K, FLOOR)
    assert up[0, 0] and not up[0, 1]                             # the box stands through the horizon; beside it, wall
    hz = horizon_row(K, FLOOR)
    assert row[0, 0] < hz - 20                                   # box top well above the horizon
    assert hz < row[0, 1] < hz + 40                              # wall base a little below it
    assert set(wall_sides(hm, (0.0, 0.0, 0.0), np.radians(np.array([0.0, 90.0, 180.0, -90.0]))).tolist()) == {0, 1, 2, 3}


def test_observe_reads_a_drawn_frame():
    hz = int(round(horizon_row(K, FLOOR)))
    img = np.zeros((360, 640, 3), np.uint8)
    img[:] = (235, 235, 235)                                     # white wall
    img[hz + 12:] = (90, 140, 200)                               # wood floor from 12 rows below the horizon
    img[hz - 50:hz + 40, 300:360] = (60, 90, 130)                # a cardboard box through the horizon
    obs = observe(img, K, FLOOR, n_cols=40)
    in_box = (obs.u > 305) & (obs.u < 355)
    assert obs.up[in_box].all() and not obs.up[~in_box].any()
    assert np.allclose(obs.row[in_box], hz - 50 - 0.5, atol=1.5)
    assert np.allclose(obs.row[~in_box], hz + 12 - 0.5, atol=1.5)


def test_search_recovers_a_pose_from_its_own_expected_view():
    hm = box_court()
    truth = (-0.3, -0.8, math.radians(50))
    obs = observe(np.zeros((360, 640, 3), np.uint8), K, FLOOR, n_cols=60)      # just the columns and bearings
    up, row = expected(hm, np.array([truth]), obs.bearing, K, FLOOR)
    obs.up, obs.row = up[0], row[0]
    r = search(hm, obs, (truth[0] + 0.3, truth[1] - 0.2, truth[2] - math.radians(6)), K, FLOOR)
    assert math.hypot(r['x'] - truth[0], r['y'] - truth[1]) < 0.04 and abs(r['yaw'] - truth[2]) < math.radians(1.5)  # 0.8 deg grid
    assert r['score'] < 1.0


def test_gates():
    good = dict(score=2.0, runner_up=3.5, n_cols=70, n_up=12, n_walls=2)
    assert skyline_ok(good)[0]
    assert not skyline_ok(dict(good, runner_up=2.3))[0]                       # not distinct
    assert not skyline_ok(dict(good, score=6.0, runner_up=9.0))[0]            # poor match
    assert not skyline_ok(dict(good, n_up=0, n_walls=1))[0]                   # one blank wall
    assert not skyline_ok(None)[0]


def test_arena_heightmap_loads():
    hm = load_heightmap()
    assert hm.heights(np.array([0.0]), np.array([0.0]))[0] < WALL_H          # court centre is not wall
    assert hm.heights(np.array([3.4]), np.array([0.0]))[0] == WALL_H          # beyond the right wall


def test_unmapped_things_are_forgiven_one_way_and_masked():
    from sar_mission.skyline import SkylineObs, inlier_fraction, mask_columns, score
    n = 20
    obs = SkylineObs(np.linspace(10, 630, n), np.zeros(n), np.zeros(n, bool), np.full(n, 200.0))
    up_exp, row_exp = np.zeros((1, n), bool), np.full((1, n), 200.0)
    assert score(obs, up_exp, row_exp)[0] == 0.0 and inlier_fraction(obs, up_exp, row_exp)[0] == 1.0
    hidden = SkylineObs(obs.u, obs.bearing, obs.up.copy(), obs.row.copy())
    hidden.up[:5] = True                                   # a standee through the horizon where the map has wall
    hidden.row[:5] = 120.0
    assert score(hidden, up_exp, row_exp)[0] == pytest.approx(5 * 3.0 / n)          # forgiven: occl_cost each
    assert inlier_fraction(hidden, up_exp, row_exp)[0] == 1.0                       # and left out of the check
    lower = SkylineObs(obs.u, obs.bearing, obs.up.copy(), obs.row.copy())
    lower.row[:5] = 230.0                                  # seeing further than the map allows: a real mismatch
    assert score(lower, up_exp, row_exp)[0] == pytest.approx(5 * 10.0 / n)
    all_hidden = SkylineObs(obs.u, obs.bearing, np.ones(n, bool), np.full(n, 100.0))
    assert np.isnan(inlier_fraction(all_hidden, up_exp, row_exp)[0])                # no verdict
    m, k = mask_columns(obs, [(100.0, 200.0)])
    assert k == int(((obs.u >= 70) & (obs.u <= 230)).sum()) and np.isnan(m.row[(obs.u > 100) & (obs.u < 200)]).all()


def test_add_boards_places_an_upright_board_where_it_faces():
    from sar_mission.skyline import add_boards
    hm = box_court()
    b = add_boards(hm, [(-1.0, -1.5, 0.0, 0.6, 1.5)])         # faces +x: the board runs along y
    h = lambda x, y: float(b.heights(np.array([x]), np.array([y]))[0])  # noqa: E731
    assert h(-1.0, -1.5) == 1.5 and h(-1.0, -1.25) == 1.5 and h(-1.0, -1.85) < 0.1   # 0.6 m along y
    assert h(-0.85, -1.5) < 0.1                                                        # thin across
    assert float(hm.heights(np.array([-1.0]), np.array([-1.5]))[0]) == 0.0           # the original is untouched
    # the camera sees it: a column looking at it is 'up' now
    up, _ = expected(b, np.array([[-2.0, -1.5, 0.0]]), np.array([0.0]), K, FLOOR)
    assert up[0, 0]


def test_target_facing_points_to_where_it_was_seen_from():
    from sar_mission.targets import TargetRegistry
    reg = TargetRegistry()
    for sx, sy in ((2.0, 0.2), (2.0, -0.2), (1.8, 0.0)):
        reg.add('SAFE', 0.9, 0.0, 0.0, 0.0, map_x=0.0, map_y=0.0, seen_from=(sx, sy))
    assert abs(reg.targets[0].facing()) < 0.05


def test_observe_takes_the_wall_base_where_the_wood_floor_starts():
    # 9 Dec: the real walls' shadowed, floor-tinted bottom band is not "wall-grey"; the base is where the wood starts
    from sar_mission.skyline import horizon_row
    img = np.full((360, 640, 3), 200, np.uint8)                          # grey wall
    hz = int(round(horizon_row(K, FLOOR)))
    img[hz + 10:hz + 30] = (120, 135, 150)                               # brownish shadow band on the wall
    img[hz + 30:] = (40, 120, 200)                                       # wood floor (BGR, orange)
    obs = observe(img, K, FLOOR, n_cols=20)
    ok = np.isfinite(obs.row) & ~obs.up
    assert ok.sum() >= 15
    assert np.all(np.abs(obs.row[ok] - (hz + 29.5)) < 3)


def test_search_stays_out_of_walls_and_reports_the_occluded_share():
    hm = load_heightmap()
    prior = (-2.9, 0.0, math.radians(-90))                               # 0.3 m from the left wall
    obs = observe(np.zeros((360, 640, 3), np.uint8), K, FLOOR, n_cols=60)
    up, row = expected(hm, np.array([prior]), obs.bearing, K, FLOOR)
    obs = SkylineObs(obs.u, obs.bearing, up[0], row[0])
    res = search(hm, obs, prior, K, FLOOR)
    assert hm.heights(np.array([res['x']]), np.array([res['y']]))[0] <= 0.0
    assert res['occl'] < 0.1 and skyline_ok(dict(res, occl=0.8))[0] is False
