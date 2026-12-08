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
                                 skyline_ok, wall_sides)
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
