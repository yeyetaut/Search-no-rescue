"""Colour floor-edge check (glass / plain walls). Run from the package folder: python3 -m pytest test"""

import numpy as np
import pytest

from sar_mission.depth_scan import FloorPlane, expected_floor_range
from sar_mission.floor_colour import colour_floor_ranges, floor_edge_rows, floor_mask_from_hsv, nose_on_floor

H, W, F, CX, CY, CAM_H = 360, 640, 300.0, 320.0, 180.0, 0.18
LEVEL = FloorPlane.level(CAM_H)
WOOD, RED_LINE, YELLOW_MAT = (15, 110, 200), (0, 200, 180), (30, 160, 220)
WHITE_WALL, GLASS_GREY, DARK = (0, 10, 230), (100, 20, 150), (0, 0, 30)
COLS = np.arange(0, W, 8)


def hsv_scene(edge_dist=None, edge_hsv=WHITE_WALL, cols=slice(None)):
    """HSV image: wood floor below the horizon, `edge_hsv` from `edge_dist` m onwards in `cols`, wall above."""
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = WHITE_WALL
    v = np.arange(H)[:, None]
    with np.errstate(divide='ignore'):
        dist = np.where(v > CY, CAM_H * F / (v - CY), np.inf) * np.ones((1, W))
    img[dist < 50] = WOOD
    if edge_dist is not None:
        region = np.zeros((H, W), bool)
        region[:, cols] = True
        img[region & (dist >= edge_dist)] = edge_hsv
    return img


def ranges_for(img, **kw):
    return colour_floor_ranges(floor_mask_from_hsv(img), 1.0, COLS, F, F, CX, CY, LEVEL, **kw)


def centre(r):
    return r[np.argmin(np.abs(COLS - CX))]


@pytest.mark.parametrize('dist', [0.5, 1.0, 1.5, 2.0])
@pytest.mark.parametrize('what', [WHITE_WALL, GLASS_GREY, DARK])
def test_floor_end_is_found_at_the_right_distance(dist, what):
    r = ranges_for(hsv_scene(dist, what, slice(280, 360)))
    assert centre(r) == pytest.approx(dist, rel=0.08)
    assert np.isinf(r[0]) and np.isinf(r[-1])


def test_open_floor_and_far_walls_are_not_obstacles():
    assert np.all(np.isinf(ranges_for(hsv_scene())))                       # floor up to the horizon
    assert np.all(np.isinf(ranges_for(hsv_scene(4.0))))                    # wall beyond max_range
    assert np.isfinite(centre(ranges_for(hsv_scene(4.0), max_range=5.0)))


def test_red_line_yellow_mat_and_glare_dont_end_the_floor():
    img = hsv_scene()
    v_line = int(CY + CAM_H * F / 1.0)                                     # floor 1 m ahead
    img[v_line:v_line + 2] = RED_LINE                                      # a court line, 2 rows thick
    img[v_line - 15:v_line - 5, 100:300] = YELLOW_MAT                       # a zone mat
    img[v_line + 10:v_line + 12, 400:420] = WHITE_WALL                      # a glare spot, 2 rows
    assert np.all(np.isinf(ranges_for(img)))


def test_edge_rows_ignore_everything_above_the_horizon():
    mask = np.ones((20, 3), bool)
    mask[:5] = False                                                       # 'sky' above row 10
    assert np.all(floor_edge_rows(mask, start_row=10, min_rows=3) == -1)
    mask[14:17, 1] = False
    assert list(floor_edge_rows(mask, start_row=10, min_rows=3)) == [-1, 16, -1]


def test_mask_resolution_scale_maps_back_to_depth_columns():
    img = hsv_scene(1.0, GLASS_GREY, slice(280, 360))
    half = img[::2, ::2]                                                   # mask at half the depth resolution
    r = colour_floor_ranges(floor_mask_from_hsv(half), 0.5, COLS, F, F, CX, CY, LEVEL)
    assert centre(r) == pytest.approx(1.0, rel=0.1)


def test_tilted_camera_uses_the_floor_plane():
    p = np.radians(4.0)
    tilted = FloorPlane(np.array([0.0, -np.cos(p), -np.sin(p)]), CAM_H)
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    exp_r, _ = expected_floor_range(v, u, F, F, CX, CY, tilted)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = WHITE_WALL
    img[exp_r < 1.2] = WOOD                                                # wall 1.2 m ahead everywhere
    r = colour_floor_ranges(floor_mask_from_hsv(img), 1.0, COLS, F, F, CX, CY, tilted)
    assert np.allclose(r[np.isfinite(r)], 1.2, rtol=0.08) and np.isfinite(r).mean() > 0.9


def test_nose_check_spots_a_non_court_floor():
    assert nose_on_floor(floor_mask_from_hsv(hsv_scene(1.0)))
    grey = hsv_scene()
    grey[grey[..., 1] > 40] = GLASS_GREY                                   # grey concrete outside the court
    assert not nose_on_floor(floor_mask_from_hsv(grey))
    close = hsv_scene(0.45, GLASS_GREY)                                    # glass 0.45 m away: wood still under the nose
    assert nose_on_floor(floor_mask_from_hsv(close))
