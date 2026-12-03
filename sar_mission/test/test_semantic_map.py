"""Tests for the live SLAM semantic map writer (no ROS needed)."""

import json
import os
import tempfile

import numpy as np

from sar_mission.semantic_map import (FREE, OCCUPIED, UNKNOWN, grid_to_image, save_semantic_map,
                                      semantic_targets, world_to_pixel)


def _grid():
    # 4 x 3 cells at 0.5 m, origin (-1, -0.5): row 0 is the lowest y
    data = [0, 0, 0, 100,
            -1, 0, 0, 0,
            -1, -1, 0, 100]
    return dict(data=data, width=4, height=3, resolution=0.5, origin=(-1.0, -0.5, 0.0))


def test_grid_to_image_values_and_flip():
    img = grid_to_image(_grid()['data'], 4, 3)
    assert img.shape == (3, 4) and img.dtype == np.uint8
    assert list(img[2]) == [FREE, FREE, FREE, OCCUPIED]          # lowest y row ends up at the bottom
    assert list(img[0]) == [UNKNOWN, UNKNOWN, FREE, OCCUPIED]


def test_world_to_pixel_matches_flipped_image():
    # (0.75, 0.75) is the centre of grid cell row 2, col 3 (top-right) -> image row 0, col 3;
    # at scale 10 that cell spans columns 30-40 and rows 0-10
    assert world_to_pixel(0.75, 0.75, (-1.0, -0.5), 0.5, 3, scale=10) == (35, 5)
    col, row = world_to_pixel(-1.0, -0.5, (-1.0, -0.5), 0.5, 3)  # grid origin = bottom-left corner
    assert (col, row) == (0, 3)


def test_semantic_targets_uses_map_frame_and_skips_unlocated():
    rows = [{'id': 1, 'class': 'SAFE', 'x': 5.0, 'y': 6.0, 'map_x': 1.2, 'map_y': -0.4, 'observations': 4},
            {'id': 2, 'class': 'THREAT', 'x': 1.0, 'y': 1.0, 'observations': 3}]
    out = semantic_targets(rows)
    assert out == [{'id': 1, 'class': 'SAFE', 'x': 1.2, 'y': -0.4, 'arena_x': 5.0, 'arena_y': 6.0,
                    'observations': 4}]


def test_semantic_targets_adds_world_frame():
    rows = [{'id': 1, 'class': 'HOSTAGE', 'x': 0, 'y': 0, 'map_x': 1.0, 'map_y': 2.0, 'observations': 3}]
    out = semantic_targets(rows, to_world=lambda x, y: (x + 10.0, y - 1.0))
    assert (out[0]['world_x'], out[0]['world_y']) == (11.0, 1.0)


def test_save_semantic_map_writes_loadable_files():
    rows = [{'id': 1, 'class': 'INJURED', 'x': 0, 'y': 0, 'map_x': 0.2, 'map_y': 0.1, 'observations': 3}]
    with tempfile.TemporaryDirectory() as d:
        prefix = os.path.join(d, 'sub', 'sar_map_test')
        paths = save_semantic_map(prefix, _grid(), rows, trail=[(0, 0), (0.5, 0.2)], extra={'exit_color': 'red'})
        for p in paths:
            assert os.path.isfile(p) and not os.path.exists(p + '.tmp')
        with open(prefix + '.pgm', 'rb') as f:
            assert f.read().startswith(b'P5\n4 3\n255\n')
        with open(prefix + '.yaml') as f:
            y = f.read()
        assert 'image: sar_map_test.pgm' in y and 'resolution: 0.5' in y and 'origin: [-1.0, -0.5, 0.0]' in y
        with open(prefix + '_semantic.json') as f:
            doc = json.load(f)
        assert doc['targets'][0]['class'] == 'INJURED' and doc['targets'][0]['x'] == 0.2
        assert doc['exit_color'] == 'red' and doc['map_image'] == 'sar_map_test.pgm'
        # saving again (periodic saves) overwrites cleanly
        assert save_semantic_map(prefix, _grid(), [], extra={})[:3] == paths[:3]
