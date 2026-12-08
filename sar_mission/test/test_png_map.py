"""png_map (drawing -> map_server map) and the LaserScan resampling for AMCL (no ROS).
Run from the package folder: python3 -m pytest test"""

import math
import os

import numpy as np
import pytest
from PIL import Image

from sar_mission.depth_scan import scan_columns, uniform_scan
from sar_mission.png_map import FREE, OCCUPIED, court_bbox, drawing_to_grid, map_yaml

HERE = os.path.dirname(os.path.abspath(__file__))
COURT_MAP = os.path.join(HERE, '..', 'court_map')


def drawing(mm_per_px=10, border=100, box=None):
    """A 6.38 x 9.72 m court drawn at mm_per_px, black border; box = (x, y, half) in arena metres."""
    w, h = round(6380 / mm_per_px), round(9720 / mm_per_px)
    free = np.zeros((h + 2 * border, w + 2 * border), bool)
    free[border:border + h, border:border + w] = True
    if box is not None:
        bx, by, half = box
        px = border + (bx + 3.19) * 1000 / mm_per_px                  # +x right
        py = border + (4.86 - by) * 1000 / mm_per_px                # +y up = image top
        r = half * 1000 / mm_per_px
        free[int(py - r):int(py + r), int(px - r):int(px + r)] = False
    return free


def cell_at(grid, origin, res, x, y):
    col = int((x - origin[0]) / res)
    row = grid.shape[0] - 1 - int((y - origin[1]) / res)          # row 0 = top = largest y
    return grid[row, col]


def test_court_is_centred_on_the_arena_origin():
    grid, origin = drawing_to_grid(drawing(), (6.38, 9.72), resolution=0.05, margin=0.3)
    assert origin == pytest.approx((-3.5, -5.175), abs=0.03)   # whole cells: 140 x 207
    for x, y in [(0, 0), (-3.09, 4.76), (3.09, -4.76)]:                 # inside, near the corners
        assert cell_at(grid, origin, 0.05, x, y) == FREE
    for x, y in [(-3.29, 0), (3.29, 0), (0, 4.96), (0, -4.96)]:        # 10 cm outside each wall
        assert cell_at(grid, origin, 0.05, x, y) == OCCUPIED


def test_obstacle_lands_where_it_was_drawn():
    grid, origin = drawing_to_grid(drawing(box=(1.0, 2.0, 0.25)), (6.38, 9.72), resolution=0.05)
    assert cell_at(grid, origin, 0.05, 1.0, 2.0) == OCCUPIED
    assert cell_at(grid, origin, 0.05, 1.0, 2.4) == FREE              # 15 cm above its top edge
    assert cell_at(grid, origin, 0.05, -1.0, -2.0) == FREE            # mirror image: not flipped


def test_drawing_not_to_scale_is_rejected():
    with pytest.raises(ValueError, match='not 7.0 x 10.0 m to scale'):
        drawing_to_grid(drawing(), (7.0, 10.0))


def test_map_yaml():
    y = map_yaml('court.pgm', 0.025, (-3.5, -5.175))
    assert 'image: court.pgm' in y and 'origin: [-3.5000, -5.1750, 0.0]' in y and 'mode: trinary' in y


def test_committed_court_map_matches_the_court():
    """court_map/court.pgm: the free area is the 6.38 x 9.72 m court, centred on the arena origin."""
    pgm = os.path.join(COURT_MAP, 'court.pgm')
    if not os.path.exists(pgm):
        pytest.skip('no court map')
    grid = np.asarray(Image.open(pgm))
    with open(os.path.join(COURT_MAP, 'court.yaml')) as f:
        meta = dict(line.split(': ', 1) for line in f.read().splitlines())
    res = float(meta['resolution'])
    ox, oy = (float(v) for v in meta['origin'].strip('[]').split(',')[:2])
    x0, y0, x1, y1 = court_bbox(grid == FREE)
    assert (x1 - x0) * res == pytest.approx(6.38, abs=2 * res)
    assert (y1 - y0) * res == pytest.approx(9.72, abs=2 * res)
    assert ox + (x0 + x1) / 2 * res == pytest.approx(0.0, abs=res)
    assert oy + (grid.shape[0] - (y0 + y1) / 2) * res == pytest.approx(0.0, abs=res)


def test_uniform_scan_is_ascending_and_evenly_spaced():
    fx, cx = 530.0, 640.0
    cols = scan_columns(1280)
    angles = np.arctan2(-(cols - cx), fx)                            # as depth_to_scan: left first, descending
    ranges = np.linspace(1.0, 5.0, len(cols)).astype(np.float32)    # 1 m at the left edge, 5 m at the right
    r, a_min, inc = uniform_scan(ranges, angles)
    assert len(r) == len(cols)
    assert a_min == pytest.approx(angles.min()) and inc > 0
    assert a_min + inc * (len(r) - 1) == pytest.approx(angles.max())
    assert r[0] == pytest.approx(5.0) and r[-1] == pytest.approx(1.0)  # right edge first
    # each beam's range belongs to the original beam nearest in angle
    u = a_min + inc * np.arange(len(r))
    for k in range(0, len(r), 17):
        j = int(np.argmin(np.abs(angles - u[k])))
        assert r[k] == ranges[j]


def test_uniform_scan_keeps_inf():
    r, _, _ = uniform_scan(np.array([np.inf, 2.0, np.inf], np.float32), np.array([0.5, 0.0, -0.5]))
    assert np.isinf(r[0]) and r[1] == 2.0 and np.isinf(r[2])
    assert math.isfinite(uniform_scan(np.array([1.0]), np.array([0.0]))[1])


def test_rectangular_zones():
    from sar_mission.arena import default_ring, in_target_area, zone_centers, zone_wh
    assert zone_wh(1.5) == (1.5, 1.5) and zone_wh([0.76, 1.07]) == (0.76, 1.07)
    z = sorted(zone_centers(6.38, 9.72, [0.76, 1.07]).values())
    expected = sorted((sx * 2.81, sy * 4.325) for sx in (-1, 1) for sy in (-1, 1))
    assert np.allclose(z, expected)
    assert default_ring(6.38, 9.72, [0.76, 1.07]) == pytest.approx((2.43, 3.79))
    # 1 m clearance from the zone rectangle's inner corner (2.43, 3.79)
    assert not in_target_area(2.43 - 0.5, 3.79 - 0.5, 6.38, 9.72, [0.76, 1.07], 1.0)
    assert in_target_area(2.43 - 0.8, 3.79 - 0.8, 6.38, 9.72, [0.76, 1.07], 1.0)


def test_mission_yaml_zones_match_the_court():
    yaml = pytest.importorskip('yaml')
    from sar_mission.arena import zone_centers
    with open(os.path.join(HERE, '..', 'config', 'mission.yaml')) as f:
        p = yaml.safe_load(f)['sar_mission']['ros__parameters']
    # the colours are placed as on the team's drawing (not zone_centers' default layout): compare corners
    corners = sorted(zone_centers(*p['court_size'], p['zone_size']).values())
    configured = sorted(tuple(p[f'zone_{c}']) for c in ('red', 'blue', 'green', 'yellow'))
    assert np.allclose(configured, corners, atol=0.002)
    assert p['zone_green'][0] < 0 < p['zone_green'][1] and p['zone_blue'][0] > 0 < p['zone_blue'][1]
    assert p['zone_red'][0] < 0 > p['zone_red'][1] and p['zone_yellow'][0] > 0 > p['zone_yellow'][1]


def test_patrol_example_is_clear_of_the_drawn_obstacles():
    """config/patrol_example.yaml: every waypoint and straight leg >= 0.4 m from occupied map cells."""
    yaml = pytest.importorskip('yaml')
    with open(os.path.join(HERE, '..', 'config', 'patrol_example.yaml')) as f:
        flat = yaml.safe_load(f)['sar_mission']['ros__parameters']['custom_route']
    assert all(isinstance(v, float) for v in flat)                  # ROS: no int/float mix
    route = list(zip(flat[0::2], flat[1::2]))
    grid = np.asarray(Image.open(os.path.join(COURT_MAP, 'court.pgm')))
    with open(os.path.join(COURT_MAP, 'court.yaml')) as f:
        meta = dict(line.split(': ', 1) for line in f.read().splitlines())
    res = float(meta['resolution'])
    ox, oy = (float(v) for v in meta['origin'].strip('[]').split(',')[:2])
    rows, cols = np.nonzero(grid == OCCUPIED)
    occ = np.c_[ox + (cols + 0.5) * res, oy + (grid.shape[0] - rows - 0.5) * res]
    for a, b in zip(route, route[1:] + route[-1:]):
        for t in np.linspace(0.0, 1.0, 30):
            p = np.add(a, np.multiply(t, np.subtract(b, a)))
            assert np.min(np.hypot(*(occ - p).T)) >= 0.4, (a, b, t)


def test_car_fits_in_the_drawn_rectangular_zone():
    """0.76 x 1.07 m zones: the car (0.50 x 0.26 m) fits either way if centred; 1.07 m along leaves more room."""
    from sar_mission.arena import car_inside_zone
    zone, size = (2.81, -4.325), [0.76, 1.07]
    assert car_inside_zone(2.81, -4.325 + 0.2, math.pi / 2, zone, size, 0.45, 0.13)       # parked along y
    assert car_inside_zone(2.81, -4.325 - 0.2, -math.pi / 2, zone, size, 0.45, 0.13)      # reversed in, along y
    assert car_inside_zone(2.81 + 0.2, -4.325, 0.0, zone, size, 0.45, 0.13)               # across, centred: fits
    assert not car_inside_zone(2.81 + 0.3, -4.325, 0.0, zone, size, 0.45, 0.13)           # nose 0.1 m too far
    assert not car_inside_zone(2.81, -4.325 + 0.45, math.pi / 2, zone, size, 0.45, 0.13)  # along, but too far in y
    assert car_inside_zone(2.75, 4.25, 1.0, (2.75, 4.25), 1.5, 0.45, 0.13)                # square still works
