"""4 Dec depth fixes: saved floor calibration, refit while still, range-scaled height cut-off, floor-end
obstacles (plain walls give no depth). Run from the package folder: python3 -m pytest test"""

import json

import numpy as np
import pytest

from sar_mission.depth_scan import (FloorCalibrator, FloorEndCheck, FloorPlane, FloorRefitter, depth_to_scan,
                                    load_floor, planes_agree, refine_floor_plane, save_floor)
from test_floor_plane import CAM_H, CX, CY, F, H, W, _floor_depth

LEVEL = FloorPlane.level(CAM_H)
SCAN = dict(row_step=1, col_step=4, min_points=3, floor=LEVEL)


def scan_ends(depth, **kw):
    """depth_to_scan with the floor-end check merged in, as the mission node does."""
    r, a = depth_to_scan(depth, F, F, CX, CY, CAM_H, **kw)
    chk = FloorEndCheck(3.0, 0.04, kw.get('min_height_slope', 0.0), min_rows=3, col_step=kw.get('col_step', 8))
    return np.minimum(r, chk.ranges(depth, F, F, CX, CY, kw.get('floor') or LEVEL)), a


def _floor_z(v):
    """Depth z at which image row v sees the floor (level camera at CAM_H)."""
    return CAM_H * F / (v - CY)


def _centre(ranges, angles):
    return ranges[np.argmin(np.abs(angles))]


# ---------------------------------------------------------------- floor-end (plain wall, no depth)
def plain_wall(dist, cols=slice(60, 100), value=np.inf):
    """Level floor with a textureless wall `dist` m ahead in `cols`: everything past it has no depth."""
    depth = _floor_depth(0.0)
    sub = depth[:, cols]
    sub[~(sub < dist)] = value          # beyond the wall base (and above the horizon): no depth
    return depth


@pytest.mark.parametrize('dist', [0.8, 1.5, 2.0])
@pytest.mark.parametrize('value', [np.inf, np.nan])
def test_plain_wall_without_depth_is_found_where_the_floor_ends(dist, value):
    depth = plain_wall(dist, value=value)
    r, a = depth_to_scan(depth, F, F, CX, CY, CAM_H, **SCAN)
    assert np.isinf(_centre(r, a)), 'the bug: no depth on the wall -> nothing seen -> drove into it'
    r, a = scan_ends(depth, **SCAN)
    assert _centre(r, a) == pytest.approx(dist, abs=0.15)
    assert np.isinf(r[0]) and np.isinf(r[-1]), 'only the wall columns'


def test_open_floor_has_no_floor_end_obstacles():
    r, _ = scan_ends(_floor_depth(0.0), **SCAN)
    assert np.all(np.isinf(r))


def test_floor_fading_out_past_the_check_range_is_not_an_obstacle():
    depth = _floor_depth(0.0)
    depth[depth > 3.0] = np.inf         # far floor too grazing to measure
    r, _ = scan_ends(depth, **SCAN)
    assert np.all(np.isinf(r))


def test_shiny_patch_near_the_car_is_not_an_obstacle():
    depth = _floor_depth(0.0)
    depth[(depth > 0.6) & (depth < 1.0)] = np.nan   # reflection: no depth, but floor again after it
    r, _ = scan_ends(depth, **SCAN)
    assert np.all(np.isinf(r))


def test_no_floor_at_all_is_left_to_the_blind_check():
    depth = np.full((H, W), np.inf, dtype=np.float32)
    r, _ = scan_ends(depth, **SCAN)
    assert np.all(np.isinf(r))


def test_textured_wall_still_seen_and_floor_end_does_not_move_it():
    depth = _floor_depth(0.0)
    depth[:, 60:100] = np.minimum(depth[:, 60:100], 1.5)
    r1, a = depth_to_scan(depth, F, F, CX, CY, CAM_H, **SCAN)
    r2, _ = scan_ends(depth, **SCAN)
    assert _centre(r1, a) == pytest.approx(1.5, abs=0.1)
    assert np.allclose(r1, r2)


def test_floor_end_with_tilted_camera_and_fitted_plane():
    from sar_mission.depth_scan import fit_floor_plane
    depth = _floor_depth(4.0, 1.0, noise=0.003)
    floor = fit_floor_plane(depth, F, F, CX, CY, CAM_H)
    _, a = depth_to_scan(depth, F, F, CX, CY, CAM_H, row_step=1, col_step=4, floor=floor)
    # wall 1.5 m ahead along the ground: cut the floor where its *ground range* passes 1.5 m
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    from sar_mission.depth_scan import expected_floor_range
    exp_r, _ = expected_floor_range(v, u, F, F, CX, CY, floor)
    depth[:, 60:100][~(exp_r[:, 60:100] < 1.5)] = np.inf
    r, a = scan_ends(depth, row_step=1, col_step=4, floor=floor, min_points=3)
    assert _centre(r, a) == pytest.approx(1.5, abs=0.15)
    assert np.isinf(r[0]) and np.isinf(r[-1])


# ---------------------------------------------------------------- range-scaled height cut-off
def test_slope_removes_far_floor_phantoms_from_a_small_tilt_error():
    depth = _floor_depth(1.0)           # camera really 1 deg down, but we assume level
    kw = dict(SCAN, min_points=1)       # the test image is too coarse for 3 far pixels per column
    r, _ = depth_to_scan(depth, F, F, CX, CY, CAM_H, 0.05, **kw)
    assert np.isfinite(r).any(), 'flat cut-off: the far floor rises above 5 cm'
    r, _ = depth_to_scan(depth, F, F, CX, CY, CAM_H, 0.05, **kw, min_height_slope=0.02)
    assert np.all(np.isinf(r))


def test_low_box_close_by_is_still_seen_with_the_slope():
    depth = _floor_depth(0.0)
    v = np.arange(H)[:, None]
    face = (v - CY >= 27) & (v - CY <= 41)          # a 9 cm high box face 0.6 m ahead
    depth[:, 70:90] = np.where(face, 0.6, depth[:, 70:90])
    r, a = depth_to_scan(depth, F, F, CX, CY, CAM_H, 0.05, **SCAN, min_height_slope=0.02)
    assert _centre(r, a) == pytest.approx(0.6, abs=0.05)
    r, a = depth_to_scan(depth, F, F, CX, CY, CAM_H, 0.10, **SCAN)
    assert np.isinf(_centre(r, a)), 'the old 10 cm cut-off misses it'


# ---------------------------------------------------------------- saved calibration
def test_save_and_load_round_trip(tmp_path):
    p = tmp_path / 'sub' / 'floor.json'
    plane = FloorPlane(np.array([0.02, -0.998, -0.06]) / np.linalg.norm([0.02, -0.998, -0.06]), 0.177)
    save_floor(str(p), plane, note='test')
    back = load_floor(str(p), cam_height=0.18)
    assert back is not None and planes_agree(back, plane, 0.01, 1e-6)
    assert json.loads(p.read_text())['pitch_down_deg'] == pytest.approx(plane.pitch_down_deg, abs=0.01)


def test_load_rejects_missing_garbage_and_unbelievable(tmp_path):
    assert load_floor(str(tmp_path / 'nope.json'), 0.18) is None
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json')
    assert load_floor(str(bad), 0.18) is None
    save_floor(str(bad), FloorPlane.level(0.50))                 # camera height far off
    assert load_floor(str(bad), 0.18) is None
    steep = np.array([0.0, -0.8, -0.6])                          # ~37 deg tilt
    save_floor(str(bad), FloorPlane(steep, 0.18))
    assert load_floor(str(bad), 0.18) is None


def test_calibrator_uses_saved_plane_when_the_fit_fails():
    saved = FloorPlane(np.array([0.0, -np.cos(0.05), -np.sin(0.05)]), CAM_H)
    cal = FloorCalibrator(CAM_H, frames=3, timeout=1.0, fallback=saved)
    wall = np.full((H, W), 1.5, dtype=np.float32)
    assert not cal.add(wall, F, F, CX, CY, now=0.0)
    assert cal.add(wall, F, F, CX, CY, now=1.5)
    assert cal.source == 'saved' and cal.fell_back and cal.plane is saved

    cal = FloorCalibrator(CAM_H, frames=3, timeout=1.0)
    cal.add(wall, F, F, CX, CY, now=0.0)
    assert cal.add(wall, F, F, CX, CY, now=1.5) and cal.source == 'level'

    cal = FloorCalibrator(CAM_H, frames=2, timeout=1.0, fallback=saved)
    d = _floor_depth(3.0, noise=0.003)
    cal.add(d, F, F, CX, CY, now=0.0)
    assert cal.add(d, F, F, CX, CY, now=0.1) and cal.source == 'fit' and not cal.fell_back


# ---------------------------------------------------------------- refit while standing still
def _tilted(deg, h=CAM_H):
    r = np.radians(deg)
    return FloorPlane(np.array([0.0, -np.cos(r), -np.sin(r)]), h)


def test_refitter_nudges_a_fitted_plane_and_ignores_outliers():
    ref = FloorRefitter(alpha=0.5)
    cur = _tilted(2.0)
    new = ref.update(cur, 'fit', _tilted(3.0))
    assert new is not None and new.pitch_down_deg == pytest.approx(2.5, abs=0.05)
    assert ref.update(cur, 'fit', _tilted(10.0)) is None        # box/wall in view: way off
    assert ref.update(cur, 'fit', None) is None


def test_refitter_replaces_a_fallback_plane_after_agreeing_fits():
    ref = FloorRefitter(needed=3)
    lvl = FloorPlane.level(CAM_H)
    assert ref.update(lvl, 'level', _tilted(5.0)) is None
    assert ref.update(lvl, 'level', _tilted(5.2)) is None
    new = ref.update(lvl, 'level', _tilted(4.9), stop=1)            # a second stop
    assert new is not None and new.pitch_down_deg == pytest.approx(5.0, abs=0.2)
    # an outlier in between restarts the agreement
    ref = FloorRefitter(needed=3)
    ref.update(lvl, 'saved', _tilted(5.0))
    ref.update(lvl, 'saved', _tilted(12.0))
    assert ref.update(lvl, 'saved', _tilted(12.1)) is None
    assert ref.update(lvl, 'saved', _tilted(12.0), stop=1) is not None


def test_refitter_needs_more_than_one_stop_to_replace_a_fallback():
    ref = FloorRefitter(needed=3, min_stops=2)
    lvl = FloorPlane.level(CAM_H)
    for _ in range(5):                                           # one long stop: same view every time
        assert ref.update(lvl, 'saved', _tilted(5.0), stop=1) is None
    assert ref.update(lvl, 'saved', _tilted(5.1), stop=2) is not None


def test_refine_tracks_a_plane_near_the_current_one_and_ignores_a_box():
    depth = _floor_depth(4.0, noise=0.003)
    new = refine_floor_plane(depth, F, F, CX, CY, _tilted(3.0))  # current plane 1 deg off
    assert new is not None and new.pitch_down_deg == pytest.approx(4.0, abs=0.3)
    wall = np.full((H, W), 0.8, dtype=np.float32)                # nothing but a wall in view
    assert refine_floor_plane(wall, F, F, CX, CY, _tilted(4.0)) is None


def test_floor_end_check_caches_geometry_until_the_plane_moves():
    chk = FloorEndCheck(3.0, 0.04, min_rows=3, col_step=4)
    depth = plain_wall(1.5)
    r1 = chk.ranges(depth, F, F, CX, CY, LEVEL)
    key = chk._key
    assert np.array_equal(r1, chk.ranges(depth, F, F, CX, CY, LEVEL)) and chk._key is key
    chk.ranges(depth, F, F, CX, CY, _tilted(1.0))
    assert chk._key != key


# ---------------------------------------------------------------- floor from the IMU (4 Dec: shiny floor, no fit)
def test_floor_from_gravity_uses_the_imu_tilt_and_measures_the_height():
    from sar_mission.depth_scan import floor_from_gravity
    up = _tilted(-6.4).normal * 9.74                            # camera tilted UP 6.4 deg, accelerometer units
    plane = floor_from_gravity(up, CAM_H)
    assert plane.pitch_down_deg == pytest.approx(-6.4, abs=0.01) and plane.height == CAM_H
    sparse = _floor_depth(-6.4)                                  # floor at CAM_H, mostly no depth
    sparse[np.random.default_rng(1).random(sparse.shape) < 0.7] = np.nan     # ~70 % of it, like the real floor
    plane = floor_from_gravity(up, CAM_H + 0.03, sparse, F, F, CX, CY)
    assert plane.height == pytest.approx(CAM_H, abs=0.005)       # measured from what depth there is
    assert floor_from_gravity(up, CAM_H, np.full((H, W), np.nan, np.float32), F, F, CX, CY).height == CAM_H
    assert floor_from_gravity(np.array([0.0, 0.0, 9.8]), CAM_H) is None    # camera pointing at the ceiling
