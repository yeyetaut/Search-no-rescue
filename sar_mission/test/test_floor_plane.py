"""Floor-plane fit + tilt-aware depth scan. Run from the package folder: python3 -m pytest test"""

import math

import numpy as np
import pytest

from sar_mission.depth_scan import FloorPlane, depth_to_scan, fit_floor_plane

H, W, F, CX, CY, CAM_H = 120, 160, 100.0, 80.0, 60.0, 0.25


def _floor_depth(pitch_down_deg, roll_deg=0.0, cam_h=CAM_H, noise=0.0, seed=0):
    """Depth image of a flat floor seen by a camera tilted down by pitch_down_deg."""
    p, r = math.radians(pitch_down_deg), math.radians(roll_deg)
    n = np.array([math.sin(r), -math.cos(p) * math.cos(r), -math.sin(p) * math.cos(r)])
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    ray = np.stack([(u - CX) / F, (v - CY) / F, np.ones_like(u)], axis=-1)   # z component = 1
    dot = ray @ n
    with np.errstate(divide='ignore'):
        depth = np.where(dot < -1e-6, -cam_h / dot, np.inf)
    if noise:
        depth = depth + np.random.default_rng(seed).normal(0, noise, depth.shape) * np.isfinite(depth)
    return depth.astype(np.float32)


def test_level_assumption_sees_tilted_floor_as_obstacle():
    depth = _floor_depth(3.0)
    ranges, _ = depth_to_scan(depth, F, F, CX, CY, CAM_H, row_step=1, col_step=4)
    assert np.isfinite(ranges).any(), 'the bug this module fixes: 3 deg tilt -> phantom obstacles'


@pytest.mark.parametrize('pitch, roll', [(0.0, 0.0), (3.0, 0.0), (8.0, 2.0), (-2.0, -1.5)])
def test_fit_recovers_tilt_and_height(pitch, roll):
    depth = _floor_depth(pitch, roll, cam_h=0.22, noise=0.005)
    floor = fit_floor_plane(depth, F, F, CX, CY, cam_height_guess=0.25)
    assert floor is not None
    assert floor.pitch_down_deg == pytest.approx(pitch, abs=0.5)
    assert floor.roll_deg == pytest.approx(roll, abs=0.5)
    assert floor.height == pytest.approx(0.22, abs=0.01)


def test_fitted_floor_removes_phantoms_but_keeps_wall():
    depth = _floor_depth(4.0, 1.0, noise=0.003)
    floor = fit_floor_plane(depth, F, F, CX, CY, CAM_H)
    ranges, angles = depth_to_scan(depth, F, F, CX, CY, CAM_H, row_step=1, col_step=4, floor=floor,
                                   min_points=3)
    assert np.all(np.isinf(ranges)), 'fitted floor alone must not be an obstacle'

    depth[:, 70:90] = np.minimum(depth[:, 70:90], 2.0)        # wall straight ahead, 2 m along the axis
    ranges, angles = depth_to_scan(depth, F, F, CX, CY, CAM_H, row_step=1, col_step=4, floor=floor,
                                   min_points=3)
    centre = np.argmin(np.abs(angles))
    assert ranges[centre] == pytest.approx(2.0, abs=0.1)
    assert np.isinf(ranges[0]) and np.isinf(ranges[-1])


def test_fit_ignores_box_in_view():
    depth = _floor_depth(3.0)
    depth[70:120, 60:100] = 1.0                                # box front face covering part of the floor
    floor = fit_floor_plane(depth, F, F, CX, CY, CAM_H)
    assert floor is not None and floor.pitch_down_deg == pytest.approx(3.0, abs=0.5)


def test_fit_rejects_frame_without_floor():
    wall = np.full((H, W), 1.5, dtype=np.float32)              # facing a wall, no floor visible
    assert fit_floor_plane(wall, F, F, CX, CY, CAM_H) is None
    assert fit_floor_plane(np.full((H, W), np.nan, dtype=np.float32), F, F, CX, CY, CAM_H) is None


def test_level_plane_matches_old_behaviour():
    lvl = FloorPlane.level(0.3)
    assert lvl.pitch_down_deg == 0.0 and lvl.roll_deg == 0.0
    fwd, right = lvl.ground_axes()
    assert np.allclose(fwd, [0, 0, 1]) and np.allclose(right, [1, 0, 0])


def test_calibrator_median_and_fallback():
    from sar_mission.depth_scan import FloorCalibrator
    cal = FloorCalibrator(CAM_H, frames=3, timeout=5.0)
    depth = _floor_depth(3.0, noise=0.003)
    assert not cal.add(depth, F, F, CX, CY, now=0.0) and not cal.add(depth, F, F, CX, CY, now=0.1)
    assert cal.add(depth, F, F, CX, CY, now=0.2) and not cal.fell_back
    assert cal.plane.pitch_down_deg == pytest.approx(3.0, abs=0.5)

    wall = FloorCalibrator(CAM_H, frames=3, timeout=1.0)                 # facing a wall: no floor
    w = np.full((H, W), 1.5, dtype=np.float32)
    assert not wall.add(w, F, F, CX, CY, now=0.0)
    assert wall.add(w, F, F, CX, CY, now=1.5) and wall.fell_back and wall.plane.pitch_down_deg == 0.0


def test_min_range_ignores_too_close_depth():
    depth = np.full((H, W), np.inf, dtype=np.float32)
    depth[40:80, 70:90] = 0.25                                          # closer than the ZED2 can measure
    r, _ = depth_to_scan(depth, F, F, CX, CY, CAM_H, row_step=1, col_step=4, min_points=3)
    assert np.isfinite(r).any()
    r, _ = depth_to_scan(depth, F, F, CX, CY, CAM_H, row_step=1, col_step=4, min_points=3, min_range=0.3)
    assert np.all(np.isinf(r))


def test_blind_fraction_flags_a_blocked_view():
    from sar_mission.depth_scan import blind_fraction
    clear = np.full((H, W), 2.0, dtype=np.float32)
    assert blind_fraction(clear) == 0.0
    blocked = np.full((H, W), np.nan, dtype=np.float32)
    assert blind_fraction(blocked) == 1.0
    close = np.full((H, W), 0.2, dtype=np.float32)                        # wall 20 cm away: below min depth
    assert blind_fraction(close, min_range=0.3) == 1.0
    too_close = np.full((H, W), -np.inf, dtype=np.float32)                 # ZED: -inf = closer than min depth
    assert blind_fraction(too_close) == 1.0
    far = np.full((H, W), np.inf, dtype=np.float32)                         # ZED: +inf = too far / no match
    assert blind_fraction(far) == 0.0                                       # open space, not a blocked view
