"""Red cones as landmarks (cone_landmarks.py): detection on synthetic frames with the real camera + floor calibration,
matching, pose, decisions (8 Dec 2026)."""
import json
import math
import os

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

from sar_mission.cone_landmarks import (CONE_BASE_R, CONE_HEIGHT, DEFAULT_CONES, ConeSighting, cone_decision,  # noqa
                                        cone_ok, detect_cones, load_cones, localise_from_cones, match_cones,
                                        pairs_consistent, pose_from_cones, project, to_arena)
from sar_mission.depth_scan import FloorPlane  # noqa: E402
from sar_mission.zone_landmarks import ground_to_pixels  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), 'data')
K = json.load(open(os.path.join(DATA, 'zone_green_20261208_info.json')))['info']['K']
FLOOR = FloorPlane.from_dict(json.load(open(os.path.join(DATA, 'floor_calib_20261208.json'))))
W, H = 640, 360
WOOD, RED = (95, 150, 205), (40, 30, 200)


def floor_img():
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (225, 225, 228)                                   # white walls above the horizon
    v = np.arange(H)[:, None]
    from sar_mission.zone_landmarks import horizon_row
    img[(v > horizon_row(K, FLOOR)).repeat(W, 1)] = WOOD
    return img


def draw_cone(img, fwd, left, height=CONE_HEIGHT, plate=0.35, body_r=0.13):
    """The silhouette of a cone (square base plate 3 cm thick + round body) standing at (fwd, left)."""
    pts = []
    for z in (0.0, 0.03):
        for dx in (-plate / 2, plate / 2):
            for dy in (-plate / 2, plate / 2):
                pts.append(project(fwd + dx, left + dy, z, K, FLOOR))
    for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):
        pts.append(project(fwd + body_r * math.cos(a), left + body_r * math.sin(a), 0.03, K, FLOOR))
    pts.append(project(fwd, left, height, K, FLOOR))
    hull = cv2.convexHull(np.array(pts, np.float32)).astype(np.int32)
    cv2.fillPoly(img, [hull], RED)


def draw_floor_quad(img, corners, colour):
    f, lft = np.array(corners, float).T
    u, v, ok = ground_to_pixels(f, lft, K, FLOOR)
    cv2.fillPoly(img, [np.stack([u, v], 1).astype(np.int32)], colour)


@pytest.mark.parametrize('fwd,left,tol', [(1.5, 0.2, 0.05), (2.5, -0.6, 0.06), (3.5, 0.8, 0.1)])
def test_detects_a_cone_and_its_distance(fwd, left, tol):
    img = floor_img()
    draw_cone(img, fwd, left)
    s = detect_cones(img, K, FLOOR)
    assert len(s) == 1
    s = s[0]
    assert s.complete and math.hypot(s.fwd - fwd, s.left - left) < tol, (s.fwd, s.left)
    assert abs(math.degrees(s.bearing - math.atan2(left, fwd))) < 1.0
    ok, why = cone_ok(s)
    assert ok, why


def test_flat_red_mat_and_lines_are_not_cones():
    img = floor_img()
    draw_floor_quad(img, [(1.0, -1.5), (1.0, 1.5), (1.05, 1.5), (1.05, -1.5)], RED)        # a court line
    draw_floor_quad(img, [(1.5, 0.3), (1.5, 1.0), (2.3, 1.0), (2.3, 0.3)], RED)            # a red mat
    assert detect_cones(img, K, FLOOR) == []


def test_thin_red_post_is_not_a_cone():
    img = floor_img()
    u, v = project(1.5, 0.3, 0.0, K, FLOOR)
    ut, vt = project(1.5, 0.3, 1.2, K, FLOOR)
    cv2.line(img, (int(u), int(v)), (int(ut), int(vt)), RED, 8)             # a door frame / pole
    assert detect_cones(img, K, FLOOR) == []


def test_cone_on_a_red_line_keeps_its_tip_distance():
    img = floor_img()
    draw_floor_quad(img, [(1.9, -2.0), (1.9, 2.0), (1.95, 2.0), (1.95, -2.0)], RED)        # line under the base
    draw_cone(img, 2.0, 0.0)
    s = detect_cones(img, K, FLOOR)
    assert len(s) == 1 and abs(s[0].range_top - 2.0) < 0.06


def test_cone_cut_off_by_the_image_edge_is_not_used():
    img = floor_img()
    draw_cone(img, 1.2, 1.4)                                    # half off the left edge (~50 deg)
    s = detect_cones(img, K, FLOOR)
    assert s and not cone_ok(s[0])[0]


def sighting(fwd, left):
    r = math.hypot(fwd, left)
    return ConeSighting(fwd, left, r, r, 0.0, 0.0, 0.0, 50.0, True)


def view(pose, cones):
    """What the car at pose sees of the given arena points (car frame)."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return [sighting(c * (cx - x) + s * (cy - y), -s * (cx - x) + c * (cy - y)) for cx, cy in cones]


def test_two_cones_give_position_and_heading():
    truth = (-1.0, -1.0, math.radians(60))
    seen = view(truth, [DEFAULT_CONES['cone_l'], DEFAULT_CONES['cone_r']])
    est = (-0.7, -1.2, math.radians(70))                        # AMCL 0.36 m and 10 deg off
    m = match_cones(seen, est, DEFAULT_CONES)
    assert sorted(n for _, n, _ in m) == ['cone_l', 'cone_r'] and pairs_consistent(m)
    x, y, yaw, from_cones, rms = pose_from_cones(m, est[2])
    assert from_cones and math.hypot(x - truth[0], y - truth[1]) < 1e-6 and abs(yaw - truth[2]) < 1e-6 and rms < 1e-6


def test_one_cone_uses_the_heading_prior():
    truth = (0.5, 2.0, math.radians(150))
    m = match_cones(view(truth, [DEFAULT_CONES['cone_fl']]), (0.4, 2.2, truth[2]), DEFAULT_CONES)
    x, y, yaw, from_cones, _ = pose_from_cones(m, truth[2])
    assert not from_cones and math.hypot(x - truth[0], y - truth[1]) < 1e-6


def test_far_off_estimate_matches_nothing_and_swapped_pairs_are_caught():
    truth = (-1.0, -1.0, math.radians(60))
    seen = view(truth, [DEFAULT_CONES['cone_l'], DEFAULT_CONES['cone_r']])
    assert match_cones(seen, (2.0, 3.0, 0.0), DEFAULT_CONES) == []
    a, b = seen
    wrong = [(a, 'cone_l', DEFAULT_CONES['cone_l']), (b, 'cone_br', DEFAULT_CONES['cone_br'])]
    assert not pairs_consistent(wrong)


def test_cone_decision():
    assert cone_decision((0, 0), 0.2, (0.1, 0), 2, 0.05)[0] == 'keep'
    assert cone_decision((0, 0), 0.2, (0.8, 0), 2, 0.05)[0] == 'reset'
    assert cone_decision((0, 0), 0.8, (0.1, 0), 1, 0.0)[0] == 'reset'
    assert cone_decision((0, 0), 2.0, (0.1, 0), 2, 0.05)[0] == 'restart'
    assert cone_decision((0, 0), 2.0, (0.1, 0), 2, 0.6)[0] == 'keep'          # cones don't fit together


def test_load_cones(tmp_path):
    assert load_cones('') == DEFAULT_CONES
    p = tmp_path / 'obstacles.json'
    p.write_text(json.dumps({'obstacles': [{'id': 'cone0', 'kind': 'cone', 'centre_arena': [1, 2]},
                                           {'id': 'object1', 'kind': 'object', 'centre_arena': [0, 0]}]}))
    assert load_cones(str(p)) == {'cone0': (1, 2)}


def test_two_cones_localise_even_with_the_estimate_far_off():
    truth = (-1.0, -1.0, math.radians(60))
    seen = view(truth, [DEFAULT_CONES['cone_l'], DEFAULT_CONES['cone_r']])
    for prior in ((-1.8, -0.2, math.radians(75)), (0.0, -1.5, math.radians(40))):     # ~1.1 m and 15-20 deg off
        x, y, yaw, rms, m = localise_from_cones(seen, DEFAULT_CONES, prior)
        assert math.hypot(x - truth[0], y - truth[1]) < 1e-6 and abs(yaw - truth[2]) < 1e-6
        assert sorted(n for _, n, _ in m) == ['cone_l', 'cone_r']
    # the mirror pose (other side of the pair, facing back) also fits two cones: the prior picks between them
    x, y, yaw, _, _ = localise_from_cones(seen, DEFAULT_CONES, (0.5, 3.0, math.radians(-120)))
    assert math.hypot(x - truth[0], y - truth[1]) > 1.0


def test_three_cones_are_unambiguous():
    truth = (0.3, -3.5, math.radians(95))
    seen = view(truth, [DEFAULT_CONES['cone_br'], DEFAULT_CONES['cone_r'], DEFAULT_CONES['cone_fl']])
    x, y, yaw, rms, m = localise_from_cones(seen, DEFAULT_CONES, (2.5, 0.0, 0.0))          # prior way off
    assert math.hypot(x - truth[0], y - truth[1]) < 1e-6 and abs(yaw - truth[2]) < 1e-6


def test_cone_fix_std_grows_with_range():
    import math as _m
    from types import SimpleNamespace as _NS
    from sar_mission.cone_landmarks import cone_fix_std
    near = [(_NS(range=1.0), 'a', (0.0, 0.0)), (_NS(range=1.2), 'b', (2.0, 0.0))]
    far = [(_NS(range=1.0), 'a', (0.0, 0.0)), (_NS(range=3.5), 'b', (2.0, 0.0))]
    (pn, yn), (pf, yf) = cone_fix_std(near), cone_fix_std(far)
    assert pn < 0.15 and _m.degrees(yn) < 3
    assert 0.5 < pf < 0.8 and _m.degrees(yf) > 10                 # 9 Dec: 0.65 m short at 3.49 m
    p1, y1 = cone_fix_std(far[1:])
    assert p1 > pf and _m.isclose(_m.degrees(y1), 15)
