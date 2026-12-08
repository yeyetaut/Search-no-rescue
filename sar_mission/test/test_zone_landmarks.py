"""Zone mats as landmarks (zone_landmarks.py): projection, detection, pose from a sighting, reset gate (8 Dec 2026)."""
import json
import math
import os

import numpy as np
import pytest

from sar_mission.depth_scan import FloorPlane
from sar_mission.zone_landmarks import (ZONE_HSV, car_pose_from_sighting, detect_zones, heading_from_edges,
                                        horizon_row, implied_zone_centre, pixels_to_ground, should_reset,
                                        ZoneSighting)

cv2 = pytest.importorskip('cv2')

DATA = os.path.join(os.path.dirname(__file__), 'data')
K = [266.3, 0.0, 318.4, 0.0, 266.3, 186.0, 0.0, 0.0, 1.0]       # the ZED at 640 x 360 (8 Dec)
W, H = 640, 360
WOOD_BGR = (88, 138, 146)                                       # ~H 21 S 113 V 146, as the court floor
TEAL_BGR = (95, 105, 40)                                        # ~H 83 S 147 V 105, as the green mat


def tilted_floor(height=0.148, pitch_up_deg=5.8):
    """Floor plane for a camera `pitch_up_deg` above level (the car's ZED looks ~6 deg up)."""
    a = math.radians(pitch_up_deg)
    # camera optical frame: y down, z forward. Tilting the camera up turns the floor's up-normal towards -z.
    return FloorPlane(np.array([0.0, -math.cos(a), -math.sin(a)]), height)


def render_mat(floor, centre_fl, size, yaw_rel=0.0, colour=TEAL_BGR):
    """Synthetic camera image: wood floor, one square mat at `centre_fl` (fwd, left) turned by yaw_rel."""
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (230, 230, 230)                                    # white wall above the horizon
    us, vs = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    f, l = pixels_to_ground(us, vs, K, floor)
    on_floor = np.isfinite(f)
    img[on_floor] = WOOD_BGR
    c, s = math.cos(-yaw_rel), math.sin(-yaw_rel)
    df, dl = f - centre_fl[0], l - centre_fl[1]
    mf, ml = c * df - s * dl, s * df + c * dl                   # into the mat's own axes
    inside = on_floor & (np.abs(mf) <= size / 2) & (np.abs(ml) <= size / 2)
    img[inside] = colour
    return img


def test_pixels_to_ground_round_trip_and_horizon():
    floor = tilted_floor()
    # straight down the optical axis' column: a pixel below the horizon lands ahead, centred
    f, l = pixels_to_ground(np.array([K[2]]), np.array([300.0]), K, floor)
    assert f[0] > 0 and abs(l[0]) < 1e-6
    # at/above the horizon: no floor
    hz = horizon_row(K, floor)
    f2, _ = pixels_to_ground(np.array([K[2], K[2]]), np.array([hz - 1, 10.0]), K, floor)
    assert np.all(np.isnan(f2))
    # left of the image centre is +left
    _, l3 = pixels_to_ground(np.array([100.0]), np.array([300.0]), K, floor)
    assert l3[0] > 0


@pytest.mark.parametrize('centre,yaw_deg', [((1.6, 0.0), 0.0), ((1.8, -0.7), 20.0), ((1.4, 0.5), -30.0)])
def test_detect_synthetic_mat_centre_and_edges(centre, yaw_deg):
    floor = tilted_floor()
    img = render_mat(floor, centre, 0.8, math.radians(yaw_deg))
    s = [z for z in detect_zones(img, K, floor) if z.colour == 'green']
    assert len(s) == 1
    s = s[0]
    assert s.complete
    assert abs(s.fwd - centre[0]) < 0.08 and abs(s.left - centre[1]) < 0.05
    assert 0.45 < s.area_m2 < 0.70        # reads low at range (outline half a pixel inside the mat): gate only
    assert s.edge_angle is not None
    d = (s.edge_angle - math.radians(yaw_deg)) % (math.pi / 2)
    assert min(d, math.pi / 2 - d) < math.radians(4)


def test_wood_floor_alone_is_not_a_zone():
    floor = tilted_floor()
    img = render_mat(floor, (1.5, 0.0), 0.0)                    # no mat at all
    assert detect_zones(img, K, floor) == []


def test_thin_red_floor_line_is_rejected_but_red_mat_found():
    floor = tilted_floor()
    red = (40, 40, 200)
    img = render_mat(floor, (1.5, 0.0), 0.0)
    us, vs = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    f, l = pixels_to_ground(us, vs, K, floor)
    img[np.isfinite(f) & (np.abs(f - 1.2) < 0.025)] = red      # a 5 cm red court line across the floor
    assert [z for z in detect_zones(img, K, floor) if z.colour == 'red'] == []
    img2 = render_mat(floor, (1.6, 0.3), 0.8, colour=red)
    assert [z.colour for z in detect_zones(img2, K, floor)] == ['red']


def test_mat_cut_off_by_image_edge_is_not_complete():
    floor = tilted_floor()
    img = render_mat(floor, (0.6, 0.0), 1.2)                    # close: runs off the bottom of the image
    s = detect_zones(img, K, floor, min_area=0.05)
    assert s and not s[0].complete and s[0].edge_angle is None


def test_heading_from_edges_picks_the_solution_near_the_prior():
    e = math.radians(20)                                        # mat edge seen 20 deg left of straight ahead
    for prior_deg, want_deg in ((-15, -20), (75, 70), (-100, -110), (170, 160)):
        got = math.degrees(heading_from_edges(e, math.radians(prior_deg)))
        assert abs((got - want_deg + 180) % 360 - 180) < 1e-6


def test_car_pose_from_sighting_inverts_implied_centre():
    s = ZoneSighting('green', 1.7, -0.8, 0.5, 900, True, math.radians(35), 0.9)
    zone = (-2.81, 4.33)
    prior = math.radians(-50)
    x, y, yaw, from_edges = car_pose_from_sighting(s, zone, prior)
    assert from_edges and abs(math.degrees(yaw) - (-35)) < 1e-6
    zx, zy = implied_zone_centre(s, (x, y), yaw)
    assert abs(zx - zone[0]) < 1e-9 and abs(zy - zone[1]) < 1e-9
    # edges too far from the prior: keep the prior heading
    x2, y2, yaw2, fe2 = car_pose_from_sighting(s, zone, math.radians(10))
    assert not fe2 and abs(yaw2 - math.radians(10)) < 1e-9


def test_should_reset_gate():
    s = ZoneSighting('blue', 1.5, 0.2, 0.6, 900, True, None, 0.9)
    assert should_reset((0, 0), 1.5, (0.1, 0), s)[0]                  # AMCL lost
    assert should_reset((0, 0), 0.2, (0.8, 0), s)[0]                  # AMCL confident but wrong
    assert not should_reset((0, 0), 0.2, (0.2, 0), s)[0]              # agree
    cut = ZoneSighting('blue', 1.5, 0.2, 0.6, 900, False, None, 0.9)
    assert not should_reset((0, 0), 1.5, (3, 0), cut)[0]              # never from a cut-off mat
    far = ZoneSighting('blue', 3.5, 0.0, 0.6, 900, True, None, 0.9)
    assert not should_reset((0, 0), 1.5, (3, 0), far)[0]              # nor from a far one


def test_real_green_frame_8_dec():
    """The 8 Dec frame near green: the teal mat in the far corner, red wall lines, white walls."""
    img = cv2.imread(os.path.join(DATA, 'zone_green_20261208.jpg'))
    K8 = json.load(open(os.path.join(DATA, 'zone_green_20261208_info.json')))['info']['K']
    floor = FloorPlane.from_dict(json.load(open(os.path.join(DATA, 'floor_calib_20261208.json'))))
    s = detect_zones(img, K8, floor)
    assert [z.colour for z in s] == ['green']                   # the red wall lines are not a red zone
    g = s[0]
    assert g.complete and 1.5 < g.range < 2.3 and 0.3 < g.area_m2 < 1.0
    assert g.fwd > 0 and g.left < 0                             # ahead, to the right


def test_zone_hsv_has_all_four_colours():
    assert set(ZONE_HSV) == {'green', 'blue', 'red', 'yellow'}
