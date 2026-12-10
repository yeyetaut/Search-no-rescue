"""Zone mats as landmarks (zone_landmarks.py): projection, detection, pose from a sighting, reset gate (8 Dec 2026)."""
import json
import math
import os

import numpy as np
import pytest

from sar_mission.depth_scan import FloorPlane
from sar_mission.zone_landmarks import (ZONE_HSV, CentreEstimator, FixAgreement, OnMat, analyse_frame,
                                        car_pose_from_sighting, car_pose_on_mat, clean_sighting, detect_zones,
                                        ground_to_pixels, heading_from_edges, horizon_row, implied_zone_centre,
                                        load_zone_centres, on_mat_decision, pixels_to_ground, reset_decision,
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
    assert 0.55 < s.area_m2 < 0.85        # 0.64 m2; ~10 % high at 2 m (one image row is ~10 cm of floor there)
    assert s.edge_angle is not None
    d = (s.edge_angle - math.radians(yaw_deg)) % (math.pi / 2)
    assert min(d, math.pi / 2 - d) < math.radians(4)


RED_BGR = (40, 40, 200)


def paint_floor(img, floor, where, colour):
    """Paint floor cells where(fwd, left) -> bool in a rendered frame."""
    us, vs = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    f, l = pixels_to_ground(us, vs, K, floor)
    on = np.isfinite(f)
    sel = np.zeros(on.shape, bool)
    sel[on] = where(f[on], l[on])
    img[sel] = colour
    return img


def test_ground_to_pixels_inverts_pixels_to_ground():
    floor = tilted_floor()
    u = np.array([100.0, 318.0, 600.0]); v = np.array([250.0, 300.0, 355.0])
    f, l = pixels_to_ground(u, v, K, floor)
    u2, v2, ok = ground_to_pixels(f, l, K, floor)
    assert ok.all() and np.allclose(u2, u, atol=1e-6) and np.allclose(v2, v, atol=1e-6)


def test_mat_with_tape_joined_on_is_still_a_clean_mat():
    """8 Dec: the red mat's blob took in the red floor tape (fill 0.57-0.67, area up to 1.8 m^2). In the top-down
    view the 5 cm tape is opened away and the mat comes out clean."""
    floor = tilted_floor()
    for centre in ((1.3, 0.2), (1.8, -0.4)):
        img = render_mat(floor, centre, 0.8, 0.0, colour=RED_BGR)
        cf, cl = centre
        paint_floor(img, floor, lambda f, l: (np.abs(l - (cl + 0.4)) < 0.025) & (f > cf - 1.5) & (f < cf + 1.5), RED_BGR)
        paint_floor(img, floor, lambda f, l: (np.abs(f - (cf - 0.4)) < 0.025) & (l > cl - 1.6) & (l < cl + 1.6), RED_BGR)
        s = [z for z in detect_zones(img, K, floor) if z.colour == 'red']
        assert len(s) == 1, centre
        s = s[0]
        assert s.complete and s.fill >= 0.8 and 0.5 < s.area_m2 < 0.85, (centre, s)
        assert abs(s.fwd - cf) < 0.1 and abs(s.left - cl) < 0.06, (centre, s)
        assert clean_sighting(s)[0]


def test_standing_on_a_mat():
    floor = tilted_floor()
    img = render_mat(floor, (0.45, 0.05), 0.8)                  # the mat runs under the camera's near view
    sightings, on = analyse_frame(img, K, floor)
    assert on is not None and on.colour == 'green' and on.fraction > 0.9
    assert 0.2 < on.strip_fwd < 0.6
    assert all(not s.complete for s in sightings)                # its centre can't be seen: not a sighting fix
    # just tape across the floor in front of the car: not a mat
    img2 = render_mat(floor, (1.5, 0.0), 0.0)
    paint_floor(img2, floor, lambda f, l: np.abs(f - 0.35) < 0.025, RED_BGR)
    assert analyse_frame(img2, K, floor)[1] is None
    # a mat further ahead: not standing on it
    assert analyse_frame(render_mat(floor, (1.5, 0.0), 0.8), K, floor)[1] is None


def test_on_mat_pose_and_decision():
    on = OnMat('green', 0.95, 0.4)
    x, y = car_pose_on_mat(on, (-2.81, 4.33), math.radians(90))     # facing +y: the camera is 0.4 m below the mat
    assert abs(x + 2.81) < 1e-9 and abs(y - 3.93) < 1e-9
    assert on_mat_decision((x, y), 0.3, (x + 0.5, y))[0] == 'keep'   # within half a mat or so: fine
    assert on_mat_decision((x, y), 0.3, (x + 1.2, y))[0] == 'reset'
    assert on_mat_decision((x, y), 2.0, (x, y))[0] == 'restart'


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


def sighting(rng=1.5, complete=True, fill=0.9, area=0.6, colour='blue'):
    return ZoneSighting(colour, rng, 0.0, area, 900, complete, None, fill)


def test_clean_sighting_rejects_what_misled_amcl_on_8_dec():
    assert clean_sighting(sighting())[0]
    assert not clean_sighting(sighting(complete=False))[0]                  # cut off by the image edge
    assert not clean_sighting(sighting(rng=2.7))[0]                         # far: heading error x range
    assert not clean_sighting(sighting(fill=0.6))[0]                        # mat merged with red tape
    assert not clean_sighting(sighting(area=1.78))[0]                       # ... too big for a mat
    assert not clean_sighting(sighting(area=0.2))[0]                        # a scrap of colour


def test_reset_decision():
    assert reset_decision((0, 0), 0.2, (0.2, 0), sighting())[0] == 'keep'   # confident and agrees
    assert reset_decision((0, 0), 0.2, (0.8, 0), sighting())[0] == 'reset'  # confident but wrong
    assert reset_decision((0, 0), 0.9, (0.1, 0), sighting())[0] == 'reset'  # unsure
    assert reset_decision((0, 0), 2.5, (0.1, 0), sighting())[0] == 'restart'  # lost: restart, don't reset in place
    for bad in (sighting(complete=False), sighting(rng=2.7), sighting(fill=0.6), sighting(area=1.78)):
        assert reset_decision((0, 0), 2.5, (3, 0), bad)[0] == 'keep'        # never from an unclean sighting


def test_fix_agreement_needs_n_consistent_fixes():
    a = FixAgreement(n=3, window=2.5, max_spread=0.2)
    assert a.add(0.0, 'red', 1.0, 2.0, 0.0) is None
    assert a.add(0.5, 'red', 1.05, 2.0, 0.02) is None
    got = a.add(1.0, 'red', 1.0, 2.05, -0.02)
    assert got is not None and abs(got[0] - 1.0167) < 1e-3 and abs(got[2]) < 0.01
    a.clear()
    a.add(0.0, 'red', 1.0, 2.0, 0.0); a.add(0.5, 'red', 1.8, 2.0, 0.0)     # one odd frame: no agreement
    assert a.add(1.0, 'red', 1.0, 2.0, 0.0) is None
    a.clear()
    a.add(0.0, 'red', 1.0, 2.0, 0.0); a.add(0.5, 'red', 1.0, 2.0, 0.0)
    assert a.add(4.0, 'red', 1.0, 2.0, 0.0) is None                         # too old: starts again
    a.clear()
    a.add(0.0, 'red', 1.0, 2.0, 0.0); a.add(0.5, 'blue', 1.0, 2.0, 0.0)     # other mat: starts again
    assert a.add(1.0, 'blue', 1.0, 2.0, 0.0) is None
    a.clear()
    a.add(0.0, 'red', 1.0, 2.0, math.radians(178)); a.add(0.5, 'red', 1.0, 2.0, math.radians(-178))
    got = a.add(1.0, 'red', 1.0, 2.0, math.pi)                              # headings across +-180 agree
    assert got is not None and abs(abs(got[2]) - math.pi) < 0.05


def test_centre_estimator_and_file(tmp_path):
    e = CentreEstimator(max_sd=0.2, min_n=3)
    assert not e.add('red', (-2.5, -4.6), 0.5)                              # AMCL unsure: not used
    for p in ((-2.5, -4.6), (-2.52, -4.58), (-2.48, -4.62), (-9.0, 9.0)):   # one outlier: the median ignores it
        assert e.add('red', p, 0.1)
    est = e.estimates()['red']
    assert est['ready'] and est['n'] == 4 and abs(est['x'] + 2.51) < 0.02 and abs(est['y'] + 4.59) < 0.02
    path = tmp_path / 'centres.json'
    path.write_text(json.dumps({'red': est, 'blue': [2.7, 4.2], 'junk': 'x'}))
    z = load_zone_centres(str(path))
    assert z['red'] == (est['x'], est['y']) and z['blue'] == (2.7, 4.2)
    assert z['green'] == (-2.81, 4.33)                                      # not in the file: default
    assert load_zone_centres(str(tmp_path / 'missing.json'))['red'] == (-2.81, -4.33)


def test_real_green_frame_8_dec():
    """The 8 Dec frame near green: the teal mat in the far corner, red wall lines, white walls."""
    img = cv2.imread(os.path.join(DATA, 'zone_green_20261208.jpg'))
    K8 = json.load(open(os.path.join(DATA, 'zone_green_20261208_info.json')))['info']['K']
    floor = FloorPlane.from_dict(json.load(open(os.path.join(DATA, 'floor_calib_20261208.json'))))
    s = detect_zones(img, K8, floor)
    assert [z.colour for z in s] == ['green']                   # the red wall lines are not a red zone
    g = s[0]
    assert g.complete and 1.5 < g.range < 2.3 and 0.4 < g.area_m2 < 0.9 and g.fill >= 0.75
    assert clean_sighting(g)[0]                                 # usable for a fix now (it was 1.95 m away)
    assert g.fwd > 0 and g.left < 0                             # ahead, to the right


def test_zone_hsv_has_all_four_colours():
    assert set(ZONE_HSV) == {'green', 'blue', 'red', 'yellow'}


def test_revive_pose_prefers_a_fresh_ekf_pose():
    """10 Dec run 1: AMCL was revived at a minutes-old confident pose and sat 4.8 m off; use the EKF when fresh."""
    from sar_mission.zone_landmarks import revive_pose
    fs = {'pose': [1.0, -2.0, 0.5], 'std': 0.3, 'yaw_std': 0.05, 'state': 'ok'}
    last_good = (-2.14, -2.87, -1.2, 0.0)
    pose, src = revive_pose(fs, 0.5, last_good, 0.3, fix_sd=0.15)
    assert src.startswith('EKF') and pose[:3] == (1.0, -2.0, 0.5)
    assert pose[4] == 0.3                                   # the EKF's own spread, not tighter
    # stale or lost EKF: the last confident AMCL pose, turned by the odometry since
    for fs2, age in ((fs, 5.0), (dict(fs, state='lost'), 0.5), (None, 0.0)):
        pose, src = revive_pose(fs2, age, last_good, 0.3, fix_sd=0.15)
        assert src.startswith('last confident') and abs(pose[2] - (-0.9)) < 1e-9
    assert revive_pose(None, 0.0, None, None, 0.15)[0] is None
