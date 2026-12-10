"""10 Dec tours: orange cones were read as red zone mats (every 'red mat' sighting), the bird's-eye grid's own
+-2 m border made side mats 'cut off', and red lines under cones made the base distance unusable."""
import math

import numpy as np

from sar_mission import cone_landmarks as cl
from sar_mission import zone_landmarks as zl
from sar_mission.depth_scan import FloorPlane

K = [266.3, 0.0, 318.4, 0.0, 266.3, 186.0, 0.0, 0.0, 1.0]
W, H = 640, 360
FLOOR = FloorPlane.level(0.143)


def paint_floor_rect(img, f0, f1, l0, l1, bgr):
    """Fill the floor rectangle fwd f0..f1, left l0..l1 (m) in the image."""
    vv, uu = np.mgrid[0:H, 0:W]
    f, l = zl.pixels_to_ground(uu.astype(float), vv.astype(float), K, FLOOR)
    with np.errstate(invalid='ignore'):
        img[(f >= f0) & (f <= f1) & (l >= l0) & (l <= l1)] = bgr


RED = (20, 20, 220)        # BGR: H ~0, S high
ORANGE_CONE = (0, 80, 240)  # H ~10 in OpenCV units -> inside the red box


def test_upright_red_blob_is_not_a_mat_but_a_flat_one_is():
    img = np.full((H, W, 3), (120, 160, 190), np.uint8)       # wood-ish
    hz = int(zl.horizon_row(K, FLOOR))
    img[hz - 60:hz + 40, 200:230] = RED                        # a 'cone' standing through the horizon
    paint_floor_rect(img, 1.2, 2.2, -1.0, -0.25, RED)          # a flat mat to the right
    s, _ = zl.analyse_frame(img, K, FLOOR, colours=['red'], max_range=3.0)
    assert len(s) == 1 and s[0].left < 0                       # only the mat, not the cone
    raw = zl.drop_standing(zl.zone_mask(__import__('cv2').cvtColor(img, __import__('cv2').COLOR_BGR2HSV), 'red'),
                           K, FLOOR)
    assert not raw[hz - 60:hz + 40, 205:225].any()


def test_side_mat_is_whole_with_the_wider_grid():
    img = np.full((H, W, 3), (120, 160, 190), np.uint8)
    paint_floor_rect(img, 1.9, 2.5, 1.3, 2.05, RED)            # whole in the image, past the old +-2.0 m grid
    s, _ = zl.analyse_frame(img, K, FLOOR, colours=['red'], max_range=3.0)
    assert len(s) == 1 and s[0].complete


def test_drop_standing_keeps_a_flat_mask():
    m = np.zeros((H, W), np.uint8)
    m[300:340, 100:300] = 255
    assert (zl.drop_standing(m, K, FLOOR) == m).all()


def _sighting(r_top, r_base, r=None):
    r = r_top if r is None else r
    return cl.ConeSighting(r, 0.0, r_top, r_base, 320.0, 100.0, 250.0, 150.0, True)


def test_cone_tip_only_within_range():
    s = _sighting(2.3, 1.6, 2.2)
    assert not cl.cone_ok(s)[0]
    ok, why = cl.cone_ok(s, tip_only_range=2.5)
    assert ok and why.startswith('clean (tip only')
    t = cl.tip_only(s)
    assert math.isclose(t.range, 2.3, rel_tol=1e-6) and math.isclose(math.atan2(t.left, t.fwd), 0.0, abs_tol=1e-9)
    assert not cl.cone_ok(_sighting(3.2, 2.3), tip_only_range=2.5)[0]      # too far for the tip alone
    assert cl.cone_ok(_sighting(2.0, 2.05))[1] == 'clean'


def test_base_stops_above_a_floor_line():
    blob = np.zeros((60, 80), bool)
    blob[0:40, 35:45] = True             # cone body (10 px wide)
    blob[40:46, 0:80] = True             # a red floor line, 80 px wide, touching the base
    v = cl._base_above_line(blob, 0, 0, 40.0, 0.0, 45.0, max_run_px=20.0)
    assert v == 39.0
