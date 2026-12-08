"""loc_viz drawing (no ROS): renders with every layer filled, crops, expected-vs-found matching (8 Dec 2026)."""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

from sar_mission.loc_viz import Renderer, crop_quad, load_expected, nearest_target  # noqa: E402


def test_crop_and_nearest():
    img = np.zeros((360, 640, 3), np.uint8)
    img[100:200, 300:350] = 255
    tile = crop_quad(img, [[300, 100], [350, 100], [350, 200], [300, 200]], size=100)
    assert tile.shape == (100, 100, 3) and tile[50, 50].tolist() == [255, 255, 255]
    targets = [{'class': 'INJURED', 'x': 0, 'y': 0, 'map_x': 1.0, 'map_y': 1.0},
               {'class': 'SAFE', 'x': 0, 'y': 0, 'map_x': 1.1, 'map_y': 1.0}]
    t, d = nearest_target({'class': 'injured', 'x': 1.3, 'y': 1.4}, targets)
    assert t['class'] == 'INJURED' and d == pytest.approx(0.5)
    assert nearest_target({'class': 'THREAT', 'x': 0, 'y': 0}, targets) is None


def test_render_everything(tmp_path):
    from sar_mission.cone_landmarks import DEFAULT_CONES
    from sar_mission.skyline import load_heightmap
    from sar_mission.zone_landmarks import load_zone_centres
    r = Renderer(load_heightmap(), DEFAULT_CONES, load_zone_centres(''))
    now = 1000.0
    r.ekf = dict(pose=[0.5, -1.0, math.radians(80)], std=0.2, state='lost',
                 hyps=[[0.5, -1.0, 1.4, 0.7], [1.5, 2.0, 0.1, 0.3]])
    r.amcl = (0.7, -1.2, 1.3, 0.3)
    r.trail.extend([(0.0, -4.0), (0.3, -2.0), (0.5, -1.0)])
    r.fixes.append((now - 2, 'cones', 0.5, -1.0, 1.4, 1))
    r.fixes.append((now - 5, 'skyline', 0.55, -1.05, 1.4, 1))
    r.sightings.append((now, 'INJURED', 1.0, 2.0))
    r.targets = [{'class': 'INJURED', 'x': 0, 'y': 0, 'map_x': 1.0, 'map_y': 2.0, 'observations': 4}]
    r.expected = [{'class': 'INJURED', 'x': 1.2, 'y': 2.1}, {'class': 'THREAT', 'x': -2.0, 'y': 3.0}]
    img = np.full((360, 640, 3), 120, np.uint8)
    dets = [dict(label='INJURED', score=0.91, quad=[[300, 100], [350, 100], [350, 200], [300, 200]], dist=1.8)]
    r.frame = (img, dets, now - 0.5)
    r.gallery.append((crop_quad(img, dets[0]['quad']), 'INJURED', 0.91, 1.8, now, 'added'))
    out = r.render(now)
    assert out.shape[0] == r.H + 48 and out.shape[1] == r.W + 640
    cv2.imwrite(str(tmp_path / 'viz.jpg'), out)


def test_load_expected(tmp_path):
    p = tmp_path / 'e.json'
    p.write_text('[{"class": "SAFE", "x": 1, "y": 2}, {"bad": 1}]')
    assert load_expected(str(p)) == [{'class': 'SAFE', 'x': 1, 'y': 2}]
    assert load_expected(str(tmp_path / 'missing.json')) == []
