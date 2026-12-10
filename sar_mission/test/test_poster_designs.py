"""Poster designs (9 Dec): naming YOLO boxes by design, one target per design, snapping onto walls."""
import math
import os

import numpy as np
import pytest

from sar_mission.targets import TargetRegistry, is_design, snap_along_ray

cv2 = pytest.importorskip('cv2')
TARGETS = os.path.join(os.path.dirname(__file__), '..', 'targets')


def _poster_view(name, h=120, bg=90):
    """A frame with the reference poster stood upright at about 1.5 m, slightly blurred like the ZED's view."""
    img = cv2.imread(os.path.join(TARGETS, 'A3 - %s.jpg' % (name[:-2] if name.endswith(' 1') else name)))
    img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    w = int(h * img.shape[1] / img.shape[0])
    p = cv2.GaussianBlur(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), (3, 3), 0)
    frame = np.full((360, 640, 3), bg, np.uint8)
    frame[100:100 + h, 300:300 + w] = p
    return frame, (300 - 4, 100 - 4, 300 + w + 4, 100 + h + 4)


@pytest.mark.parametrize('name,label', [('Threat 2', 'THREAT'), ('Threat 3', 'THREAT'), ('Injured 1', 'INJURED'),
                                        ('Injured 2', 'INJURED'), ('Hostage 3', 'HOSTAGE')])
def test_design_matcher_names_a_clear_poster(name, label):
    from sar_mission.poster_designs import DesignMatcher
    m = DesignMatcher(TARGETS)
    frame, box = _poster_view(name)
    assert m.identify(frame, box, label) == name


def test_design_matcher_refuses_small_or_unclear_boxes():
    from sar_mission.poster_designs import DesignMatcher
    m = DesignMatcher(TARGETS)
    frame, box = _poster_view('Threat 2', h=30)
    assert m.identify(frame, box, 'THREAT') is None                    # too small to tell
    noise = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    assert m.identify(noise, (300, 100, 380, 220), 'THREAT') is None     # nothing like any design
    assert all(lab != 'SAFE' for _, lab, _ in m.refs)                   # SAFE designs come from the star


def test_is_design():
    assert is_design('Threat 2') and is_design('SAFE (BLUE Star)')
    assert not is_design('THREAT') and not is_design('SAFE') and not is_design('')


def test_one_target_per_design_however_far_the_depth_scatters():
    r = TargetRegistry(merge_radius=0.6, min_obs=1)
    a = r.add('THREAT', 0.8, 1.0, 1.0, 0.0, poster='Threat 2')
    b = r.add('THREAT', 0.8, 2.0, 1.0, 1.0, poster='Threat 2')         # 1 m off: still the same poster
    assert a is b and len(r.targets) == 1
    c = r.add('THREAT', 0.8, 1.1, 1.0, 2.0, poster='Threat 3')         # close, but another design
    assert c is not a
    d = r.add('THREAT', 0.8, 1.2, 1.0, 3.0, poster='THREAT')           # unnamed: nearest of its class
    assert d in (a, c) and len(r.targets) == 2


def test_distinct_drops_a_second_target_of_the_same_design_and_keeps_close_different_ones():
    r = TargetRegistry(merge_radius=0.6, min_obs=1, duplicate_radius=0.4, design_merge_radius=0.5)
    r.add('SAFE', 0.8, 0.0, 0.0, 0.0, poster='SAFE (BLUE Star)')
    r.add('SAFE', 0.8, 0.0, 0.0, 0.1, poster='SAFE (BLUE Star)')
    r.add('SAFE', 0.8, 3.0, 0.0, 1.0, poster='SAFE (BLUE Star)')       # beyond design_merge_radius: new target
    r.add('THREAT', 0.8, 0.2, 0.0, 2.0, poster='Threat 2')             # 0.2 m from it, but another design
    ds = r.distinct()                                                    # strict: one per design
    assert [t.design for t in ds].count('SAFE (BLUE Star)') == 1
    ds = r.distinct(keep_far_designs=True)                               # answers: the one 3 m away is kept (10 Dec)
    assert [t.design for t in ds].count('SAFE (BLUE Star)') == 2 and any(t.design == 'Threat 2' for t in ds)


def test_distinct_keeps_same_design_far_apart():
    """10 Dec: YOLO called two standees 6 m apart 'Threat 3'; both are answers."""
    r = TargetRegistry(min_obs=1)
    for i in range(5):
        r.add('THREAT', 0.9, 3.6, -1.8, float(i), poster='Threat 3', map_x=3.6, map_y=-1.8)
    for i in range(3):
        r.add('THREAT', 0.9, -1.6, 2.5, 10.0 + i, poster='Threat 3', map_x=-1.6, map_y=2.5)
    r.add('THREAT', 0.9, -1.0, 2.5, 20.0, poster='Threat 3', map_x=-1.0, map_y=2.5)   # 0.6 m away: same poster
    assert len(r.distinct()) == 1                                        # 'all found' count stays strict
    ds = r.distinct(keep_far_designs=True)
    assert len(ds) == 2 and all(t.design == 'Threat 3' for t in ds)
    assert len(r.answers(lambda x, y: (x, y))) == 2                      # both in the answer file


def test_snap_along_the_line_of_sight_onto_the_wall():
    wall = lambda x, y: x >= 3.0                                         # noqa: E731  wall face at x = 3
    p = snap_along_ray(2.7, 0.0, 0.0, 0.0, wall, max_shift=0.5)
    assert p is not None and abs(p[1]) < 1e-9 and 2.9 < p[0] < 3.0       # just in front of the face
    p = snap_along_ray(3.3, 0.3, 0.0, 0.0, wall, max_shift=0.5)         # depth too long: inside the wall
    assert p is not None and 2.85 < p[0] < 3.0 and abs(p[1] / p[0] - 0.3 / 3.3) < 1e-6   # same bearing
    assert snap_along_ray(2.0, 0.0, 0.0, 0.0, wall, max_shift=0.5) is None              # nothing close: unchanged


def test_registry_reports_snapped_map_positions():
    r = TargetRegistry(min_obs=1)
    r.add('INJURED', 0.9, 2.7, 0.0, 0.0, poster='Injured 1', map_x=2.7, map_y=0.0, map_seen_from=(0.0, 0.0))
    r.occupied = lambda x, y: x >= 3.0                                   # noqa: E731
    row = r.report()[0]
    assert 2.9 < row['map_x'] < 3.0 and row['snapped'] > 0.15 and row['design'] == 'Injured 1'
    (x, y, c), = r.answers(lambda x, y: (x, y))
    assert 2.9 < x < 3.0 and c == 'INJURED'
    assert math.isclose(r.targets[0].map_x, 2.7)                         # the sightings themselves are kept
