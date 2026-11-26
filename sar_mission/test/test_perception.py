"""Poster recognition and exit star on the real challenge posters (targets/). Run: python3 -m pytest test"""

import os

import cv2
import numpy as np
import pytest

from sar_mission.exit_star import ExitLatch, detect_star_on_poster, detect_stars
from sar_mission.target_matcher import TargetMatcher, class_from_filename, depth_at, pixel_to_camera

TARGETS = os.path.join(os.path.dirname(__file__), '..', 'targets')
POSTERS = sorted(f for f in os.listdir(TARGETS) if f.endswith('.jpg'))


@pytest.fixture(scope='module')
def matcher():
    return TargetMatcher(TARGETS)


def scene(poster: str, height_px: int, tilt_deg: float = 30.0, seed: int = 0):
    """The poster pasted into a 1280x720 frame, seen at an angle, slightly blurred/noisy/darker, JPEG'd."""
    rng = np.random.default_rng(seed)
    ref = cv2.imread(os.path.join(TARGETS, poster))
    h, w = ref.shape[:2]
    s = height_px / max(h, w)
    tw, th = w * s, h * s
    cx, cy = rng.uniform(tw, 1280 - tw), rng.uniform(th / 2 + 5, 720 - th / 2 - 5)
    k = np.cos(np.radians(tilt_deg))
    d = (1 - k) * th * 0.3
    dst = np.float32([[cx - tw * k / 2, cy - th / 2 + d], [cx + tw * k / 2, cy - th / 2],
                      [cx + tw * k / 2, cy + th / 2], [cx - tw * k / 2, cy + th / 2 - d]])
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), dst)
    img = np.full((720, 1280, 3), 140, np.uint8)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (1280, 720)) > 0
    img[mask] = cv2.warpPerspective(ref, M, (1280, 720))[mask]
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    img = np.clip(img * rng.uniform(0.7, 1.1) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1], 1), dst


def test_all_15_posters_loaded_with_classes(matcher):
    assert len(POSTERS) == 15
    assert {class_from_filename(p) for p in POSTERS} == {'SAFE', 'INJURED', 'HOSTAGE', 'THREAT'}
    expected = {p[5:-4] for p in POSTERS if 'Star)' not in p}
    expected = {'Normal Survivor' if '(no sign)' in n else n for n in expected}
    assert {r.name for r in matcher.refs} == expected


@pytest.mark.parametrize('poster', POSTERS)
def test_every_poster_recognised_with_right_class_and_location(matcher, poster):
    img, true_quad = scene(poster, height_px=200, tilt_deg=35, seed=POSTERS.index(poster))
    found = matcher.match(img)
    assert found, 'not recognised'
    assert found[0].label == class_from_filename(poster)
    assert np.linalg.norm(np.array(found[0].center) - true_quad.mean(axis=0)) < 15   # px


def test_small_poster_is_missed_rather_than_mislabelled(matcher):
    """At long range we may not recognise a poster, but we must never give it the wrong class."""
    for i, poster in enumerate(POSTERS):
        for m in matcher.match(scene(poster, height_px=100, seed=100 + i)[0]):
            assert m.label == class_from_filename(poster), poster


def test_no_posters_in_clutter(matcher):
    rng = np.random.default_rng(7)
    noise = np.clip(rng.normal(130, 40, (720, 1280, 3)), 0, 255).astype(np.uint8)
    blobs = np.full((720, 1280, 3), 120, np.uint8)
    for _ in range(40):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.rectangle(blobs, tuple(int(v) for v in rng.integers(0, 1280, 2)),
                      tuple(int(v) for v in rng.integers(0, 720, 2)), c, -1)
    assert matcher.match(noise) == [] and matcher.match(blobs) == []


def test_two_posters_in_one_frame(matcher):
    a, _ = scene('A3 - Threat 4.jpg', 220, tilt_deg=10, seed=1)
    b, _ = scene('A3 - Injured.jpg', 220, tilt_deg=10, seed=2)
    img = np.hstack([a[:, 320:960], b[:, 320:960]])
    labels = {m.label for m in matcher.match(img)}
    assert labels <= {'THREAT', 'INJURED'} and len(labels) >= 1


@pytest.mark.parametrize('colour', ['RED', 'BLUE', 'YELLOW', 'GREEN'])
def test_exit_star_colour_on_survivor_poster(matcher, colour):
    poster = next(p for p in POSTERS if f'({colour} Star)' in p)
    img, _ = scene(poster, height_px=220, tilt_deg=30)
    stars = detect_stars(img)
    assert stars and stars[0].colour == colour.lower()
    matches = matcher.match(img)
    assert matches and matches[0].label == 'SAFE'
    ps = detect_star_on_poster(img, matches[0].quad)
    assert ps is not None and ps.colour == colour.lower()


def test_no_star_on_plain_survivor_poster(matcher):
    img, _ = scene('A3 - Normal Survivor (no sign).jpg', height_px=220, tilt_deg=25)
    matches = matcher.match(img)
    assert matches and matches[0].label == 'SAFE'
    assert detect_star_on_poster(img, matches[0].quad) is None


def test_no_star_on_other_posters():
    for poster in POSTERS:
        if 'Star' not in poster:
            assert detect_stars(cv2.imread(os.path.join(TARGETS, poster))) == [], poster


def test_exit_latch_needs_consistent_sightings():
    star = detect_stars(cv2.imread(os.path.join(TARGETS, 'A3 - Normal Survivor (RED Star).jpg')))
    latch = ExitLatch(window=5, required=3)
    assert latch.update(star) is None and latch.update([]) is None and latch.update(star) is None
    assert latch.update(star) == 'red'
    assert latch.update([]) == 'red'                       # latched


def test_depth_lookup_and_back_projection():
    depth = np.full((360, 640), np.nan, np.float32)
    depth[100:200, 300:400] = 2.0                           # poster region at 2 m (depth at half res)
    quad = np.float32([[600, 200], [800, 200], [800, 400], [600, 400]])   # in the 1280x720 RGB image
    z = depth_at(depth, quad, scale=0.5)
    assert z == pytest.approx(2.0)
    p = pixel_to_camera(350, 150, z, 300.0, 300.0, 320.0, 180.0)
    assert p == pytest.approx([0.2, -0.2, 2.0])
    assert depth_at(np.full((360, 640), np.nan, np.float32), quad, 0.5) is None
