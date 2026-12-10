"""Judges' answer format (11 Dec 2026): 'CLASS, x, y' in cm, origin at the red corner, x to yellow, y to green."""
import os

import yaml

from sar_mission.arena import answer_line, judges_xy

W, L = 6.38, 9.72


def test_corners_match_the_judges_numbers():
    # arena frame: court centre origin, red at -x/-y, yellow +x/-y, green -x/+y, blue +x/+y
    assert judges_xy(-W / 2, -L / 2, W, L) == (0.0, 0.0)                     # red corner
    x, y = judges_xy(W / 2, -L / 2, W, L)
    assert (round(x * 100), round(y * 100)) == (638, 0)                      # yellow
    x, y = judges_xy(-W / 2, L / 2, W, L)
    assert (round(x * 100), round(y * 100)) == (0, 972)                      # green
    x, y = judges_xy(W / 2, L / 2, W, L)
    assert (round(x * 100), round(y * 100)) == (638, 972)                    # blue


def test_zone_centres_land_in_their_corners():
    # the zones the run uses (mission.yaml; the code default zone_centers() has red/green swapped and is unused)
    cfg = os.path.join(os.path.dirname(__file__), '..', 'config', 'mission.yaml')
    params = yaml.safe_load(open(cfg))['sar_mission']['ros__parameters']
    assert params['answer_frame'] == 'court_corner'
    assert tuple(params['court_size']) == (W, L)
    zones = {z: params[f'zone_{z}'] for z in ('red', 'yellow', 'green', 'blue')}
    want = {'red': (False, False), 'yellow': (True, False), 'green': (False, True), 'blue': (True, True)}
    for name, (hi_x, hi_y) in want.items():
        x, y = judges_xy(*zones[name], W, L)
        assert 0 < x < W and 0 < y < L
        assert (x > W / 2) == hi_x and (y > L / 2) == hi_y, name


def test_line_format():
    assert answer_line('INJURED', 0.24, 0.37) == 'INJURED, 24, 37'
    assert answer_line('HOSTAGE', 1.304, 2.476) == 'HOSTAGE, 130, 248'
    assert answer_line('SAFE', 6.38, 9.72) == 'SAFE, 638, 972'


def test_off_court_answers_are_clamped_inside():
    # 10 Dec 16:12 session: THREAT at arena (3.74, -1.51) = 56 cm past the right wall
    x, y = judges_xy(3.74, -1.51, W, L, inset=0.05)
    assert answer_line('THREAT', x, y) == 'THREAT, 633, 335'
    x, y = judges_xy(-9.0, 9.0, W, L, inset=0.05)
    assert (round(x, 2), round(y, 2)) == (0.05, 9.67)
    assert judges_xy(0.37, -0.4, W, L, inset=0.05) == judges_xy(0.37, -0.4, W, L)   # inside: unchanged
