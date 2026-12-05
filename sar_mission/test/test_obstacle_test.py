"""obstacle_test verdicts (the ROS part runs on the car). Run from the package folder: python3 -m pytest test"""

import math

import numpy as np

from sar_mission.obstacle_test import append_row, front_nearest, judge, median_nearest, print_summary

INF = math.inf


def near(depth=INF, end=INF, colour=INF):
    return {'depth': depth, 'floor end': end, 'floor colour': colour, 'combined': min(depth, end, colour)}


def test_front_nearest_only_looks_straight_ahead():
    angles = np.radians([-40, -8, 0, 8, 40])
    assert front_nearest(np.array([0.3, 2.0, 1.5, INF, 0.2]), angles) == 1.5
    assert front_nearest(np.array([0.3, INF, INF, INF, 0.2]), angles) == INF


def test_median_needs_the_check_to_see_it_most_of_the_time():
    frames = [near(depth=1.0), near(depth=1.02), near(), near(), near()]
    assert median_nearest(frames)['depth'] == INF
    assert median_nearest(frames[:3])['depth'] == 1.02


def test_verdicts():
    assert judge('wall', 1.0, near(end=1.05))[0] == 'PASS'
    v, note = judge('wall', 2.0, near(end=2.1, colour=2.2))
    assert v == 'PASS' and 'floor end' in note and 'floor colour' in note
    assert judge('box', 1.0, near())[0] == 'MISS'
    assert judge('box', 1.0, near(depth=1.4))[0] == 'MISS'                 # seen too late
    v, note = judge('glass', 2.0, near(colour=1.2))
    assert v == 'EARLY' and 'floor colour' in note
    assert judge('wall', 3.0, near(end=3.4))[0] == 'PASS'                  # 15 % of 3 m = 0.45
    assert judge('open', 0.0, near(end=2.6))[0] == 'PASS'
    v, note = judge('open', 0.0, near(colour=0.8))
    assert v == 'PHANTOM' and 'floor colour' in note


def test_summary(tmp_path, capsys):
    p = str(tmp_path / 'o.csv')
    for what, d, v in (('wall', 1.0, 'PASS'), ('box', 0.5, 'MISS')):
        append_row(p, {'time': 't', 'what': what, 'dist_m': d, 'verdict': v, 'depth': '-', 'floor end': '1.02',
                       'floor colour': '-', 'combined': '1.02', 'frames': 15, 'note': ''})
    print_summary(p)
    out = capsys.readouterr().out
    assert '1/2 pass' in out and out.index('box') < out.index('wall')
