"""Exit star colour by majority vote over the run (11 Dec 2026): one star colour per run, others are misreads."""
import os

import yaml

from sar_mission.exit_star import ExitVotes, StarDetection


def star(c):
    return [StarDetection(c, (0, 0, 10, 10), (5, 5), 50.0, 0.9, 5)]


def test_no_decision_below_required():
    v = ExitVotes(required=5)
    for _ in range(4):
        v.add(star('red'))
    v.add([])
    assert v.decide() is None and v.sightings == 4


def test_early_misread_is_outvoted():
    # the old latch: 5 early 'green' misreads -> green for good. Here the true colour overtakes it.
    v = ExitVotes(required=5)
    for _ in range(5):
        v.add(star('green'))
    assert v.decide() == 'green'
    for _ in range(12):
        v.add(star('blue'))
    assert v.decide() == 'blue'
    assert v.summary() == 'blue 12, green 5'


def test_tie_goes_to_first_to_reach_required():
    v = ExitVotes(required=3)
    for c in ['red'] * 3 + ['blue'] * 3:
        v.add(star(c))
    assert v.decide() == 'red'
    v.add(star('blue'))
    assert v.decide() == 'blue'


def test_majority_is_the_default():
    cfg = os.path.join(os.path.dirname(__file__), '..', 'config', 'mission.yaml')
    assert yaml.safe_load(open(cfg))['sar_mission']['ros__parameters']['exit_vote'] == 'majority'
