"""Fixes from the 5 Dec code review."""
import math
import os

import yaml

from sar_mission.avoidance import StallDetector, SteeringFilter
from sar_mission.launch_args import RUN_ARGS, run_params, run_params_file
from sar_mission.targets import TargetRegistry

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_both_launch_files_take_the_shared_run_args():
    for name in ('mission.launch.py', 'live_slam.launch.py'):
        src = open(os.path.join(HERE, 'launch', name)).read()
        assert 'from sar_mission.launch_args import RUN_ARGS, run_params, run_params_file' in src, name
        assert 'run_params_file(run_params(get))' in src or 'run_params_file(params)' in src, name
    assert {'answer_start_x', 'answer_start_y', 'answer_start_yaw_deg', 'start_zone'} <= set(RUN_ARGS)


def test_run_params_file_round_trip():
    given = {'start_zone': 'red', 'answer_start_x': '1.2', 'answer_start_yaw_deg': '90'}
    params = run_params(lambda k: given.get(k, RUN_ARGS[k][0]))
    assert params['start_zone'] == 'red' and params['answer_start_x'] == 1.2 and params['start_x'] == 999.0
    loaded = yaml.safe_load(open(run_params_file(params)))['sar_mission']['ros__parameters']
    assert loaded == params


def test_steering_filter_reset_clears_the_hold():
    f = SteeringFilter(alpha=1.0, deadband=0.0, hold_time=0.5)
    f(0.2, 0.0)
    f(-0.2, 1.0)                  # direction change at t=1.0 starts the hold
    f.reset()                     # e.g. a reverse
    assert f(0.2, 1.2) == 0.2     # was 0.0 for the rest of the old hold


def test_stall_after_a_stop_is_no_start_not_impact():
    # mission_node.send() resets the detector on every stop / reverse command
    s = StallDetector(moving_speed=0.15, stopped_speed=0.05, impact_time=0.6, start_grace=3.0)
    s.update(0.0, True, 0.4)      # driving
    s.reset()                     # look pause
    results = [s.update(1.0 + 0.1 * i, True, 0.0) for i in range(15)]   # ESC slow to start again
    assert 'impact' not in results


def test_one_standee_seen_as_two_classes_gives_one_answer():
    r = TargetRegistry(merge_radius=0.6, min_obs=3, duplicate_radius=0.4)
    for _ in range(4):
        r.add('SAFE', 0.9, 1.0, 1.0, 0.0, map_x=1.0, map_y=1.0)
    for _ in range(3):
        r.add('THREAT', 0.9, 1.05, 1.0, 0.0, map_x=1.05, map_y=1.0)
    assert r.answers(lambda x, y: (x, y)) == [(1.0, 1.0, 'SAFE')]
    assert len(r.distinct()) == 1


def test_two_standees_apart_both_answered():
    r = TargetRegistry(merge_radius=0.6, min_obs=3, duplicate_radius=0.4)
    for _ in range(3):
        r.add('SAFE', 0.9, 1.0, 1.0, 0.0, map_x=1.0, map_y=1.0)
        r.add('THREAT', 0.9, 1.5, 1.0, 0.0, map_x=1.5, map_y=1.0)
    assert sorted(a[2] for a in r.answers(lambda x, y: (x, y))) == ['SAFE', 'THREAT']
    assert math.isclose(len(r.distinct()), 2)
