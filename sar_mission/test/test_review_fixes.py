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


# ---- second review (5 Dec)
import numpy as np

from sar_mission.arena import car_inside_zone, revisit_points
from sar_mission.avoidance import AvoidParams, choose_command, heading_clearance, path_clearance


def test_zero_ranges_block_every_heading():
    # blind view (mission sets every beam to 0) or the car past a virtual wall: must stop, was 'clear'
    a = np.linspace(-0.6, 0.6, 160)
    r = np.zeros(160)
    assert choose_command(0.0, r, a, AvoidParams())[2] == 'blocked'
    assert choose_command(0.0, r, a, AvoidParams(turn_radius=1.5, escape_dist=0.8))[2] == 'blocked'
    assert heading_clearance(r, a, 0.3, 0.3) == 0.0
    assert (path_clearance(r, a, [-0.5, 0.0, 0.5], 0.3, 1.5) == 0.0).all()


def test_open_floor_still_clear():
    a = np.linspace(-0.6, 0.6, 160)
    r = np.full(160, np.inf)
    assert choose_command(0.0, r, a, AvoidParams(turn_radius=1.5, escape_dist=0.8))[2] == 'clear'


def test_reverse_speed_reading_is_not_moving_forward():
    s = StallDetector(moving_speed=0.15, stopped_speed=0.05, impact_time=0.6, start_grace=3.0, moving_after=0.5)
    out = []
    for i in range(30):                     # forward commanded right after a reverse
        t = 0.1 * i
        speed = 0.3 if t < 0.4 else 0.0    # lagging estimate still shows the reverse, then the ESC delay
        out.append(s.update(t, True, speed))
    assert 'impact' not in out


def test_real_impact_still_detected():
    s = StallDetector(moving_speed=0.15, stopped_speed=0.05, impact_time=0.6, start_grace=3.0, moving_after=0.5)
    out = [s.update(0.1 * i, True, 0.4) for i in range(20)]            # 2 s driving
    out += [s.update(2.0 + 0.1 * i, True, 0.0) for i in range(10)]     # then stopped dead
    assert 'impact' in out


def test_car_inside_zone():
    zone = (2.75, 4.25)
    assert car_inside_zone(2.75, 4.25, 1.0, zone, 1.5, 0.45, 0.13)
    assert car_inside_zone(2.9, 4.4, math.pi / 4, zone, 1.5, 0.45, 0.13)           # off centre, still inside
    assert not car_inside_zone(2.75, 3.75, math.pi / 2, zone, 1.5, 0.45, 0.13)    # rear sticks out
    assert not car_inside_zone(2.0, 4.25, 0.0, zone, 1.5, 0.45, 0.13)


def test_revisit_points_face_the_poster_from_where_it_was_seen():
    pts = revisit_points((0.0, 0.0), [(0.0, 2.0), (0.0, 2.5)])
    assert pts == [(0.0, 2.4), (0.0, 1.2)]
    # seen from near a wall: the far point would be outside the court and is dropped
    pts = revisit_points((3.0, 0.0), [(1.0, 0.0)], width=7.0)
    assert pts == [(0.6, 0.0), (1.8, 0.0)]
    assert revisit_points((3.2, 0.0), [(4.0, 0.0)], width=7.0) == []   # only outside the court


def test_answers_fill_free_slots():
    r = TargetRegistry(merge_radius=0.6, min_obs=3, duplicate_radius=0.4)
    for _ in range(3):
        r.add('SAFE', 0.9, 0.0, 0.0, 0.0, map_x=0.0, map_y=0.0)
    r.add('THREAT', 0.9, 2.0, 0.0, 0.0, map_x=2.0, map_y=0.0)          # seen once
    r.add('HOSTAGE', 0.9, 0.1, 0.0, 0.0, map_x=0.1, map_y=0.0)         # once, next to the SAFE: duplicate
    ident = lambda x, y: (x, y)  # noqa: E731
    assert r.answers(ident) == [(0.0, 0.0, 'SAFE')]
    assert r.answers(ident, fill=True) == [(0.0, 0.0, 'SAFE'), (2.0, 0.0, 'THREAT')]
    assert r.answers(ident, max_n=1, fill=True) == [(0.0, 0.0, 'SAFE')]
    assert [t['class'] for t in r.report(distinct=True)] == ['SAFE']


def test_seen_from_recorded():
    r = TargetRegistry()
    t = r.add('SAFE', 0.9, 1.0, 1.0, 0.0, seen_from=(0.0, 0.0))
    r.add('SAFE', 0.9, 1.0, 1.1, 0.0, seen_from=(0.5, 0.0))
    assert t.seen_from == [(0.0, 0.0), (0.5, 0.0)]


def test_time_available_is_a_run_arg():
    assert RUN_ARGS['time_available'][0] == '600.0'
