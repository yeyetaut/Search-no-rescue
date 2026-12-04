"""range_test.py logic (the ROS part runs on the car). Run from the package folder: python3 -m pytest test"""

from dataclasses import dataclass

from sar_mission.range_test import (append_row, frame_result, read_rows, recommend, reliable_range,
                                    summarise_run)


@dataclass
class D:
    label: str
    score: float
    height_px: float = 100.0


def row(truth, dist, angle, correct):
    return {'truth': truth, 'dist_m': dist, 'angle_deg': angle, 'correct_rate': correct}


def test_frame_result_takes_the_top_score_like_the_mission():
    assert frame_result([], 'HOSTAGE')[:2] == (False, False)
    r = frame_result([D('THREAT', 0.9), D('HOSTAGE', 0.4)], 'HOSTAGE')
    assert r[:4] == (True, False, 'THREAT', 0.9)                # the wrong box would win the vote
    r = frame_result([D('THREAT', 0.3), D('HOSTAGE', 0.4)], 'HOSTAGE')
    assert r[:4] == (True, True, 'HOSTAGE', 0.4)


def test_frame_result_applies_the_size_gate():
    small = [D('HOSTAGE', 0.9, height_px=30.0)]
    assert frame_result(small, 'HOSTAGE')[0]
    assert frame_result(small, 'HOSTAGE', min_px=40.0)[:2] == (False, False)   # the mission ignores it


def test_summary_keeps_detectors_apart(tmp_path, capsys):
    from sar_mission.range_test import for_detector, print_summary
    p = str(tmp_path / 'r.csv')
    append_row(p, summarise_run('SAFE', 1.0, 0.0, [(True, True, 'SAFE', 0.9, 200.0)], [1.0], 'matcher'))
    append_row(p, summarise_run('SAFE', 1.0, 0.0, [(False, False, None, None, None)], [None], 'yolo'))
    assert len(for_detector(read_rows(p), 'yolo')) == 1 and len(for_detector(read_rows(p), '')) == 2
    print_summary(p, 0.7)
    assert 'pick one with --detector' in capsys.readouterr().out
    print_summary(p, 0.7, 'matcher')
    assert 'view_range: 1.0' in capsys.readouterr().out


def test_summarise_run_counts_rates_and_wrong_labels():
    res = [(True, True, 'HOSTAGE', 0.8, 120.0), (True, False, 'THREAT', 0.6, 118.0),
           (True, False, 'THREAT', 0.7, 119.0), (False, False, None, None, None)]
    out = summarise_run('HOSTAGE', 2.0, 0.0, res, [2.05, 1.98, None, None], 'yolo')
    assert out['detect_rate'] == 0.75 and out['correct_rate'] == 0.25
    assert out['wrong_labels'] == 'THREAT:2'
    assert out['median_score'] == 0.7 and out['median_depth_m'] == 2.015


def test_reliable_range_stops_at_the_first_failure_and_takes_the_worst_class():
    rows = [row('SAFE', d, 0, 1.0) for d in (1.0, 1.5, 2.0, 2.5, 3.0)]
    rows += [row('HOSTAGE', 1.0, 0, 0.9), row('HOSTAGE', 1.5, 0, 0.8), row('HOSTAGE', 2.0, 0, 0.3),
             row('HOSTAGE', 2.5, 0, 0.9)]                    # 2.5 m passing by luck doesn't count
    assert reliable_range(rows, 0, 0.7) == 1.5
    assert reliable_range([r for r in rows if r['truth'] == 'SAFE'], 0, 0.7) == 3.0
    assert reliable_range(rows, 45, 0.7) is None


def test_recommend_view_range_and_angle():
    rows = [row('SAFE', d, a, c) for d in (1.0, 1.5, 2.0, 2.5) for a, c in ((0, 0.9), (30, 0.9))]
    rows += [row('SAFE', 1.0, 45, 0.8), row('SAFE', 1.5, 45, 0.75), row('SAFE', 2.0, 45, 0.2)]
    rows += [row('SAFE', 1.0, 60, 0.1)]
    rec = recommend(rows, 0.7, 0.7)
    assert rec['view_range'] == 2.5
    assert rec['max_view_angle_deg'] == 30.0                 # 45 deg holds only to 1.5 m < 0.7 x 2.5
    assert rec['range_by_class']['SAFE'] == 2.5


def test_csv_round_trip(tmp_path):
    p = str(tmp_path / 'sub' / 'r.csv')
    r = summarise_run('SAFE', 1.0, 0.0, [(True, True, 'SAFE', 0.9, 200.0)], [1.01], 'matcher')
    append_row(p, r)
    append_row(p, r)
    rows = read_rows(p)
    assert len(rows) == 2 and rows[0]['truth'] == 'SAFE' and float(rows[1]['correct_rate']) == 1.0
