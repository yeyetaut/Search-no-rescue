"""9 Dec 2026: loc_viz's session record and tools/mapping/loc_report.py."""
import json
import os
import sys

import numpy as np

from sar_mission.loc_viz import SessionRecorder

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'tools', 'mapping'))


def fake_session(tmp_path):
    rec = SessionRecorder(str(tmp_path), every=0.0)
    t0 = 1000.0
    lines = []

    def add(rtype, wall, **d):
        lines.append(json.dumps(dict(d, type=rtype, wall=wall)))
    for i in range(120):                                   # 60 s at 2 Hz; lost from 20 to 30 s
        w = t0 + 0.5 * i
        state = 'lost' if 20 <= 0.5 * i < 30 else 'ok'
        add('state', w, t=w, pose=[0.01 * i, 0.0, 0.0], std=0.1, yaw_std=0.03, state=state, hyps=[],
            amcl=[0.01 * i + 0.2, 0.0, 0.0, 0.15])
    add('result', t0 + 20.0, what='event', t=0, text='LOST: the camera does not match the map', state='lost')
    add('result', t0 + 30.0, what='event', t=0, text='recovered after 10.0 s (cones)', state='ok')
    for i in range(6):
        add('fix', t0 + 5 * i, kind='cones', poses=[[0.05 * i, 0.1, 0.0]])
        add('result', t0 + 5 * i, what='fix', t=10.0, t_img=9.7, kind='cones', note='', poses=[[0.05 * i, 0.1, 0.0]],
            res='accepted' if i < 4 else 'gated', before=[0.05 * i, 0.0, 0.0], after=[0.05 * i, 0.05, 0.0], std=0.1,
            state='ok')
    add('result', t0 + 40, what='amcl_reset', t=0, amcl=[1, 1, 0], to=[0, 0, 0])
    add('result', t0 + 41, what='skyline_check', t=0, t_img=0, res='ok', cols=40, frac=0.42, state='ok')
    add('det', t0 + 42, t=0, state='WAIT', dets=[{'label': 'INJURED', 'score': 0.9, 'note': 'added', 'quad': []}])
    rec.targets([{'id': 1, 'class': 'INJURED', 'x': 1.0, 'y': 2.0, 'map_x': 1.0, 'map_y': 2.0, 'observations': 4}])
    rec.f.write('\n'.join(lines) + '\n{"cut off')
    rec.close()
    with open(os.path.join(rec.dir, 'posters_expected.json'), 'w') as f:
        json.dump([{'class': 'INJURED', 'x': 1.2, 'y': 2.0}, {'class': 'SAFE', 'x': 0.0, 'y': 0.0}], f)
    return rec.dir


def test_report_numbers(tmp_path):
    from loc_report import report
    out = report(fake_session(tmp_path), out_png=False)
    assert 'LOST 1 time(s)' in out and 'for 10 s' in out and 'recovered after 10.0 s' in out
    cones = [ln for ln in out.splitlines() if ln.strip().startswith('cones')][0]
    assert cones.split()[1:3] == ['6', '4'] and 'gated 2' in cones
    assert 'AMCL reset from the EKF: 1' in out
    assert 'median 20 cm' in out                         # fused vs AMCL
    assert '20 cm away' in out and 'NOT FOUND' in out    # expected posters
    assert 'median 0.42' in out


def test_report_picture(tmp_path):
    from loc_report import report
    d = fake_session(tmp_path)
    report(d)
    assert os.path.getsize(os.path.join(d, 'report.png')) > 10000


def test_recorder_frames(tmp_path):
    rec = SessionRecorder(str(tmp_path), every=3.0)
    assert rec.frame_due(100.0)
    rec.save_frame(np.zeros((36, 64, 3), np.uint8), 12.5, 100.0, ekf={'pose': [0, 0, 0]})
    assert not rec.frame_due(101.0) and rec.frame_due(103.1)
    rec.close()
    assert os.path.exists(os.path.join(rec.dir, 'frames', '12.500.jpg'))
    last = json.loads(open(os.path.join(rec.dir, 'session.jsonl')).read().splitlines()[-1])
    assert last['type'] == 'frame' and last['file'] == '12.500.jpg'
