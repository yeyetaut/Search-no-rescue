"""camera_check and map_check logic (no ROS). Run from the package folder: python3 -m pytest test"""

import sqlite3

import numpy as np

from sar_mission.camera_check import judge
from sar_mission.depth_scan import FloorPlane
from sar_mission.map_check import main, summarise, verdict

STILL = np.tile([0.0, 9.81, 0.0], (100, 1)) + np.random.default_rng(0).normal(0, 0.02, (100, 3))
TILTED = FloorPlane(np.array([0.0, -0.994, 0.11]), 0.149)          # ~6.5 deg up


def test_camera_check_passes_a_good_setup():
    assert judge(13.0, STILL, TILTED, True) == []


def test_camera_check_names_each_problem():
    assert 'depth only' in judge(5.0, STILL, TILTED, True)[0]
    shaken = STILL + np.random.default_rng(1).normal(0, 1.0, STILL.shape)
    assert 'moving' in judge(13.0, shaken, TILTED, True)[0]
    assert 'not enough floor depth' in judge(13.0, STILL, FloorPlane(TILTED.normal, 0.15), False)[0]
    assert 'outside' in judge(13.0, STILL, FloorPlane(TILTED.normal, 0.30), True)[0]
    assert 'more than 15 deg' in judge(13.0, STILL, None, False)[0]
    assert 'no IMU' in judge(13.0, np.zeros((0, 3)), None, False)[0]


def make_db(path, poses, loops=0):
    c = sqlite3.connect(path)
    c.execute('create table Node (id integer, stamp real, pose blob)')
    c.execute('create table Link (from_id integer, to_id integer, type integer)')
    for i, (t, x, y) in enumerate(poses, 1):
        m = np.eye(3, 4, dtype=np.float32)
        m[0, 3], m[1, 3] = x, y
        c.execute('insert into Node values (?, ?, ?)', (i, t, m.tobytes()))
        c.execute('insert into Link values (?, ?, 0)', (i, i + 1))
    for i in range(loops):
        c.execute('insert into Link values (?, 1, 1)', (len(poses) - i,))
    c.commit()
    c.close()


def test_map_check_good_and_jumping_maps(tmp_path, capsys):
    loop = [(i * 2.0, 2.5 * np.cos(i / 8), 3.5 * np.sin(i / 8)) for i in range(60)]   # ~0.4 m per 2 s node
    good = str(tmp_path / 'good.db')
    make_db(good, loop, loops=3)
    s = summarise(good)
    assert s['nodes'] == 60 and s['loop_closures'] == 3 and s['max_speed'] < 0.5
    assert verdict(s) == [] and main([good]) == 0
    jumped = loop[:30] + [(t, x + 6.0, y) for t, x, y in loop[30:]]
    bad = str(tmp_path / 'bad.db')
    make_db(bad, jumped)
    problems = verdict(summarise(bad))
    assert any('m/s between two nodes' in p for p in problems)
    assert any('no loop closures' in p for p in problems)
    assert main([bad]) == 1 and 'needs checking' in capsys.readouterr().out
