"""odom_cov (realistic odometry covariance for RTAB-Map) and the map_check loop count (7 Dec). No ROS.
Run from the package folder: python3 -m pytest test"""

import os
import sqlite3

import numpy as np
import pytest

from sar_mission.map_check import MIN_LOOP_GAP, summarise
from sar_mission.odom_cov import loosen_covariance, realistic_covariance, std_of

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_covariance_is_a_diagonal_6x6_with_the_given_std():
    cov = realistic_covariance(0.03, 0.035)
    m = np.array(cov).reshape(6, 6)
    assert len(cov) == 36 and np.count_nonzero(m - np.diag(np.diag(m))) == 0
    assert np.allclose(np.sqrt(np.diag(m)), [0.03] * 3 + [0.035] * 3)
    assert std_of(cov) == pytest.approx([0.03] * 3 + [0.035] * 3)


def test_covariance_rejects_zero_or_negative_std():
    for bad in ((0.0, 0.035), (0.03, -1.0)):
        with pytest.raises(ValueError):
            realistic_covariance(*bad)


def test_loosen_only_raises_and_keeps_a_lost_tracking_covariance():
    floor = realistic_covariance(0.03, 0.035)
    zed = realistic_covariance(0.0004, 0.0001)                       # what the ZED published on 7 Dec
    assert std_of(loosen_covariance(zed, floor)) == pytest.approx(std_of(floor))
    lost = list(realistic_covariance(0.0004, 0.0001))
    lost[0] = lost[7] = 9999.0                                       # ZED lost tracking in x, y
    lost[1] = 0.5                                                    # an off-diagonal term is kept as is
    out = loosen_covariance(lost, floor)
    assert out[0] == out[7] == 9999.0 and out[1] == 0.5
    assert std_of(out)[5] == pytest.approx(0.035)


def test_the_7_dec_rejection_would_pass_with_the_new_covariance():
    """RTAB-Map rejected a closure when an odometry link moved > 3 std (RGBD/OptimizeMaxError 3).
    7 Dec log: abs error 0.0235 m on a link with std 0.000403 m -> ratio 31. With 3 cm it is < 1."""
    error = 0.023526
    assert error / 0.000403 > 3
    assert error / std_of(realistic_covariance(0.03, 0.035))[0] < 3


def test_live_slam_feeds_rtabmap_the_corrected_odometry():
    src = open(os.path.join(HERE, 'launch', 'live_slam.launch.py')).read()
    assert "'odom_topic': '/ekf/odom' if ekf else '/zed/odom_cov'" in src      # odom_source:=zed (default)
    assert "DeclareLaunchArgument('odom_source', default_value='zed'" in src
    assert "executable='odom_cov'" in src
    assert "'odom_cov = sar_mission.odom_cov:main'" in open(os.path.join(HERE, 'setup.py')).read()
    readme = open(os.path.join(HERE, 'README.md')).read()
    assert 'odom_topic:=/zed/zed_node/odom' not in readme and readme.count('ros2 run sar_mission odom_cov') == 2


def test_map_check_does_not_count_links_to_the_previous_node(tmp_path):
    """7 Dec: 139 type-1 links, every one to the node just before (car standing still): no real revisit."""
    path = str(tmp_path / 'still.db')
    c = sqlite3.connect(path)
    c.execute('create table Node (id integer, stamp real, pose blob)')
    c.execute('create table Link (from_id integer, to_id integer, type integer)')
    for i in range(1, 101):
        m = np.eye(3, 4, dtype=np.float32)
        m[0, 3] = 0.05 * i
        c.execute('insert into Node values (?, ?, ?)', (i, float(i), m.tobytes()))
        c.execute('insert into Link values (?, ?, 0)', (i, i + 1))
        c.execute('insert into Link values (?, ?, 1)', (i + 1, i))          # trivial "closure"
    c.execute('insert into Link values (?, ?, 1)', (100, 100 - MIN_LOOP_GAP))  # one real revisit
    c.execute('insert into Link values (?, ?, 1)', (100 - MIN_LOOP_GAP, 100))  # the same pair, stored both ways
    c.commit()
    c.close()
    assert summarise(path)['loop_closures'] == 1
