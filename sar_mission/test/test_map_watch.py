"""map_watch advice logic (the ROS part runs on the car). Run from the package folder: python3 -m pytest test"""

from sar_mission.map_watch import MapWatch


def drive(w, t0, x0, dist, speed=0.3, hz=30, yaw=0.0):
    out, n = [], int(dist / speed * hz)
    for i in range(1, n + 1):
        out += w.odom(t0 + i / hz, x0 + i * speed / hz, 0.0, yaw)
    return out, t0 + n / hz, x0 + dist


def stand(w, t0, x, secs, hz=30):
    for i in range(1, int(secs * hz) + 1):
        w.odom(t0 + i / hz, x, 0.0, 0.0)
    return t0 + secs


def test_asks_for_a_stop_after_driving_too_far_and_resets_after_one():
    w = MapWatch()
    w.odom(0.0, 0.0, 0.0, 0.0)
    out, t, x = drive(w, 0.0, 0.0, 1.2)
    assert not any('STOP' in s for s in out)
    out, t, x = drive(w, t, x, 0.6)
    assert any(s.startswith('STOP') for s in out)
    t = stand(w, t, x, 2.0)
    assert w.since_stop == 0.0
    out, t, x = drive(w, t, x, 1.0)
    assert not out and abs(w.driven - 2.8) < 0.05


def test_tracking_jump_is_reported_and_not_counted_as_driving():
    w = MapWatch()
    w.odom(0.0, 0.0, 0.0, 0.0)
    w.odom(0.1, 0.03, 0.0, 0.0)
    out = w.odom(0.2, 6.0, 3.0, 0.0)
    assert out and out[0].startswith('TRACKING JUMP') and w.jumps == 1
    assert w.driven < 0.05
    assert w.odom(0.3, 6.03, 3.0, 0.0) == []     # carries on from the new pose without a second alarm


def test_fast_turns_warn_once_per_interval():
    w = MapWatch()
    outs = [w.odom(i / 30, 0.0, 0.0, i / 30 * 1.5) for i in range(60)]   # 86 deg/s for 2 s
    assert sum(len(o) for o in outs) == 1 and 'TURN SLOWER' in outs[1][0]


def test_loop_closures_stale_depth_and_status():
    w = MapWatch()
    assert w.info(10, 0, 0) == [] and w.nodes == 10
    assert 'loop closure' in w.info(11, 3, 0)[0] and w.loops == 1
    for i in range(50):
        w.depth(i * 0.1)
    assert abs(w.depth_hz(4.95) - 10) < 0.5
    assert any('DEPTH STALE' in s for s in w.check_stale(7.0))
    assert 'loop closures 1' in w.status(7.0)
