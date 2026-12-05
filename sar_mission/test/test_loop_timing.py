from sar_mission.loop_timing import LoopTiming


def test_steady_loop_no_warning():
    lt = LoopTiming(control_period=0.1, clock=lambda: 0.0)
    for i in range(100):
        lt.tick(i * 0.1)
    for _ in range(120):
        lt.add('depth', 0.020)
    for _ in range(30):
        lt.add('posters', 0.150)
    line, warnings = lt.summary(now=10.0)
    assert 'control every 100 ms (worst 100)' in line
    assert 'depth 12.0/s, 20 ms each' in line
    assert 'posters 3.0/s, 150 ms each' in line
    assert warnings == []


def test_late_loop_warns_and_resets():
    lt = LoopTiming(control_period=0.1, clock=lambda: 0.0)
    for t in (0.0, 0.1, 0.2, 0.6, 0.7):     # one 400 ms gap
        lt.tick(t)
    line, warnings = lt.summary(now=1.0)
    assert 'worst 400' in line and 'depth none' in line
    assert len(warnings) == 1 and 'fell behind' in warnings[0]
    line, warnings = lt.summary(now=2.0)     # new period: nothing recorded
    assert 'control' not in line and warnings == []
