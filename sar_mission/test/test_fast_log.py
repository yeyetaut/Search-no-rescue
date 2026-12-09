from sar_mission.fast_log import FastLogger, FastLogMixin


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def make():
    out, clock = [], Clock()
    log = FastLogger(object(), emit=lambda sev, msg, f: out.append((sev, msg, f.f_code.co_name, f.f_lineno)),
                     clock=clock)
    return log, out, clock


def test_plain_lines_always_print_with_the_callers_location():
    log, out, _ = make()
    log.info('a')
    log.warn('b')
    log.error('c')
    assert [(o[0], o[1]) for o in out] == [('INFO', 'a'), ('WARN', 'b'), ('ERROR', 'c')]
    assert out[0][2] == 'test_plain_lines_always_print_with_the_callers_location'


def test_throttle_is_per_call_site():
    log, out, clock = make()
    for i in range(5):
        log.info(f'x{i}', throttle_duration_sec=1.0)    # one site
        log.info(f'y{i}', throttle_duration_sec=1.0)    # another site
        clock.t += 0.3
    assert [o[1] for o in out] == ['x0', 'y0', 'x4', 'y4']


def test_once_and_skip_first():
    log, out, _ = make()
    for i in range(3):
        log.info(f'o{i}', once=True)
        log.info(f's{i}', skip_first=True)
    assert [o[1] for o in out] == ['o0', 's1', 's2']


def test_other_attributes_come_from_the_wrapped_logger():
    class L:
        name = 'sar_mission'
    assert FastLogger(L(), emit=lambda *a: None).name == 'sar_mission'


def test_mixin_wraps_the_nodes_logger_once():
    class Base:
        def get_logger(self):
            return 'rclpy logger'

    class N(FastLogMixin, Base):
        pass
    n = N()
    assert isinstance(n.get_logger(), FastLogger) and n.get_logger() is n.get_logger()
    assert n.get_logger()._logger == 'rclpy logger'
