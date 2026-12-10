"""10 Dec: mat fixes in fuse mode. r14yellow_161212 had 62 mat sightings and 0 fixes (45 cut off, 14 > 2.0 m, 3 at
fill 0.72-0.74). Fuse mode now takes whole mats to 2.5 m and fill 0.6, with a range-dependent std, and no longer
uses the ~0.4 m biased 'at the mat' fix."""
import math
import re
from pathlib import Path

import pytest

from test_ekf_wiring import Log
from test_late_fixes_1209 import _zone_fix
from sar_mission.zone_landmarks import OnMat, ZoneSighting, clean_sighting, mat_fix_std

LOG = Path(__file__).resolve().parents[3] / 'maps' / 'loc_sessions' / 'tour_r14yellow_161212.filtered.log'
GATE = (2.5, 0.6, (0.3, 1.0))


def mat(rng, fill=0.7, area=0.55, whole=True):
    return ZoneSighting('yellow', rng, 0.0, area, 500, whole, None, fill)


def test_std_grows_with_range_squared():
    assert mat_fix_std(0.5) == 0.10 and math.isclose(mat_fix_std(1.5), 0.15)
    assert math.isclose(mat_fix_std(2.5), 0.15 * (2.5 / 1.5) ** 2)


@pytest.mark.parametrize('s,ok', [(mat(2.2), True), (mat(2.6), False), (mat(2.0, fill=0.55), False),
                                  (mat(2.0, area=1.13), False), (mat(1.5, whole=False), False)])
def test_fuse_gates(s, ok):
    assert clean_sighting(s, *GATE)[0] == ok


def _node():
    zf = _zone_fix()
    n = zf.ZoneFix.__new__(zf.ZoneFix)
    log = Log()
    n.get_logger = lambda: log
    n.log = log
    n.fuse, n.fuse_gate, n.fuse_on_mat = True, GATE, False
    n.seen, n.zones = {}, {'yellow': (2.81, -4.325)}
    n.fprior = lambda: (2.8, -2.2, -math.pi / 2, 0.15, False, [], 'EKF')
    n.sent = []
    n.publish_fix = lambda *a, **k: n.sent.append(a)
    return n


def test_fuse_publishes_a_2_2m_mat_with_its_range_std():
    n = _node()
    assert n.on_sighting(mat(2.2), 0.0) is True
    (kind, poses, sd, _ysd, colour), = n.sent
    assert kind == 'mat' and colour == 'yellow' and math.isclose(sd, mat_fix_std(2.2))


def test_fuse_skips_the_at_the_mat_fix():
    n = _node()
    n.on_mat(OnMat('yellow', 0.8, 0.45), 0.0)
    assert not n.sent and any('fuse_on_mat off' in m for _, m in n.log.lines)


def test_replay_161212_mat_sightings():
    if not LOG.exists():
        pytest.skip('10 Dec launch log not on this machine')
    pat = re.compile(r'ZONE (\w+): ([+-][\d.]+) fwd ([+-][\d.]+) left \(([\d.]+) m\), ([\d.]+) m2, fill ([\d.]+), '
                     r'(whole|cut off)')
    old = new = total = 0
    for line in LOG.read_text().splitlines():
        m = pat.search(line)
        if not m:
            continue
        col, fwd, left, _, area, fill, comp = m.groups()
        s = ZoneSighting(col, float(fwd), float(left), float(area), 0, comp == 'whole', None, float(fill))
        total += 1
        old += clean_sighting(s, 2.0, 0.75, (0.3, 1.0))[0]
        new += clean_sighting(s, *GATE)[0]
    assert total == 62 and old == 0 and new == 7
