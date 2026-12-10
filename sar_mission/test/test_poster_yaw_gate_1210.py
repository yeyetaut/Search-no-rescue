"""10 Dec smooth_yellow_140554: AMCL's heading 35-45 deg off the EKF's for 5 s smeared one THREAT standee into 5
targets (4 answers). Poster sightings are skipped while the two headings disagree by more than poster_yaw_gate_deg."""
import math
import time
from types import SimpleNamespace as NS

from test_ekf_wiring import M, Log                       # noqa: F401 - stubs ROS on the laptop


def gate_node(gate_deg=20.0, hold=1.0, fusion=True):
    n = M.__new__(M)
    log = Log()
    n.get_logger = lambda: log
    n.poster_yaw_gate = math.radians(gate_deg)
    n.poster_yaw_hold = hold
    n.loc_yaw_gap = (0.0, -1e9)
    n.loc_yaw_bad_until = -1e9
    n.posters_yaw_gated = 0
    n.fusion = object() if fusion else None
    return n


def test_open_when_headings_agree():
    n = gate_node()
    n.note_loc_yaw_gap(math.radians(10), math.radians(0))
    assert not n.poster_yaw_gated()


def test_shut_when_headings_disagree_and_wraps_across_180():
    n = gate_node()
    n.note_loc_yaw_gap(math.radians(-8), math.radians(-54))      # the 10 Dec numbers
    assert n.poster_yaw_gated()
    n = gate_node()
    n.note_loc_yaw_gap(math.radians(175), math.radians(-178))    # 7 deg apart across +-180
    assert not n.poster_yaw_gated()


def test_stays_shut_for_hold_after_they_agree_again():
    n = gate_node(hold=1.0)
    n.note_loc_yaw_gap(math.radians(40), 0.0)
    n.note_loc_yaw_gap(0.0, 0.0)
    assert n.poster_yaw_gated()
    n.loc_yaw_bad_until = time.monotonic() - 0.01                # hold over
    assert not n.poster_yaw_gated()


def test_off_without_ekf_when_disabled_or_stale():
    n = gate_node(fusion=False)
    n.note_loc_yaw_gap(math.radians(40), 0.0)
    assert not n.poster_yaw_gated()
    n = gate_node(gate_deg=0.0)
    n.note_loc_yaw_gap(math.radians(40), 0.0)
    assert not n.poster_yaw_gated()
    n = gate_node()
    n.note_loc_yaw_gap(math.radians(40), 0.0)
    n.loc_yaw_gap = (n.loc_yaw_gap[0], time.monotonic() - 3.0)   # no comparison for 3 s: don't block forever
    n.loc_yaw_bad_until = -1e9
    assert not n.poster_yaw_gated()


def test_gated_frame_adds_no_targets():
    n = gate_node()
    n.poster_hold_s = 0.0                                        # hold off: skipped (hold: test_poster_hold_1210)
    n.note_loc_yaw_gap(math.radians(40), 0.0)
    n.depth, n.K, n.pose = object(), (1, 1, 0, 0), (0.0, 0.0, 0.0)
    n.lookup = lambda *a: (_ for _ in ()).throw(AssertionError('placed a gated poster'))
    n.speed_est, n.still_speed = 0.0, 0.05
    n.exit_color, n.start_zone = 'blue', 'yellow'
    rows = [dict(note='')]
    msg = NS(header=NS(frame_id='cam', stamp=None))
    n._process_matches(msg, 640, [NS(label='THREAT')], {}, [], rows)
    assert n.posters_yaw_gated == 1 and 'heading' in rows[0]['note']


# ---- poster_pose: every sighting is also placed with the EKF pose ('map_ekf'), used with poster_pose: ekf


class _EKF:
    def __init__(self, pose):
        self.pose, self.initialised = pose, True


def placement_node(amcl, ekf, mode='shadow'):
    n = gate_node()
    n.fusion = NS(ekf=_EKF(ekf))
    n.lm = None
    n.raw_pose = amcl
    n.pose_ekf = mode
    return n


def _apply(C, p):
    c, s = math.cos(C[2]), math.sin(C[2])
    return C[0] + c * p[0] - s * p[1], C[1] + s * p[0] + c * p[1]


def test_ekf_placement_rotates_sightings_about_the_car():
    # AMCL: car at (1, 2) facing +x; EKF: same place, facing +10 deg. A poster 2 m ahead (AMCL) is 2 m ahead
    # along +10 deg with the EKF
    n = placement_node((1.0, 2.0, 0.0), (1.0, 2.0, math.radians(10)))
    q = _apply(n.ekf_placement(), (3.0, 2.0))
    assert math.isclose(q[0], 1 + 2 * math.cos(math.radians(10)), abs_tol=1e-9)
    assert math.isclose(q[1], 2 + 2 * math.sin(math.radians(10)), abs_tol=1e-9)
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(_apply(n.ekf_placement(), (1.0, 2.0)), (1.0, 2.0)))


def test_ekf_placement_shift_and_drive_mode_and_no_ekf():
    n = placement_node((1.0, 2.0, 0.5), (1.3, 1.9, 0.5))
    q = _apply(n.ekf_placement(), (4.0, 4.0))
    assert math.isclose(q[0], 4.3, abs_tol=1e-9) and math.isclose(q[1], 3.9, abs_tol=1e-9)
    assert placement_node((1, 2, 0), (5, 5, 1), mode='drive').ekf_placement() == (0.0, 0.0, 0.0)  # TF has it
    n = placement_node((1, 2, 0), (5, 5, 1))
    n.fusion.ekf.initialised = False
    assert n.ekf_placement() is None
    n = gate_node(fusion=False)
    n.raw_pose = (0, 0, 0)
    assert n.ekf_placement() is None
