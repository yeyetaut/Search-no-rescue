"""10 Dec run 5: 11 poster targets -> 11 A* discs, 7 of them ringing the car near the middle bar -> no path.
standee_discs() merges targets closer than merge_dist and drops those next to a mapped wall / box."""
from test_ekf_wiring import mn          # noqa: F401 - stubs ROS on the laptop
standee_discs = mn.standee_discs

RUN5 = [(0.4, -2.9), (0.4, -0.3), (0.4, 0.7), (0.5, -0.3), (0.8, -4.0), (1.0, -3.4), (1.1, -0.8), (1.2, 1.1),
        (1.4, 0.4), (1.4, 0.9), (2.1, -0.5)]


def test_close_targets_merge_into_one_disc():
    assert standee_discs([(0.4, -0.3), (0.5, -0.3)]) == ((0.5, -0.3),) or \
        standee_discs([(0.4, -0.3), (0.5, -0.3)]) == ((0.4, -0.3),)
    assert len(standee_discs([(0.0, 0.0), (0.3, 0.0), (0.5, 0.2)])) == 1


def test_far_targets_stay_separate():
    assert len(standee_discs([(0.0, 0.0), (1.0, 0.0)])) == 2


def test_targets_next_to_a_wall_are_dropped():
    clearance = lambda x, y: 3.19 - abs(x)          # noqa: E731 - only the side walls
    assert standee_discs([(3.0, 0.0), (0.0, 0.0)], clearance=clearance) == ((0.0, 0.0),)


def test_run5_ring_shrinks():
    assert len(standee_discs(RUN5)) == 9                    # merging only: two duplicate pairs
    # with the real map most of the ring are posters on the middle bar / boxes (clearance 0.00-0.21 m):
    near = {(0.4, -2.9), (0.4, -0.3), (0.5, -0.3), (1.4, 0.4), (1.4, 0.9)}
    clearance = lambda x, y: 0.1 if (round(x, 1), round(y, 1)) in near else 1.0   # noqa: E731
    assert len(standee_discs(RUN5, clearance=clearance)) <= 7


def test_off_switch_keeps_all_but_exact_duplicates():
    assert len(standee_discs(RUN5, merge_dist=0.0)) == len(RUN5)


# --- 10 Dec run 5, wedged: stuck-skips only after the car moved or after a while
def test_first_stuck_skip_is_allowed():
    assert mn.stuck_skip_allowed(None, (0.0, 0.0), 10.0)


def test_no_second_skip_while_standing_in_the_same_place():
    assert not mn.stuck_skip_allowed((10.0, 0.0, 0.0), (0.05, 0.02), 12.0)


def test_skip_again_after_moving_or_waiting():
    assert mn.stuck_skip_allowed((10.0, 0.0, 0.0), (0.4, 0.0), 12.0)
    assert mn.stuck_skip_allowed((10.0, 0.0, 0.0), (0.0, 0.0), 31.0)
