"""10 Dec yellow tour: AMCL at (3.57, -3.20), inside the right wall, was reset to (3.74, -3.20) - outside the court,
because the map's floor beyond the walls counts as free. court_bounded() keeps way_out() on the court."""
from sar_mission.planner import court_bounded, inside_obstacle, way_out

W, L = 6.38, 9.72


def wall(x, y):                       # a 0.5 m thick right wall from x = 3.19 to 3.69; free beyond it
    return 3.19 <= x <= 3.69


def test_plain_way_out_can_leave_the_court():
    q = way_out(wall, 3.57, -3.20)
    assert q is not None and q[0] > 3.19


def test_court_bounded_way_out_stays_on_the_court():
    occ = court_bounded(wall, W, L)
    q = way_out(occ, 3.57, -3.20)
    assert q is None or abs(q[0]) < 3.19 - 0.05


def test_court_bounded_far_outside_is_inside_an_obstacle_and_court_is_free():
    occ = court_bounded(lambda x, y: False, W, L)
    assert inside_obstacle(occ, 3.9, 0.0)
    assert not occ(0.0, 0.0) and not occ(3.0, 4.6)
