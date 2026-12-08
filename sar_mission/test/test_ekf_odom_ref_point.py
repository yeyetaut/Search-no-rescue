"""ekf_odom's orientation and covariance helpers, ref_point's zone positions (no ROS)."""

import math
from types import SimpleNamespace as NS

import pytest

from sar_mission.ekf_odom import output_covariance, quat_of, rpy_of, scaled, with_yaw
from sar_mission.ref_point import prior_covariance, zone_in_map


def q(x, y, z, w):
    return NS(x=x, y=y, z=z, w=w)


def test_quat_round_trip():
    for r, p, y in [(0.0, 0.0, 0.0), (0.02, -0.11, 1.3), (-0.05, 0.12, -2.9)]:
        assert rpy_of(q(*quat_of(r, p, y))) == pytest.approx((r, p, y), abs=1e-9)


def test_with_yaw_keeps_the_camera_tilt():
    zed = q(*quat_of(0.01, -0.113, 0.4))              # camera tilted 6.5 deg, ZED yaw 0.4
    assert rpy_of(q(*with_yaw(zed, -1.0))) == pytest.approx((0.01, -0.113, -1.0), abs=1e-9)


def test_covariance_goes_up_when_lost():
    ok, lost = output_covariance(False, 0.03, 0.035, 0.5, 0.2), output_covariance(True, 0.03, 0.035, 0.5, 0.2)
    assert ok[0] == pytest.approx(0.03 ** 2) and ok[35] == pytest.approx(0.035 ** 2)
    assert lost[0] == pytest.approx(0.25) and lost[35] == pytest.approx(0.04)


def test_scaled():
    assert scaled((1.0, -2.0, 0.3), 0.93) == pytest.approx((0.93, -1.86, 0.3))


def test_zones_from_a_yellow_start_facing_the_front_wall():
    assert zone_in_map('yellow') == pytest.approx((0.0, 0.0))
    assert zone_in_map('blue') == pytest.approx((8.65, 0.0))      # straight ahead, up the right wall
    assert zone_in_map('red') == pytest.approx((0.0, 5.62))       # to the left along the back
    assert zone_in_map('green') == pytest.approx((8.65, 5.62))


def test_zones_from_a_green_start_facing_down_the_court():
    assert zone_in_map('red', 'green', -90.0) == pytest.approx((8.65, 0.0))
    assert zone_in_map('blue', 'green', -90.0) == pytest.approx((0.0, 5.62))


def test_prior_pins_position_only():
    c = prior_covariance(0.15)
    assert c[0] == c[7] == pytest.approx(0.0225)
    assert c[35] > 100 and c[14] > 100


def test_compose_map_odom_with_odom_pose():
    import math
    from sar_mission.pose_ekf import compose
    x, y, yaw = compose((1.0, 2.0, math.pi / 2), (0.5, 0.0, 0.1))   # 0.5 m ahead in odom, odom turned 90 deg in map
    assert abs(x - 1.0) < 1e-9 and abs(y - 2.5) < 1e-9 and abs(yaw - (math.pi / 2 + 0.1)) < 1e-9
