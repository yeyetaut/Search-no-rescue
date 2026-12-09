"""9 Dec evening, offline fixes: cone distance from stereo depth, far cones ignored while the pose is sure, poster
duplicates merged and off-court posters clamped, skipped waypoints named when the route ends."""
import math
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

from test_ekf_wiring import M, Log                       # noqa: F401 - stubs ROS on the laptop
from test_cone_landmarks import FLOOR, K, draw_cone, floor_img
from sar_mission.cone_landmarks import (CONE_BODY_R, CONE_HEIGHT, cone_fix_std, depth_range, detect_cones,
                                        with_depth)
from sar_mission.targets import TargetRegistry, nearest_free

cv2 = pytest.importorskip('cv2')


@pytest.mark.parametrize('fwd,left', [(2.5, 0.3), (3.4, -0.5)])
def test_cone_distance_from_stereo_depth(fwd, left):
    img = floor_img()
    draw_cone(img, fwd, left)
    s = detect_cones(img, K, FLOOR)[0]
    # rays cast only around the cone's axis (fast): the depth image is nan elsewhere
    depth = np.full((360, 640), np.nan, np.float32)
    u0, u1 = int(s.u) - 4, int(s.u) + 5
    v0, v1 = int(s.v_top), int(s.v_base) + 1
    full = cone_depth_image_window(fwd, left, u0, u1, v0, v1)
    depth[v0:v1, u0:u1] = full
    r = depth_range(s, depth, K, FLOOR)
    assert r is not None and abs(r - math.hypot(fwd, left)) < 0.03, (r, math.hypot(fwd, left))
    s2 = with_depth(s, r)
    assert math.isclose(s2.range, r) and math.isclose(s2.bearing, s.bearing)
    # a fix from it is trusted like stereo depth, not like an image row
    (p_row, _), (p_st, _) = cone_fix_std([(s, 'a', (0, 0))]), cone_fix_std([(s2, 'a', (0, 0))])
    assert p_st < p_row


def cone_depth_image_window(fwd, left, u0, u1, v0, v1):
    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    f_ax, r_ax = FLOOR.ground_axes()
    n = np.asarray(FLOOR.normal, float)
    out = np.full((v1 - v0, u1 - u0), np.nan, np.float32)
    t = np.arange(0.3, 6.0, 0.001)
    for v in range(v0, v1):
        for u in range(u0, u1):
            d = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
            p = t[:, None] * d[None, :]
            up = p @ n + FLOOR.height
            gf, gl = p @ f_ax, -(p @ r_ax)
            r = CONE_BODY_R * np.clip(1 - up / CONE_HEIGHT, 0, 1)
            inside = (np.hypot(gf - fwd, gl - left) <= r) & (up > 0.03) & (up < CONE_HEIGHT)
            if inside.any():
                out[v - v0, u - u0] = p[np.argmax(inside), 2]
    return out


def test_stereo_distance_far_from_the_row_distance_is_not_used():
    img = floor_img()
    draw_cone(img, 2.5, 0.0)
    s = detect_cones(img, K, FLOOR)[0]
    assert with_depth(s, 1.2) is s                        # a standee in front of the cone
    assert with_depth(s, None) is s
    assert not math.isfinite(s.depth_range)


# ---- zone_fix: far cones while the EKF is sure
class _AnyAttr(type):
    def __getattr__(cls, name):            # Transition.TRANSITION_ACTIVATE etc.
        return 0


def _zone_fix():
    if 'lifecycle_msgs' not in sys.modules:
        for mod in ('lifecycle_msgs', 'lifecycle_msgs.msg', 'lifecycle_msgs.srv'):
            m = types.ModuleType(mod)
            m.__getattr__ = lambda name: _AnyAttr(name, (), {})
            sys.modules[mod] = m
    from sar_mission import zone_fix
    return zone_fix


def sighting(rng, bearing=0.0):
    from sar_mission.cone_landmarks import ConeSighting
    return ConeSighting(rng * math.cos(bearing), rng * math.sin(bearing), rng, rng, 320.0, 100.0, 200.0, 100.0, True)


@pytest.mark.parametrize('sd,lost,used', [(0.15, False, False), (0.5, False, True), (0.15, True, True)])
def test_far_cone_is_only_used_while_the_pose_is_unsure(sd, lost, used):
    zf = _zone_fix()
    n = zf.ZoneFix.__new__(zf.ZoneFix)
    log = Log()
    n.get_logger = lambda: log
    n.cone_far_range, n.cone_far_min_sd = 2.5, 0.3
    n.cones = {'a': (0.0, 3.5)}
    n.fprior = lambda: (0.0, 0.0, math.pi / 2, sd, lost, [], 'EKF')
    sent = []
    n.publish_fix = lambda *a, **k: sent.append(a)
    n.fuse_cones([sighting(3.5)], 'CONES')
    assert bool(sent) == used, log.lines


# ---- posters
def test_same_class_duplicates_are_one_answer_but_designs_stay_apart():
    r = TargetRegistry(merge_radius=0.6, min_obs=1, duplicate_radius=0.4)
    for _ in range(5):
        r.add('SAFE', 0.9, 0.25, -2.8, 0.0)
    r.add('SAFE', 0.9, 0.09, -3.39, 1.0)                 # 0.61 m away along the line of sight (9 Dec)
    r.add('SAFE', 0.9, -0.45, -3.69, 2.0)                # 1.1 m away: another standee
    assert len(r.targets) == 3 and len(r.distinct()) == 2
    r2 = TargetRegistry(merge_radius=0.6, min_obs=1, duplicate_radius=0.4)
    r2.add('SAFE', 0.9, 0.0, 0.0, 0.0, poster='SAFE (BLUE Star)')
    r2.add('SAFE', 0.9, 0.65, 0.0, 0.0, poster='SAFE (RED Star)')
    assert len(r2.distinct()) == 2


def test_a_poster_off_the_court_moves_to_the_nearest_free_point():
    occupied = lambda x, y: x > 3.19 or x < -3.19 or abs(y) > 4.86     # noqa: E731
    r = TargetRegistry(min_obs=1)
    r.occupied = occupied
    t = r.add('THREAT', 0.9, 3.45, -0.7, 0.0, map_x=3.45, map_y=-0.7, map_seen_from=(3.0, -3.0))
    x, y = r.map_position(t)
    assert not occupied(x, y) and 3.1 < x < 3.19 and abs(y + 0.7) < 0.05
    assert nearest_free(0.0, 0.0, lambda x, y: True, 0.2) is None


# ---- route: skipped waypoints are named
def test_route_end_names_the_skipped_waypoints():
    n = M.__new__(M)
    n.get_logger = lambda: Log()
    n.look_pause, n.wp_index = 0, 1
    n.reset_goal_state = n.maybe_replan_live_coverage = n.replan = lambda: None
    M.next_waypoint(n, skipped='stuck')
    M.next_waypoint(n)
    assert n.wp_index == 3 and n.wp_skipped == ((1, 'stuck'),)
    assert M.wp_skipped == ()                              # the class default is untouched


# ---- driving (from the 9 Dec goto logs)
def test_pid_starts_with_the_trim_and_holds_it_while_standing():
    from sar_mission.avoidance import HeadingPID
    pid = HeadingPID(kp=0.5, ki=0.3, max_out=0.2, i_limit=0.3, i_zone=0.15, trim=-0.07)
    assert math.isclose(pid(0.0, 0.0), -0.07)
    for k in range(1, 30):                                # 3 s standing with the target 5 deg left
        pid(math.radians(5), k * 0.1, integrate=False)
    assert math.isclose(pid.terms[1], -0.07)
    for k in range(30, 60):
        pid(math.radians(5), k * 0.1)
    assert pid.terms[1] > -0.07                           # moving: learned
    assert HeadingPID(ki=0.0, trim=-0.07)(0.0, 0.0) == 0.0   # no I term: no trim (ki 0)


def test_reverse_check_uses_the_true_clearance():
    from test_map_holes import court_with_hollow_box, grid_msg
    from sar_mission import mission_node as mn
    msg = grid_msg(court_with_hollow_box())
    clear = mn.clearance_lookup(msg)
    assert clear(2.0, 2.0) == 0.0                         # inside the (filled) box
    assert abs(clear(2.0, 1.3) - 0.4) < 0.03              # box face at y 1.7
    n = M.__new__(M)
    n.map_clearance, n.rear_clearance = clear, 0.25
    n.court_w, n.court_l = 10.0, 10.0
    n.arena = NS(odom_to_arena=lambda x, y: (0.0, 0.0, 0.0))
    assert M.rear_point_clear(n, 2.0, 1.4)                # 0.30 m from the box: clear (the old window said no)
    assert not M.rear_point_clear(n, 2.0, 1.5)            # 0.20 m

