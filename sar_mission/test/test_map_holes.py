"""Hollow box outlines in the static map (9 Dec): pockets the car can't reach count as occupied; an AMCL pose or a
zone_fix candidate inside a wall or box is not used, and AMCL is reset out of it."""

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from test_ekf_wiring import M, bare_lm, drive, mn          # noqa: F401 - stubs ROS on the laptop
from sar_mission.planner import fill_enclosed, inside_obstacle, way_out
from sar_mission.targets import snap_along_ray

RES = 0.025


def court_with_hollow_box():
    """A 4 x 4 m court (walls 0.1 m thick) with a 0.6 x 0.6 m box at (2, 2) drawn as a 5 cm outline: OccupancyGrid
    data (row 0 = lowest y), origin (0, 0)."""
    n = int(4 / RES)
    occ = np.zeros((n, n), bool)
    occ[:4, :] = occ[-4:, :] = occ[:, :4] = occ[:, -4:] = True
    b0, b1 = int(1.7 / RES), int(2.3 / RES)
    occ[b0:b1, b0:b0 + 2] = occ[b0:b1, b1 - 2:b1] = occ[b0:b0 + 2, b0:b1] = occ[b1 - 2:b1, b0:b1] = True
    return occ


def grid_msg(occ):
    h, w = occ.shape
    return NS(info=NS(width=w, height=h, resolution=RES, origin=NS(position=NS(x=0.0, y=0.0))),
              data=list(np.where(occ, 100, 0).ravel()))


def test_fill_enclosed_fills_the_box_inside_and_keeps_the_floor():
    occ = court_with_hollow_box()
    filled = fill_enclosed(occ)
    c = int(2.0 / RES)
    assert not occ[c, c] and filled[c, c]                   # inside the box: now solid
    assert not filled[int(1.0 / RES), int(1.0 / RES)]        # the floor stays free
    assert (filled >= occ).all()                             # nothing occupied is freed
    assert filled.sum() - occ.sum() == ((int(2.3 / RES) - int(1.7 / RES) - 4) ** 2)


def test_lookup_counts_the_box_inside_as_occupied():
    occ = mn.occupied_lookup(grid_msg(court_with_hollow_box()))
    assert occ(2.0, 2.0) and occ(2.2, 1.85)
    assert not occ(1.0, 1.0) and not occ(1.6, 2.0)


def test_inside_and_way_out():
    occ = mn.occupied_lookup(grid_msg(court_with_hollow_box()))
    assert inside_obstacle(occ, 2.0, 2.0)
    assert not inside_obstacle(occ, 1.72, 2.0)               # 2 cm in from the face: the car touching it
    q = way_out(occ, 2.0, 2.2)                               # nearest face: the top one (y = 2.3)
    assert q is not None and not occ(*q) and q[1] == pytest.approx(2.35, abs=0.03) and abs(q[0] - 2.0) < 0.05


def test_a_too_long_depth_reading_snaps_to_the_box_front_not_inside_it():
    """Seen from (1, 2) looking +x, the poster on the box front (x = 1.7) read 0.3 m too far: it lands inside the box.
    With the outline map it snapped to the inner face of the box's back; filled, onto the front."""
    hollow = grid_msg(court_with_hollow_box())
    raw = court_with_hollow_box()

    def occ_hollow(x, y):
        c, r = int(x / RES), int(y / RES)
        return 0 <= c < raw.shape[1] and 0 <= r < raw.shape[0] and bool(raw[r, c])
    old = snap_along_ray(2.0, 2.0, 1.0, 2.0, occ_hollow)
    new = snap_along_ray(2.0, 2.0, 1.0, 2.0, mn.occupied_lookup(hollow))
    assert old[0] > 2.1                                       # the old map: inside the box
    assert new[0] == pytest.approx(1.65, abs=0.03)            # 5 cm in front of the front face


def test_amcl_inside_a_box_is_not_a_fix_and_amcl_is_reset_out():
    n = bare_lm('shadow')
    n.map_occupied = mn.occupied_lookup(grid_msg(court_with_hollow_box()))
    n.map_is_arena = False                                  # test grid: corner origin, not court-centred
    n.results = []
    n.lm_result = lambda **k: n.results.append(k)
    M.update_pose_from_tf(n)
    drive(n, 1.0)
    n.results = []
    used = n.lm.stats['accepted']
    n.fusion.ekf.P[:3, :3] = np.diag([0.5 ** 2, 0.5 ** 2, math.radians(10) ** 2])   # the EKF is not sure
    M.landmark_tick(n, (1.0, 1.0, 0.0), (2.0, 2.2, 0.3))     # AMCL: inside the box
    assert n.lm.stats['accepted'] == used
    assert any(r.get('res') == 'inside obstacle' for r in n.results)
    assert len(n.initial_pose_pub.msgs) == 1
    to = [r['to'] for r in n.results if r.get('what') == 'amcl_reset']
    assert len(to) == 1 and n.map_occupied(to[0][0], to[0][1]) is False and to[0][1] > 2.3
    assert to[0][2] == pytest.approx(0.3)                    # AMCL's heading kept
    assert any('inside a wall or box' in m and 'resetting AMCL' in m for _, m in n.log.lines)


def test_amcl_inside_a_box_with_a_sure_ekf_is_reset_to_the_ekf():
    n = bare_lm('shadow')
    n.map_occupied = mn.occupied_lookup(grid_msg(court_with_hollow_box()))
    n.map_is_arena = False                                  # test grid: corner origin, not court-centred
    n.results = []
    n.lm_result = lambda **k: n.results.append(k)
    M.update_pose_from_tf(n)
    drive(n, 1.0)
    n.results = []
    n.fusion.ekf.P[:3, :3] = np.diag([0.05 ** 2, 0.05 ** 2, math.radians(2) ** 2])
    e = n.lm.ekf.pose
    M.landmark_tick(n, (1.0, 1.0, 0.0), (2.0, 2.0, 0.0))
    to = [r['to'] for r in n.results if r.get('what') == 'amcl_reset']
    assert len(to) == 1 and to[0][:2] == pytest.approx(e[:2], abs=1e-6)


def test_amcl_on_free_floor_is_still_a_fix():
    n = bare_lm('shadow')
    n.map_occupied = mn.occupied_lookup(grid_msg(court_with_hollow_box()))
    n.map_is_arena = False                                  # test grid: corner origin, not court-centred
    n.lm_result = lambda **k: None
    M.update_pose_from_tf(n)
    drive(n, 1.0)
    used = n.lm.stats['accepted']
    e = n.lm.ekf.pose
    M.landmark_tick(n, (0.01, 0.0, 0.0), (e[0] + 0.05, e[1], e[2]))
    assert n.lm.stats['accepted'] == used + 1 and not n.initial_pose_pub.msgs


def test_zone_fix_candidates_inside_a_box_are_dropped():
    from sar_mission.landmark_fusion import Fix, fix_to_json
    n = bare_lm('shadow')
    n.map_occupied = mn.occupied_lookup(grid_msg(court_with_hollow_box()))
    n.map_is_arena = False                                  # test grid: corner origin, not court-centred
    n.results = []
    n.lm_result = lambda **k: n.results.append(k)
    M.update_pose_from_tf(n)
    drive(n, 1.0)
    n.results = []
    t = n.fusion.ekf.t
    M.on_landmark_fix(n, NS(data=fix_to_json(Fix(t, 'cones', [(2.0, 2.0, 0.0)]), 'cone_a')))
    assert not n.results and any('every candidate is inside' in m for _, m in n.log.lines)
    M.on_landmark_fix(n, NS(data=fix_to_json(Fix(t, 'cones', [(2.0, 2.0, 0.0), (1.0, 1.0, 0.0)]), 'cone_b')))
    assert n.results[-1]['poses'] == [(1.0, 1.0, 0.0)]


@pytest.mark.parametrize('from_ekf,inside_switch,want', [(False, True, 1), (True, False, 0), (False, False, 0)])
def test_box_reset_has_its_own_switch(from_ekf, inside_switch, want):
    """Goal drives run with amcl_reset_from_ekf false; the reset out of a box must still happen (9 Dec)."""
    n = bare_lm('shadow')
    n.amcl_reset, n.amcl_reset_inside = from_ekf, inside_switch
    n.map_occupied = mn.occupied_lookup(grid_msg(court_with_hollow_box()))
    n.map_is_arena = False                                  # test grid: corner origin, not court-centred
    n.results = []
    n.lm_result = lambda **k: n.results.append(k)
    M.update_pose_from_tf(n)
    drive(n, 1.0)
    n.fusion.ekf.P[:3, :3] = np.diag([0.5 ** 2, 0.5 ** 2, math.radians(10) ** 2])
    M.landmark_tick(n, (1.0, 1.0, 0.0), (2.0, 2.2, 0.3))
    assert len(n.initial_pose_pub.msgs) == want


def test_a_missing_yolo_model_falls_back_to_the_matcher():
    import os
    import threading
    from test_ekf_wiring import Log
    n = M.__new__(M)
    log = Log()
    n.get_logger = lambda: log
    n.det_ready = threading.Event()
    n.det_worker, n.det_worker_fails, n.detector = None, 0, None
    n.det_kind = 'yolo'
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    n.det_kw = dict(targets_dir=os.path.join(pkg, 'targets'), min_score=0.45, yolo_model='/nonexistent/poster.engine',
                    yolo_conf=0.5, yolo_imgsz=960, yolo_class_map=[''], yolo_device='', yolo_class_names=[''])
    M.load_detector(n, own_process=False)
    assert n.det_ready.is_set() and n.det_kind == 'matcher'
    assert 'feature matcher' in n.detector.describe()
    assert any(k == 'error' and 'FALLING BACK' in m for k, m in log.lines)
