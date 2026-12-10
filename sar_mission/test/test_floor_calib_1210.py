"""10 Dec static_check_1600: a start-up fit of 'camera 0.031 m up' (real 0.149) was accepted with
floor_height_tolerance 0.15, saved, and loaded by the next run when its own fit failed: the floor right in front read
as a wall and the car was stuck at the start (tour_r14blue_160539). The yaml tolerance must reject it."""
import json
import os

import yaml

from sar_mission.depth_scan import load_floor

HERE = os.path.dirname(__file__)


def params():
    with open(os.path.join(HERE, '..', 'config', 'mission.yaml')) as f:
        return yaml.safe_load(f)['sar_mission']['ros__parameters']


def calib(tmp_path, height, normal):
    p = tmp_path / 'floor_calib.json'
    p.write_text(json.dumps({'normal': normal, 'height': height, 'pitch_down_deg': 0.0, 'roll_deg': 0.0}))
    return str(p)


def test_bad_saved_floor_from_static_check_is_rejected(tmp_path):
    P = params()
    bad = calib(tmp_path, 0.031214, [0.0972, -0.9929, -0.0684])          # the 16:00:52 file, verbatim
    assert load_floor(bad, P['camera_height'], P['floor_max_tilt_deg'], P['floor_height_tolerance']) is None


def test_good_saved_floor_still_loads(tmp_path):
    P = params()
    good = calib(tmp_path, 0.149, [0.0, -0.996, 0.089])                  # ~5 deg pitch, the earlier good fit
    assert load_floor(good, P['camera_height'], P['floor_max_tilt_deg'], P['floor_height_tolerance']) is not None


def _calib_node(saved, imu_plane):
    from collections import deque
    from unittest import mock
    from test_ekf_wiring import M, Log                       # noqa: F401 - stubs ROS on the laptop
    from sar_mission.depth_scan import FloorCalibrator
    n = M.__new__(M)
    log = Log()
    n.get_logger = lambda: log
    n.log = log
    n.floor_calib, n.floor_imu, n.floor_imu_wait, n.cam_height, n.obst_min_h_level = True, True, 6.0, 0.15, 0.05
    n.floor, n.floor_source = None, ''
    n.floor_cal = FloorCalibrator(0.15, 10, 4.0, 15.0, 0.06, fallback=saved)
    n.imu_acc = deque(maxlen=100)
    n.imu_floor = lambda *a: imu_plane if len(n.imu_acc) >= 20 else None
    n.saved = []
    n.save_floor_calibration = lambda note: n.saved.append((note, n.floor.height))
    return n, mock


def test_floor_waits_for_the_imu_instead_of_loading_the_saved_plane():
    """tour_r14blue_160539: depth fit 0 frames, IMU not in yet at the 4 s timeout -> the saved (bad) plane was used.
    Now it waits up to floor_imu_wait for the IMU, then takes the IMU floor."""
    import numpy as np
    from sar_mission.depth_scan import FloorPlane
    saved = FloorPlane(np.array([0.0972, -0.9929, -0.0684]), 0.031)
    imu = FloorPlane(np.array([0.0, -0.9934, -0.1149]), 0.146)
    n, mock = _calib_node(saved, imu)
    depth = np.full((40, 40), np.nan, np.float32)                     # no usable depth: every fit fails
    with mock.patch('sar_mission.mission_node.time.monotonic', side_effect=[100.0, 104.5, 106.0]):
        assert n.calibrate_floor(depth, 20, 20, 20, 20) is False      # still within the timeout
        assert n.calibrate_floor(depth, 20, 20, 20, 20) is False      # timed out, IMU empty: wait, not 'saved'
        assert n.floor is None
        n.imu_acc.extend([(0.0, -9.8, 0.0)] * 30)                     # the IMU arrives
        assert n.calibrate_floor(depth, 20, 20, 20, 20) is True
    assert n.floor_source == 'imu' and abs(n.floor.height - 0.146) < 1e-6
    assert any('waiting for the IMU' in m for _, m in n.log.lines)


def test_floor_falls_back_once_the_imu_wait_is_over():
    import numpy as np
    from sar_mission.depth_scan import FloorPlane
    saved = FloorPlane(np.array([0.0, -0.9962, -0.0872]), 0.149)
    n, mock = _calib_node(saved, None)
    depth = np.full((40, 40), np.nan, np.float32)
    with mock.patch('sar_mission.mission_node.time.monotonic', side_effect=[100.0, 111.0]):
        assert n.calibrate_floor(depth, 20, 20, 20, 20) is False
        assert n.calibrate_floor(depth, 20, 20, 20, 20) is True       # 4 + 6 s over: the saved plane, as before
    assert n.floor_source == 'saved' and abs(n.floor.height - 0.149) < 1e-6
