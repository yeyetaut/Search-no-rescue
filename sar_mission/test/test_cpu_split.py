"""9 Dec 2026: poster detection in its own process, coverage / extra-search planning in the background."""
import glob
import os
import time

import cv2
import numpy as np
import pytest

from sar_mission.detectors import make_detector
from sar_mission.perception_worker import PerceptionWorker, find_posters

TARGETS = os.path.join(os.path.dirname(__file__), '..', 'targets')
KW = dict(targets_dir=TARGETS, min_score=0.45, yolo_model='', yolo_conf=0.5, yolo_imgsz=960, yolo_class_map=[''],
          yolo_device='', yolo_class_names=[''])


def poster_frame():
    """A 640x360 'camera frame' with one of the reference posters in it."""
    ref = cv2.imread(sorted(glob.glob(os.path.join(TARGETS, '*.jpg')))[0])
    h = 212
    w = int(h * ref.shape[1] / ref.shape[0])         # keep the poster's (landscape) shape
    frame = np.full((360, 640, 3), 120, np.uint8)
    frame[74:74 + h, 320 - w // 2:320 - w // 2 + w] = cv2.resize(ref, (w, h))
    return frame


def test_worker_gives_the_same_answer_as_in_process():
    frame = poster_frame()
    local = find_posters(make_detector('matcher', **KW), frame, True)
    w = PerceptionWorker('matcher', KW, start_timeout=60)
    try:
        assert w.description
        remote = w.analyse(frame, True, timeout=30)
        assert [m.label for m in remote[0]] == [m.label for m in local[0]]
        assert all(np.allclose(a.quad, b.quad) for a, b in zip(remote[0], local[0]))
        assert len(remote[0]) >= 1                       # it does find the poster
        assert sorted(remote[1]) == sorted(local[1]) and len(remote[2]) == len(local[2])
        blank = w.analyse(np.zeros((360, 640, 3), np.uint8), False, timeout=30)
        assert blank[0] == [] and blank[2] == []
    finally:
        w.close()
    assert not w.alive()


def test_dead_worker_raises():
    w = PerceptionWorker('matcher', KW, start_timeout=60)
    w.proc.kill()
    w.proc.join(5)
    with pytest.raises(Exception):
        w.analyse(poster_frame(), False, timeout=2)
    w.close()


def test_bad_detector_fails_at_start():
    with pytest.raises(RuntimeError):
        PerceptionWorker('nonsense', KW, start_timeout=60)


def test_extra_search_runs_in_the_background():
    from test_ekf_wiring import bare
    n = bare()
    n.extra_job = None
    n.try_extra_search = lambda t: (time.sleep(0.3), True)[1]
    assert n.extra_search_async(10.0) is None          # started: hold still
    assert n.extra_search_async(10.0) is None          # still planning
    time.sleep(0.5)
    assert n.extra_search_async(10.0) is True          # the answer, once
    assert n.extra_job is None


def test_coverage_plan_in_the_background_runs_once():
    from test_ekf_wiring import bare
    n = bare()
    n.cov_thread, calls = None, []
    n.plan_coverage_route = lambda: (calls.append(1), time.sleep(0.3))
    n.plan_coverage_in_background()
    n.plan_coverage_in_background()                    # already planning: no second plan
    assert n.planning_now()
    time.sleep(0.5)
    assert not n.planning_now() and calls == [1]
