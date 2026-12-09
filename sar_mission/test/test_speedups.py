"""9 Dec speed-ups must not change results."""
import threading
from types import SimpleNamespace as NS

import numpy as np

from sar_mission.skyline import WALL_H, HeightMap


def naive_heights(hm, x, y):                     # the original HeightMap.heights
    ix = np.floor((x - hm.x0) / hm.res).astype(np.int64)
    iy = np.floor((y - hm.y0) / hm.res).astype(np.int64)
    ny, nx = hm.H.shape
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    out = np.full(np.shape(x), WALL_H, np.float32)
    out[inside] = hm.H[iy[inside], ix[inside]]
    return out


def test_padded_heights_match_the_original_inside_and_outside_the_grid():
    rng = np.random.default_rng(1)
    hm = HeightMap(rng.uniform(0, 2, (37, 23)).astype(np.float32), 0.05, -0.6, -0.9)
    x = rng.uniform(-3, 3, (4, 7, 50)).astype(np.float32)
    y = rng.uniform(-3, 3, (4, 7, 50)).astype(np.float32)
    got = hm.heights(x, y)
    assert got.dtype == np.float32 and got.shape == x.shape
    assert np.array_equal(got, naive_heights(hm, x, y))
    hm.H[3, 4] = 1.75                               # a changed map is seen (the pad is rebuilt per new map only)
    hm2 = HeightMap(hm.H.copy(), hm.res, hm.x0, hm.y0)
    assert np.array_equal(hm2.heights(x, y), naive_heights(hm2, x, y))


def test_no_poster_detection_until_the_detector_has_loaded():
    from test_ekf_wiring import M                 # MissionNode, with ROS stubbed
    n = NS(det_ready=threading.Event(), exit_color=None, det_worker=None)
    assert M.find_posters(n, np.zeros((4, 4, 3), np.uint8)) == ([], {}, [])
