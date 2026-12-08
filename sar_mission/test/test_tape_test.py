"""tape_test (ZED distance vs tape) and the region-of-interest ZED config (8 Dec). No ROS."""

import math
import os

import numpy as np
import pytest
import yaml

from sar_mission.tape_test import ROI_TOP, along_start, band_valid_fraction, path_stats, summarise

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_path_stats():
    poses = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.1), (3.0, 0.0, math.radians(5))]
    path, straight, dyaw = path_stats(poses)
    assert path == pytest.approx(3.0) and straight == pytest.approx(3.0) and dyaw == pytest.approx(5.0)
    assert path_stats([(0, 0, 0)]) == (0.0, 0.0, 0.0)


def test_band_valid_fraction_looks_at_the_bottom_rows_only():
    d = np.full((100, 10), np.nan, np.float32)
    d[:70] = 2.0                                   # top 70 %: valid
    assert band_valid_fraction(d) == 0.0
    d[85:] = 0.5                                   # half the band
    assert band_valid_fraction(d) == pytest.approx(0.5)


def test_summary_per_label():
    rows = [{'label': 'noroi', 'ratio': '0.84'}, {'label': 'noroi', 'ratio': '0.86'}, {'label': 'roi', 'ratio': '0.97'}]
    s = summarise(rows)
    assert s['noroi'][0] == 2 and s['noroi'][1] == pytest.approx(0.85) and s['noroi'][2] == pytest.approx(0.02)
    assert s['roi'] == (1, pytest.approx(0.97), 0.0)


def test_roi_config_masks_tracking_only_and_keeps_the_mapping_settings():
    load = lambda f: yaml.safe_load(open(os.path.join(HERE, 'config', f)))['/**']['ros__parameters']  # noqa: E731
    base, roi = load('zed_mapping.yaml'), load('zed_mapping_roi.yaml')
    for k, v in base.items():
        assert roi[k] == v                         # same speed-ups as the normal mapping config
    r = roi['region_of_interest']
    assert r['apply_to_depth'] is False and r['apply_to_positional_tracking'] is True and r['automatic_roi'] is False
    poly = yaml.safe_load(r['manual_polygon'])
    assert max(y for _, y in poly) == pytest.approx(ROI_TOP)        # the band tape_test checks is the masked one


def test_along_start_ignores_sideways_drift():
    """Started facing +y (parallel to the wall), drove 1.6 m up the court but drifted 0.4 m sideways."""
    along, side = along_start([(0.0, 0.0, math.pi / 2), (-0.4, 1.6, math.pi / 2 + 0.2)])
    assert along == pytest.approx(1.6) and side == pytest.approx(0.4)
