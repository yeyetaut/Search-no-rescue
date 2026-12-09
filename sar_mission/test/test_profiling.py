import os
import time

from sar_mission.profiling import ThreadProfile


def test_off_without_the_environment_variable():
    p = ThreadProfile('main', env={})
    assert not p.active and p.poll() is None


def test_writes_a_profile_when_the_time_is_up(tmp_path):
    p = ThreadProfile('main', env={'SAR_PROFILE_S': '0.01', 'SAR_PROFILE_DIR': str(tmp_path)})
    assert p.active
    sum(i * i for i in range(1000))
    time.sleep(0.02)
    path = p.poll()
    assert path and os.path.exists(path) and not p.active
    assert p.poll() is None


def test_bad_value_means_off():
    assert not ThreadProfile('main', env={'SAR_PROFILE_S': 'x'}).active
