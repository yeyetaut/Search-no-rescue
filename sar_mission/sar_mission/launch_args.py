"""Per-run launch arguments shared by launch/mission.launch.py and launch/live_slam.launch.py.

Both launch files must accept the same per-run settings: on 5 Dec live_slam.launch.py was found to lack the
answer_start_* arguments, so in the online-SLAM run every answer would have been written in the car's own start
frame. One list here, used by both, and a test that checks it.
"""

import os
import tempfile
from typing import Callable, Dict, Tuple, Union

# name: (default, description). Strings stay strings; the rest are floats (use decimals on the command line).
RUN_ARGS: Dict[str, Tuple[str, str]] = {
    'start_zone': ('green', 'red | blue | green | yellow'),
    'start_yaw_deg': ('999.0', 'car heading in the arena frame (deg); 999 = facing the court centre'),
    'start_x': ('999.0', "car's real start position in the arena frame (m); 999 = the start zone's centre"),
    'start_y': ('999.0', ''),
    # the judges' world frame for the answer file: car start position + heading in it
    'answer_start_x': ('0.0', "car's start position in the judges' frame (m), for the answer file"),
    'answer_start_y': ('0.0', ''),
    'answer_start_yaw_deg': ('0.0', "car's start heading in the judges' frame (deg)"),
    # after a restart: seconds of the 13-min session left, so every deadline moves earlier to fit
    'time_available': ('600.0', 's of the session left at this launch (600 = a full run)'),
}
STRING_ARGS = ('start_zone',)


def run_params(get: Callable[[str], str]) -> Dict[str, Union[str, float]]:
    """The per-run settings from the launch configuration (`get(name)` -> the string given on the command line)."""
    return {k: (get(k) if k in STRING_ARGS else float(get(k))) for k in RUN_ARGS}


def run_params_file(params: dict) -> str:
    """Per-run settings as a yaml file keyed by the node's name, loaded after mission.yaml.

    On Foxy a launch dict (or -p) is applied as '/**' and loses to the 'sar_mission:' entries in
    mission.yaml, so start_zone etc. were silently ignored (found 3 Dec). A file with the same node key,
    loaded last, wins.
    """
    path = os.path.join(tempfile.gettempdir(), f'sar_mission_run_{os.getpid()}.yaml')
    lines = ['sar_mission:', '  ros__parameters:']
    for k, v in params.items():
        lines.append(f"    {k}: '{v}'" if isinstance(v, str) else f'    {k}: {v!r}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return path
