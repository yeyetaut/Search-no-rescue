"""Optional cProfile of one thread of the mission node (9 Dec 2026). Off unless SAR_PROFILE_S is set.

  SAR_PROFILE_S=90 bash ~/maps/start_loc_test.sh          # the launch passes the environment to the nodes
  python3 -c "import pstats; pstats.Stats('~/maps/profile_main_<time>.prof').sort_stats('tottime').print_stats(30)"

Each profiled thread (main = the ROS callbacks, control, perception) writes its own .prof after SAR_PROFILE_S
seconds, to SAR_PROFILE_DIR (default ~/maps). cProfile slows the profiled code down, roughly 1.5-2x: use the
split between functions, not the absolute times.
"""

import os
import time
from typing import Optional


class ThreadProfile:
    def __init__(self, name: str, env=os.environ):
        self.name = name
        self.pr = None
        try:
            secs = float(env.get('SAR_PROFILE_S', '0') or 0)
        except ValueError:
            secs = 0.0
        if secs > 0:
            import cProfile
            self.dir = os.path.expanduser(env.get('SAR_PROFILE_DIR', '~/maps'))
            self.t_end = time.monotonic() + secs
            self.pr = cProfile.Profile()
            self.pr.enable()           # profiles the calling thread only

    @property
    def active(self) -> bool:
        return self.pr is not None

    def poll(self) -> Optional[str]:
        """Call from the profiled thread. Once the time is up: stop, write the .prof, return its path."""
        if self.pr is None or time.monotonic() < self.t_end:
            return None
        self.pr.disable()
        path = os.path.join(self.dir, f'profile_{self.name}_{time.strftime("%H%M%S")}.prof')
        try:
            self.pr.dump_stats(path)
        except OSError:
            path = None
        self.pr = None
        return path
