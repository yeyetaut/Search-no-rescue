"""How busy the Jetson is during a run: one log line every few seconds.

  control  how often the 10 Hz driving loop actually runs (it shares a thread with the depth checks, so slow
           depth processing makes the car react late)
  depth    depth frames per second and milliseconds of processing each
  posters  poster checks per second (background thread) and milliseconds each (YOLO / matcher)

Thread-safe enough for this: list.append and dict swaps are atomic in CPython.
"""

import time
from typing import Dict, List, Optional, Tuple


class LoopTiming:
    def __init__(self, control_period: float = 0.1, late_factor: float = 2.5, clock=time.monotonic):
        self.clock = clock
        self.control_period = control_period
        self.late_factor = late_factor
        self.last_tick: Optional[float] = None
        self.start = clock()
        self.data: Dict[str, List[float]] = {}

    def tick(self, t: Optional[float] = None) -> None:
        """Call at the start of every control loop: records the gap since the last one."""
        t = self.clock() if t is None else t
        if self.last_tick is not None:
            self.data.setdefault('control', []).append(t - self.last_tick)
        self.last_tick = t

    def add(self, name: str, seconds: float) -> None:
        """Processing time of one depth frame ('depth') or one poster check ('posters')."""
        self.data.setdefault(name, []).append(seconds)

    def summary(self, now: Optional[float] = None) -> Tuple[str, List[str]]:
        """(one status line, warnings) for the time since the last summary, then starts a new period."""
        now = self.clock() if now is None else now
        data, self.data = self.data, {}
        period = max(1e-6, now - self.start)
        self.start = now
        parts, warnings = [], []
        gaps = data.get('control', [])
        if gaps:
            worst = max(gaps)
            parts.append(f'control every {1000 * sum(gaps) / len(gaps):.0f} ms (worst {1000 * worst:.0f})')
            if worst > self.late_factor * self.control_period:
                warnings.append(f'driving loop fell behind: {1000 * worst:.0f} ms between updates (want '
                                f'{1000 * self.control_period:.0f}), so the car reacts late. Close the desktop apps, '
                                f'lower yolo_imgsz or perception_hz')
        for name in ('depth', 'posters'):
            d = data.get(name, [])
            if d:
                parts.append(f'{name} {len(d) / period:.1f}/s, {1000 * sum(d) / len(d):.0f} ms each '
                             f'(worst {1000 * max(d):.0f})')
            else:
                parts.append(f'{name} none')
        return 'Timing: ' + ', '.join(parts), warnings
