"""Goal-directed obstacle avoidance (a simple vector-field-histogram / follow-the-gap hybrid).

For a fan of candidate headings we compute how far the car could drive along each one before its
body (a corridor `half_width` wide) hits a scan point. Among headings that are clear for at least
`clear_dist`, we pick the one closest to the goal direction. If nothing is clear we take the heading
with the most room, and stop if even that is shorter than `stop_dist`.
"""

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np


@dataclass
class AvoidParams:
    half_width: float = 0.30      # car half-width + safety margin (m)
    clear_dist: float = 1.2       # a heading is "clear" if free for this far (m)
    stop_dist: float = 0.45       # stop if the best heading is blocked closer than this (m)
    max_steer: float = 0.2        # |angular.z| limit understood by car_control
    steer_gain: float = 0.5       # angular.z per rad of heading error
    speed: float = 0.3            # "slow" throttle
    candidate_step_deg: float = 3.0
    candidate_span_deg: float = 50.0  # look +/- this much for candidate headings


def heading_clearance(ranges: np.ndarray, angles: np.ndarray, heading: float, half_width: float) -> float:
    """Distance the corridor along `heading` can extend before hitting a scan point."""
    finite = np.isfinite(ranges)
    if not finite.any():
        return math.inf
    r, a = ranges[finite], angles[finite]
    along = r * np.cos(a - heading)
    lateral = np.abs(r * np.sin(a - heading))
    blocking = (along > 0) & (lateral < half_width)
    return float(along[blocking].min()) if blocking.any() else math.inf


def choose_command(goal_bearing: float, ranges: Sequence[float], angles: Sequence[float],
                   p: AvoidParams = AvoidParams()) -> Tuple[float, float, str, float]:
    """Return (linear_x, angular_z, mode, chosen_heading).

    goal_bearing: direction to the goal in the robot frame (rad, left positive).
    mode: 'clear' (heading straight for goal), 'avoid' (deviating), 'blocked' (stopped).
    """
    ranges = np.asarray(ranges, dtype=np.float32)
    angles = np.asarray(angles, dtype=np.float32)
    span = math.radians(p.candidate_span_deg)
    target = max(-span, min(span, goal_bearing))

    step = math.radians(p.candidate_step_deg)
    n = int(round(span / step))
    candidates = [k * step for k in range(-n, n + 1)]
    clearance = {h: heading_clearance(ranges, angles, h, p.half_width) for h in candidates}

    goal_clear = heading_clearance(ranges, angles, target, p.half_width)
    if goal_clear >= p.clear_dist:
        heading, mode = target, 'clear'
    else:
        free = [h for h in candidates if clearance[h] >= p.clear_dist]
        if free:
            heading, mode = min(free, key=lambda h: abs(h - target)), 'avoid'
        else:
            heading = max(candidates, key=lambda h: (clearance[h], -abs(h - target)))
            if clearance[heading] < p.stop_dist:
                return 0.0, 0.0, 'blocked', heading
            mode = 'avoid'

    steer = max(-p.max_steer, min(p.max_steer, p.steer_gain * heading))
    return p.speed, steer, mode, heading


class SteeringFilter:
    """Stops steering jitter on a car whose steering is effectively left / straight / right.

    - low-pass:  new = alpha * cmd + (1 - alpha) * previous
    - deadband:  |steer| below `deadband` -> drive straight (no twitching around zero)
    - hold:      after a change of direction, keep it for at least `hold_time` seconds
    """

    def __init__(self, alpha: float = 0.4, deadband: float = 0.04, hold_time: float = 0.5):
        self.alpha, self.deadband, self.hold_time = alpha, deadband, hold_time
        self.smoothed = 0.0
        self.output = 0.0
        self.last_change = -math.inf

    def __call__(self, steer: float, now: float) -> float:
        self.smoothed = self.alpha * steer + (1 - self.alpha) * self.smoothed
        out = 0.0 if abs(self.smoothed) < self.deadband else self.smoothed
        new_dir, old_dir = _sign(out), _sign(self.output)
        if new_dir != old_dir:
            if now - self.last_change < self.hold_time:
                return self.output if old_dir != 0 else 0.0
            self.last_change = now
        self.output = out
        return out

    def reset(self):
        self.smoothed = self.output = 0.0


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)
