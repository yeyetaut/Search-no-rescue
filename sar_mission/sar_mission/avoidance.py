"""Goal-directed obstacle avoidance (a simple vector-field-histogram / follow-the-gap hybrid).

For a fan of candidate headings we compute how far the car could drive along each one before its
body (a corridor `half_width` wide) hits a scan point. Among headings that are clear for at least
`clear_dist`, we pick the one closest to the goal direction. If nothing is clear we take the heading
with the most room, and stop if even that is shorter than `stop_dist`.

With turn_radius > 0 (5 Dec) the room along a heading is measured along the path the car can really drive
there: a full-lock arc until it points that way, then straight. The car can't turn on the spot; with the old
straight corridors a heading 50 deg off looked clear while the arc to it (1.1 m forward at a 1.5 m radius) ran
into the wall the car then hit (4 Dec runs: colour check saw the wall at 0.4-0.7 m, 'avoid', still hit it).
"""

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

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
    turn_radius: float = 0.0      # m at full lock; > 0 = measure room along the arc the car drives (path_clearance)
    escape_dist: float = 0.0      # no heading clear for clear_dist and the best has less room than this: stop
                                  #   ('blocked', so the mission reverses) instead of creeping on (0 = off)


def heading_clearance(ranges: np.ndarray, angles: np.ndarray, heading: float, half_width: float) -> float:
    """Distance the corridor along `heading` can extend before hitting a scan point."""
    finite = np.isfinite(ranges)
    if not finite.any():
        return math.inf
    r, a = ranges[finite], angles[finite]
    along = r * np.cos(a - heading)
    lateral = np.abs(r * np.sin(a - heading))
    # >= 0: a range of 0 means 'touching' (blind view, car past a virtual wall, inside a hit circle) and must
    # block every heading. With > 0 it blocked nothing and the car drove on at full speed (5 Dec review)
    blocking = (along >= 0) & (lateral < half_width)
    return float(along[blocking].min()) if blocking.any() else math.inf


def path_clearance(ranges: np.ndarray, angles: np.ndarray, headings: Sequence[float], half_width: float,
                   radius: float, max_len: float = 3.0, step: float = 0.05) -> np.ndarray:
    """For each heading: how far the car can drive along the path it really takes there (full-lock arc of
    `radius` until it points that way, then straight) before its body (`half_width` either side of the
    path) reaches a scan point. Same answer as heading_clearance when radius = 0. inf = clear to max_len.

    A scan point blocks the path where the path passes closest to it (if that is within half_width), at that
    distance along the path. Points behind the start or past the end of the path don't block.
    """
    headings = np.asarray(headings, dtype=np.float64)
    finite = np.isfinite(ranges)
    if not finite.any():
        return np.full(headings.shape, np.inf)
    r, a = np.asarray(ranges, np.float64)[finite], np.asarray(angles, np.float64)[finite]
    px, py = r * np.cos(a), r * np.sin(a)                            # car frame: x forward, y left
    s = np.arange(0.0, max_len + step / 2, step)                     # (S,)
    sign = np.sign(headings)[:, None]                                # (H, 1)
    if radius > 0:
        turn = radius * np.abs(headings)[:, None]                    # arc length to reach the heading
        phi = np.minimum(s[None, :], turn) / radius                  # (H, S) angle turned so far
        ax, ay = radius * np.sin(phi), sign * radius * (1 - np.cos(phi))
        th = sign * phi
    else:                                                            # turns on the spot: straight along h
        turn = np.zeros((len(headings), 1))
        ax = ay = np.zeros((len(headings), len(s)))
        th = np.repeat(headings[:, None], len(s), axis=1)
    straight = np.maximum(s[None, :] - turn, 0.0)
    cx = ax + straight * np.cos(th)                                  # (H, S) path centre
    cy = ay + straight * np.sin(th)
    dx = px[None, None, :] - cx[:, :, None]                          # (H, S, N)
    dy = py[None, None, :] - cy[:, :, None]
    d2 = dx * dx + dy * dy
    k = np.argmin(d2, axis=1)                                        # (H, N) nearest path sample per point
    hh = np.arange(len(headings))[:, None]
    nn = np.arange(len(px))[None, :]
    tk = th[hh, k]
    t = dx[hh, k, nn] * np.cos(tk) + dy[hh, k, nn] * np.sin(tk)      # along-path offset from that sample
    lat = np.abs(-dx[hh, k, nn] * np.sin(tk) + dy[hh, k, nn] * np.cos(tk))
    along = s[k] + t
    blocks = (lat < half_width) & (along >= -1e-9) & (along <= max_len)   # range 0 blocks (see heading_clearance)
    return np.where(blocks, np.maximum(along, 0.0), np.inf).min(axis=1)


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
    if p.turn_radius > 0:
        room = path_clearance(ranges, angles, candidates + [target], p.half_width, p.turn_radius,
                              max_len=max(3.0, 2 * p.clear_dist))
        clearance = dict(zip(candidates, room[:-1].tolist()))
        goal_clear = float(room[-1])
    else:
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
            if clearance[heading] < max(p.stop_dist, p.escape_dist):
                return 0.0, 0.0, 'blocked', heading
            mode = 'avoid'

    steer = max(-p.max_steer, min(p.max_steer, p.steer_gain * heading))
    return p.speed, steer, mode, heading


# ---------------------------------------------------------------- turning circle (car-like steering)
# The car can't turn on the spot: at full steering it drives a circle of `radius` (measured 3 Dec: ~1.5 m
# at max_steer 0.2). A target inside that circle can't be reached going forward - the car orbits it.
# Reversing with the wheels turned the OTHER way swings the nose towards the target (a 3-point turn).

def blocked_turn_side(goal_bearing: float, ranges: Sequence[float], angles: Sequence[float],
                      min_bearing: float = math.radians(20.0)) -> int:
    """Blocked (e.g. nose to a wall): which way the nose should swing while reversing, +1 = left.

    Towards the goal when it is clearly to one side, else towards the more open half of the scan.
    Reverse with the wheels turned the other way (wheel = -side) to swing the nose that way.
    """
    if abs(goal_bearing) >= min_bearing:
        return 1 if goal_bearing > 0 else -1
    r = np.nan_to_num(np.asarray(ranges, dtype=np.float32), nan=0.0, posinf=20.0, neginf=0.0)
    a = np.asarray(angles, dtype=np.float32)
    left, right = r[a > 0], r[a < 0]
    lm = float(np.median(left)) if left.size else 0.0
    rm = float(np.median(right)) if right.size else 0.0
    return 1 if lm >= rm else -1


def turn_center(x: float, y: float, yaw: float, radius: float, side: int) -> Tuple[float, float]:
    """Centre of the full-lock circle; side +1 = turning left, -1 = right."""
    return x - side * radius * math.sin(yaw), y + side * radius * math.cos(yaw)


def arc_pose(x: float, y: float, yaw: float, radius: float, side: int, s: float) -> Tuple[float, float, float]:
    """Pose after driving arc length s (negative = reversing) at full lock towards `side`."""
    cx, cy = turn_center(x, y, yaw, radius, side)
    dyaw = side * s / radius
    ang = math.atan2(y - cy, x - cx) + dyaw
    return cx + radius * math.cos(ang), cy + radius * math.sin(ang), yaw + dyaw


def _bearing(x, y, yaw, tx, ty) -> float:
    b = math.atan2(ty - y, tx - x) - yaw
    return math.atan2(math.sin(b), math.cos(b))


def reverse_turn_side(x: float, y: float, yaw: float, tx: float, ty: float, radius: float,
                      min_bearing: float = math.radians(60), margin: float = 0.1) -> int:
    """+1/-1 = the target (tx, ty) is on that side, inside the full-lock circle and at least min_bearing
    off the nose: reverse with the wheels turned to -side. 0 = a forward turn gets there."""
    b = _bearing(x, y, yaw, tx, ty)
    if abs(b) < min_bearing:
        return 0
    side = 1 if b >= 0 else -1
    cx, cy = turn_center(x, y, yaw, radius, side)
    return side if math.hypot(tx - cx, ty - cy) < radius - margin else 0


def reverse_turn_done(x: float, y: float, yaw: float, tx: float, ty: float, radius: float, side: int,
                      margin: float = 0.1, aligned: float = math.radians(30)) -> bool:
    """Stop reversing once a forward turn reaches the target (hysteresis: radius + margin), or the nose
    already points within `aligned` of it."""
    if abs(_bearing(x, y, yaw, tx, ty)) < aligned:
        return True
    cx, cy = turn_center(x, y, yaw, radius, side)
    return math.hypot(tx - cx, ty - cy) >= radius + margin


def blind_reverse_allowed(map_room: float, pose_trusted: bool, used: int, max_used: int,
                          min_room: float = 0.3) -> bool:
    """Stuck, and the map says there's no room behind: back off anyway (a short, 'blind' reverse) only when the map
    check can't be believed - the pose is lost / unsure / outside the court - and only `max_used` times per waypoint.
    10 Dec runs 1 and 2: with a wrong pose the map put a wall behind the car ("no room to reverse (0.0 m clear
    behind)" 121 and 79 times), it never backed out of a poster 1.1 m ahead and skipped 34-35 waypoints as stuck.
    There is no rear camera: keep the reverse short (blind_reverse_dist)."""
    return map_room < min_room and not pose_trusted and used < max_used


class HeadingPID:
    """PID on heading error (rad, left positive) -> angular.z for car_control.

    - P: same role as the old `steer_gain` (kp = steer_gain, ki = kd = 0 reproduces it exactly)
    - I: removes a steady drift, e.g. a steering servo trim that isn't quite centred
    - D: damps zig-zag; low-pass filtered (d_alpha) and skipped on the first sample after reset(),
         so a jump in the target heading (new waypoint, clear <-> avoid) doesn't kick the steering
    Anti-windup: the integral is clamped to +-i_limit and does not grow while the output is saturated
    in the same direction as the error.
    i_zone (rad): the integral only runs while |error| < i_zone, so a turn can't wind it up (that caused
    the overshoot); it then only learns the steering trim on near-straight driving, and soft_reset()
    keeps it across waypoints and pauses. i_zone = inf reproduces the old behaviour.
    trim: the steering the car needs to drive straight (left +), the I term's starting value: the run starts with
    it instead of learning it from 0 (9 Dec: every green start veered left ~30 deg in ~2 s; 3 Dec: straight needs
    ~0.07 right).
    """

    def __init__(self, kp: float = 0.5, ki: float = 0.0, kd: float = 0.0, max_out: float = 0.2,
                 i_limit: float = 0.5, d_alpha: float = 0.5, max_dt: float = 0.5, i_zone: float = math.inf,
                 trim: float = 0.0):
        self.kp, self.ki, self.kd, self.i_zone = kp, ki, kd, i_zone
        self.max_out, self.i_limit, self.d_alpha, self.max_dt = max_out, i_limit, d_alpha, max_dt
        self.trim = trim
        self.reset()

    def reset(self):
        self.integral = max(-self.i_limit, min(self.i_limit, self.trim / self.ki)) if self.ki > 0 else 0.0
        self.soft_reset()

    def soft_reset(self):
        """Target heading jumps (new waypoint, mode change, pause): drop the D history. The integral is
        kept when i_zone is finite (it is then a learned steering trim, not turn wind-up)."""
        if not math.isfinite(self.i_zone):
            self.integral = 0.0
        self.d_filt = 0.0
        self.prev_error = None
        self.prev_t = None
        self.terms = (0.0, 0.0, 0.0)   # last (p, i, d) contributions, for debugging

    def __call__(self, error: float, now: float, integrate: bool = True) -> float:
        """integrate False (the car standing): the I term is held, not learned."""
        dt = None if self.prev_t is None else now - self.prev_t
        if dt is not None and not (0.0 < dt <= self.max_dt):
            self.soft_reset()          # stalled loop or clock jump: don't differentiate/integrate across it
            dt = None
        p = self.kp * error
        if dt is not None:
            raw_d = (error - self.prev_error) / dt
            self.d_filt = self.d_alpha * raw_d + (1 - self.d_alpha) * self.d_filt
            new_int = max(-self.i_limit, min(self.i_limit, self.integral + error * dt))
            unclamped = p + self.ki * new_int + self.kd * self.d_filt
            saturated_same_way = abs(unclamped) > self.max_out and _sign(unclamped) == _sign(error)
            if integrate and not saturated_same_way and abs(error) < self.i_zone:
                self.integral = new_int
        i = self.ki * self.integral
        d = self.kd * self.d_filt
        self.prev_error, self.prev_t = error, now
        self.terms = (p, i, d)
        return max(-self.max_out, min(self.max_out, p + i + d))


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
        self.last_change = -math.inf      # else the old hold timer blocks the first steer after a reverse


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


# ---------------------------------------------------------------- impacts (glass, 3 Dec)
# The ZED sees through glass and the glass reflections corrupt the pose, so neither the depth scan nor the
# virtual walls stop the car at a glass wall. Hitting something shows up without the pose being right:
# forward speed is commanded but the car stops moving.

class StallDetector:
    """Forward commanded but not moving.

    'impact':   the car was moving (>= moving_speed) and then stopped (< stopped_speed) for impact_time while
                forward was still commanded - it ran into something.
    'no start': forward commanded for start_grace (the ESC needs ~1-1.7 s to get going) without ever moving.
    Call update() every control tick; it resets whenever forward isn't commanded (pauses, reversing).
    """

    def __init__(self, moving_speed: float = 0.15, stopped_speed: float = 0.05, impact_time: float = 0.6,
                 start_grace: float = 2.5, moving_after: float = 0.5):
        self.moving_speed, self.stopped_speed = moving_speed, stopped_speed
        self.impact_time, self.start_grace = impact_time, start_grace
        self.moving_after = moving_after      # s of forward command before a speed reading counts as 'moving'
        self.reset()

    def reset(self):
        self.cmd_since = None
        self.slow_since = None
        self.was_moving = False

    def update(self, now: float, forward_cmd: bool, speed: float):
        if not forward_cmd:
            self.reset()
            return None
        if self.cmd_since is None:
            self.cmd_since = now
        if speed >= self.moving_speed:
            # the speed estimate ignores direction and lags ~0.3-0.4 s: right after a reverse it still reads the
            # reverse speed, which made the ESC's reverse->forward delay look like an impact (5 Dec review)
            if now - self.cmd_since >= self.moving_after:
                self.was_moving = True
            self.slow_since = None
            return None
        if speed >= self.stopped_speed:
            self.slow_since = None
            return None
        if self.slow_since is None:
            self.slow_since = now
        if now - self.slow_since < self.impact_time:
            return None
        if self.was_moving:
            return 'impact'
        if now - self.cmd_since >= self.start_grace:
            return 'no start'
        return None


class JoltMeter:
    """Peak jolt from the ZED IMU over the last few seconds: how far the acceleration jumps away from its slow
    average (gravity + steady driving), smoothed over `smooth` s against motor vibration. m/s^2.

    A collision stops the car within a few hundredths of a second: from 0.3 m/s that is several m/s^2. A stall
    (the weak 104 throttle, 4 Dec) or a frozen pose (camera against a wall) has no such spike. The impact check
    uses it to tell them apart; the threshold (impact_min_jolt) has to be measured on the car (jolt_watch).
    """

    def __init__(self, tau: float = 1.0, smooth: float = 0.03, keep: float = 3.0):
        self.tau, self.smooth, self.keep = tau, smooth, keep
        self.avg = None            # slow average of the acceleration vector (gravity + steady driving)
        self.last_t = 0.0
        self.recent = deque()      # (t, acc) within `smooth`, and their running sum
        self.recent_sum = np.zeros(3)
        self.jolts = deque()       # (t, jolt) within `keep`

    def add(self, t: float, ax: float, ay: float, az: float):
        """One IMU sample (called a few hundred times a second: kept cheap)."""
        a = np.array([ax, ay, az], dtype=np.float64)
        if self.avg is None:
            self.avg, self.last_t = a.copy(), t
        dt = min(max(t - self.last_t, 0.0), 0.1)
        self.last_t = t
        self.recent.append((t, a))
        self.recent_sum += a
        while t - self.recent[0][0] >= self.smooth and len(self.recent) > 1:
            self.recent_sum -= self.recent.popleft()[1]
        while self.jolts and t - self.jolts[0][0] >= self.keep:
            self.jolts.popleft()
        smoothed = self.recent_sum / len(self.recent)
        self.jolts.append((t, float(np.linalg.norm(smoothed - self.avg))))
        self.avg += (dt / self.tau) * (a - self.avg)                  # slow: a crash spike barely moves it

    def peak(self, now: float, window: float) -> Optional[float]:
        """Largest jolt in the last `window` s, or None with no IMU data then."""
        js = [j for s, j in self.jolts if now - s <= window]
        return max(js) if js else None


def obstacle_ranges(x: float, y: float, yaw: float, angles: Sequence[float], points: Sequence[Tuple[float, float]],
                    radius: float, max_range: float = 20.0) -> np.ndarray:
    """Distance along each scan beam (angles relative to yaw, left positive) to the nearest of a set of
    circular obstacles (e.g. where the car hit something it couldn't see). inf where a beam misses them all."""
    a = yaw + np.asarray(angles, dtype=np.float64)
    c, s = np.cos(a), np.sin(a)
    out = np.full(a.shape, np.inf)
    for px, py in points:
        dx, dy = px - x, py - y
        if math.hypot(dx, dy) - radius > max_range:
            continue
        along = dx * c + dy * s                       # distance along the beam to the closest approach
        perp2 = (dx * dx + dy * dy) - along * along
        hit = (along > 0) & (perp2 <= radius * radius)
        d = along - np.sqrt(np.maximum(0.0, radius * radius - perp2))
        d = np.where(hit, np.maximum(d, 0.0), np.inf)
        out = np.minimum(out, d)
    return out.astype(np.float32)
