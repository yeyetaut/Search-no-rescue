"""Accumulates per-frame poster recognitions into a de-duplicated list of targets with locations.

A target's position is the per-axis MEDIAN of its sightings (not the mean), so one bad depth reading or
a sighting taken mid-turn can't drag the reported position away.
"""

import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

SAFE, INJURED, HOSTAGE, THREAT = 'SAFE', 'INJURED', 'HOSTAGE', 'THREAT'
FINAL_CLASSES = (SAFE, INJURED, HOSTAGE, THREAT)


def is_design(poster: str) -> bool:
    """A poster name that names one design ('Threat 2', 'SAFE (BLUE Star)', a matcher reference), not just a class
    ('THREAT': YOLO when the design wasn't clear). Every poster in the arena has its own design (9 Dec)."""
    return bool(poster) and poster.upper() not in FINAL_CLASSES


@dataclass
class Target:
    id: int
    x: float
    y: float
    map_x: Optional[float] = None
    map_y: Optional[float] = None
    votes: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    posters: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    n_obs: int = 0
    first_seen: float = 0.0
    xs: List[float] = field(default_factory=list)
    ys: List[float] = field(default_factory=list)
    map_xs: List[float] = field(default_factory=list)
    map_ys: List[float] = field(default_factory=list)
    seen_from: List[Tuple[float, float]] = field(default_factory=list)   # car position (same frame as x, y)
    map_seen_from: List[Tuple[float, float]] = field(default_factory=list)   # car position (map frame)

    def add(self, label: str, conf: float, x: float, y: float, poster: str = '',
            map_x: Optional[float] = None, map_y: Optional[float] = None,
            seen_from: Optional[Tuple[float, float]] = None,
            map_seen_from: Optional[Tuple[float, float]] = None):
        self.n_obs += 1
        if map_seen_from is not None and map_x is not None:
            self.map_seen_from.append((float(map_seen_from[0]), float(map_seen_from[1])))
        if seen_from is not None:
            self.seen_from.append((float(seen_from[0]), float(seen_from[1])))
        self.xs.append(x)
        self.ys.append(y)
        self.x = statistics.median(self.xs)
        self.y = statistics.median(self.ys)
        if map_x is not None and map_y is not None:
            self.map_xs.append(map_x)
            self.map_ys.append(map_y)
            self.map_x = statistics.median(self.map_xs)
            self.map_y = statistics.median(self.map_ys)
        w = max(conf, 0.05)
        self.votes[label] += w
        if poster:
            self.posters[poster] += w

    def facing(self) -> Optional[float]:
        """Direction the poster faces (same frame as x, y): the mean direction from it to where it was seen from
        (YOLO reads a poster from its front). None if never seen with a position."""
        if not self.seen_from:
            return None
        ux = sum((sx - self.x) / max(1e-6, math.hypot(sx - self.x, sy - self.y)) for sx, sy in self.seen_from)
        uy = sum((sy - self.y) / max(1e-6, math.hypot(sx - self.x, sy - self.y)) for sx, sy in self.seen_from)
        return math.atan2(uy, ux) if math.hypot(ux, uy) > 1e-6 else None

    @property
    def label(self) -> str:
        return max(self.votes, key=self.votes.get)

    @property
    def poster(self) -> str:
        return max(self.posters, key=self.posters.get) if self.posters else ''

    @property
    def design(self) -> str:
        """The most-voted design among its sightings ('' if none named one)."""
        d = {k: v for k, v in self.posters.items() if is_design(k)}
        return max(d, key=d.get) if d else ''


def snap_along_ray(x: float, y: float, sx: float, sy: float, occupied: Callable[[float, float], bool],
                   max_shift: float = 0.5, offset: float = 0.05, step: float = 0.02) -> Optional[Tuple[float, float]]:
    """Move a poster seen from (sx, sy) at (x, y) along that line of sight onto the nearest wall or obstacle face
    within max_shift (stopping `offset` in front of it), or None if there is none. The bearing to a poster is
    good; its depth is what is off (stereo, 1-4 m), so the line of sight is the direction to correct along.
    Posters stand against walls and obstacles: 9 Dec, 11 of 23 targets were within 0.1 m of one, 7 more 0.15-0.5 m."""
    d = math.hypot(x - sx, y - sy)
    if d < 0.2:
        return None
    ux, uy = (x - sx) / d, (y - sy) / d
    best = None
    k = 0
    while k * step <= max_shift:                     # nearest first: try +s and -s along the ray
        for s in ((k * step,) if k == 0 else (k * step, -k * step)):
            r = d + s
            if r <= 0.2:
                continue
            if occupied(sx + ux * r, sy + uy * r):
                # the face: step back towards the car until free, then `offset` more. Not further back than
                # max_shift from the reading: seen at a shallow angle, a point deep in a wall would slide far
                # along it (the caller then moves it to the nearest free point instead)
                while r > 0.2 and occupied(sx + ux * r, sy + uy * r):
                    r -= step / 2
                    if r < d - max_shift:
                        return None
                r = max(0.2, r - offset)
                best = (sx + ux * r, sy + uy * r)
                break
        if best is not None:
            return best
        k += 1
    return None


def nearest_free(x: float, y: float, occupied: Callable[[float, float], bool], max_dist: float = 1.0,
                 step: float = 0.025, n_dirs: int = 24, margin: float = 0.05) -> Optional[Tuple[float, float]]:
    """The nearest free point (`margin` clear of the face) to (x, y) within max_dist, or None. For a target that
    ends up inside a wall, outside the court or inside an obstacle (a long depth reading that no face along the
    line of sight caught): the poster is on the face nearest to where it was put."""
    r = step
    while r <= max_dist:
        free = [2 * math.pi * k / n_dirs for k in range(n_dirs)
                if not occupied(x + r * math.cos(2 * math.pi * k / n_dirs), y + r * math.sin(2 * math.pi * k / n_dirs))]
        if free:
            def entry(a):                      # where this direction leaves the obstacle, to ~2 mm
                lo, hi = r - step, r
                while hi - lo > 0.002:
                    mid = (lo + hi) / 2
                    lo, hi = (lo, mid) if not occupied(x + mid * math.cos(a), y + mid * math.sin(a)) else (mid, hi)
                return hi
            a = min(free, key=entry)
            rr = entry(a) + margin
            return x + rr * math.cos(a), y + rr * math.sin(a)
        r += step
    return None


class TargetRegistry:
    def __init__(self, merge_radius: float = 0.6, min_obs: int = 3, duplicate_radius: float = 0.4,
                 design_merge_radius: float = 1.5, same_class_radius: float = 0.75):
        self.merge_radius = merge_radius
        self.min_obs = min_obs
        self.duplicate_radius = duplicate_radius
        self.design_merge_radius = design_merge_radius
        # distinct(): a same-class target this close to a better-seen one is the same poster, its depth readings
        # split into two clusters (9 Dec, 14:15 session: 20 distinct targets for ~12 standees, e.g. SAFE 202 / 22
        # obs 0.62 m apart along the line of sight, THREAT 205 / 102 0.62 m, INJURED 48 / 17 0.43 m)
        self.same_class_radius = same_class_radius
        self.targets: List[Target] = []
        # occupied(map_x, map_y) -> bool from the static map (walls + obstacles): reported positions are snapped
        # onto the face their poster stands against (snap_along_ray). None: no snapping.
        self.occupied: Optional[Callable[[float, float], bool]] = None
        self.snap_max_shift = 0.35   # 9 Dec simulation: 0.5 pulled standees < 0.5 m from a wall onto the wall
        self.clamp_max = 1.0         # a target inside a wall / obstacle / off the court moves to the nearest free point

    def map_position(self, t: Target) -> Optional[Tuple[float, float]]:
        """Its map position, snapped onto a wall / obstacle face along the mean line of sight when one is close;
        if it is still inside something (off the court, in a box), moved to the nearest free point."""
        if t.map_x is None or t.map_y is None:
            return None
        if self.occupied is None:
            return t.map_x, t.map_y
        try:
            if t.map_seen_from:
                sx = statistics.median(p[0] for p in t.map_seen_from)
                sy = statistics.median(p[1] for p in t.map_seen_from)
                s = snap_along_ray(t.map_x, t.map_y, sx, sy, self.occupied, self.snap_max_shift)
                if s is not None:
                    return s
            if self.occupied(t.map_x, t.map_y):
                c = nearest_free(t.map_x, t.map_y, self.occupied, self.clamp_max)
                if c is not None:
                    return c
        except Exception:  # noqa: BLE001 - a bad map lookup must not lose the target
            pass
        return t.map_x, t.map_y

    def add(self, label: str, conf: float, x: float, y: float, t: float, poster: str = '',
            map_x: Optional[float] = None, map_y: Optional[float] = None,
            seen_from: Optional[Tuple[float, float]] = None,
            map_seen_from: Optional[Tuple[float, float]] = None) -> Target:
        """Merge a recognition into the nearest target of the same class, or start a new one.

        Different classes are never merged: two posters can stand closer together than merge_radius.
        With a design (is_design(poster)): into the target of that design if one is within design_merge_radius
        (each design is one poster, however far its depth readings scatter), and never into a target that is
        already another design.
        """
        best = None
        named = is_design(poster)
        if named:
            same = [(math.hypot(tg.x - x, tg.y - y), i) for i, tg in enumerate(self.targets) if tg.design == poster]
            same = [c for c in same if c[0] < self.design_merge_radius]
            if same:
                best = self.targets[min(same)[1]]
        if best is None:
            best_d = self.merge_radius
            for tg in self.targets:
                d = math.hypot(tg.x - x, tg.y - y)
                if d < best_d and tg.label == label and not (named and tg.design and tg.design != poster):
                    best, best_d = tg, d
        if best is None:
            best = Target(id=len(self.targets) + 1, x=x, y=y, map_x=map_x, map_y=map_y, first_seen=t)
            self.targets.append(best)
        best.add(label, conf, x, y, poster, map_x=map_x, map_y=map_y, seen_from=seen_from,
                 map_seen_from=map_seen_from)
        return best

    def report(self, distinct: bool = False) -> List[dict]:
        """Targets seen at least `min_obs` times, in the order they were first seen. distinct: one per standee
        (distinct()), for what the judges see (the semantic map); all of them for the run log."""
        out = []
        for t in (self.distinct() if distinct else self.targets):
            if t.n_obs < self.min_obs:
                continue
            row = {'id': t.id, 'class': t.label, 'poster': t.poster, 'design': t.design, 'x': round(t.x, 2),
                   'y': round(t.y, 2), 'observations': t.n_obs, 'first_seen_s': round(t.first_seen, 1)}
            mp = self.map_position(t)
            if mp is not None:
                row['map_x'] = round(mp[0], 2)
                row['map_y'] = round(mp[1], 2)
                row['snapped'] = round(math.hypot(mp[0] - t.map_x, mp[1] - t.map_y), 2)
            out.append(row)
        return sorted(out, key=lambda r: r['first_seen_s'])

    def distinct(self, min_obs: Optional[int] = None, keep_far_designs: bool = False) -> List[Target]:
        """Targets seen at least min_obs times (default: the confirmation count), most observations first, one
        per standee: a target closer than duplicate_radius to a better-seen one is the same standee read as
        another class (targets of different classes are never merged in add()), so it is dropped rather than
        reported as a second answer. Designs: a second target of a design already kept is dropped (each design is
        in the arena once), unless keep_far_designs and it is farther than design_merge_radius: for the answer file
        (10 Dec: YOLO named at least two standees 6 m apart 'Threat 3' in four runs, and the 'each design once' rule
        dropped a real THREAT; an extra answer costs nothing, a missing one does). NOT for 'all targets found'
        (that would end the search early on a wrongly named extra). Different designs are kept however close."""
        min_obs = self.min_obs if min_obs is None else min_obs
        out: List[Target] = []
        for t in sorted(self.targets, key=lambda t: -t.n_obs):
            if t.n_obs < min_obs:
                continue
            d = t.design
            if d and any(k.design == d and not (keep_far_designs and
                                                math.hypot(t.x - k.x, t.y - k.y) >= self.design_merge_radius)
                         for k in out):
                continue
            if any(not (d and k.design and k.design != d) and (
                    math.hypot(t.x - k.x, t.y - k.y) < self.duplicate_radius or
                    (k.label == t.label and math.hypot(t.x - k.x, t.y - k.y) < self.same_class_radius))
                   for k in out):
                continue
            out.append(t)
        return out

    def answers(self, to_world, max_n: int = 12, fill: bool = False) -> List[Tuple[float, float, str]]:
        """(x, y, class) for the judged answer file: one per standee (distinct()), most observations first (only
        the first max_n entries count), positioned with to_world(map_x, map_y) -> (x, y).
        fill: if fewer than max_n are confirmed, add targets seen fewer times (down to once) in the free slots,
        most seen first - a wrong entry costs nothing, a right one scores."""
        rows = []
        chosen = self.distinct(1 if fill else None, keep_far_designs=True)
        if fill:                                   # confirmed ones first, then the rest by observations
            chosen.sort(key=lambda t: (t.n_obs < self.min_obs, -t.n_obs))
        for t in chosen:
            mp = self.map_position(t)
            if mp is None:
                continue
            x, y = to_world(*mp)
            rows.append((round(float(x), 2), round(float(y), 2), t.label))
        return rows[:max_n]

    def classes_found(self) -> set:
        return {r['class'] for r in self.report()}

    def to_json(self, **extra) -> str:
        return json.dumps({'targets': self.report(), **extra}, indent=2)
