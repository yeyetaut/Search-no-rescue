"""Accumulates per-frame poster recognitions into a de-duplicated list of targets with locations.

A target's position is the per-axis MEDIAN of its sightings (not the mean), so one bad depth reading or
a sighting taken mid-turn can't drag the reported position away.
"""

import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

SAFE, INJURED, HOSTAGE, THREAT = 'SAFE', 'INJURED', 'HOSTAGE', 'THREAT'
FINAL_CLASSES = (SAFE, INJURED, HOSTAGE, THREAT)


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

    def add(self, label: str, conf: float, x: float, y: float, poster: str = '',
            map_x: Optional[float] = None, map_y: Optional[float] = None,
            seen_from: Optional[Tuple[float, float]] = None):
        self.n_obs += 1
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


class TargetRegistry:
    def __init__(self, merge_radius: float = 0.6, min_obs: int = 3, duplicate_radius: float = 0.4):
        self.merge_radius = merge_radius
        self.min_obs = min_obs
        self.duplicate_radius = duplicate_radius
        self.targets: List[Target] = []

    def add(self, label: str, conf: float, x: float, y: float, t: float, poster: str = '',
            map_x: Optional[float] = None, map_y: Optional[float] = None,
            seen_from: Optional[Tuple[float, float]] = None) -> Target:
        """Merge a recognition into the nearest target of the same class, or start a new one.

        Different classes are never merged: two posters can stand closer together than merge_radius.
        """
        best, best_d = None, self.merge_radius
        for tg in self.targets:
            d = math.hypot(tg.x - x, tg.y - y)
            if d < best_d and tg.label == label:
                best, best_d = tg, d
        if best is None:
            best = Target(id=len(self.targets) + 1, x=x, y=y, map_x=map_x, map_y=map_y, first_seen=t)
            self.targets.append(best)
        best.add(label, conf, x, y, poster, map_x=map_x, map_y=map_y, seen_from=seen_from)
        return best

    def report(self, distinct: bool = False) -> List[dict]:
        """Targets seen at least `min_obs` times, in the order they were first seen. distinct: one per standee
        (distinct()), for what the judges see (the semantic map); all of them for the run log."""
        out = []
        for t in (self.distinct() if distinct else self.targets):
            if t.n_obs < self.min_obs:
                continue
            row = {'id': t.id, 'class': t.label, 'poster': t.poster, 'x': round(t.x, 2), 'y': round(t.y, 2),
                   'observations': t.n_obs, 'first_seen_s': round(t.first_seen, 1)}
            if t.map_x is not None and t.map_y is not None:
                row['map_x'] = round(t.map_x, 2)
                row['map_y'] = round(t.map_y, 2)
            out.append(row)
        return sorted(out, key=lambda r: r['first_seen_s'])

    def distinct(self, min_obs: Optional[int] = None) -> List[Target]:
        """Targets seen at least min_obs times (default: the confirmation count), most observations first, one
        per standee: a target closer than duplicate_radius to a better-seen one is the same standee read as
        another class (targets of different classes are never merged in add()), so it is dropped rather than
        reported as a second answer."""
        min_obs = self.min_obs if min_obs is None else min_obs
        out: List[Target] = []
        for t in sorted(self.targets, key=lambda t: -t.n_obs):
            if t.n_obs < min_obs:
                continue
            if any(math.hypot(t.x - k.x, t.y - k.y) < self.duplicate_radius for k in out):
                continue
            out.append(t)
        return out

    def answers(self, to_world, max_n: int = 12, fill: bool = False) -> List[Tuple[float, float, str]]:
        """(x, y, class) for the judged answer file: one per standee (distinct()), most observations first (only
        the first max_n entries count), positioned with to_world(map_x, map_y) -> (x, y).
        fill: if fewer than max_n are confirmed, add targets seen fewer times (down to once) in the free slots,
        most seen first - a wrong entry costs nothing, a right one scores."""
        rows = []
        chosen = self.distinct(1 if fill else None)
        if fill:                                   # confirmed ones first, then the rest by observations
            chosen.sort(key=lambda t: (t.n_obs < self.min_obs, -t.n_obs))
        for t in chosen:
            if t.map_x is None or t.map_y is None:
                continue
            x, y = to_world(t.map_x, t.map_y)
            rows.append((round(float(x), 2), round(float(y), 2), t.label))
        return rows[:max_n]

    def classes_found(self) -> set:
        return {r['class'] for r in self.report()}

    def to_json(self, **extra) -> str:
        return json.dumps({'targets': self.report(), **extra}, indent=2)
