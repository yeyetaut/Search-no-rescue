"""Accumulates per-frame poster recognitions into a de-duplicated list of targets with locations."""

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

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

    def add(self, label: str, conf: float, x: float, y: float, poster: str = '',
            map_x: Optional[float] = None, map_y: Optional[float] = None):
        self.n_obs += 1
        a = 1.0 / self.n_obs          # running mean of position
        self.x += a * (x - self.x)
        self.y += a * (y - self.y)
        if map_x is not None and map_y is not None:
            if self.map_x is None:
                self.map_x, self.map_y = map_x, map_y
            else:
                self.map_x += a * (map_x - self.map_x)
                self.map_y += a * (map_y - self.map_y)
        w = max(conf, 0.05)
        self.votes[label] += w
        if poster:
            self.posters[poster] += w

    @property
    def label(self) -> str:
        return max(self.votes, key=self.votes.get)

    @property
    def poster(self) -> str:
        return max(self.posters, key=self.posters.get) if self.posters else ''


class TargetRegistry:
    def __init__(self, merge_radius: float = 0.6, min_obs: int = 3):
        self.merge_radius = merge_radius
        self.min_obs = min_obs
        self.targets: List[Target] = []

    def add(self, label: str, conf: float, x: float, y: float, t: float, poster: str = '',
            map_x: Optional[float] = None, map_y: Optional[float] = None) -> Target:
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
        best.add(label, conf, x, y, poster, map_x=map_x, map_y=map_y)
        return best

    def report(self) -> List[dict]:
        """Targets seen at least `min_obs` times, in the order they were first seen."""
        out = []
        for t in self.targets:
            if t.n_obs < self.min_obs:
                continue
            row = {'id': t.id, 'class': t.label, 'poster': t.poster, 'x': round(t.x, 2), 'y': round(t.y, 2),
                   'observations': t.n_obs, 'first_seen_s': round(t.first_seen, 1)}
            if t.map_x is not None and t.map_y is not None:
                row['map_x'] = round(t.map_x, 2)
                row['map_y'] = round(t.map_y, 2)
            out.append(row)
        return sorted(out, key=lambda r: r['first_seen_s'])

    def classes_found(self) -> set:
        return {r['class'] for r in self.report()}

    def to_json(self, **extra) -> str:
        return json.dumps({'targets': self.report(), **extra}, indent=2)
