"""Global path planning on the pre-built RTAB-Map occupancy grid (A*, 8-connected).

The grid is downsampled to `plan_resolution` (a cell is blocked if any original cell in it is occupied),
obstacles are inflated by the car's radius, and unknown cells are allowed but cost extra.
"""

import heapq
import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]


def fill_enclosed(occupied: np.ndarray) -> np.ndarray:
    """`occupied` (bool grid) with every free pocket the car can't reach from the main floor area filled in: the inside
    of a box whose map outline is hollow, single-cell gaps in a wall line. The main floor area is the largest
    4-connected free region. 9 Dec: court_ply had 39 such pockets, 12 of them inside boxes; a pose or a poster
    position that lands in one is inside the box."""
    free = (~occupied).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    if n <= 2:
        return occupied.copy()
    main = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return lab != main


def inside_obstacle(occupied, x: float, y: float, depth: float = 0.05) -> bool:
    """(x, y) is at least `depth` m inside a wall or obstacle: occupied there and `depth` m away on all four sides.
    A pose that close to a face may just be the car touching it, so that doesn't count."""
    return all(occupied(x + dx, y + dy) for dx, dy in ((0.0, 0.0), (depth, 0.0), (-depth, 0.0), (0.0, depth),
                                                       (0.0, -depth)))


def court_bounded(occupied, width: float, length: float, margin: float = 0.05):
    """occupied(x, y) that also counts everything off the court (centred frame, `margin` m inside the walls) as
    occupied. The map has free / unknown floor outside the walls, so a plain way_out() from a pose inside a wall
    could reset AMCL outside the court (10 Dec yellow tour: AMCL (3.57, -3.20) -> reset to (3.74, -3.20))."""
    hx, hy = width / 2 - margin, length / 2 - margin

    def occ(x: float, y: float) -> bool:
        return abs(x) > hx or abs(y) > hy or occupied(x, y)
    return occ


def way_out(occupied, x: float, y: float, max_dist: float = 0.8, step: float = 0.025, clearance: float = 0.05,
            n_dirs: int = 16) -> Optional[Point]:
    """The nearest point outside the obstacle (x, y) is in, `clearance` m clear of its face, or None within max_dist."""
    r = step
    while r <= max_dist + 1e-9:
        for k in range(n_dirs):
            a = 2 * math.pi * k / n_dirs
            px, py = x + r * math.cos(a), y + r * math.sin(a)
            if not occupied(px, py):
                qx, qy = px + clearance * math.cos(a), py + clearance * math.sin(a)
                if not occupied(qx, qy):
                    return qx, qy
        r += step
    return None


class GridPlanner:
    def __init__(self, data: Sequence[int], width: int, height: int, resolution: float, origin: Point,
                 inflation_radius: float = 0.35, plan_resolution: float = 0.1,
                 occupied_threshold: int = 50, unknown_cost: float = 3.0):
        grid = np.asarray(data, dtype=np.int16).reshape(height, width)   # row = y, col = x
        f = max(1, int(round(plan_resolution / resolution)))
        h, w = (height + f - 1) // f, (width + f - 1) // f
        pad = np.full((h * f, w * f), -1, dtype=np.int16)
        pad[:height, :width] = grid
        blocks = pad.reshape(h, f, w, f)
        occupied = (blocks >= occupied_threshold).any(axis=(1, 3))
        known = (blocks >= 0).any(axis=(1, 3))

        self.res = resolution * f
        self.origin = origin
        self.h, self.w = h, w
        r = max(1, int(math.ceil(inflation_radius / self.res)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        self.occupied = occupied      # raw obstacles (not inflated): used for line of sight
        self.blocked = cv2.dilate(occupied.astype(np.uint8), kernel).astype(bool)
        self.cost = np.where(known, 1.0, unknown_cost)

    # ---------------------------------------------------------------- coordinates
    def to_cell(self, p: Point) -> Tuple[int, int]:
        return (int((p[1] - self.origin[1]) / self.res), int((p[0] - self.origin[0]) / self.res))

    def to_world(self, c: Tuple[int, int]) -> Point:
        return (self.origin[0] + (c[1] + 0.5) * self.res, self.origin[1] + (c[0] + 0.5) * self.res)

    def inside(self, c) -> bool:
        return 0 <= c[0] < self.h and 0 <= c[1] < self.w

    def free(self, c) -> bool:
        return self.inside(c) and not self.blocked[c]

    def nearest_free(self, c, max_radius_cells: int = 30) -> Optional[Tuple[int, int]]:
        if self.free(c):
            return c
        for r in range(1, max_radius_cells + 1):
            ring = [(c[0] + dr, c[1] + dc) for dr in range(-r, r + 1) for dc in (-r, r)] + \
                   [(c[0] + dr, c[1] + dc) for dr in (-r, r) for dc in range(-r + 1, r)]
            ring = [q for q in ring if self.free(q)]
            if ring:
                return min(ring, key=lambda q: (q[0] - c[0]) ** 2 + (q[1] - c[1]) ** 2)
        return None

    def is_free_point(self, p: Point) -> bool:
        return self.free(self.to_cell(p))

    # ---------------------------------------------------------------- A*
    def plan(self, start: Point, goal: Point) -> Optional[List[Point]]:
        """Path of world points from start to goal, or None if unreachable.

        Start/goal inside an inflated obstacle are moved to the nearest free cell (the robot may be
        brushing an inflated wall; a waypoint may land on an obstacle).
        """
        s = self.nearest_free(self.to_cell(start))
        g = self.nearest_free(self.to_cell(goal))
        if s is None or g is None:
            return None
        moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                 (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
        gscore = {s: 0.0}
        parent = {s: None}
        heap = [(self._h(s, g), 0.0, s)]
        while heap:
            _, gs, c = heapq.heappop(heap)
            if c == g:
                return self._reconstruct(parent, c)
            if gs > gscore[c]:
                continue
            for dr, dc, step in moves:
                n = (c[0] + dr, c[1] + dc)
                if not self.free(n):
                    continue
                if dr and dc and not (self.free((c[0] + dr, c[1])) and self.free((c[0], c[1] + dc))):
                    continue  # no corner cutting
                ng = gs + step * self.cost[n]
                if ng < gscore.get(n, math.inf):
                    gscore[n], parent[n] = ng, c
                    heapq.heappush(heap, (ng + self._h(n, g), ng, n))
        return None

    @staticmethod
    def _h(a, b) -> float:
        dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
        return (dr + dc) + (math.sqrt(2) - 2) * min(dr, dc)   # octile distance

    def _reconstruct(self, parent, c) -> List[Point]:
        cells = []
        while c is not None:
            cells.append(c)
            c = parent[c]
        return [self.to_world(c) for c in reversed(cells)]


def segment_clear(pl: 'GridPlanner', a: Point, b: Point, clearance: float, step: float = 0.05) -> bool:
    """True if no RAW (un-inflated) map obstacle is within `clearance` of the straight segment a-b. For the exit
    dock: the mat centre is closer to the side wall than the A* inflation, so A* can't plan the last leg."""
    r = int(math.ceil(clearance / pl.res))
    n = max(1, int(math.ceil(math.dist(a, b) / step)))
    for i in range(n + 1):
        t = i / n
        p = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        cr, cc = pl.to_cell(p)
        if not pl.inside((cr, cc)):
            return False
        win = pl.occupied[max(0, cr - r):cr + r + 1, max(0, cc - r):cc + r + 1]
        if win.any():
            ys, xs = np.nonzero(win)
            for yy, xx in zip(ys, xs):
                q = pl.to_world((max(0, cr - r) + yy, max(0, cc - r) + xx))
                if math.dist(q, p) < clearance + pl.res / 2:
                    return False
    return True


def lookahead_point(path: Sequence[Point], pos: Point, lookahead: float) -> Point:
    """Pure-pursuit style target: the first path point at least `lookahead` away, searching from the
    path point closest to the robot (so passed points are ignored)."""
    i0 = min(range(len(path)), key=lambda i: math.dist(path[i], pos))
    for p in path[i0:]:
        if math.dist(p, pos) >= lookahead:
            return p
    return path[-1]
