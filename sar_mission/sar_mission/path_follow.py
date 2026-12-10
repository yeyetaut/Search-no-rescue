"""Follow a planned (x, y, heading) path forwards and in reverse (10 Dec: smooth tours from a Hybrid-A* planner
that knows the car's turning radius). Pure geometry, no ROS: the mission node does the driving.

Path points are (x, y, heading_rad, stop) in one frame. The motion direction of each edge k -> k+1 comes from the
geometry (the edge against the headings), so it doesn't depend on how a planner labels its cusps.
"""
import math
from typing import List, Sequence, Tuple

PathPoint = Tuple[float, float, float, int]


def load_path(flat: Sequence[float], dedup: float = 0.01) -> List[PathPoint]:
    """Flat [x, y, heading_deg, stop, ...] -> points; consecutive duplicates (< dedup m) merged (stop flags kept)."""
    if len(flat) < 8 or len(flat) % 4:
        return []
    pts: List[PathPoint] = []
    for i in range(0, len(flat), 4):
        x, y, h, s = float(flat[i]), float(flat[i + 1]), math.radians(float(flat[i + 2])), int(round(flat[i + 3]))
        if pts and math.hypot(x - pts[-1][0], y - pts[-1][1]) < dedup:
            px, py, ph, ps = pts[-1]
            pts[-1] = (px, py, h, max(ps, s))   # the later heading: the one the car leaves with
            continue
        pts.append((x, y, h, s))
    return pts if len(pts) >= 2 else []


def edge_dirs(pts: Sequence[PathPoint]) -> List[int]:
    """+1 forward / -1 reverse for each edge k -> k+1: does the car's nose point along the motion?"""
    out = []
    for a, b in zip(pts, pts[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        hx = math.cos(a[2]) + math.cos(b[2])
        hy = math.sin(a[2]) + math.sin(b[2])
        out.append(1 if dx * hx + dy * hy >= 0 else -1)
    return out


def segments(pts: Sequence[PathPoint]) -> List[Tuple[int, int, int]]:
    """(first point, last point, dir) of each run of same-direction edges; a segment's last point is the next
    one's first (the cusp)."""
    d = edge_dirs(pts)
    segs, s0 = [], 0
    for k in range(1, len(d) + 1):
        if k == len(d) or d[k] != d[s0]:
            segs.append((s0, k, d[s0]))
            s0 = k
    return segs


def nearest_on(points: Sequence[Tuple[float, float]], pos, lo: int, hi: int) -> Tuple[int, float]:
    """Index (lo..hi) of the point nearest pos and its distance."""
    best, bd = lo, float('inf')
    for k in range(lo, hi + 1):
        dd = math.dist(points[k], pos)
        if dd < bd:
            best, bd = k, dd
    return best, bd


def lookahead_target(points: Sequence[Tuple[float, float]], pos, i: int, end: int, dist: float):
    """First point from index i to end at least dist from pos (else the end point), and its index."""
    for k in range(i, end + 1):
        if math.dist(points[k], pos) >= dist:
            return points[k], k
    return points[end], end


def passed_point(pos, yaw: float, direction: int, target) -> bool:
    """True once the car has driven past target along its motion direction (target behind it)."""
    mx, my = math.cos(yaw) * direction, math.sin(yaw) * direction
    return (target[0] - pos[0]) * mx + (target[1] - pos[1]) * my < 0.0


def pursuit_curvature(pos, yaw: float, direction: int, target, min_ld: float = 0.2) -> float:
    """Pure pursuit: curvature (1/m, + = the motion turns left/CCW) of the arc through target, for the car moving
    forward (direction +1) or backward (-1)."""
    dx, dy = target[0] - pos[0], target[1] - pos[1]
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = c * dx + s * dy, -s * dx + c * dy          # target in the car frame (x forward)
    if direction < 0:
        lx, ly = -lx, -ly                               # frame of the motion (x backward)
    ld = max(min_ld, math.hypot(lx, ly))
    return 2.0 * ly / (ld * ld)


def steer_fraction(curvature: float, direction: int, fwd_radius: float, rev_radius: float,
                   rev_steer_frac: float, limit: float = 1.0) -> float:
    """Fraction of full lock (+ = wheels left) for a motion curvature. Forward: full lock = 1 / fwd_radius.
    Reverse (measured at rev_steer_frac of lock: radius rev_radius): the wheels go the other way, since backing
    with the wheels left turns the motion clockwise."""
    if direction > 0:
        f = curvature * fwd_radius
    else:
        f = -curvature * rev_radius * rev_steer_frac
    return max(-limit, min(limit, f))
