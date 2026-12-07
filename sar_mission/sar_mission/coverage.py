"""Coverage search on the pre-built map: where to drive and look, and in what order.

The target posters are moved after the arena is mapped, so the map gives us the obstacles but not the
targets. We plan a route that lets the camera see the whole search area, built greedily so that each
next move has the best value: (new area seen) / (time to drive it + look pause).

1. Coverage grid = the planner's map at `res` (0.2 m). Cells to cover: free cells in the search area.
   Occluders: occupied cells (not inflated), so the space behind a box counts as hidden.
2. Camera model: from a point with heading h the ZED sees the cells within [min_range, view_range]
   and +-fov/2 of h with a clear line of sight. It only looks forward.
3. Moves, from the car's current point and heading:
   - leg:  drive straight along a 1 m lattice (8 directions, turning at most 90 deg, up to
           `max_leg_steps`). The camera sweeps everything seen along the way.
   - jump: drive (around obstacles) to any lattice point and look along one heading there. Only the
           view at the end counts. Gets the car out of dead ends and into hidden corners. Unless the
           car would already arrive roughly facing that way, an approach waypoint `approach_dist`
           behind the point is added first (the car can't turn on the spot).
   Travel distances come from a Dijkstra distance field, so obstacles are driven around.
4. Stop at `target_fraction` covered, or when no move adds `min_gain` m2.

Because the order is greedy by value per second, a run cut short by the clock has still seen about the
most area it could in the time it had.

Facing (4 Dec): the targets are one-sided standees, so seeing a spot from behind finds nothing. With
facing_bins > 1 each cell is split into that many possible facing directions, and a look only covers the
facings whose front it sees within max_view_angle_deg. A facing pointing straight into a wall or box (its front
blocked within facing_clearance) is left out: nobody can see that poster's front. Coverage is then the share of
(cell, facing) pairs seen, so the plan prefers seeing places from several sides. facing_bins = 1 is the old
"seen once from anywhere" model. Gap filling also stops at the time budget instead of running past it.

Also here: Dijkstra distance fields (used for the exit time budget) and the exit time estimate.
"""

import heapq
import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from sar_mission.arena import wrap_angle
from sar_mission.planner import GridPlanner

Point = Tuple[float, float]
Cell = Tuple[int, int]
MaskFn = Callable[[np.ndarray, np.ndarray], np.ndarray]   # (X, Y) map-frame arrays -> bool array


@dataclass
class CoverageParams:
    res: float = 0.2                # coverage grid cell (m)
    view_range: float = 1.5         # posters recognised reliably up to here (m); ~1.7 m at HD720
    min_range: float = 0.4          # closer than this the poster doesn't fit in the frame (m)
    fov_deg: float = 90.0           # usable horizontal field of view (ZED2 is ~110 deg)
    spacing: float = 1.0            # lattice the route is built on (m)
    max_leg_steps: int = 10         # longest straight leg, in lattice steps
    approach_dist: float = 1.0      # approach waypoint this far behind a viewpoint (m)
    aligned_deg: float = 35.0       # arriving within this of the heading needs no approach waypoint
    speed: float = 0.3              # m/s, to turn distance into time
    pause: float = 1.5              # s stopped at the end of each leg
    target_fraction: float = 0.95   # stop once this much of the search area has been seen
    min_gain: float = 0.5           # m2; a leg must add at least this much new area (a cell seen once = res^2)
    max_viewpoints: int = 60        # gap-filling moves
    lane_spacings: tuple = (1.5, 2.0, 2.5)   # lane patterns tried (m)
    lane_overrun: float = 1.0       # lanes start/end this far outside the search area (m)
    turn_radius: float = 0.0        # car's full-lock turning radius (m); lanes closer than 2x need a 3-point
                                    #   turn at every lane change (0 = ignore)
    reverse_turns: bool = True      # 3-point turns available; False = lanes closer than 2x radius not used
    turn_penalty_s: float = 10.0    # time added per lane change that needs a 3-point turn
    search_budget_s: float = 720.0  # pick the best-covering lane pattern that fits in this time
    facing_bins: int = 1            # possible poster facings per cell (1 = ignore facing; 8 = every 45 deg)
    max_view_angle_deg: float = 60.0  # a poster is recognised up to this far off its front (facing_bins > 1)
    facing_clearance: float = 0.4   # m; a facing whose front is blocked this close (wall/box) can't be seen


@dataclass
class Viewpoint:
    x: float
    y: float
    heading: float
    approach: Optional[Point]       # waypoint to pass first so the car arrives facing `heading`
    gain_m2: float                  # new area this viewpoint sees
    covered_fraction: float         # of the search area, after this viewpoint
    travel_m: float                 # from the previous viewpoint

    def waypoints(self) -> List[Point]:
        return ([self.approach] if self.approach else []) + [(self.x, self.y)]


@dataclass
class CoveragePlan:
    viewpoints: List[Viewpoint] = field(default_factory=list)
    area_m2: float = 0.0            # coverable search area
    covered_fraction: float = 0.0
    length_m: float = 0.0
    est_time_s: float = 0.0
    start_fraction: float = 0.0     # of the search area already seen before this plan (mid-run re-plans)

    def waypoints(self) -> List[Point]:
        return [w for v in self.viewpoints for w in v.waypoints()]


class CoverageGrid:
    """The planner's map at the coverage resolution (map frame)."""

    def __init__(self, planner: GridPlanner, res: float = 0.2):
        f = max(1, int(round(res / planner.res)))
        h, w = -(-planner.h // f), -(-planner.w // f)
        occ = np.zeros((h * f, w * f), bool)
        occ[:planner.h, :planner.w] = planner.occupied
        blk = np.ones((h * f, w * f), bool)
        blk[:planner.h, :planner.w] = planner.blocked
        self.occ = occ.reshape(h, f, w, f).any(axis=(1, 3))
        self.free = (~blk).reshape(h, f, w, f).any(axis=(1, 3))   # drivable somewhere in the cell
        self.res = planner.res * f
        self.origin = planner.origin
        self.h, self.w = h, w
        cols, rows = np.meshgrid(np.arange(w), np.arange(h))
        self.X = self.origin[0] + (cols + 0.5) * self.res
        self.Y = self.origin[1] + (rows + 0.5) * self.res

    def to_cell(self, p: Point) -> Cell:
        return (int(math.floor((p[1] - self.origin[1]) / self.res)),
                int(math.floor((p[0] - self.origin[0]) / self.res)))

    def to_world(self, c: Cell) -> Point:
        return (self.origin[0] + (c[1] + 0.5) * self.res, self.origin[1] + (c[0] + 0.5) * self.res)

    def inside(self, c: Cell) -> bool:
        return 0 <= c[0] < self.h and 0 <= c[1] < self.w


# ---------------------------------------------------------------- distance fields
def nearest_true(mask: np.ndarray, c: Cell, max_cells: int = 15) -> Optional[Cell]:
    if 0 <= c[0] < mask.shape[0] and 0 <= c[1] < mask.shape[1] and mask[c]:
        return c
    cells = np.argwhere(mask)
    if cells.size == 0:
        return None
    d2 = (cells[:, 0] - c[0]) ** 2 + (cells[:, 1] - c[1]) ** 2
    i = int(np.argmin(d2))
    return (int(cells[i, 0]), int(cells[i, 1])) if d2[i] <= max_cells ** 2 else None


def distance_field(free: np.ndarray, start: Cell, res: float) -> np.ndarray:
    """Driving distance (m) from `start` to every cell (8-connected Dijkstra, no corner cutting)."""
    h, w = free.shape
    s = nearest_true(free, start)
    dist = [[math.inf] * w for _ in range(h)]
    if s is None:
        return np.full((h, w), np.inf)
    fr = free.tolist()
    r2 = math.sqrt(2)
    steps = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
             (-1, -1, r2), (-1, 1, r2), (1, -1, r2), (1, 1, r2))
    dist[s[0]][s[1]] = 0.0
    heap = [(0.0, s[0], s[1])]
    while heap:
        d, r, c = heapq.heappop(heap)
        if d > dist[r][c]:
            continue
        for dr, dc, k in steps:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < h and 0 <= nc < w and fr[nr][nc]):
                continue
            if dr and dc and not (fr[r + dr][c] and fr[r][c + dc]):
                continue
            nd = d + k
            if nd < dist[nr][nc]:
                dist[nr][nc] = nd
                heapq.heappush(heap, (nd, nr, nc))
    return np.array(dist) * res


def field_distance(grid: CoverageGrid, D: np.ndarray, p: Point, search_cells: int = 3) -> Optional[float]:
    """Distance-field value at `p`; if p's cell is not drivable, the best nearby one plus the step."""
    r, c = grid.to_cell(p)
    best = None
    for dr in range(-search_cells, search_cells + 1):
        for dc in range(-search_cells, search_cells + 1):
            q = (r + dr, c + dc)
            if grid.inside(q) and math.isfinite(D[q]):
                v = D[q] + math.hypot(dr, dc) * grid.res
                best = v if best is None else min(best, v)
    return best


def exit_time_needed(dist_m: float, speed: float, safety: float = 1.5, margin: float = 60.0) -> float:
    """Seconds to keep in reserve for driving `dist_m` to the exit."""
    return dist_m / max(speed, 0.05) * safety + margin


# ---------------------------------------------------------------- search more or exit?
def expected_new_targets(missing: int, seen_before: float, seen_after: float, detect_prob: float = 0.8) -> float:
    """Targets a stretch of extra search is expected to find, if it takes the search area seen from
    `seen_before` to `seen_after` (fractions).

    An unfound target is either on ground not seen yet, or on seen ground but missed (the detector finds a
    target it sees with detect_prob). With targets spread evenly, the chance it's on the new ground is
    new / (unseen + seen * (1 - detect_prob)), and then it's found with detect_prob.
    """
    if missing <= 0:
        return 0.0
    pd = min(max(detect_prob, 0.0), 1.0)
    unseen = min(max(1.0 - seen_before, 0.0), 1.0)
    new = min(max(seen_after - seen_before, 0.0), unseen)
    where = unseen + (1.0 - unseen) * (1.0 - pd)
    if where <= 0.0:
        return 0.0
    return missing * new / where * pd


def time_points_lost(arrive_now: float, extra_s: float, full_until: float = 300.0, tmax: float = 600.0,
                     points: float = 20.0, at_tmax: float = 0.5) -> float:
    """Exit-time points lost by arriving extra_s later than arrive_now (s of run clock). v2 rules: full
    `points` up to full_until, then linear down to points * at_tmax at tmax (1 point per 30 s)."""
    rate = points * (1.0 - at_tmax) / max(1e-6, tmax - full_until)

    def late(a):
        return max(0.0, min(a, tmax) - full_until)
    return rate * (late(arrive_now + max(0.0, extra_s)) - late(arrive_now))



def extra_search_budget(t: float, chunk: float, exit_deadline: float, exit_need: float,
                        search_time_limit: float) -> float:
    """Seconds an extra-search stretch may take: one chunk, no later than the exit budget allows, and no later
    than search_time_limit (the control loop starts the exit there, so coverage past it would never be driven)."""
    return min(chunk, exit_deadline - t - exit_need, search_time_limit - t)


def extra_search_cost(t: float, extra_s: float, exit_now_s: float, exit_after_s: float,
                      full_until: float = 300.0, tmax: float = 600.0, points: float = 20.0,
                      time_shift: float = 0.0) -> float:
    """Exit-time points an extra-search stretch costs.

    t: launch clock now. extra_s: the stretch's driving time. exit_now_s / exit_after_s: exit drive time from here /
    from the stretch's last waypoint. The arrival moves from t + exit_now_s by extra_s plus however much longer the
    exit drive gets (a stretch to the far side makes it longer; never counted as shorter than 0 extra).
    time_shift: s of the session already used before this launch (tmax - time_available after a restart). The
    points clock is the session clock, so its 5-min and 10-min marks come that much earlier on the launch clock."""
    delay = max(0.0, extra_s + exit_after_s - exit_now_s)
    return time_points_lost(t + exit_now_s, delay, full_until - time_shift, tmax - time_shift, points)


# ---------------------------------------------------------------- visibility
def _view_offsets(range_cells: float, min_cells: float):
    R = int(math.ceil(range_cells))
    dr, dc = np.mgrid[-R:R + 1, -R:R + 1]
    d = np.hypot(dr, dc)
    keep = (d <= range_cells) & (d >= min_cells)
    dr, dc = dr[keep], dc[keep]
    ang = np.arctan2(dr, dc)                       # rows = +y, cols = +x
    t = np.linspace(0.0, 1.0, int(math.ceil(2 * range_cells)) + 2)[1:-1]
    sr = np.rint(dr[:, None] * t).astype(int)      # cells along each line of sight
    sc = np.rint(dc[:, None] * t).astype(int)
    return dr, dc, ang, sr, sc, R




# ---------------------------------------------------------------- camera sweep
class _Camera:
    """Marks the search-area (cell, facing) pairs the camera sees from a pose / along a drive.

    Pair index = region cell index * nb + facing bin. With nb = 1 a pair is just the cell.
    """

    def __init__(self, g: CoverageGrid, region_idx: np.ndarray, p: CoverageParams):
        self.g = g
        self.dr, self.dc, self.ang, self.sr, self.sc, R = _view_offsets(p.view_range / g.res, p.min_range / g.res)
        self.pad = R + 1
        self.occ = np.pad(g.occ, self.pad, constant_values=False)   # off the map: nothing blocks the view
        self.idx = np.pad(region_idx, self.pad, constant_values=-1)
        self.half_fov = math.radians(p.fov_deg) / 2
        self.nb = max(1, int(p.facing_bins))
        if self.nb > 1:
            # a poster facing phi is seen from the camera if the camera is in front of it: the direction from
            # the poster back to the camera (ang + pi) is within max_view_angle of phi
            phis = np.arange(self.nb) * 2 * math.pi / self.nb
            back = self.ang[:, None] + math.pi
            off = np.abs(np.arctan2(np.sin(back - phis[None, :]), np.cos(back - phis[None, :])))
            self.bins_seen = off <= math.radians(p.max_view_angle_deg) + 1e-9     # (n_offsets, nb)
        # one look sees ~2.7 of a cell's 8 facings (60 deg): gains count a cell seen once as res^2, so
        # min_gain means the same with or without facings
        per_look = float(self.bins_seen.sum(axis=1).mean()) if self.nb > 1 else 1.0
        self.pair_area = g.res ** 2 / max(per_look, 1e-9)
        self._los = {}

    def visible(self, cell: Cell, heading: float) -> np.ndarray:
        """Pair indices seen from `cell` looking along `heading`."""
        if cell not in self._los:
            R0, C0 = cell[0] + self.pad, cell[1] + self.pad
            if not (0 <= R0 < self.idx.shape[0] and 0 <= C0 < self.idx.shape[1]):
                return np.zeros(0, int)
            tgt = self.idx[R0 + self.dr, C0 + self.dc]
            self._los[cell] = (tgt >= 0) & ~self.occ[R0 + self.sr, C0 + self.sc].any(axis=1), tgt
        seen, tgt = self._los[cell]
        fov = np.abs(np.arctan2(np.sin(self.ang - heading), np.cos(self.ang - heading))) <= self.half_fov
        keep = seen & fov
        if self.nb == 1:
            return tgt[keep]
        o, b = np.nonzero(self.bins_seen[keep])
        return tgt[keep][o] * self.nb + b

    def drive(self, covered: np.ndarray, path) -> None:
        """Mark everything seen while driving along a polyline (camera facing the direction of travel)."""
        step = self.g.res
        for a, b in zip(path, path[1:]):
            d = math.dist(a, b)
            if d < 1e-6:
                continue
            h = math.atan2(b[1] - a[1], b[0] - a[0])
            for i in range(int(d / step) + 1):
                t = i * step / d
                covered[self.visible(self.g.to_cell((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)), h)] = True


def facing_blocked(g: CoverageGrid, region: np.ndarray, nb: int, clearance: float) -> np.ndarray:
    """(n_region * nb) bool: True where a poster in that cell facing that way would face a wall or box within
    `clearance` (or the map edge), so its front can't be seen. All False when nb == 1."""
    cells = np.argwhere(region)
    out = np.zeros((len(cells), nb), bool)
    if nb == 1 or len(cells) == 0:
        return out.ravel()
    n_steps = max(1, int(math.ceil(clearance / g.res)))
    for b in range(nb):
        phi = b * 2 * math.pi / nb
        for k in range(1, n_steps + 1):
            d = min(k * g.res, clearance)
            r = np.floor(cells[:, 0] + 0.5 + d * math.sin(phi) / g.res).astype(int)
            c = np.floor(cells[:, 1] + 0.5 + d * math.cos(phi) / g.res).astype(int)
            inside = (r >= 0) & (r < g.h) & (c >= 0) & (c < g.w)
            blk = ~inside
            blk[inside] = g.occ[r[inside], c[inside]]
            out[:, b] |= blk
    return out.ravel()


def _path_length(path) -> float:
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


# ---------------------------------------------------------------- lanes
def lane_layout(region_xy: np.ndarray, angle: float, spacing: float) -> Tuple[int, float]:
    """(number of lanes, real distance between neighbouring lanes) when lanes at most `spacing` apart
    cover the region across `angle`. The lanes are spread evenly, so the real spacing is often smaller."""
    v = -region_xy[:, 0] * math.sin(angle) + region_xy[:, 1] * math.cos(angle)
    width = float(v.max() - v.min())
    n = max(1, int(math.ceil(width / spacing - 1e-6)))     # 10.0000001 / 2.5 is still 4 lanes
    return n, width / n


def lane_waypoints(region_xy: np.ndarray, start: Point, angle: float, spacing: float,
                   overrun: float) -> List[Point]:
    """Back-and-forth lanes over the region cells (N x 2, map frame), along the direction `angle`.

    The first lane is the one nearest the start, entered from its end nearest the start.
    """
    ca, sa = math.cos(angle), math.sin(angle)
    u = region_xy[:, 0] * ca + region_xy[:, 1] * sa           # along the lanes
    v = -region_xy[:, 0] * sa + region_xy[:, 1] * ca          # across the lanes
    n, _ = lane_layout(region_xy, angle, spacing)
    vs = [v.min() + (v.max() - v.min()) * (i + 0.5) / n for i in range(n)]
    u0, u1 = u.min() - overrun, u.max() + overrun
    su, sv = start[0] * ca + start[1] * sa, -start[0] * sa + start[1] * ca
    if abs(sv - vs[-1]) < abs(sv - vs[0]):
        vs.reverse()
    forward = abs(su - u0) <= abs(su - u1)
    pts = []
    for vv in vs:
        a, b = (u0, u1) if forward else (u1, u0)
        pts += [(a * ca - vv * sa, a * sa + vv * ca), (b * ca - vv * sa, b * sa + vv * ca)]
        forward = not forward
    return pts


class _Setup:
    """Grid, search region, camera and which (cell, facing) pairs count - shared by plan and evaluate."""

    def __init__(self, planner: GridPlanner, region_fn: MaskFn, p: CoverageParams):
        self.g = g = CoverageGrid(planner, p.res)
        self.region = region_fn(g.X, g.Y) & ~g.occ
        self.n_region = int(self.region.sum())
        self.area_m2 = self.n_region * g.res ** 2
        region_idx = np.full(self.region.shape, -1, int)
        region_idx[self.region] = np.arange(self.n_region)
        self.cam = _Camera(g, region_idx, p)
        # facings that face a wall can't be seen: they start as covered and don't count
        self.blocked = facing_blocked(g, self.region, self.cam.nb, p.facing_clearance)
        self.n_blocked = int(self.blocked.sum())
        self.n_pairs = self.n_region * self.cam.nb - self.n_blocked

    def frac(self, covered: np.ndarray) -> float:
        if self.n_pairs <= 0:
            return 1.0
        return (int(np.count_nonzero(covered)) - self.n_blocked) / self.n_pairs


def clip_lanes(pts: List[Point], ok: MaskFn, step: float = 0.1) -> List[Point]:
    """Shorten each lane (consecutive pairs of lane_waypoints) to the part where ok(x, y) holds, so lane ends
    respect the drive area (e.g. 'stay 2 m off the end walls') and the coverage estimate counts only what the
    car will really see. A lane with no such part is dropped."""
    out = []
    for a, b in zip(pts[0::2], pts[1::2]):
        n = max(2, int(math.dist(a, b) / step) + 1)
        t = np.linspace(0.0, 1.0, n)
        xs, ys = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        good = np.nonzero(ok(xs, ys))[0]
        if len(good):
            out += [(float(xs[good[0]]), float(ys[good[0]])), (float(xs[good[-1]]), float(ys[good[-1]]))]
    return out


# ---------------------------------------------------------------- planner
# Lattice directions for gap filling: heading k * 45 deg -> (row step, col step); rows = +y, cols = +x
_DIRS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
_HEADINGS = [wrap_angle(math.radians(45 * k)) for k in range(8)]


def plan_coverage(planner: GridPlanner, start: Point, start_yaw: float, region_fn: MaskFn,
                  candidate_fn: MaskFn, p: CoverageParams = CoverageParams(),
                  lane_angle: float = 0.0, seen: Sequence[Tuple[float, float, float]] = (),
                  use_lanes: bool = True) -> CoveragePlan:
    """Search route (map frame) that lets the camera see the cells where region_fn is true.

    region_fn: where targets can be (e.g. the 10 x 10 m search area).
    candidate_fn: where gap-filling moves may go (e.g. search area + buffer corridor).
    lane_angle: direction of the arena's x axis in the map frame (lanes are tried along x and y).
    seen: (x, y, heading) poses the camera has already looked from (re-planning mid-run): counted as covered.
    use_lanes: False = gap filling only, from `start` (re-planning mid-run: lanes would redo covered ground).
    """
    S = _Setup(planner, region_fn, p)
    g, region, cam, frac = S.g, S.region, S.cam, S.frac
    nb, n_region = cam.nb, S.n_region
    plan = CoveragePlan(area_m2=S.area_m2)
    if S.n_pairs <= 0:
        plan.covered_fraction = 1.0
        return plan
    cell_area = cam.pair_area               # m2 credited per newly seen (cell, facing) pair

    already = S.blocked.copy()
    for x, y, h in seen:
        already[cam.visible(g.to_cell((x, y)), h)] = True

    def fresh():
        return already.copy()

    # --- gap-filling lattice: straight legs between points 1 m apart, 8 directions
    step = max(1, int(round(p.spacing / g.res)))
    sub = np.zeros_like(region)
    sub[step // 2::step, step // 2::step] = True
    lattice = {}                                            # (r, c) -> (x, y)
    for r, c in zip(*np.nonzero(candidate_fn(g.X, g.Y) & g.free & sub)):
        xy = g.to_world((int(r), int(c)))
        if planner.is_free_point(xy):
            lattice[(int(r), int(c))] = xy
    vis = {(r, c, k): cam.visible((r, c), h) for (r, c) in lattice for k, h in enumerate(_HEADINGS)}

    def edge_free(a: Point, b: Point) -> bool:
        n = max(2, int(math.dist(a, b) / (planner.res * 0.5)))
        return all(planner.is_free_point((a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n))
                   for i in range(n + 1))

    edges = {}                                              # (r, c, k) -> next lattice cell, if drivable
    for (r, c), xy in lattice.items():
        for k, (dy, dx) in enumerate(_DIRS):
            q = (r + dy * step, c + dx * step)
            if q in lattice and edge_free(xy, lattice[q]):
                edges[(r, c, k)] = q

    scratch = np.zeros(n_region * nb, bool)
    aligned = math.radians(p.aligned_deg)

    def leg_options(covered, cell, k_now):
        """Straight legs from a lattice point, turning at most 90 deg: (gain, length, end cell, k)."""
        out = []
        for turn in (-2, -1, 0, 1, 2):
            k = (k_now + turn) % 8
            unit = p.spacing * (math.sqrt(2) if k % 2 else 1.0)
            cur, gain, touched = cell, 0, []
            for n in range(1, p.max_leg_steps + 1):
                cur = edges.get((cur[0], cur[1], k))
                if cur is None:
                    break
                idx = vis[(cur[0], cur[1], k)]
                new = idx[~covered[idx] & ~scratch[idx]]
                scratch[new] = True
                touched.append(new)
                gain += new.size
                out.append((gain * cell_area, n * unit, cur, k))
            for t in touched:
                scratch[t] = False
        return out

    def gap_fill(covered: np.ndarray, pos: Point, yaw: float, time_left: float) -> Tuple[List[Viewpoint], float]:
        """Greedy legs / jumps on the lattice, best new area per second, until target_fraction or time_left
        (s) runs out."""
        out, length = [], 0.0
        c0 = g.to_cell(pos)
        cell_now = c0 if c0 in lattice and math.dist(lattice[c0], pos) < 0.3 else None
        used_jumps = set()
        while len(out) < p.max_viewpoints and frac(covered) < p.target_fraction:
            k_now = int(round(yaw / (math.pi / 4))) % 8
            best = None                     # (score, gain, travel, end cell, k, approach, is_leg)
            if cell_now is not None:
                for gain, length_leg, end, k in leg_options(covered, cell_now, k_now):
                    if gain >= p.min_gain and length_leg / p.speed + p.pause <= time_left:
                        score = gain / (length_leg / p.speed + p.pause)
                        if best is None or score > best[0]:
                            best = (score, gain, length_leg, end, k, None, True)
            # jumps: drive around obstacles to any lattice point and look along one heading there
            D = distance_field(g.free, g.to_cell(pos), g.res)
            for (r, c), (x, y) in lattice.items():
                if not math.isfinite(D[r, c]):
                    continue
                straight = math.hypot(x - pos[0], y - pos[1])
                arrive = math.atan2(y - pos[1], x - pos[0]) if straight >= 0.5 else yaw
                for k in range(8):
                    if (r, c, k) in used_jumps:
                        continue
                    idx = vis[(r, c, k)]
                    gain = np.count_nonzero(~covered[idx]) * cell_area
                    if gain < p.min_gain:
                        continue
                    if abs(wrap_angle(arrive - _HEADINGS[k])) <= aligned:
                        travel, approach = float(D[r, c]), None
                    else:
                        approach = (x - p.approach_dist * math.cos(_HEADINGS[k]),
                                    y - p.approach_dist * math.sin(_HEADINGS[k]))
                        d_ap = field_distance(g, D, approach, search_cells=0) \
                            if planner.is_free_point(approach) else None
                        if d_ap is None:
                            continue
                        travel = d_ap + p.approach_dist
                    # a car can't spin round: a first point behind it costs a 3-point turn (or a loop), counted as
                    # the distance it drives in turn_penalty_s. Without this, re-plans mid-run (everything ahead
                    # already seen) send the car straight back behind itself.
                    fx_, fy_ = approach if approach is not None else (x, y)
                    if p.turn_radius > 0 and math.hypot(fx_ - pos[0], fy_ - pos[1]) >= 0.3 and \
                            abs(wrap_angle(math.atan2(fy_ - pos[1], fx_ - pos[0]) - yaw)) > math.pi / 2:
                        travel += p.turn_penalty_s * p.speed
                    if travel / p.speed + p.pause > time_left:
                        continue
                    score = gain / (travel / p.speed + p.pause)
                    if best is None or score > best[0]:
                        best = (score, gain, travel, (r, c), k, approach, False)
            if best is None:
                break
            _, gain, travel, end, k, approach, is_leg = best
            if is_leg:      # everything seen along the leg is now covered
                cur = cell_now
                while cur != end:
                    cur = edges[(cur[0], cur[1], k)]
                    covered[vis[(cur[0], cur[1], k)]] = True
            else:
                covered[vis[(end[0], end[1], k)]] = True
                used_jumps.add((end[0], end[1], k))
            x, y = lattice[end]
            out.append(Viewpoint(x, y, _HEADINGS[k], approach, gain, float(frac(covered)), travel))
            length += travel
            time_left -= travel / p.speed + p.pause
            pos, yaw, cell_now = (x, y), _HEADINGS[k], end
        return out, length

    if not use_lanes:
        covered = fresh()
        f0 = float(frac(covered))
        fill, fill_len = gap_fill(covered, start, start_yaw, p.search_budget_s)
        return CoveragePlan(viewpoints=fill, area_m2=plan.area_m2, covered_fraction=float(frac(covered)),
                            length_m=fill_len, est_time_s=fill_len / p.speed + len(fill) * p.pause,
                            start_fraction=f0)

    # --- lanes (both orientations, each spacing), simulated on the map with A* detours, then gap filling.
    # Keep the plan that fits the time budget with the best coverage (to 1 %), then the fastest.
    region_xy = np.stack([g.X[region], g.Y[region]], axis=1)
    best_plan, best_key = None, None
    for angle in (lane_angle, lane_angle + math.pi / 2):
        layouts = {sp: lane_layout(region_xy, angle, sp) for sp in p.lane_spacings}
        tight_of = {sp: n > 1 and real < 2 * p.turn_radius for sp, (n, real) in layouts.items()}  # U-turn > gap
        spacings = list(p.lane_spacings)
        if not p.reverse_turns:              # no 3-point turns: only lane gaps the car can U-turn in
            spacings = [sp for sp in spacings if not tight_of[sp]] or [max(spacings)]
        for spacing in spacings:
            n_lanes, tight = layouts[spacing][0], tight_of[spacing]
            covered = fresh()
            cand = CoveragePlan(area_m2=plan.area_m2)
            pos, yaw = start, start_yaw
            for w in clip_lanes(lane_waypoints(region_xy, start, angle, spacing, p.lane_overrun), candidate_fn):
                path = planner.plan(pos, w)
                if path is None:
                    continue                      # unreachable lane end: skip it
                path = [pos] + path[1:]
                before = int(np.count_nonzero(covered))
                cam.drive(covered, path)
                leg = _path_length(path)
                if math.dist(path[-1], pos) > 0.3:
                    yaw = math.atan2(path[-1][1] - pos[1], path[-1][0] - pos[0])
                end = path[-1]                    # where the planner really gets to (lane end snapped off walls)
                gain = (int(np.count_nonzero(covered)) - before) * cell_area
                cand.viewpoints.append(Viewpoint(end[0], end[1], yaw, None, gain, float(frac(covered)), leg))
                cand.length_m += leg
                pos = path[-1]
            lanes_time = cand.length_m / p.speed + len(cand.viewpoints) * p.pause
            if tight:
                lanes_time += (n_lanes - 1) * p.turn_penalty_s
            fill, fill_len = gap_fill(covered, pos, yaw, max(0.0, p.search_budget_s - lanes_time))
            cand.viewpoints += fill
            cand.length_m += fill_len
            cand.covered_fraction = float(frac(covered))
            cand.est_time_s = lanes_time + fill_len / p.speed + len(fill) * p.pause
            fits = cand.est_time_s <= p.search_budget_s
            key = (fits, round(cand.covered_fraction, 2) if fits else 0.0, -cand.est_time_s)
            if best_key is None or key > best_key:
                best_plan, best_key = cand, key
    return best_plan


def evaluate_plan(planner: GridPlanner, start: Point, region_fn: MaskFn, plan: CoveragePlan,
                  p: CoverageParams = CoverageParams()) -> float:
    """Share of the search area (or of its (cell, facing) pairs, by p.facing_bins) a plan's route lets the
    camera see: drive each viewpoint's waypoints with A*, then look along its heading. For comparing plans."""
    S = _Setup(planner, region_fn, p)
    if S.n_pairs <= 0:
        return 1.0
    g, cam, covered = S.g, S.cam, S.blocked.copy()
    pos = start
    for v in plan.viewpoints:
        for w in v.waypoints():
            path = planner.plan(pos, w)
            if path is None:
                continue
            path = [pos] + path[1:]
            cam.drive(covered, path)
            pos = path[-1]
        covered[cam.visible(g.to_cell(pos), v.heading)] = True
    return S.frac(covered)
