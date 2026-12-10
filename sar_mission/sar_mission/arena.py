"""Arena geometry: frames, zone positions and the search route.

Arena frame: origin at the court centre, x across the court (width), y along it (length), metres.
v2 rules (27 Nov 2026): a ~7 x 10 m court (squash court) with four 1.5 x 1.5 m corner zones, targets at
least 1 m from any zone:

    red (top-left)      blue (top-right)
    green (bottom-left) yellow (bottom-right)

All of this is configurable in config/mission.yaml - measure the real court on the day.
"""

import math
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

Point = Tuple[float, float]
Pose = Tuple[float, float, float]

COURT_WIDTH, COURT_LENGTH, ZONE_SIZE = 7.0, 10.0, 1.5


ZoneSize = Union[float, Sequence[float]]


def zone_wh(zone_size: ZoneSize) -> Point:
    """(across, along) size of a corner zone: one number = square, or [across, along]."""
    if isinstance(zone_size, (int, float)):
        return float(zone_size), float(zone_size)
    zx, zy = zone_size
    return float(zx), float(zy)


def zone_centers(width: float = COURT_WIDTH, length: float = COURT_LENGTH,
                 zone_size: ZoneSize = ZONE_SIZE) -> Dict[str, Point]:
    zx, zy = zone_wh(zone_size)
    hx, hy = width / 2 - zx / 2, length / 2 - zy / 2
    return {'red': (-hx, hy), 'blue': (hx, hy), 'green': (-hx, -hy), 'yellow': (hx, -hy)}


DEFAULT_ZONE_CENTERS: Dict[str, Point] = zone_centers()


def default_ring(width: float = COURT_WIDTH, length: float = COURT_LENGTH, zone_size: ZoneSize = ZONE_SIZE) -> Point:
    """Half-sizes of the corridor loop: its corners sit at the inner corners of the zones."""
    zx, zy = zone_wh(zone_size)
    return width / 2 - zx, length / 2 - zy


def _ring(ring: Union[float, Sequence[float]]) -> Point:
    if isinstance(ring, (int, float)):
        return float(ring), float(ring)
    return float(ring[0]), float(ring[1])


def in_court(ax, ay, width: float = COURT_WIDTH, length: float = COURT_LENGTH, margin: float = 0.0):
    """True where (ax, ay) is inside the court, at least `margin` from the walls (works on arrays)."""
    return (np.abs(ax) <= width / 2 - margin) & (np.abs(ay) <= length / 2 - margin)


def in_target_area(ax, ay, width: float = COURT_WIDTH, length: float = COURT_LENGTH,
                   zone_size: ZoneSize = ZONE_SIZE, zone_clearance: float = 1.0, wall_margin: float = 0.0):
    """True where a target may stand: inside the court and at least zone_clearance from every zone."""
    zx, zy = zone_wh(zone_size)
    dx = np.maximum(0.0, (width / 2 - zx) - np.abs(ax))           # distance to the nearest zone rectangle
    dy = np.maximum(0.0, (length / 2 - zy) - np.abs(ay))
    return in_court(ax, ay, width, length, wall_margin) & (np.hypot(dx, dy) >= zone_clearance)


def court_wall_ranges(ax: float, ay: float, ayaw: float, angles, width: float = COURT_WIDTH,
                      length: float = COURT_LENGTH, inset: float = 0.0, max_range: float = 20.0,
                      end_inset: float = 0.0, wall_insets: Sequence[float] = (0.0, 0.0, 0.0, 0.0)) -> np.ndarray:
    """Distance (m) from (ax, ay) along each scan beam to the court wall, in the arena frame.

    angles: beam directions relative to the heading ayaw (left positive), as from depth_to_scan.
    A plain wall can give the ZED no depth at all (3 Dec), so these 'virtual walls' are merged into the
    depth scan: the walls never move and the pose is known. inset > 0 pulls the walls in (pose error margin);
    end_inset pulls in only the end walls (y = +-length/2), which are plain and make the ZED lose tracking
    up close (3 Dec), so the car turns away from them earlier. wall_insets adds a per-wall pull-in in the
    order (-x, +x, -y, +y), e.g. for the glass wall.
    """
    a = ayaw + np.asarray(angles, dtype=np.float64)
    c, s = np.cos(a), np.sin(a)
    xn, xp, yn, yp = (float(v) for v in wall_insets)
    hxn, hxp = width / 2 - inset - xn, width / 2 - inset - xp
    hyn, hyp = length / 2 - inset - end_inset - yn, length / 2 - inset - end_inset - yp
    with np.errstate(divide='ignore', invalid='ignore'):
        tx = np.where(c > 1e-9, (hxp - ax) / c, np.where(c < -1e-9, (-hxn - ax) / c, np.inf))
        ty = np.where(s > 1e-9, (hyp - ay) / s, np.where(s < -1e-9, (-hyn - ay) / s, np.inf))
    return np.clip(np.minimum(tx, ty), 0.0, max_range).astype(np.float32)


WALLS = ('-x', '+x', '-y', '+y')     # arena walls: x = -width/2, x = +width/2, y = -length/2, y = +length/2


def wall_insets_for(wall: str, inset: float) -> Tuple[float, float, float, float]:
    """(-x, +x, -y, +y) insets with `inset` on one named wall ('' = none)."""
    out = [0.0, 0.0, 0.0, 0.0]
    if wall:
        if wall not in WALLS:
            raise ValueError(f'unknown wall {wall!r}: use one of {WALLS} or ""')
        out[WALLS.index(wall)] = inset
    return tuple(out)


def away_from_wall(ax, ay, wall: str, margin: float, width: float = COURT_WIDTH, length: float = COURT_LENGTH):
    """True where (ax, ay) is at least `margin` from one named wall ('' = everywhere). Works on arrays: the
    area-mask form of keep_route_off_wall, for planners that should never put a waypoint there."""
    if not wall or margin <= 0:
        return np.ones(np.shape(ax), bool)
    if wall not in WALLS:
        raise ValueError(f'unknown wall {wall!r}: use one of {WALLS} or ""')
    d = {'-x': np.asarray(ax) + width / 2, '+x': width / 2 - np.asarray(ax),
         '-y': np.asarray(ay) + length / 2, '+y': length / 2 - np.asarray(ay)}[wall]
    return d >= margin


def keep_route_off_wall(route: Sequence[Point], wall: str, margin: float, width: float = COURT_WIDTH,
                        length: float = COURT_LENGTH) -> List[Point]:
    """Move waypoints so they stay at least `margin` from one wall (e.g. the glass wall: depth sees through
    it and its reflections corrupt the visual odometry, 3 Dec). Consecutive duplicates are dropped."""
    if not wall:
        return list(route)
    if wall not in WALLS:
        raise ValueError(f'unknown wall {wall!r}: use one of {WALLS} or ""')
    out: List[Point] = []
    for x, y in route:
        if wall == '-x':
            x = max(x, -width / 2 + margin)
        elif wall == '+x':
            x = min(x, width / 2 - margin)
        elif wall == '-y':
            y = max(y, -length / 2 + margin)
        else:
            y = min(y, length / 2 - margin)
        if not out or math.dist(out[-1], (x, y)) > 1e-6:
            out.append((x, y))
    return out


def wrap_angle(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def to_local(origin: Pose, x: float, y: float) -> Point:
    """(x, y) expressed in the frame of `origin` (x forward, y left of that pose)."""
    dx, dy = x - origin[0], y - origin[1]
    c, s = math.cos(origin[2]), math.sin(origin[2])
    return c * dx + s * dy, -s * dx + c * dy


def judges_xy(ax: float, ay: float, court_w: float, court_l: float, inset: float = None) -> Point:
    """Arena frame (court centre, metres) -> the judges' answer frame (metres): origin at the RED corner (where the
    red mat's corner meets the two walls), +x along the short edge towards yellow, +y along the long edge towards
    green. Same axes as ours (red is at -x/-y), so it is a shift by half the court (11 Dec 2026 instructions:
    yellow corner (638, 0) cm, green (0, 972), blue (638, 972)).
    inset: clamp into the court, this far inside the walls. Every standee is inside, so an answer off the court
    (depth overshoot onto the wall behind a standee: 10 Dec 16:12 had THREAT at x 6.93 m) only gets closer to all
    of them when moved to the nearest point inside (projection onto a convex set)."""
    x, y = ax + court_w / 2.0, ay + court_l / 2.0
    if inset is not None:
        x = min(max(x, inset), court_w - inset)
        y = min(max(y, inset), court_l - inset)
    return x, y


def answer_line(cls: str, x_m: float, y_m: float) -> str:
    """One judged answer line, 'CLASS, x, y' with x and y in whole centimetres (judges' format: 'INJURED, 24, 37')."""
    return f'{cls}, {int(round(x_m * 100.0))}, {int(round(y_m * 100.0))}'


class ArenaFrame:
    """Converts between the robot's odometry/map frame and the arena frame.

    Anchored by one pose known in both frames: the car stands at `start_xy` facing `start_yaw` in the
    arena, and at `odom_pose` in the odometry/map frame. ZED odometry starts at (0, 0, 0), which is the
    default; with RTAB-Map localization the map pose at the start is used, so the pre-built map may have
    been recorded from any spot.
    """

    def __init__(self, start_xy: Point, start_yaw: float, odom_pose: Pose = (0.0, 0.0, 0.0)):
        self.sx, self.sy = start_xy
        self.syaw = start_yaw
        self.ox, self.oy, oyaw = odom_pose
        self.theta = wrap_angle(start_yaw - oyaw)       # rotation odom -> arena
        self._c, self._s = math.cos(self.theta), math.sin(self.theta)

    @classmethod
    def from_start_zone(cls, zone_center: Point, start_yaw: float = None,
                        odom_pose: Pose = (0.0, 0.0, 0.0)) -> 'ArenaFrame':
        """start_yaw=None means the robot starts facing the arena centre."""
        if start_yaw is None:
            start_yaw = math.atan2(-zone_center[1], -zone_center[0])
        return cls(zone_center, start_yaw, odom_pose)

    def odom_to_arena(self, x: float, y: float, yaw: float = 0.0) -> Tuple[float, float, float]:
        x, y = x - self.ox, y - self.oy
        ax = self.sx + self._c * x - self._s * y
        ay = self.sy + self._s * x + self._c * y
        return ax, ay, wrap_angle(yaw + self.theta)

    def arena_to_odom(self, ax: float, ay: float) -> Point:
        dx, dy = ax - self.sx, ay - self.sy
        return self.ox + self._c * dx + self._s * dy, self.oy - self._s * dx + self._c * dy


def _nearest_index(points: Sequence[Point], p: Point) -> int:
    return min(range(len(points)), key=lambda i: math.dist(points[i], p))


def search_route(start: Point, ring=default_ring(), lanes: Sequence[float] = (-1.75, 0.0, 1.75),
                 lane_half_length: float = 3.0) -> List[Point]:
    """Default search route, starting from the start zone.

    1. A loop (rectangle of half-sizes `ring` = (rx, ry)) starting at the corner nearest the start zone -
       the camera sees into the middle of the court from all sides.
    2. A serpentine along the court (y) on lanes at x = `lanes`.
    """
    rx, ry = _ring(ring)
    corners = [(-rx, ry), (rx, ry), (rx, -ry), (-rx, -ry)]  # clockwise
    i0 = _nearest_index(corners, start)
    loop = [corners[(i0 + k) % 4] for k in range(4)] + [corners[i0]]

    # Serpentine: start with the lane nearest the loop's end point, heading away from its y side
    end_x, end_y = loop[-1]
    lane_order = sorted(lanes, reverse=end_x > 0)  # nearest lane first
    going_down = end_y > 0
    serp: List[Point] = []
    for x in lane_order:
        ys = (lane_half_length, -lane_half_length) if going_down else (-lane_half_length, lane_half_length)
        serp += [(x, ys[0]), (x, ys[1])]
        going_down = not going_down
    return loop + serp


def car_inside_zone(ax: float, ay: float, ayaw: float, zone: Point, zone_size: ZoneSize, rear_offset: float,
                    half_width: float, front_offset: float = 0.05, margin: float = 0.05) -> bool:
    """True when the whole car is inside the zone (centre `zone`, size zone_size: one number = square, or
    [across, along]), `margin` in from its edges. (ax, ay, ayaw) is the camera pose in the arena frame; the car reaches front_offset ahead of the camera
    and rear_offset behind it, half_width either side. This is the exit rule: a much bigger target than a small
    circle at the zone centre, which made the car circle next to the walls (5 Dec review)."""
    c, s = math.cos(ayaw), math.sin(ayaw)
    zx, zy = zone_wh(zone_size)
    lim_x, lim_y = zx / 2 - margin, zy / 2 - margin
    for along in (front_offset, -rear_offset):
        for side in (half_width, -half_width):
            x = ax + along * c - side * s
            y = ay + along * s + side * c
            if abs(x - zone[0]) > lim_x or abs(y - zone[1]) > lim_y:
                return False
    return True


def revisit_points(target: Point, seen_from: Sequence[Point], near: float = 1.2, far: float = 2.4,
                   width: float = COURT_WIDTH, length: float = COURT_LENGTH, wall_margin: float = 0.5) -> List[Point]:
    """Waypoints to look at a target again, square on from the side it was seen from: `far` then `near` in front
    of it, so the car arrives facing it. Points closer than wall_margin to a wall are dropped. Used to look for
    the exit star on the SAFE posters already found when the sign hasn't been read yet."""
    tx, ty = target
    if seen_from:
        sx = float(np.median([p[0] for p in seen_from]))
        sy = float(np.median([p[1] for p in seen_from]))
    else:
        sx, sy = 0.0, 0.0                                   # unknown: from the court centre
    d = math.hypot(sx - tx, sy - ty)
    if d < 1e-6:
        sx, sy, d = -tx, -ty, math.hypot(tx, ty) or 1.0
        if d < 1e-6:
            return []
    ux, uy = (sx - tx) / d, (sy - ty) / d
    pts = [(round(tx + k * ux, 2), round(ty + k * uy, 2)) for k in (far, near)]
    return [p for p in pts if in_court(p[0], p[1], width, length, wall_margin)]


def exit_route(current: Point, exit_zone: Point, ring=default_ring(), dock_dist: float = 0.0) -> List[Point]:
    """Route to the exit zone: go to the loop corner in front of the exit zone, then into it.

    The corner is skipped if the robot is already closer to the zone than the corner is.
    dock_dist > 0 (11 Dec): before the zone, a staging point dock_dist out from its centre along the court's long
    axis (y), so the last leg goes straight in along the mat's long side. Cutting in diagonally (A* goal pushed off
    the centre by the wall inflation) left part of the car off the mat for all four zones.
    """
    rx, ry = _ring(ring)
    corner = (math.copysign(rx, exit_zone[0]), math.copysign(ry, exit_zone[1]))
    route = []
    if math.dist(current, exit_zone) > math.dist(corner, exit_zone):
        route.append(corner)
    if dock_dist > 0:
        route.append(dock_point(exit_zone, dock_dist))
    route.append(exit_zone)
    return route


def dock_point(exit_zone: Point, dock_dist: float) -> Point:
    """Staging point dock_dist from the zone centre towards the court's middle along y (the mat's long side)."""
    return (exit_zone[0], round(exit_zone[1] - math.copysign(dock_dist, exit_zone[1]), 3))


def dock_heading(exit_zone: Point) -> float:
    """Heading (arena frame, rad) from the staging point into the zone: towards the end wall it is next to."""
    return math.copysign(math.pi / 2, exit_zone[1])


def exit_arrived(ax: float, ay: float, ayaw: float, zone: Point, zone_size: ZoneSize, rear_offset: float,
                 half_width: float, margin: float, centre_tol: float, front_offset: float = 0.05) -> bool:
    """Docked: the whole car inside the zone `margin` in from its edges AND the camera within centre_tol of the
    centre (so localisation error of ~margin still leaves all four wheels on the mat; the judges count the exit only
    with every wheel on it)."""
    return (math.dist((ax, ay), zone) <= centre_tol and
            car_inside_zone(ax, ay, ayaw, zone, zone_size, rear_offset, half_width, front_offset, margin))


def court_occupancy(arena: 'ArenaFrame', width: float = COURT_WIDTH, length: float = COURT_LENGTH,
                    res: float = 0.05, pad: float = 0.5):
    """Occupancy grid (RTAB-Map style: 0 free, 100 occupied) of the empty court in the odom/map frame, for
    planning before anything is mapped (live SLAM). Returns (data, width_cells, height_cells, origin): cells
    inside the court are free, the `pad` m band around it is wall."""
    import numpy as np
    corners = [arena.arena_to_odom(sx * (width / 2 + pad), sy * (length / 2 + pad))
               for sx in (-1, 1) for sy in (-1, 1)]
    x0, y0 = min(c[0] for c in corners), min(c[1] for c in corners)
    x1, y1 = max(c[0] for c in corners), max(c[1] for c in corners)
    w, h = int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res))
    X, Y = np.meshgrid(x0 + (np.arange(w) + 0.5) * res, y0 + (np.arange(h) + 0.5) * res)
    ax, ay, _ = arena.odom_to_arena(X, Y)
    grid = np.where(in_court(ax, ay, width, length), 0, 100).astype(np.int16)
    return grid, w, h, (x0, y0)


def overlay_occupied(grid, origin: Point, res: float, other, other_w: int, other_h: int, other_res: float,
                     other_origin: Point, threshold: int = 50):
    """Mark `grid` cells occupied (100) where another occupancy grid (e.g. the live map so far) is occupied.
    grid: H x W int array, changed in place and returned. other: flat data, row-major (RTAB-Map /map)."""
    import numpy as np
    h, w = grid.shape
    X, Y = np.meshgrid(origin[0] + (np.arange(w) + 0.5) * res, origin[1] + (np.arange(h) + 0.5) * res)
    c = np.floor((X - other_origin[0]) / other_res).astype(int)
    r = np.floor((Y - other_origin[1]) / other_res).astype(int)
    inside = (r >= 0) & (r < other_h) & (c >= 0) & (c < other_w)
    o = np.asarray(other, dtype=np.int16).reshape(other_h, other_w)
    occ = np.zeros_like(inside)
    occ[inside] = o[r[inside], c[inside]] >= threshold
    grid[occ] = 100
    return grid
