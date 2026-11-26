"""Arena geometry: frames, zone positions and the search route.

Arena frame (from the challenge brief layout): origin at the arena centre, x to the right, y up,
units in metres. The 20 x 20 m arena spans [-10, 10] in x and y. The 10 x 10 m central search area
spans [-5, 5]. The four 3 x 3 m start/exit zones sit in the corners:

    red (top-left)      blue (top-right)
    green (bottom-left) yellow (bottom-right)

All of this is configurable in config/mission.yaml - measure the real arena on the day.
"""

import math
from typing import Dict, List, Sequence, Tuple

Point = Tuple[float, float]

DEFAULT_ZONE_CENTERS: Dict[str, Point] = {
    'red': (-8.5, 8.5),
    'blue': (8.5, 8.5),
    'green': (-8.5, -8.5),
    'yellow': (8.5, -8.5),
}


def wrap_angle(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


class ArenaFrame:
    """Converts between the robot's odometry frame and the arena frame.

    The ZED odometry starts at (0, 0, yaw 0) wherever the camera was switched on, so we only need to
    know where the robot was (start_xy) and which way it faced (start_yaw) in the arena at that moment.
    """

    def __init__(self, start_xy: Point, start_yaw: float):
        self.sx, self.sy = start_xy
        self.syaw = start_yaw
        self._c, self._s = math.cos(start_yaw), math.sin(start_yaw)

    @classmethod
    def from_start_zone(cls, zone_center: Point, start_yaw: float = None) -> 'ArenaFrame':
        """start_yaw=None means the robot starts facing the arena centre."""
        if start_yaw is None:
            start_yaw = math.atan2(-zone_center[1], -zone_center[0])
        return cls(zone_center, start_yaw)

    def odom_to_arena(self, x: float, y: float, yaw: float = 0.0) -> Tuple[float, float, float]:
        ax = self.sx + self._c * x - self._s * y
        ay = self.sy + self._s * x + self._c * y
        return ax, ay, wrap_angle(yaw + self.syaw)

    def arena_to_odom(self, ax: float, ay: float) -> Point:
        dx, dy = ax - self.sx, ay - self.sy
        return self._c * dx + self._s * dy, -self._s * dx + self._c * dy


def _nearest_index(points: Sequence[Point], p: Point) -> int:
    return min(range(len(points)), key=lambda i: math.dist(points[i], p))


def search_route(start: Point, ring: float = 6.5, lanes: Sequence[float] = (-2.5, 0.0, 2.5),
                 lane_half_length: float = 4.0) -> List[Point]:
    """Default search route, starting from the start zone.

    1. A loop around the central search area in the buffer corridor (square of half-size `ring`),
       starting at the corner nearest the start zone - the camera sees into the search area from all sides.
    2. A serpentine through the search area along vertical lanes at x = `lanes`.
    """
    corners = [(-ring, ring), (ring, ring), (ring, -ring), (-ring, -ring)]  # clockwise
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


def exit_route(current: Point, exit_zone: Point, ring: float = 6.5) -> List[Point]:
    """Route to the exit zone: go to the buffer-corridor corner in front of the exit zone, then into it.

    The corridor corner is skipped if the robot is already closer to the zone than the corner is.
    """
    corner = (math.copysign(ring, exit_zone[0]), math.copysign(ring, exit_zone[1]))
    route = []
    if math.dist(current, exit_zone) > math.dist(corner, exit_zone):
        route.append(corner)
    route.append(exit_zone)
    return route
