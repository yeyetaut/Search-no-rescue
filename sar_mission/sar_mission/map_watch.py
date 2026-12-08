"""Watch a hand-driven (joystick) mapping run and say when to stop, slow down or go back.

Started by live_slam.launch.py when mission:=false. Nothing here publishes /cmd_vel. It only reads the ZED
odometry, the depth image and RTAB-Map's info, and logs:
  - a status line every few seconds (distance driven, map nodes, loop closures, depth rate)
  - TRACKING JUMP: the raw ZED odometry moved more than jump_m between two messages (camera against a plain
    wall, 4 Dec). Stop, back off to where the view has texture, and drive back over mapped ground.
  - STOP: more than stop_every_m driven without standing still for stop_s. Still frames make better map nodes.
  - TURN SLOWER: yaw rate above max_yaw_rate_deg (blurred frames, lost tracking)
  - DEPTH / ODOM STALE: no message for stale_s
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class WatchParams:
    jump_m: float = 0.5
    stop_every_m: float = 1.5
    stop_s: float = 1.5
    still_speed: float = 0.03       # m/s
    max_yaw_rate_deg: float = 45.0
    stale_s: float = 1.0
    warn_every_s: float = 3.0       # don't repeat the same warning faster than this


@dataclass
class MapWatch:
    p: WatchParams = field(default_factory=WatchParams)
    driven: float = 0.0
    since_stop: float = 0.0
    jumps: int = 0
    nodes: int = 0
    loops: int = 0
    _last: Optional[tuple] = None   # (t, x, y, yaw)
    _still_since: Optional[float] = None
    _warned: dict = field(default_factory=dict)
    _depth_times: List[float] = field(default_factory=list)
    _last_depth: Optional[float] = None

    def _warn(self, key: str, t: float, text: str) -> List[str]:
        if t - self._warned.get(key, -1e9) < self.p.warn_every_s:
            return []
        self._warned[key] = t
        return [text]

    def odom(self, t: float, x: float, y: float, yaw: float) -> List[str]:
        out: List[str] = []
        last, self._last = self._last, (t, x, y, yaw)
        if last is None:
            return out
        dt = t - last[0]
        d = math.dist(last[1:3], (x, y))
        if dt <= 0 or dt > 0.5:
            return out
        if d > self.p.jump_m:
            self.jumps += 1
            self._last = None      # don't count the jump as driving
            return [f'TRACKING JUMP {d:.1f} m - STOP. Back off from the wall, then drive back over ground '
                    f'already mapped so RTAB-Map can find itself again']
        self.driven += d
        self.since_stop += d
        if d / dt < self.p.still_speed:
            self._still_since = t if self._still_since is None else self._still_since
            if t - self._still_since >= self.p.stop_s:
                self.since_stop = 0.0
        else:
            self._still_since = None
        if self.since_stop > self.p.stop_every_m:
            out += self._warn('stop', t, f'STOP for {self.p.stop_s:.0f} s ({self.since_stop:.1f} m since the last stop)')
        rate = abs(math.degrees(math.atan2(math.sin(yaw - last[3]), math.cos(yaw - last[3])))) / dt
        if rate > self.p.max_yaw_rate_deg:
            out += self._warn('yaw', t, f'TURN SLOWER ({rate:.0f} deg/s)')
        return out

    def depth(self, t: float):
        self._last_depth = t
        self._depth_times = [s for s in self._depth_times if t - s < 5.0] + [t]

    def info(self, ref_id: int, loop_id: int, proximity_id: int) -> List[str]:
        self.nodes = max(self.nodes, ref_id)
        if loop_id > 0 or proximity_id > 0:
            self.loops += 1
            return [f'loop closure: node {ref_id} matched node {max(loop_id, proximity_id)}']
        return []

    def depth_hz(self, t: float) -> float:
        recent = [s for s in self._depth_times if t - s < 5.0]
        return len(recent) / 5.0

    def check_stale(self, t: float) -> List[str]:
        out: List[str] = []
        if self._last_depth is not None and t - self._last_depth > self.p.stale_s:
            out += self._warn('depth', t, f'DEPTH STALE ({t - self._last_depth:.1f} s) - stop and wait')
        if self._last is not None and t - self._last[0] > self.p.stale_s:
            out += self._warn('odom', t, f'ODOM STALE ({t - self._last[0]:.1f} s) - stop and wait')
        return out

    def status(self, t: float) -> str:
        return (f'driven {self.driven:.1f} m, {self.since_stop:.1f} m since the last stop, map nodes {self.nodes}, '
                f'loop closures {self.loops}, tracking jumps {self.jumps}, depth {self.depth_hz(t):.0f} Hz')


def main():
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    rclpy.init()
    node = Node('map_watch')
    P = lambda n, d: node.declare_parameter(n, d).value  # noqa: E731
    w = MapWatch(WatchParams(jump_m=P('jump_m', 0.5), stop_every_m=P('stop_every_m', 1.5), stop_s=P('stop_s', 1.5),
                             max_yaw_rate_deg=P('max_yaw_rate_deg', 45.0)))
    log = node.get_logger()
    now = lambda: node.get_clock().now().nanoseconds * 1e-9  # noqa: E731

    def say(lines, warn=True):
        # two separate call sites: on Foxy one logging line can't switch severity ("Logger severity cannot be
        # changed between calls"), which crashed map_watch at the first loop-closure message (8 Dec)
        for s in lines:
            if warn:
                log.warn(s)
            else:
                log.info(s)

    def on_odom(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        say(w.odom(now(), p.x, p.y, yaw))

    node.create_subscription(Odometry, P('odom_topic', '/zed/zed_node/odom'), on_odom, qos_profile_sensor_data)
    node.create_subscription(Image, P('depth_topic', '/zed/zed_node/depth/depth_registered'),
                             lambda m: w.depth(now()), qos_profile_sensor_data)
    try:
        try:
            from rtabmap_msgs.msg import Info      # rtabmap_ros >= 0.21
        except ImportError:
            from rtabmap_ros.msg import Info       # Foxy
        node.create_subscription(Info, P('info_topic', '/rtabmap/info'),
                                 lambda m: say(w.info(m.ref_id, m.loop_closure_id, m.proximity_detection_id),
                                               warn=False), 10)
    except ImportError:
        log.warn('rtabmap_ros messages not found: no node / loop-closure counts')
    node.create_timer(0.5, lambda: say(w.check_stale(now())))
    node.create_timer(P('status_period', 5.0), lambda: log.info(w.status(now())))
    log.info('Watching the mapping run. Drive with the controller; stop every ~1.5 m for 2 s.')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    log.info('Final: ' + w.status(now()))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
