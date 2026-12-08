"""Top-down picture of the map being built, for watching a hand-driven mapping run from a laptop.

Reads /rtabmap/map (occupancy grid), the ZED odometry (30 Hz) and RTAB-Map's map -> odom correction (sampled
for a moment every 2 s: a full TF listener decodes the 200 Hz IMU TF and cost 40% CPU), writes ~/maps/live_map.png every 2 s.
Up = the direction the car faced at the start (+x), left = +y. Grey = unknown, white = free, black = obstacle.
Blue = path driven, red arrow = car now, green = start. Grid lines every 1 m. Never publishes anything.
The latest map_watch status line and advice (STOP / TURN SLOWER / TRACKING JUMP) are read from the mapping launch's
log file and drawn above the map.
Localisation (8 Dec): the corner zones are drawn where the 8 Dec map recorded them (LIVE_ZONES=0 hides them), and the
top bar counts RTAB-Map's fixes on /rtabmap/localization_pose.

Run on the car, with the same environment as the rest of the stack:
  source /opt/ros/foxy/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/tour/env.sh
  python3 live_view.py [path/to/mapping_launch.log]
On the laptop: tools/mapping/pull_map.sh <car-ip>, then open tools/mapping/live_map.html next to the pulled live_map.png.
"""
import math
import os
import re
import sys
import time

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from tf2_msgs.msg import TFMessage

OUT = os.path.expanduser('~/maps/live_map.png')
PX = 800          # longest side of the picture
PAD = 0.6         # m around the map / path
# corner zones in the map frame of the 8 Dec map (origin = yellow centre facing up the right wall), as the map recorded
# where the car stood in each; red was never visited, so it is the nominal spot. BGR colours.
ZONES = {'yellow': ((0.0, 0.0), (0, 200, 230)), 'blue': ((8.39, 0.13), (220, 80, 0)),
         'green': ((8.13, 6.55), (0, 160, 0)), 'red': ((0.0, 5.62), (0, 0, 220))}
SHOW_ZONES = os.environ.get('LIVE_ZONES', '1') != '0'
# LIVE_ARENA=1 (AMCL on the scan map, png_map.launch.py): /map from map_server, map frame = arena frame (court centre,
# +y towards the front wall); the zones are where the car stands in each corner, and the picture is turned so the
# front wall is at the top
ARENA = os.environ.get('LIVE_ARENA', '0') == '1'
MAP_TOPIC = os.environ.get('LIVE_MAP_TOPIC', '/map' if ARENA else '/rtabmap/map')
if ARENA:
    ZONES = {'yellow': ((2.81, -4.33), (0, 200, 230)), 'blue': ((2.81, 4.33), (220, 80, 0)),
             'green': ((-2.81, 4.33), (0, 160, 0)), 'red': ((-2.81, -4.33), (0, 0, 220))}


LOG = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/maps/logs/map.log')
STAMP = re.compile(r'\[(\d+\.\d+)\] \[map_watch\]: (.*)')
ANSI = re.compile(r'\x1b\[[0-9;]*m')


def watch_lines():
    """(latest map_watch status line, latest map_watch advice if < 8 s old) from the mapping log."""
    try:
        with open(LOG, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 20000))
            lines = f.read().decode('utf-8', 'replace').splitlines()
    except OSError:
        return 'map_watch: no log', ''
    status, advice = 'map_watch: nothing yet', ''
    for ln in reversed(lines):
        m = STAMP.search(ANSI.sub('', ln))
        if not m:
            continue
        t, text = float(m.group(1)), m.group(2).strip()
        if text.startswith('driven'):
            if status.startswith('map_watch: nothing'):
                status = text
        elif not advice and time.time() - t < 8:
            advice = text[:90]
        if not status.startswith('map_watch: nothing') and (advice or time.time() - t > 8):
            break
    return status, advice


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class LiveView(Node):
    def __init__(self):
        super().__init__('live_view')
        self.grid = None
        self.path = []            # (x, y)
        self.dist = 0.0
        self.t0 = time.monotonic()
        self.last_tf = None
        self.corr = (0.0, 0.0, 0.0)      # map -> odom (x, y, yaw)
        self.corr_t = None
        self.odom = None
        self.tf_sub = None
        self.tf_open = 0.0
        self.tf_got = False              # map -> odom received in this window: close it at the next tick
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(OccupancyGrid, MAP_TOPIC, self.on_map, QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Odometry, os.environ.get('LIVE_ODOM', '/zed/zed_node/odom'), self.on_odom, qos_profile_sensor_data)
        self.loc_n, self.loc_t, self.loc_xy = 0, None, None
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose' if ARENA else '/rtabmap/localization_pose',
                                 self.on_loc, 10)
        self.create_timer(0.2, self.on_pose)
        self.create_timer(0.1, self.tf_window)
        self.create_timer(2.0, self.render)

    def on_odom(self, m):
        q = m.pose.pose.orientation
        self.odom = (m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(q), time.monotonic())

    def tf_window(self):                 # listen to /tf for up to 0.5 s every 2 s, just for map -> odom
        now = time.monotonic()
        if self.tf_sub is None and now - self.tf_open > 2.0:
            self.tf_sub = self.create_subscription(TFMessage, '/tf', self.on_tf, 50)
            self.tf_open = now
            self.tf_got = False
        elif self.tf_sub is not None and (self.tf_got or now - self.tf_open > 0.5):
            self.destroy_subscription(self.tf_sub)
            self.tf_sub = None

    def on_tf(self, m):
        for t in m.transforms:
            if t.header.frame_id == 'map' and t.child_frame_id == 'odom':
                tr = t.transform
                self.corr = (tr.translation.x, tr.translation.y, yaw_of(tr.rotation))
                self.corr_t = time.monotonic()
                self.tf_got = True        # got it: close the window at the next tick

    def on_loc(self, m):
        self.loc_n += 1
        self.loc_t = time.monotonic()
        self.loc_xy = (m.pose.pose.position.x, m.pose.pose.position.y)
        if ARENA:                     # AMCL: draw its own pose. (map -> odom sampled every 2 s x the jumpy ZED odom
            p = self.loc_xy           # put the arrow metres off between samples, 8 Dec.)
            self.last_tf = (p[0], p[1], yaw_of(m.pose.pose.orientation), self.loc_t)
            if self.path:
                self.dist += math.dist(p, self.path[-1])
            self.path.append(p)

    def on_map(self, m):
        self.grid = m

    def on_pose(self):
        if ARENA:                                       # the pose comes from /amcl_pose (on_loc)
            return
        if self.odom is None or self.corr_t is None:   # no map -> odom yet: the pose would be in the wrong frame
            return
        ox_, oy_, oyaw, t = self.odom
        cx, cy, cyaw = self.corr
        c, s_ = math.cos(cyaw), math.sin(cyaw)
        p = (cx + c * ox_ - s_ * oy_, cy + s_ * ox_ + c * oy_)
        yaw = oyaw + cyaw
        self.last_tf = (p[0], p[1], yaw, t)
        if not self.path or math.dist(p, self.path[-1]) > 0.03:
            if self.path:
                self.dist += math.dist(p, self.path[-1])
            self.path.append(p)

    def render(self):
        g = self.grid
        xs = [0.0] + [p[0] for p in self.path] + ([z[0][0] for z in ZONES.values()] if SHOW_ZONES else [])
        ys = [0.0] + [p[1] for p in self.path] + ([z[0][1] for z in ZONES.values()] if SHOW_ZONES else [])
        if g is not None:
            res, ox, oy = g.info.resolution, g.info.origin.position.x, g.info.origin.position.y
            xs += [ox, ox + g.info.width * res]
            ys += [oy, oy + g.info.height * res]
        x_lo, x_hi = min(xs) - PAD, max(xs) + PAD
        y_lo, y_hi = min(ys) - PAD, max(ys) + PAD
        x_hi = max(x_hi, x_lo + 3.0)
        y_hi = max(y_hi, y_lo + 3.0)
        s = PX / max(x_hi - x_lo, y_hi - y_lo)          # px per m
        H, W = int((x_hi - x_lo) * s), int((y_hi - y_lo) * s)

        def px(x, y):                                     # world -> (col, row); up = +x, left = +y
            return int((y_hi - y) * s), int((x_hi - x) * s)

        img = np.full((H, W, 3), 140, np.uint8)
        if g is not None:
            a = np.array(g.data, np.int16).reshape(g.info.height, g.info.width)
            shade = np.full(a.shape, 140, np.uint8)
            shade[a == 0] = 255
            shade[a > 50] = 0
            shade[(a > 0) & (a <= 50)] = 200
            d = shade.T[::-1, ::-1]                       # rows: x descending, cols: y descending
            c0, r0 = px(ox + g.info.width * res, oy + g.info.height * res)
            c1, r1 = px(ox, oy)
            if r1 > r0 and c1 > c0:
                img[max(r0, 0):r1, max(c0, 0):c1] = cv2.resize(d, (c1 - c0, r1 - r0),
                                                              interpolation=cv2.INTER_NEAREST)[max(-r0, 0):, max(-c0, 0):, None]
        for k in range(math.ceil(x_lo), math.floor(x_hi) + 1):      # 1 m grid
            r = px(k, 0)[1]
            cv2.line(img, (0, r), (W, r), (225, 225, 225) if k else (120, 200, 120), 1)
        for k in range(math.ceil(y_lo), math.floor(y_hi) + 1):
            c = px(0, k)[0]
            cv2.line(img, (c, 0), (c, H), (225, 225, 225) if k else (120, 200, 120), 1)
        if len(self.path) > 1:
            cv2.polylines(img, [np.array([px(*p) for p in self.path], np.int32)], False, (220, 120, 0), 2)
        cv2.circle(img, px(0, 0), 7, (0, 170, 0), -1)
        if SHOW_ZONES:
            for name, ((zx, zy), col) in ZONES.items():
                cv2.circle(img, px(zx, zy), int(0.4 * s), col, 2)
                if not ARENA:                         # (text would come out sideways after the turn)
                    cv2.putText(img, name, (px(zx, zy)[0] - 20, px(zx, zy)[1] - int(0.4 * s) - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        if self.loc_xy:
            cv2.drawMarker(img, px(*self.loc_xy), (180, 0, 180), cv2.MARKER_CROSS, 18, 2)
        status = 'waiting for RTAB-Map map' if g is None else f'map {g.info.width * g.info.resolution:.1f} x {g.info.height * g.info.resolution:.1f} m'
        if self.last_tf:
            x, y, yaw, t = self.last_tf
            a, b = px(x, y), px(x + 0.45 * math.cos(yaw), y + 0.45 * math.sin(yaw))
            cv2.arrowedLine(img, a, b, (0, 0, 230), 3, tipLength=0.4)
            age = time.monotonic() - t
            status += f' | car x {x:+.2f} y {y:+.2f} m, heading {math.degrees(yaw):+.0f} deg | driven {self.dist:.1f} m'
            if age > 2:
                status += f' | POSE STALE {age:.0f}s'
            if self.corr_t is None:
                status += ' | no map correction yet'
        else:
            status += ' | no pose yet'
        if self.loc_n:
            status += f' | LOCALISED {self.loc_n}x, last {time.monotonic() - self.loc_t:.0f}s ago'
        else:
            status += ' | NOT LOCALISED YET'
        status += time.strftime(' | %H:%M:%S')
        if ARENA:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)     # up = +y (front wall), right = +x
            W = img.shape[1]
        bar = np.full((28, W, 3), 255, np.uint8)
        cv2.putText(bar, status, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45 if W > 600 else 0.35, (0, 0, 0), 1, cv2.LINE_AA)
        watch, advice = watch_lines()
        bar2 = np.full((26, W, 3), 235, np.uint8)
        cv2.putText(bar2, watch, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42 if W > 600 else 0.33, (60, 60, 60), 1, cv2.LINE_AA)
        bars = [bar, bar2]
        if advice:
            bar3 = np.full((44, W, 3), (40, 40, 220), np.uint8)
            cv2.putText(bar3, advice, (8, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8 if W > 600 else 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            bars.append(bar3)
        tmp = OUT + '.tmp.png'
        cv2.imwrite(tmp, np.vstack(bars + [img]))
        os.replace(tmp, OUT)


def main():
    rclpy.init()
    rclpy.spin(LiveView())


if __name__ == '__main__':
    main()
