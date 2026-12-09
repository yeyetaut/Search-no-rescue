"""loc_viz: one picture of localisation + poster recognition, for watching a test from the laptop (8 Dec 2026).

Left, the arena from the scan (arena = map frame: origin court centre, +y = front wall, drawn at the top):
  walls / obstacles (height map), red cones, zone mats;
  the fused pose (EKF, landmark_fusion) with its 1-sigma circle and trail, AMCL's pose (thin grey arrow), and while
  lost the hypotheses (purple, size = weight);
  recent landmark fixes (dots: cone red, mat by colour, skyline cyan, faded with age);
  every poster sighting placed on the map (small dots, class colour) and the registry's targets (filled circles,
  class letter + observations);
  where the posters are expected (expected_file: hollow squares) with a line and the error to the nearest target
  of the same class.
Right, the newest camera frame with the recognised posters boxed, and the latest poster crops (class, score, range).

Inputs: the ZED colour image, /sar/detections (mission_node, every frame with posters), /sar/fusion_state
(mission_node, landmarks on), /amcl_pose, /sar/landmark_fix (zone_fix fuse), /sar/report (registry).
Writes ~/maps/loc_viz.jpg every `period` s. Never publishes anything.
On the laptop: tools/mapping/pull_viz.sh <car-ip>, then open tools/mapping/loc_viz.html.

expected_file (default ~/maps/posters_expected.json), arena frame, metres:
  [{"class": "INJURED", "x": 1.2, "y": 3.4, "name": "near the blue mat"}, ...]
"""

import json
import math
import os
import time
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

CLASS_BGR = {'SAFE': (60, 180, 60), 'INJURED': (0, 140, 255), 'HOSTAGE': (0, 215, 255), 'THREAT': (40, 40, 220)}
ZONE_BGR = {'red': (40, 40, 220), 'blue': (220, 90, 0), 'green': (40, 160, 40), 'yellow': (0, 200, 230)}
FIX_BGR = {'cones': (40, 40, 230), 'cone': (90, 90, 230), 'skyline': (230, 200, 0), 'mat': (200, 80, 200),
           'amcl': (150, 150, 150)}
STATE_BGR = {'ok': (60, 180, 60), 'unsure': (0, 170, 255), 'lost': (60, 60, 230)}


def class_bgr(label: str) -> Tuple[int, int, int]:
    return CLASS_BGR.get(str(label).upper(), (200, 200, 200))


def crop_quad(img: np.ndarray, quad: Sequence[Sequence[float]], size: int = 140, pad: float = 0.08) -> np.ndarray:
    """The poster's bounding box (plus a margin), scaled to fit a size x size tile."""
    q = np.asarray(quad, float)
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    mx, my = (x1 - x0) * pad, (y1 - y0) * pad
    h, w = img.shape[:2]
    x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
    x1, y1 = int(min(w, x1 + mx)), int(min(h, y1 + my))
    tile = np.full((size, size, 3), 40, np.uint8)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return tile
    c = img[y0:y1, x0:x1]
    k = size / max(c.shape[0], c.shape[1])
    c = cv2.resize(c, (max(1, int(c.shape[1] * k)), max(1, int(c.shape[0] * k))))
    oy, ox = (size - c.shape[0]) // 2, (size - c.shape[1]) // 2
    tile[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
    return tile


def nearest_target(exp: dict, targets: List[dict]) -> Optional[Tuple[dict, float]]:
    """The target of the same class nearest to an expected poster -> (target, distance m), or None."""
    best = None
    for t in targets:
        if str(t.get('class', '')).upper() != str(exp.get('class', '')).upper():
            continue
        x, y = target_xy(t)
        d = math.hypot(x - exp['x'], y - exp['y'])
        if best is None or d < best[1]:
            best = (t, d)
    return best


def target_xy(t: dict) -> Tuple[float, float]:
    """A registry target's position in the map (= arena) frame: map_x/map_y when the report has them."""
    if t.get('map_x') is not None and t.get('map_y') is not None:
        return float(t['map_x']), float(t['map_y'])
    return float(t['x']), float(t['y'])


class Renderer:
    """Draws the dashboard from plain data (no ROS): set the fields, call render()."""

    def __init__(self, hm=None, cones: Dict[str, Tuple[float, float]] = None,
                 zones: Dict[str, Tuple[float, float]] = None, court: Tuple[float, float] = (6.38, 9.72),
                 scale: float = 68.0, margin: float = 0.3):
        self.hm, self.cones, self.zones = hm, cones or {}, zones or {}
        self.hx, self.hy = court[0] / 2, court[1] / 2
        self.s, self.m = scale, margin
        self.W = int(round((2 * (self.hx + margin)) * scale))
        self.H = int(round((2 * (self.hy + margin)) * scale))
        self.base = self._static()
        # dynamic data (the node fills these)
        self.ekf = None            # dict from /sar/fusion_state: pose, std, yaw_std, state, hyps
        self.amcl = None           # (x, y, yaw, sd)
        self.trail = deque(maxlen=2000)
        self.fixes = deque(maxlen=200)       # (t, kind, x, y, yaw, n_candidates)
        self.sightings = deque(maxlen=400)   # (t, label, x, y)
        self.gallery = deque(maxlen=8)       # (tile, label, score, dist, t, note)
        self.frame = None                    # (bgr, dets, t)
        self.targets: List[dict] = []
        self.boards: List[Sequence[float]] = []      # standees in the skyline map (x, y, facing, width, height)
        self.nav: dict = {}                            # /sar/nav: state, waypoints, goal, A* path (map frame)
        self.expected: List[dict] = []
        self.counts = dict(frames_with_posters=0, detections=0)

    # ---- map geometry
    def px(self, x: float, y: float) -> Tuple[int, int]:
        return (int(round((x + self.hx + self.m) * self.s)), int(round((self.hy + self.m - y) * self.s)))

    def _static(self) -> np.ndarray:
        img = np.full((self.H, self.W, 3), 235, np.uint8)
        if self.hm is not None:
            xs = np.linspace(-self.hx - self.m, self.hx + self.m, self.W)
            ys = np.linspace(self.hy + self.m, -self.hy - self.m, self.H)
            X, Y = np.meshgrid(xs, ys)
            Hh = self.hm.heights(X.ravel(), Y.ravel()).reshape(X.shape)
            img[Hh > 0.03] = (150, 150, 150)
            img[Hh >= 5.0] = (70, 70, 70)
        else:
            cv2.rectangle(img, self.px(-self.hx, self.hy), self.px(self.hx, -self.hy), (70, 70, 70), 3)
        for k in range(int(-self.hx), int(self.hx) + 1):          # 1 m grid
            cv2.line(img, self.px(k, -self.hy), self.px(k, self.hy), (215, 215, 215), 1)
        for k in range(int(-self.hy), int(self.hy) + 1):
            cv2.line(img, self.px(-self.hx, k), self.px(self.hx, k), (215, 215, 215), 1)
        for colour, (zx, zy) in self.zones.items():
            c = ZONE_BGR.get(colour, (180, 180, 180))
            ov = img.copy()
            cv2.rectangle(ov, self.px(zx - 0.45, zy + 0.45), self.px(zx + 0.45, zy - 0.45), c, -1)
            img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
        for name, (cx, cy) in self.cones.items():
            p = self.px(cx, cy)
            cv2.fillPoly(img, [np.array([(p[0], p[1] - 9), (p[0] - 7, p[1] + 6), (p[0] + 7, p[1] + 6)])],
                         (40, 40, 230))
        return img

    def _arrow(self, img, x, y, yaw, colour, length=0.35, thick=2):
        a, b = self.px(x, y), self.px(x + length * math.cos(yaw), y + length * math.sin(yaw))
        cv2.arrowedLine(img, a, b, colour, thick, tipLength=0.35)

    # ---- render
    def render(self, now: float = None) -> np.ndarray:
        now = time.time() if now is None else now
        m = self.base.copy()
        # fixes, faded with age (30 s)
        for t, kind, x, y, yaw, n in self.fixes:
            age = now - t
            if age > 30:
                continue
            c = FIX_BGR.get(kind, (120, 120, 120))
            c = tuple(int(v + (235 - v) * min(age / 30, 1)) for v in c)
            cv2.circle(m, self.px(x, y), 3 if n == 1 else 2, c, -1)
        # standees placed in the skyline map: a thick line, a tick towards its face
        for bx, by, byaw, bw, _ in self.boards:
            dx, dy = -math.sin(byaw) * bw / 2, math.cos(byaw) * bw / 2
            cv2.line(m, self.px(bx - dx, by - dy), self.px(bx + dx, by + dy), (90, 60, 30), 4)
            cv2.line(m, self.px(bx, by), self.px(bx + 0.15 * math.cos(byaw), by + 0.15 * math.sin(byaw)),
                     (90, 60, 30), 1)
        # poster sightings
        for t, label, x, y in self.sightings:
            cv2.circle(m, self.px(x, y), 2, class_bgr(label), -1)
        # where the mission is driving (/sar/nav): A* path to the goal, the waypoints after it, the goal
        nav = self.nav or {}
        if nav.get('path'):
            cv2.polylines(m, [np.array([self.px(*p) for p in nav['path']], np.int32)], False, (200, 0, 200), 2)
        rt = nav.get('route') or []
        if len(rt) > 1:
            cv2.polylines(m, [np.array([self.px(*p) for p in rt], np.int32)], False, (220, 160, 220), 1)
        for i, p in enumerate(rt):
            cv2.circle(m, self.px(*p), 6 if i == 0 else 4, (200, 0, 200), 2 if i == 0 else 1)
        if nav.get('goal'):
            gx, gy = self.px(*nav['goal'])
            cv2.drawMarker(m, (gx, gy), (200, 0, 200), cv2.MARKER_CROSS, 16, 2)
        # trail
        if len(self.trail) > 1:
            cv2.polylines(m, [np.array([self.px(x, y) for x, y in self.trail], np.int32)], False, (200, 120, 0), 1)
        # expected posters and errors (labels drawn last, over everything)
        labels = []
        for e in self.expected:
            p = self.px(e['x'], e['y'])
            c = class_bgr(e.get('class', ''))
            cv2.rectangle(m, (p[0] - 7, p[1] - 7), (p[0] + 7, p[1] + 7), c, 2)
            nt = nearest_target(e, self.targets)
            if nt is not None:
                tx, ty = target_xy(nt[0])
                cv2.line(m, p, self.px(tx, ty), (80, 80, 80), 1, cv2.LINE_AA)
                labels.append((f'{nt[1] * 100:.0f} cm', p))
            else:
                labels.append(('not found', p))
        # registry targets
        for t in self.targets:
            x, y = target_xy(t)
            p = self.px(x, y)
            cv2.circle(m, p, 8, class_bgr(t.get('class', '')), -1)
            cv2.circle(m, p, 8, (30, 30, 30), 1)
            cv2.putText(m, f"{str(t.get('class', '?'))[:1]}{t.get('observations', '')}", (p[0] - 7, p[1] - 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 30, 30), 1, cv2.LINE_AA)
        for txt, p in labels:
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            x0 = p[0] + 10 if p[0] + 10 + tw < self.W else p[0] - 10 - tw
            cv2.rectangle(m, (x0 - 1, p[1] + 14 - th - 1), (x0 + tw + 1, p[1] + 16), (255, 255, 255), -1)
            cv2.putText(m, txt, (x0, p[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv2.LINE_AA)
        # AMCL
        if self.amcl is not None:
            self._arrow(m, *self.amcl[:3], (120, 120, 120), 0.3, 1)
        # EKF / hypotheses
        if self.ekf is not None:
            x, y, yaw = self.ekf['pose'][:3]
            st = self.ekf.get('state', 'ok')
            for h in self.ekf.get('hyps', []):
                self._arrow(m, h[0], h[1], h[2], (180, 60, 160), 0.15 + 0.35 * h[3], 1 + int(2 * h[3]))
            r = max(2, int(self.ekf.get('std', 0.0) * self.s))
            cv2.circle(m, self.px(x, y), r, STATE_BGR.get(st, (0, 0, 0)), 1, cv2.LINE_AA)
            self._arrow(m, x, y, yaw, STATE_BGR.get(st, (0, 0, 0)), 0.4, 3)
        # right panel: camera + gallery + status
        right_w = 640
        R = np.full((self.H, right_w, 3), 30, np.uint8)
        if self.frame is not None:
            img, dets, ft = self.frame
            f = img.copy()
            for d in dets:
                q = np.asarray(d['quad'], np.int32)
                c = class_bgr(d['label'])
                cv2.polylines(f, [q], True, c, 2)
                cv2.putText(f, f"{d['label']} {d['score']:.2f}" + (f" {d['dist']:.1f}m" if d.get('dist') else ''),
                            (int(q[:, 0].min()), max(12, int(q[:, 1].min()) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c,
                            1, cv2.LINE_AA)
            f = cv2.resize(f, (right_w, int(f.shape[0] * right_w / f.shape[1])))
            R[:f.shape[0]] = f[:self.H]
            cv2.putText(R, f'frame {now - ft:.1f} s ago', (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                        cv2.LINE_AA)
        y0 = 370
        tile = 152
        for k, (tl, label, score, dist, t, note) in enumerate(list(self.gallery)[::-1]):
            cx, cy = (k % 4) * (tile + 8) + 4, y0 + (k // 4) * (tile + 22)
            if cy + tile + 20 > self.H:
                break
            tl = cv2.resize(tl, (tile, tile))
            R[cy:cy + tile, cx:cx + tile] = tl
            cv2.rectangle(R, (cx, cy), (cx + tile - 1, cy + tile - 1), class_bgr(label), 2)
            cv2.putText(R, f"{label} {score:.2f}" + (f" {dist:.1f}m" if dist else ''), (cx, cy + tile + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, class_bgr(label), 1, cv2.LINE_AA)
        # status bar over the map
        bar = np.full((48, self.W + right_w, 3), 20, np.uint8)
        if self.ekf is not None:
            st = self.ekf.get('state', '?')
            x, y, yaw = self.ekf['pose'][:3]
            txt = (f"{st.upper()}  ({x:+.2f}, {y:+.2f}) {math.degrees(yaw):+.0f} deg  sd {self.ekf.get('std', 0):.2f} m"
                   + (f"  {len(self.ekf.get('hyps', []))} hypotheses" if self.ekf.get('hyps') else ''))
            cv2.putText(bar, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, STATE_BGR.get(st, (255, 255, 255)), 2,
                        cv2.LINE_AA)
        else:
            cv2.putText(bar, 'no fused pose yet (mission landmarks + zone_fix fuse?)', (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        amcl = (f"AMCL ({self.amcl[0]:+.2f}, {self.amcl[1]:+.2f}) sd {self.amcl[3]:.2f}" if self.amcl else 'AMCL -')
        recent = [f for f in self.fixes if now - f[0] < 10]
        kinds = {}
        for f in recent:
            kinds[f[1]] = kinds.get(f[1], 0) + 1
        found = sum(1 for e in self.expected if (nearest_target(e, self.targets) or (None, 99))[1] < 0.5)
        nav = self.nav or {}
        line2 = ((f"{nav.get('state', '')} wp {nav.get('wp', 0)}/{nav.get('wp', 0) + len(nav.get('route') or [])}   "
                  if nav else '') +
                 f"{amcl}   fixes in 10 s: {kinds or 'none'}   targets {len(self.targets)}   sightings "
                 f"{self.counts['detections']}" + (f"   expected found <0.5 m: {found}/{len(self.expected)}"
                                                    if self.expected else ''))
        cv2.putText(bar, line2, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        return np.vstack([bar, np.hstack([m, R])])


def load_expected(path: str) -> List[dict]:
    try:
        with open(os.path.expanduser(path)) as f:
            data = json.load(f)
        return [d for d in data if isinstance(d, dict) and 'x' in d and 'y' in d]
    except (OSError, ValueError, TypeError):
        return []


class SessionRecorder:
    """The localisation test on disk, for tools/mapping/loc_report.py (9 Dec): session.jsonl (one JSON object a line,
    'type' + 'wall' time: fusion states, AMCL, fixes and their outcome, skyline observations and checks,
    detections, the target list when it changes, saved frames) + frames/<stamp>.jpg every `every` s."""

    def __init__(self, root: str, every: float = 3.0):
        self.dir = os.path.join(os.path.expanduser(root), time.strftime('%Y%m%d_%H%M%S'))
        os.makedirs(os.path.join(self.dir, 'frames'), exist_ok=True)
        self.f = open(os.path.join(self.dir, 'session.jsonl'), 'a', buffering=1)
        self.every, self.last_frame, self.last_targets = every, 0.0, None

    def write(self, kind: str, d: dict):
        self.f.write(json.dumps(dict(d, type=kind, wall=round(time.time(), 3))) + '\n')

    def targets(self, targets: list):
        if targets != self.last_targets:
            self.last_targets = targets
            self.write('targets', {'targets': targets})

    def frame_due(self, now: float) -> bool:
        return now - self.last_frame >= self.every

    def save_frame(self, bgr, stamp: float, now: float, **info):
        self.last_frame = now
        name = f'{stamp:.3f}.jpg'
        cv2.imwrite(os.path.join(self.dir, 'frames', name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.write('frame', dict(info, file=name, stamp=stamp))

    def close(self):
        self.f.close()


def main():
    import rclpy
    from cv_bridge import CvBridge
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    from sar_mission.cone_landmarks import load_cones
    from sar_mission.landmark_fusion import fix_from_json
    from sar_mission.zone_landmarks import load_zone_centres

    class LocViz(Node):
        def __init__(self):
            super().__init__('loc_viz')
            P = lambda n, d: self.declare_parameter(n, d).value  # noqa: E731
            self.out = os.path.expanduser(P('out', '~/maps/loc_viz.jpg'))
            self.expected_file = P('expected_file', '~/maps/posters_expected.json')
            hm = None
            try:
                from sar_mission.skyline import load_heightmap
                hm = load_heightmap(P('heightmap_file', ''))
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f'no height map ({e!r}): walls only')
            self.r = Renderer(hm, load_cones(P('cones_file', '')),
                              load_zone_centres(P('zone_centres_file', '~/sar_reports/zone_centres.json')))
            self.bridge = CvBridge()
            self.frames = deque(maxlen=30)          # recent colour images (stamp, msg), to crop detections from
            self.last_trail = None
            self.t_expected = 0.0
            qos = qos_profile_sensor_data
            self.create_subscription(Image, P('rgb_topic', '/zed/zed_node/rgb/image_rect_color'), self.on_rgb, qos)
            self.create_subscription(String, '/sar/detections', self.on_dets, 10)
            self.create_subscription(String, '/sar/fusion_state', self.on_fstate, 10)
            self.create_subscription(String, '/sar/landmark_fix', self.on_fix, 20)
            self.create_subscription(String, '/sar/report', self.on_report, 5)
            self.create_subscription(String, '/sar/learned_boards', self.on_boards, 5)
            self.create_subscription(String, '/sar/nav', self.on_nav, 5)
            self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.on_amcl,
                                     QoSProfile(depth=5, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                                reliability=ReliabilityPolicy.RELIABLE))
            self.create_timer(P('period', 1.0), self.tick)
            # record: the session on disk (frames every record_every s) for tools/mapping/loc_report.py
            self.rec = SessionRecorder(P('record_dir', '~/maps/loc_sessions'), P('record_every', 3.0)) \
                if P('record', True) else None
            if self.rec is not None:
                self.create_subscription(String, '/sar/landmark_result', self.on_result, 50)
                self.create_subscription(String, '/sar/skyline_obs', self.on_skyobs, 5)
            self.get_logger().info(f'loc_viz -> {self.out}; expected posters from {self.expected_file}'
                                   + (f'; recording to {self.rec.dir}' if self.rec else ''))

        def record(self, kind, d):
            if self.rec is not None:
                try:
                    self.rec.write(kind, d)
                except (OSError, TypeError, ValueError) as e:
                    self.get_logger().error(f'recording failed: {e!r}', throttle_duration_sec=10.0)

        def on_result(self, m):
            try:
                self.record('result', json.loads(m.data))
            except ValueError:
                pass

        def on_skyobs(self, m):
            try:
                self.record('skyobs', json.loads(m.data))
            except ValueError:
                pass

        @staticmethod
        def stamp(m) -> float:
            return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

        def on_rgb(self, m):
            self.frames.append((self.stamp(m), m))

        def frame_at(self, t: float):
            best = min(self.frames, key=lambda f: abs(f[0] - t), default=None)
            if best is None or abs(best[0] - t) > 0.05:
                return None
            return self.bridge.imgmsg_to_cv2(best[1], desired_encoding='bgr8')

        def on_dets(self, m):
            try:
                d = json.loads(m.data)
            except ValueError:
                return
            r, now = self.r, time.time()
            dets = d.get('dets', [])
            self.record('det', d)
            r.counts['frames_with_posters'] += 1
            r.counts['detections'] += len(dets)
            img = self.frame_at(float(d['t']))
            for det in dets:
                if det.get('map'):
                    r.sightings.append((now, det['label'], det['map'][0], det['map'][1]))
                if img is not None:
                    r.gallery.append((crop_quad(img, det['quad']), det['label'], det['score'], det.get('dist'), now,
                                      det.get('note', '')))
            if img is not None:
                r.frame = (img, dets, now)

        def on_fstate(self, m):
            try:
                d = json.loads(m.data)
            except ValueError:
                return
            self.r.ekf = d
            self.record('state', dict(d, amcl=list(self.r.amcl) if self.r.amcl else None))
            x, y = d['pose'][:2]
            if self.last_trail is None or math.dist(self.last_trail, (x, y)) > 0.05:
                self.r.trail.append((x, y))
                self.last_trail = (x, y)

        def on_fix(self, m):
            try:
                f, _ = fix_from_json(m.data)
            except (ValueError, KeyError):
                return
            try:
                self.record('fix', json.loads(m.data))
            except ValueError:
                pass
            for p in f.poses:
                self.r.fixes.append((time.time(), f.kind, p[0], p[1], p[2], len(f.poses)))

        def on_report(self, m):
            try:
                self.r.targets = json.loads(m.data).get('targets', [])
            except ValueError:
                return
            if self.rec is not None:
                self.rec.targets(self.r.targets)

        def on_nav(self, m):
            try:
                self.r.nav = json.loads(m.data)
            except ValueError:
                pass

        def on_boards(self, m):
            try:
                self.r.boards = [tuple(map(float, v)) for v in json.loads(m.data)]
            except (ValueError, TypeError):
                pass

        def on_amcl(self, m):
            p, c = m.pose.pose, m.pose.covariance
            yaw = math.atan2(2 * (p.orientation.w * p.orientation.z + p.orientation.x * p.orientation.y),
                             1 - 2 * (p.orientation.y ** 2 + p.orientation.z ** 2))
            self.r.amcl = (p.position.x, p.position.y, yaw, math.sqrt(max(c[0], c[7], 0.0)))
            self.record('amcl', {'pose': [p.position.x, p.position.y, yaw], 'sd': self.r.amcl[3],
                                 'yaw_sd': math.sqrt(max(c[35], 0.0)), 'stamp': self.stamp(m)})

        def tick(self):
            now = time.time()
            if now - self.t_expected > 5.0:             # edit the file during a test: picked up within 5 s
                self.t_expected = now
                self.r.expected = load_expected(self.expected_file)
            if self.r.frame is None and self.frames:    # no posters yet: still show the camera
                self.r.frame = (self.bridge.imgmsg_to_cv2(self.frames[-1][1], desired_encoding='bgr8'), [], now)
            elif self.r.frame is not None and now - self.r.frame[2] > 3.0 and self.frames:
                self.r.frame = (self.bridge.imgmsg_to_cv2(self.frames[-1][1], desired_encoding='bgr8'), [], now)
            if self.rec is not None and self.rec.frame_due(now) and self.frames:
                st, msg = self.frames[-1]
                try:
                    self.rec.save_frame(self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8'), st, now,
                                        ekf=self.r.ekf, amcl=list(self.r.amcl) if self.r.amcl else None)
                except (OSError, ValueError) as e:
                    self.get_logger().error(f'frame save failed: {e!r}', throttle_duration_sec=10.0)
            img = self.r.render(now)
            tmp = self.out + '.tmp.jpg'
            cv2.imwrite(tmp, img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            os.replace(tmp, self.out)

    rclpy.init()
    rclpy.spin(LocViz())


if __name__ == '__main__':
    main()
