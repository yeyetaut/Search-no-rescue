#!/usr/bin/env python3
"""Live terminal + browser check for poster recognition and exit star detection on the ZED camera.

Subscribes to the ZED RGB, depth, camera_info, and TF (map / odom), runs TargetMatcher +
detect_star_on_poster + detect_stars, prints detections with distance + (x, y) + bearing angle
to the terminal, and serves an annotated MJPEG stream on http://<robot-ip>:8080/.
Does NOT publish /cmd_vel.
"""

from http.server import BaseHTTPRequestHandler, HTTPServer
import math
import os
from socketserver import ThreadingMixIn
import threading
import time

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

from sar_mission.exit_star import ExitLatch, detect_star_on_poster, detect_stars
from sar_mission.target_matcher import TargetMatcher, depth_at, pixel_to_camera

CLASS_BGR = {
    'SAFE': (40, 210, 40),
    'INJURED': (0, 150, 255),
    'HOSTAGE': (0, 230, 240),
    'THREAT': (40, 40, 240),
}
STAR_BGR = {
    'red': (40, 40, 240),
    'blue': (240, 140, 40),
    'green': (40, 210, 40),
    'yellow': (0, 230, 240),
}


def _quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class _ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _FrameStore:
    def __init__(self):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.jpeg = None
        self.seq = 0

    def update(self, bgr: np.ndarray):
        ok, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            return
        with self.cond:
            self.jpeg = buf.tobytes()
            self.seq += 1
            self.cond.notify_all()


def _start_mjpeg_server(port: int, store: _FrameStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path in ('/', '/index.html'):
                body = (
                    b'<!doctype html><html><body style="margin:0;background:#111;display:flex;'
                    b'justify-content:center;align-items:center;height:100vh;">'
                    b'<img src="/stream" style="max-width:100%;max-height:100vh;"/></body></html>'
                )
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == '/stream':
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.end_headers()
                last_seq = -1
                try:
                    while True:
                        with store.cond:
                            store.cond.wait_for(lambda: store.seq != last_seq, timeout=2.0)
                            jpg, last_seq = store.jpeg, store.seq
                        if jpg is None:
                            continue
                        self.wfile.write(
                            b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                            + str(len(jpg)).encode()
                            + b'\r\n\r\n'
                            + jpg
                            + b'\r\n'
                        )
                except (BrokenPipeError, ConnectionResetError):
                    return
            self.send_error(404)

    server = _ThreadedHTTPServer(('0.0.0.0', port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class PerceptionCheckNode(Node):
    def __init__(self):
        super().__init__('sar_perception_check')
        self.declare_parameter('targets_dir', '')
        self.declare_parameter('min_match_score', 0.45)
        self.declare_parameter('rgb_topic', '/zed/zed_node/rgb/image_rect_color')
        self.declare_parameter('depth_topic', '/zed/zed_node/depth/depth_registered')
        self.declare_parameter('depth_info_topic', '/zed/zed_node/depth/camera_info')
        self.declare_parameter('hz', 3.0)
        self.declare_parameter('http_port', 8080)

        targets_dir = self.get_parameter('targets_dir').value or os.path.join(
            get_package_share_directory('sar_mission'), 'targets'
        )
        min_score = float(self.get_parameter('min_match_score').value)
        rgb_topic = self.get_parameter('rgb_topic').value
        depth_topic = self.get_parameter('depth_topic').value
        depth_info_topic = self.get_parameter('depth_info_topic').value
        hz = float(self.get_parameter('hz').value)
        http_port = int(self.get_parameter('http_port').value)

        t0 = time.monotonic()
        self.matcher = TargetMatcher(targets_dir, min_score=min_score)
        self.latch = ExitLatch(window=10, required=5)
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.latest_rgb = None
        self.latest_depth = None
        self.K = None
        self.last_rgb_msg = None
        self.logged_shape = False
        self.last_idle_log = 0.0
        self.store = _FrameStore()
        self.server = None
        if http_port > 0:
            try:
                self.server = _start_mjpeg_server(http_port, self.store)
                self.get_logger().info(f'Live camera viewer: http://10.29.44.224:{http_port}/ (or http://localhost:{http_port}/)')
            except OSError as e:
                self.get_logger().warn(f'Could not start MJPEG server on port {http_port}: {e}')

        self.get_logger().info(
            f'Loaded {len(self.matcher.refs)} reference templates from {targets_dir} '
            f'in {time.monotonic() - t0:.2f}s (min_score={min_score})'
        )
        self.get_logger().info(f'Listening on RGB={rgb_topic}, depth={depth_topic}')

        self.create_subscription(Image, rgb_topic, self._on_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, depth_topic, self._on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, depth_info_topic, self._on_info, qos_profile_sensor_data)
        self.create_timer(1.0 / max(hz, 0.5), self._tick)

    def _on_rgb(self, msg: Image):
        self.latest_rgb = msg

    def _on_depth(self, msg: Image):
        self.latest_depth = msg

    def _on_info(self, msg: CameraInfo):
        self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def _lookup_world(self, cam_frame: str):
        """Return (frame_name, R, t) for map -> cam_frame if available, else odom -> cam_frame."""
        if not cam_frame:
            return None, None, None
        for target_frame in ('map', 'odom'):
            try:
                tf = self.tf_buffer.lookup_transform(target_frame, cam_frame, Time(), Duration(seconds=0.05))
                tr = tf.transform.translation
                return target_frame, _quat_to_matrix(tf.transform.rotation), np.array([tr.x, tr.y, tr.z])
            except Exception:
                continue
        return None, None, None

    def _tick(self):
        msg = self.latest_rgb
        if msg is None:
            now = time.monotonic()
            if now - self.last_idle_log >= 3.0:
                self.get_logger().warn('Waiting for RGB frames...')
                self.last_idle_log = now
            return
        if msg is self.last_rgb_msg:
            return
        self.last_rgb_msg = msg

        t0 = time.monotonic()
        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        depth = None
        if self.latest_depth is not None:
            try:
                depth = self.bridge.imgmsg_to_cv2(self.latest_depth, desired_encoding='32FC1')
            except Exception:
                depth = None

        if not self.logged_shape:
            d_info = f'{depth.shape[1]}x{depth.shape[0]}' if depth is not None else 'none'
            self.get_logger().info(f'Camera stream live: RGB={bgr.shape[1]}x{bgr.shape[0]}, depth={d_info}')
            self.logged_shape = True

        matches = self.matcher.match(bgr)
        poster_stars = {}
        for m in matches:
            if m.label == 'SAFE':
                ps = detect_star_on_poster(bgr, m.quad)
                if ps is not None:
                    poster_stars[id(m)] = ps
        # Prioritise stars read directly from the matched SAFE poster, with full-frame detector as backup
        stars = list(poster_stars.values()) + detect_stars(bgr)
        latched = self.latch.update(stars)
        dt_ms = (time.monotonic() - t0) * 1000.0

        world_frame, R, t_vec = self._lookup_world(msg.header.frame_id) if matches else (None, None, None)

        vis = bgr.copy()
        # Log and draw exit star FIRST (higher priority than plain Normal Survivor)
        for s in stars[:1]:
            x, y, w, h = s.bbox
            scol = STAR_BGR.get(s.colour, (255, 255, 255))
            cv2.rectangle(vis, (x, y), (x + w, y + h), scol, 3)
            latch_str = f'LATCHED={latched.upper()}' if latched else f'votes={self.latch.sightings}/5'
            src = 'poster-roi' if poster_stars else 'full-frame'
            stxt = f'EXIT STAR: {s.colour.upper()} ({latch_str})'
            cv2.putText(vis, stxt, (max(10, x), max(25, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, stxt, (max(10, x), max(25, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, scol, 2, cv2.LINE_AA)
            self.get_logger().info(
                f'EXIT STAR -> {s.colour.upper()} [{src}] | area={s.area:.0f}px '
                f'{latch_str} ({dt_ms:.0f} ms)'
            )

        for m in matches:
            dist_str = 'no depth'
            pos_str = 'pos=n/a'
            ang_str = ''
            if depth is not None:
                scale = depth.shape[1] / bgr.shape[1]
                z = depth_at(depth, m.quad, scale)
                if z is not None:
                    dist_str = f'{z:.2f} m'
                    if self.K is not None:
                        u, v = m.center
                        fx, fy, cx, cy = self.K
                        p_cam = pixel_to_camera(u * scale, v * scale, z, fx, fy, cx, cy)
                        bearing_deg = math.degrees(math.atan2(-p_cam[0], z))
                        ang_str = f' angle={bearing_deg:+.1f}deg'
                        if R is not None:
                            pos = R @ p_cam + t_vec
                            pos_str = f'{world_frame}=({pos[0]:.2f}, {pos[1]:.2f})'
                        else:
                            pos_str = f'cam=(x={z:.2f}, y={-p_cam[0]:.2f})'
            ps = poster_stars.get(id(m))
            disp_name = f'{m.name} ({ps.colour.upper()} Star)' if ps else m.name
            col = STAR_BGR.get(ps.colour, CLASS_BGR.get(m.label, (255, 255, 255))) if ps else CLASS_BGR.get(m.label, (255, 255, 255))
            pts = np.round(m.quad).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], True, col, 3)
            cx_px, cy_px = int(m.center[0]), int(m.center[1])
            txt = f'{m.label} ({disp_name}) {dist_str} {pos_str}'
            cv2.putText(vis, txt, (max(10, cx_px - 160), max(30, cy_px - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, txt, (max(10, cx_px - 160), max(30, cy_px - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
            self.get_logger().info(
                f'POSTER "{disp_name}" -> {m.label} | dist={dist_str} | {pos_str}{ang_str} | '
                f'score={m.score:.2f} inliers={m.inliers} h={m.height_px:.0f}px ({dt_ms:.0f} ms)'
            )

        hud = f'{dt_ms:.0f} ms/frame | exit: {(latched or "none").upper()}'
        cv2.putText(vis, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        self.store.update(vis)

        if matches or stars:
            self.last_idle_log = time.monotonic()
        else:
            now = time.monotonic()
            if now - self.last_idle_log >= 2.0:
                self.get_logger().info(f'No poster/star in view ({dt_ms:.0f} ms/frame)')
                self.last_idle_log = now


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionCheckNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.server is not None:
            node.server.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
