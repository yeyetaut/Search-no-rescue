#!/usr/bin/env python3
"""Search and Rescue mission node.

States:  WAIT -> SEARCH -> EXIT -> DONE
  WAIT    until odometry and depth arrive
  SEARCH  drive the search route, avoiding obstacles; recognise every target poster the camera sees
          and keep looking for the exit star. route_mode 'coverage' (default): lanes + gap filling
          planned on the pre-built map so the camera sees the whole search area (coverage.py);
          'lanes': the fixed route from arena.py
  EXIT    once the route is done / all 4 classes found / the time budget says go: drive to the exit
          zone whose colour the exit star showed. The time budget is checked every second: leave when
          elapsed + (driving distance to the exit / speed) * exit_safety + exit_margin reaches the
          mission time limit
  DONE    stop and save the report (also on the hard mission time limit)

Inputs : ZED odometry, depth image + camera info, RGB image, TF
Outputs: /cmd_vel (Twist), /sar/report (JSON String), /sar/markers (rviz), report JSON file

Perception (poster recognition + exit star) runs in a background thread on the latest RGB frame, so
the ~0.1-0.4 s it takes per frame never stalls the 10 Hz drive loop.
"""

import json
import math
import os
import threading
import time
from collections import deque

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PointStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from sar_mission.arena import ArenaFrame, exit_route, search_route, wrap_angle
from sar_mission.avoidance import AvoidParams, SteeringFilter, choose_command
from sar_mission.coverage import (CoverageGrid, CoverageParams, distance_field, exit_time_needed,
                                  field_distance, plan_coverage)
from sar_mission.depth_scan import depth_to_scan
from sar_mission.exit_star import ExitLatch, detect_star_on_poster, detect_stars
from sar_mission.planner import GridPlanner, lookahead_point
from sar_mission.target_matcher import TargetMatcher, depth_at, pixel_to_camera
from sar_mission.targets import FINAL_CLASSES, TargetRegistry

ZONES = ('red', 'blue', 'green', 'yellow')
CLASS_COLORS = {'SAFE': (0.1, 0.8, 0.1), 'INJURED': (1.0, 0.5, 0.0), 'HOSTAGE': (1.0, 0.9, 0.0),
                'THREAT': (0.9, 0.1, 0.1)}


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quat_to_matrix(q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class MissionNode(Node):
    def __init__(self):
        super().__init__('sar_mission')
        P = self._param
        # --- topics / frames
        # pose_source 'odom': ZED odometry topic, frame `odom` (drifts over a 20 min run)
        # pose_source 'tf':   TF `odom_frame` -> `base_frame`; set odom_frame to 'map' when running
        #                     RTAB-Map localization in a pre-built map (no drift)
        self.pose_source = P('pose_source', 'odom')
        self.odom_frame = P('odom_frame', 'odom')
        self.base_frame = P('base_frame', 'zed_camera_link')
        # --- arena
        self.zones = {z: tuple(P(f'zone_{z}', list(c))) for z, c in
                      {'red': (-8.5, 8.5), 'blue': (8.5, 8.5), 'green': (-8.5, -8.5), 'yellow': (8.5, -8.5)}.items()}
        self.start_zone = P('start_zone', 'green')
        start_yaw_deg = P('start_yaw_deg', 999.0)  # 999 = facing the arena centre
        self.arena = ArenaFrame.from_start_zone(
            self.zones[self.start_zone], None if start_yaw_deg > 360 else math.radians(start_yaw_deg))
        self.ring = P('ring', 6.5)
        custom = P('custom_route', [0.0])  # flat [x1, y1, x2, y2, ...] in arena frame; [0.0] = use default
        if len(custom) >= 2:
            self.route = [(custom[i], custom[i + 1]) for i in range(0, len(custom) - 1, 2)]
        else:
            self.route = search_route(self.zones[self.start_zone], self.ring, P('lanes', [-2.5, 0.0, 2.5]),
                                      P('lane_half_length', 4.0))
        # --- coverage search on the pre-built map (route_mode 'lanes' = the fixed route above)
        self.route_mode = P('route_mode', 'coverage') if len(custom) < 2 else 'custom'   # a custom route wins
        self.search_half_size = P('search_half_size', 5.0)    # targets are within +-this (arena frame)
        self.drive_half_size = P('drive_half_size', 7.0)      # gap-filling moves stay within +-this
        self.cov_params = dict(view_range=P('view_range', 1.5), fov_deg=P('camera_fov_deg', 90.0),
                               lane_spacings=tuple(P('lane_spacings', [1.5, 2.0, 2.5])),
                               target_fraction=P('coverage_target', 0.95),
                               search_budget_s=P('search_budget', 720.0))
        self.map_wait_timeout = P('map_wait_timeout', 20.0)
        self.wp_radius = P('waypoint_radius', 0.8)
        self.wp_timeout = P('waypoint_timeout', 40.0)
        # --- timing (s from mission start)
        self.search_time_limit = P('search_time_limit', 1100.0)
        self.exit_decision_time = P('exit_decision_time', 1020.0)
        self.mission_time_limit = P('mission_time_limit', 1170.0)
        self.nominal_speed = P('nominal_speed', 0.3)          # m/s the car really drives at - MEASURE
        self.exit_safety = P('exit_safety', 1.5)              # exit drive time x this ...
        self.exit_margin = P('exit_margin', 60.0)             # ... + this many seconds
        self.early_exit = P('early_exit_when_all_found', True)
        self.fallback_exit_color = P('fallback_exit_color', '')
        # --- perception
        self.cam_height = P('camera_height', 0.25)
        self.obst_min_h = P('obstacle_min_height', 0.05)
        self.obst_max_h = P('obstacle_max_height', 1.0)
        self.max_target_range = P('max_target_range', 4.0)
        self.perception_period = 1.0 / P('perception_hz', 3.0)
        targets_dir = P('targets_dir', '') or os.path.join(get_package_share_directory('sar_mission'), 'targets')
        self.matcher = TargetMatcher(targets_dir, min_score=P('min_match_score', 0.45))
        self.get_logger().info(f'Loaded {len(self.matcher.refs)} poster references from {targets_dir}')
        self.registry = TargetRegistry(P('target_merge_radius', 0.6), P('target_min_observations', 3))
        self.registry_lock = threading.Lock()
        self.latch = ExitLatch(window=P('sign_vote_window', 10), required=P('sign_votes_needed', 5))
        # --- control
        self.avoid = AvoidParams(half_width=P('car_half_width', 0.30), clear_dist=P('clear_dist', 1.2),
                                 stop_dist=P('stop_dist', 0.45), max_steer=P('max_steer', 0.2),
                                 steer_gain=P('steer_gain', 0.5), speed=P('speed', 0.3))
        # --- global planning on the pre-built map
        self.use_planner = P('use_global_planner', True)
        self.inflation_radius = P('inflation_radius', 0.35)
        self.plan_resolution = P('plan_resolution', 0.1)
        self.lookahead = P('lookahead', 0.8)
        # --- coping with a blurry / noisy camera
        self.depth_min_points = P('depth_min_points', 3)      # pixels needed to believe an obstacle
        self.scans = deque(maxlen=max(1, P('scan_median_frames', 3)))  # per-beam median over frames
        self.look_pause = P('look_pause', 1.5)                # s stopped to get sharp frames
        self.look_interval = P('look_interval', 6.0)          # s of driving between pauses (0 = only at waypoints)
        self.moving_conf_scale = P('moving_conf_scale', 0.3)  # weight of sightings made while moving
        self.still_speed = P('still_speed', 0.05)             # m/s below which the car counts as still
        self.steer_filter = SteeringFilter(P('steer_alpha', 0.4), P('steer_deadband', 0.04),
                                           P('steer_hold_time', 0.5))
        self.stuck_time = P('stuck_time', 5.0)
        self.allow_reverse = P('allow_reverse', False)
        self.report_dir = os.path.expanduser(P('report_dir', '~/sar_reports'))

        # --- state
        self.state = 'WAIT'
        self.t0 = None
        self.pose = None              # (x, y, yaw) in odom
        self.scan = None              # (ranges, angles, stamp)
        self.K = None
        self.wp_index, self.wp_start = 0, None
        self.exit_color = None
        self.depth = None             # latest depth image (metres) for locating posters
        self.latest_rgb = None        # latest RGB message, processed by the perception thread
        self.progress_ref = None      # (time, x, y) for stuck detection
        self.reverse_until = 0.0
        self.mode = ''
        self.report_path = None
        self.planner = None           # GridPlanner built from the map
        self.path = None              # current A* path (map frame) for waypoint self.path_wp
        self.path_wp = -1
        self.pause_until = 0.0
        self.last_pause = time.monotonic()
        self.speed_est = 0.0
        self.last_pose_sample = None  # (time, x, y)
        self.dist_travelled = 0.0     # m since mission start (for the effective speed)
        self.coverage_planned = False
        self.coverage_pts = []        # planned search waypoints (map frame), for rviz
        self.wait_since = None
        self.cov_grid = None          # coarse map + distance fields from each zone (exit time budget)
        self.zone_dist = {}
        self.exit_need = None         # s to keep in reserve for the exit drive
        self.last_budget_check = 0.0
        self.last_budget_log = 0.0
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        qos = qos_profile_sensor_data
        self.create_subscription(Odometry, P('odom_topic', '/zed/zed_node/odom'), self.on_odom, qos)
        self.create_subscription(CameraInfo, P('depth_info_topic', '/zed/zed_node/depth/camera_info'),
                                 self.on_info, qos)
        self.create_subscription(Image, P('depth_topic', '/zed/zed_node/depth/depth_registered'), self.on_depth, qos)
        self.create_subscription(Image, P('rgb_topic', '/zed/zed_node/rgb/image_rect_color'), self.on_rgb, qos)
        if self.use_planner:
            map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(OccupancyGrid, P('map_topic', '/map'), self.on_map, map_qos)
            self.create_timer(P('replan_period', 1.0), self.replan)
        self.create_subscription(PointStamped, '/clicked_point', self.on_clicked_point, 10)
        self.cmd_pub = self.create_publisher(Twist, P('cmd_vel_topic', '/cmd_vel'), 10)
        self.report_pub = self.create_publisher(String, '/sar/report', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/sar/markers', 10)
        self.create_timer(0.1, self.control_loop)
        self.create_timer(2.0, self.publish_report)
        threading.Thread(target=self.perception_loop, daemon=True).start()
        self.get_logger().info(f'Start zone {self.start_zone}, {len(self.route)} search waypoints: {self.route}')

    def _param(self, name, default):
        self.declare_parameter(name, default)
        return self.get_parameter(name).value

    # ------------------------------------------------------------------ callbacks
    def elapsed(self) -> float:
        return 0.0 if self.t0 is None else time.monotonic() - self.t0

    def update_pose_from_tf(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.odom_frame, self.base_frame, Time())
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'No TF {self.odom_frame}->{self.base_frame}: {e}', throttle_duration_sec=3.0)
            return
        tr = tf.transform.translation
        self.pose = (tr.x, tr.y, yaw_from_quat(tf.transform.rotation))

    def on_odom(self, msg: Odometry):
        if self.pose_source != 'odom':
            return
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def on_map(self, msg: OccupancyGrid):
        i = msg.info
        self.planner = GridPlanner(msg.data, i.width, i.height, i.resolution,
                                   (i.origin.position.x, i.origin.position.y),
                                   self.inflation_radius, self.plan_resolution)
        self.path_wp = -1  # force replan on the new map
        if self.cov_grid is None:
            self.get_logger().info(f'Map received: {i.width * i.resolution:.1f} x {i.height * i.resolution:.1f} m')
            self.build_zone_distances()
        if self.route_mode == 'coverage' and not self.coverage_planned:
            self.plan_coverage_route()

    def build_zone_distances(self):
        """Driving-distance field from every zone, so the exit time budget is a lookup."""
        try:
            self.cov_grid = CoverageGrid(self.planner, 0.2)
            for z, c in self.zones.items():
                self.zone_dist[z] = distance_field(self.cov_grid.free, self.cov_grid.to_cell(self.arena.arena_to_odom(*c)),
                                                   self.cov_grid.res)
        except Exception as e:  # noqa: BLE001 - fall back to straight-line distances
            self.get_logger().error(f'zone distance fields failed: {e}')
            self.zone_dist = {}

    def plan_coverage_route(self):
        """Plan the search route on the map: lanes + gap filling that let the camera see the search area."""
        if self.state != 'WAIT':
            self.send(0.0, 0.0)          # planning blocks the control loop for a moment
        t_start = time.monotonic()
        start, yaw = (self.pose[:2], self.pose[2]) if self.pose else (self.arena.arena_to_odom(
            *self.zones[self.start_zone]), 0.0)

        def square(half):
            def inside(X, Y):
                ax, ay, _ = self.arena.odom_to_arena(X, Y)
                return (np.abs(ax) <= half) & (np.abs(ay) <= half)
            return inside

        try:
            params = CoverageParams(speed=self.nominal_speed, pause=self.look_pause, **self.cov_params)
            plan = plan_coverage(self.planner, start, yaw, square(self.search_half_size),
                                 square(self.drive_half_size), params, lane_angle=-self.arena.syaw)
        except Exception as e:  # noqa: BLE001 - never lose the run to the planner: keep the lane route
            self.get_logger().error(f'coverage planning failed ({e}): keeping the lane route')
            self.coverage_planned = True
            return
        self.coverage_planned = True
        if not plan.viewpoints:
            self.get_logger().warn('coverage planner found no route: keeping the lane route')
            return
        route = [self.arena.odom_to_arena(*w)[:2] for w in plan.waypoints()]
        route = [(round(float(x), 2), round(float(y), 2)) for x, y in route]
        self.route = route if self.state == 'WAIT' else self.route[:self.wp_index] + route
        self.coverage_pts = plan.waypoints()
        self.path, self.path_wp = None, -1
        self.get_logger().info(
            f'Coverage route: {len(route)} waypoints, sees {plan.covered_fraction:.0%} of {plan.area_m2:.0f} m2, '
            f'{plan.length_m:.0f} m, ~{plan.est_time_s / 60:.1f} min at {self.nominal_speed} m/s '
            f'(planned in {time.monotonic() - t_start:.1f} s): {route}')

    def on_clicked_point(self, msg: PointStamped):
        """Calibration helper: click 'Publish Point' in rviz to print map and arena coordinates."""
        ax, ay, _ = self.arena.odom_to_arena(msg.point.x, msg.point.y)
        self.get_logger().info(f'Clicked {msg.header.frame_id} ({msg.point.x:.2f}, {msg.point.y:.2f}) '
                               f'= arena ({ax:.2f}, {ay:.2f})')

    def replan(self):
        if self.planner is None or self.pose is None or self.state not in ('SEARCH', 'EXIT', 'EXIT_PENDING'):
            return
        if self.wp_index >= len(self.route):
            return
        goal = self.arena.arena_to_odom(*self.route[self.wp_index])
        path = self.planner.plan(self.pose[:2], goal)
        if path is None:
            self.get_logger().warn(f'No path to waypoint {self.wp_index} - driving reactively',
                                   throttle_duration_sec=5.0)
        self.path, self.path_wp = path, self.wp_index

    def on_info(self, msg: CameraInfo):
        self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def on_depth(self, msg: Image):
        if self.K is None:
            return
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
        self.depth = depth
        fx, fy, cx, cy = self.K
        ranges, angles = depth_to_scan(depth, fx, fy, cx, cy, self.cam_height, self.obst_min_h, self.obst_max_h,
                                       min_points=self.depth_min_points)
        if self.scans and self.scans[-1].shape != ranges.shape:
            self.scans.clear()
        self.scans.append(ranges)
        # Median over the last few frames: an obstacle must persist to count, a hole must persist to vanish
        filtered = np.median(np.stack(self.scans), axis=0) if len(self.scans) > 1 else ranges
        self.scan = (filtered, angles, time.monotonic())

    def on_rgb(self, msg: Image):
        self.latest_rgb = msg         # the perception thread picks up the newest frame

    def perception_loop(self):
        """Background thread: recognise posters and look for the exit star on the newest frame."""
        last = None
        while rclpy.ok():
            t_start = time.monotonic()
            msg = self.latest_rgb
            if msg is not None and msg is not last and self.state in ('SEARCH', 'EXIT', 'EXIT_PENDING'):
                last = msg
                try:
                    self.process_frame(msg)
                except Exception as e:  # noqa: BLE001 - never let perception kill the thread
                    self.get_logger().error(f'perception error: {e}', throttle_duration_sec=5.0)
            time.sleep(max(0.02, self.perception_period - (time.monotonic() - t_start)))

    def process_frame(self, msg: Image):
        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        matches = self.matcher.match(bgr)

        # --- exit star (prioritise star read directly from any matched SAFE poster, then full-frame)
        poster_stars = {}
        for m in matches:
            if m.label == 'SAFE':
                ps = detect_star_on_poster(bgr, m.quad)
                if ps is not None:
                    poster_stars[id(m)] = ps
        if self.exit_color is None:
            stars = list(poster_stars.values()) + detect_stars(bgr)
            if stars:
                self.get_logger().info(f'saw {stars[0].colour} star ({self.latch.sightings + 1} sightings)',
                                       throttle_duration_sec=1.0)
            color = self.latch.update(stars)
            if color:
                self.exit_color = color
                self.get_logger().info(f'EXIT SIGN: colour {color.upper()} (t={self.elapsed():.0f}s)')

        # --- target posters
        depth, K, pose = self.depth, self.K, self.pose
        if depth is None or K is None or pose is None or not matches:
            return
        R, t = self.lookup(msg.header.frame_id)
        if R is None:
            return
        scale = depth.shape[1] / bgr.shape[1]           # depth may be published at another resolution
        fx, fy, cx, cy = K
        moving = self.speed_est > self.still_speed
        for m in matches:
            z = depth_at(depth, m.quad, scale)
            if z is None:
                self.get_logger().info(f'poster {m.name} seen but no depth', throttle_duration_sec=2.0)
                continue
            u, v = m.center
            p_cam = pixel_to_camera(u * scale, v * scale, z, fx, fy, cx, cy)
            pos = R @ p_cam + t
            if math.hypot(pos[0] - pose[0], pos[1] - pose[1]) > self.max_target_range:
                continue
            conf = m.score * (self.moving_conf_scale if moving else 1.0)  # motion blur: trust less
            ax, ay, _ = self.arena.odom_to_arena(pos[0], pos[1])
            ps = poster_stars.get(id(m))
            poster_name = f'{m.name} ({ps.colour.upper()} Star)' if ps else m.name
            with self.registry_lock:
                tg = self.registry.add(m.label, conf, ax, ay, self.elapsed(), poster=poster_name,
                                       map_x=float(pos[0]), map_y=float(pos[1]))
            self.get_logger().info(
                f'poster "{poster_name}" -> {m.label} (dist={z:.2f} m, map=({pos[0]:.2f}, {pos[1]:.2f}), '
                f'arena=({ax:.2f}, {ay:.2f}), score={m.score:.2f}, {m.inliers} inl) '
                f'[target {tg.id}, {tg.n_obs} obs]',
                throttle_duration_sec=1.0,
            )

    def lookup(self, frame: str):
        """Rotation + translation from `frame` into the odom frame."""
        if not frame or frame == self.odom_frame:
            return np.eye(3), np.zeros(3)
        try:
            tf = self.tf_buffer.lookup_transform(self.odom_frame, frame, Time(), Duration(seconds=0.1))
        except Exception as e:  # noqa: BLE001 - any TF failure just skips this message
            self.get_logger().warn(f'TF {frame}->{self.odom_frame} unavailable: {e}', throttle_duration_sec=5.0)
            return None, None
        tr = tf.transform.translation
        return quat_to_matrix(tf.transform.rotation), np.array([tr.x, tr.y, tr.z])

    # ------------------------------------------------------------------ mission logic
    def update_speed_estimate(self):
        now = time.monotonic()
        if self.pose is None:
            return
        if self.last_pose_sample is not None and now - self.last_pose_sample[0] >= 0.3:
            t0, x0, y0 = self.last_pose_sample
            d = math.hypot(self.pose[0] - x0, self.pose[1] - y0)
            self.speed_est = d / (now - t0)
            if self.t0 is not None and d < 1.0:       # ignore relocalisation jumps
                self.dist_travelled += d
            self.last_pose_sample = (now, self.pose[0], self.pose[1])
        elif self.last_pose_sample is None:
            self.last_pose_sample = (now, self.pose[0], self.pose[1])

    def control_loop(self):
        if self.pose_source == 'tf':
            self.update_pose_from_tf()
        self.update_speed_estimate()
        if self.state == 'DONE':
            self.send(0.0, 0.0)
            return
        if self.state == 'WAIT':
            if self.route_mode == 'coverage' and not self.coverage_planned and self.use_planner:
                now = time.monotonic()
                self.wait_since = self.wait_since or now
                if now - self.wait_since < self.map_wait_timeout:
                    self.get_logger().info('Waiting for the map to plan the coverage route...', throttle_duration_sec=3.0)
                    return
                self.get_logger().warn(f'No map after {self.map_wait_timeout:.0f} s: starting on the lane route',
                                       throttle_duration_sec=60.0)
            if self.pose is not None and self.scan is not None:
                self.t0 = time.monotonic()
                self.set_state('SEARCH')
                self.wp_start = self.t0
            else:
                self.get_logger().info('Waiting for odometry and depth...', throttle_duration_sec=3.0)
                return

        t = self.elapsed()
        if t > self.mission_time_limit:
            return self.finish('mission time limit')
        if self.state in ('SEARCH', 'EXIT_PENDING') and self.time_to_leave(t):
            self.start_exit(f'time budget (exit drive needs ~{self.exit_need:.0f} s)', force=True)
        if self.state == 'SEARCH':
            with self.registry_lock:
                all_found = set(FINAL_CLASSES) <= self.registry.classes_found()
            if self.early_exit and all_found and self.exit_color:
                self.start_exit('all target classes found')
            elif t > self.search_time_limit:
                self.start_exit('search time limit')
            elif self.wp_index >= len(self.route):
                self.start_exit('search route complete')
        if self.state == 'EXIT_PENDING':
            self.start_exit('retry')

        if self.state in ('SEARCH', 'EXIT', 'EXIT_PENDING'):
            self.follow_route()

    # ------------------------------------------------------------------ time budget
    def speed_ref(self) -> float:
        """Speed to plan the exit with: the measured average (pauses and detours included) once there is
        a minute of data, never more than nominal_speed."""
        t = self.elapsed()
        if t > 60.0 and self.dist_travelled > 0.5:
            return min(self.nominal_speed, max(0.05, self.dist_travelled / t))
        return self.nominal_speed

    def exit_distance(self) -> float:
        """Driving distance to the exit; if its colour is unknown yet, to the farthest possible one."""
        zones = [self.exit_color] if self.exit_color else [z for z in ZONES if z != self.start_zone]
        here_arena = self.arena_pose()[:2]
        dists = []
        for z in zones:
            d = None
            if z in self.zone_dist and self.cov_grid is not None:
                d = field_distance(self.cov_grid, self.zone_dist[z], self.pose[:2])
            dists.append(d if d is not None else 1.4 * math.dist(here_arena, self.zones[z]))
        return max(dists)

    def time_to_leave(self, t: float) -> bool:
        now = time.monotonic()
        if self.exit_need is None or now - self.last_budget_check >= 1.0:
            self.last_budget_check = now
            dist, v = self.exit_distance(), self.speed_ref()
            self.exit_need = exit_time_needed(dist, v, self.exit_safety, self.exit_margin)
            if now - self.last_budget_log >= 30.0:
                self.last_budget_log = now
                self.get_logger().info(
                    f'Time budget: t={t:.0f} s, exit {dist:.1f} m away at {v:.2f} m/s -> needs {self.exit_need:.0f} s, '
                    f'{self.mission_time_limit - t - self.exit_need:.0f} s of search left')
        return t + self.exit_need >= self.mission_time_limit

    def start_exit(self, why: str, force: bool = False):
        """force: time is up, so guess the exit now if the sign hasn't been seen."""
        color = self.exit_color
        if color is None:
            if not force and self.elapsed() < self.exit_decision_time:
                if self.state != 'EXIT_PENDING':
                    self.get_logger().warn(f'{why}, but no exit sign seen yet: repeating the corridor loop')
                    ring = search_route(self.arena_pose()[:2], self.ring)[:5]
                    self.route = self.route[:self.wp_index] + ring
                    self.state = 'EXIT_PENDING'
                if self.wp_index >= len(self.route):
                    self.route += self.route[-5:]
                return
            color = self.fallback_exit_color or min(
                (z for z in ZONES if z != self.start_zone),
                key=lambda z: math.dist(self.zones[z], self.arena_pose()[:2]))
            self.get_logger().warn(f'No exit sign by t={self.elapsed():.0f}s: guessing exit {color}')
            self.exit_color = color
        here = self.arena_pose()[:2]
        self.route = self.route[:self.wp_index] + exit_route(here, self.zones[color], self.ring)
        self.wp_start = time.monotonic()
        self.get_logger().info(f'{why}: heading to {color.upper()} exit via {self.route[self.wp_index:]}')
        self.set_state('EXIT')

    def finish(self, why: str):
        self.send(0.0, 0.0)
        self.set_state('DONE')
        self.get_logger().info(f'MISSION DONE ({why}) at t={self.elapsed():.0f}s')
        self.publish_report()
        self.get_logger().info('FINAL REPORT:\n' + self.report_json())

    def set_state(self, s: str):
        if s != self.state:
            self.get_logger().info(f'State {self.state} -> {s} (t={self.elapsed():.0f}s)')
            self.state = s

    def arena_pose(self):
        return self.arena.odom_to_arena(*self.pose)

    def follow_route(self):
        now = time.monotonic()
        if self.scan is None or now - self.scan[2] > 0.5:
            self.get_logger().warn('Depth scan stale - stopping', throttle_duration_sec=2.0)
            return self.send(0.0, 0.0)
        if self.wp_index >= len(self.route):
            if self.state == 'EXIT':
                return self.finish('reached exit zone')
            return self.send(0.0, 0.0)

        x, y, yaw = self.pose
        gx, gy = self.route[self.wp_index]
        goal = self.arena.arena_to_odom(gx, gy)
        path = self.path if self.path and self.path_wp == self.wp_index else None
        if path:
            goal = path[-1]          # waypoint snapped out of an obstacle by the planner
        if math.dist(goal, (x, y)) < self.wp_radius:
            self.get_logger().info(f'Reached waypoint {self.wp_index} ({gx}, {gy})')
            return self.next_waypoint()
        if now - self.wp_start > self.wp_timeout:
            self.get_logger().warn(f'Waypoint {self.wp_index} ({gx}, {gy}) timed out - skipping')
            return self.next_waypoint()

        if now < self.reverse_until:
            return self.send(-self.avoid.speed, self.reverse_steer)

        # Stop-and-look: the camera blurs while moving, so pause regularly for sharp frames
        if now < self.pause_until:
            self.wp_start += 0.1          # pauses don't count towards the waypoint timeout
            self.progress_ref = None
            return self.send(0.0, 0.0)
        if self.look_interval > 0 and now - self.last_pause > self.look_interval:
            return self.start_pause(now)

        tx, ty = lookahead_point(path, (x, y), self.lookahead) if path else goal
        bearing = wrap_angle(math.atan2(ty - y, tx - x) - yaw)
        v, steer, mode, _ = choose_command(bearing, self.scan[0], self.scan[1], self.avoid)
        if mode != self.mode:
            self.get_logger().info(f'Drive mode: {mode}')
            self.mode = mode
        if mode != 'blocked':
            steer = self.steer_filter(steer, now)
        self.check_stuck(now, v, steer)
        self.send(v, steer)

    def start_pause(self, now):
        self.steer_filter.reset()
        self.pause_until = now + self.look_pause
        self.last_pause = self.pause_until
        self.send(0.0, 0.0)

    def next_waypoint(self):
        if self.look_pause > 0:
            self.start_pause(time.monotonic())
        self.wp_index += 1
        self.wp_start = time.monotonic()
        self.progress_ref = None
        self.path, self.path_wp = None, -1
        self.replan()

    def check_stuck(self, now, v, steer):
        x, y, _ = self.pose
        if self.progress_ref is None or math.hypot(x - self.progress_ref[1], y - self.progress_ref[2]) > 0.15:
            self.progress_ref = (now, x, y)
            return
        if now - self.progress_ref[0] > self.stuck_time:
            self.progress_ref = (now, x, y)
            if self.allow_reverse:
                self.get_logger().warn('Stuck - reversing')
                self.reverse_until = now + 1.5
                self.reverse_steer = -steer if steer else self.avoid.max_steer
            else:
                self.get_logger().warn('Stuck (no progress) - skipping waypoint')
                self.next_waypoint()

    def send(self, v: float, steer: float):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(steer)
        self.cmd_pub.publish(cmd)

    # ------------------------------------------------------------------ reporting
    def report_json(self) -> str:
        with self.registry_lock:
            return self.registry.to_json(exit_color=self.exit_color, state=self.state,
                                         elapsed_s=round(self.elapsed(), 1), start_zone=self.start_zone,
                                         frame='arena: origin at centre, x right, y up, metres')

    def publish_report(self):
        if self.t0 is None:
            return
        js = self.report_json()
        self.report_pub.publish(String(data=js))
        os.makedirs(self.report_dir, exist_ok=True)
        if self.report_path is None:
            self.report_path = os.path.join(self.report_dir, time.strftime('sar_report_%Y%m%d_%H%M%S.json'))
        with open(self.report_path, 'w') as f:
            f.write(js)
        self.publish_markers(json.loads(js)['targets'])

    def publish_markers(self, targets):
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for i, tg in enumerate(targets):
            ox, oy = self.arena.arena_to_odom(tg['x'], tg['y'])
            for j, kind in enumerate((Marker.CYLINDER, Marker.TEXT_VIEW_FACING)):
                m = Marker()
                m.header.frame_id, m.header.stamp = self.odom_frame, stamp
                m.ns, m.id, m.type, m.action = 'sar_targets', 2 * i + j, kind, Marker.ADD
                m.pose.position.x, m.pose.position.y = ox, oy
                m.pose.orientation.w = 1.0
                r, g, b = CLASS_COLORS.get(tg['class'], (1.0, 1.0, 1.0))
                m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, 0.9
                if kind == Marker.CYLINDER:
                    m.scale.x = m.scale.y = 0.4
                    m.scale.z = 1.0
                    m.pose.position.z = 0.5
                else:
                    m.scale.z = 0.35
                    m.pose.position.z = 1.3
                    m.text = f"{tg['id']}: {tg['class']}"
                arr.markers.append(m)
        if self.coverage_pts:
            m = Marker()
            m.header.frame_id, m.header.stamp = self.odom_frame, stamp
            m.ns, m.id, m.type, m.action = 'sar_coverage', 0, Marker.LINE_STRIP, Marker.ADD
            m.pose.orientation.w = 1.0
            m.scale.x = 0.05
            m.color.r, m.color.g, m.color.b, m.color.a = 0.2, 0.6, 1.0, 0.8
            for x, y in self.coverage_pts:
                m.points.append(Point(x=float(x), y=float(y), z=0.05))
            arr.markers.append(m)
        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(5):
            node.send(0.0, 0.0)
        if node.t0 is not None:
            node.publish_report()
            print(node.report_json())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
