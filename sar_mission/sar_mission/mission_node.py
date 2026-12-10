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

import dataclasses
import functools
import json
import math
import os
import signal
import threading
import time
import traceback
from collections import deque

# One OpenBLAS thread (9 Dec): our matrices are tiny, and OpenBLAS's worker threads spin against the other
# processes on the Jetson (a 3x3 inv took 1.4 ms in the profiled run, 33 us single-threaded). Before numpy.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PointStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
from rcl_interfaces.msg import SetParametersResult
from std_msgs.msg import Float32MultiArray, String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from sar_mission.arena import (car_inside_zone, revisit_points, dock_heading, dock_point, exit_arrived,
                               ArenaFrame, court_occupancy, court_wall_ranges, default_ring, exit_route, in_court,
                               in_target_area, overlay_occupied,
                               keep_route_off_wall, search_route, away_from_wall, to_local, wall_insets_for, wrap_angle, zone_centers,
                               zone_wh, judges_xy, answer_line)
from sar_mission.avoidance import (blind_reverse_allowed, blocked_turn_side, obstacle_ranges, JoltMeter,
                                   StallDetector, AvoidParams,
                                   HeadingPID,
                                   SteeringFilter, arc_pose, choose_command, path_clearance,
                                   reverse_turn_done, reverse_turn_side)
from sar_mission.coverage import (CoverageGrid, CoverageParams, distance_field, exit_time_needed,
                                  expected_new_targets, extra_search_budget, extra_search_cost, field_distance,
                                  plan_coverage)
from sar_mission.depth_scan import (FloorCalibrator, FloorEndCheck, FloorPlane, FloorRefitter, blind_fraction,
                                    depth_to_scan, fit_floor_plane, floor_from_gravity, load_floor, planes_agree,
                                    refine_floor_plane, save_floor,
                                    scan_columns, uniform_scan)
from sar_mission.floor_colour import colour_floor_ranges, floor_mask, nose_on_floor
from sar_mission.path_follow import (lookahead_target, load_path, nearest_on, passed_point, pursuit_curvature,
                                     segments, steer_fraction)
from sar_mission.exit_star import ExitLatch, ExitVotes
from sar_mission.planner import segment_clear, GridPlanner, court_bounded, fill_enclosed, inside_obstacle, lookahead_point, way_out
from sar_mission.pose_ekf import EKFParams, PoseFusion, apply_correction, compose, correction
from sar_mission.cone_landmarks import load_cones
from sar_mission.landmark_fusion import relative as lf_relative
from sar_mission.landmark_fusion import (Fix, LandmarkFusion, LostParams, amcl_heading_jump, amcl_reset_needed,
                                         fix_from_json, obs_from_json, scorer_for, state_to_json)
from sar_mission.semantic_map import save_semantic_map
from sar_mission.detectors import make_detector
from sar_mission.perception_worker import PerceptionWorker, find_posters, make_designs
from sar_mission.fast_log import FastLogMixin
from sar_mission.loop_timing import LoopTiming
from sar_mission.profiling import ThreadProfile
from sar_mission.target_matcher import depth_at, pixel_to_camera
from sar_mission.targets import TargetRegistry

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


def locked(fn):
    """Callbacks that change what the control thread uses (the pose EKF, landmark fusion, the planner): run them
    under MissionNode.cb_lock, which control_step holds for its whole tick (9 Dec: control in its own thread)."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self.cb_lock:
            return fn(self, *args, **kwargs)
    return wrapper


def guarded(fn):
    """For executor callbacks: on Foxy an exception escapes rclpy.spin and ends the whole run (the car stops for
    good). Log it and carry on instead: a bad depth frame or a failed file write costs one update, not the run."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'{fn.__name__} failed: {e!r}\n{traceback.format_exc()}',
                                    throttle_duration_sec=5.0)
            return None
    return wrapper



def occupied_lookup(msg, threshold: int = 50):
    """occupied(x, y) on an OccupancyGrid message (walls + obstacles; unknown and outside count as free). Free pockets
    the car can't reach (hollow box outlines, gaps in a wall line) count as occupied: fill_enclosed()."""
    i = msg.info
    w, h, res = i.width, i.height, i.resolution
    ox, oy = i.origin.position.x, i.origin.position.y
    grid = fill_enclosed(np.asarray(msg.data, dtype=np.int16).reshape(h, w) >= threshold)

    def occupied(x: float, y: float) -> bool:
        c, r = int((x - ox) / res), int((y - oy) / res)
        return 0 <= c < w and 0 <= r < h and bool(grid[r, c])
    return occupied


def stuck_skip_allowed(last_skip, here, now: float, min_move: float = 0.3, interval: float = 20.0) -> bool:
    """A stuck-skip is allowed unless the last one was from (about) here less than `interval` s ago: skipping
    waypoints doesn't move a wedged car (10 Dec run 5: 7 skips in 20 s, standing still). last_skip = (t, x, y)."""
    if last_skip is None:
        return True
    t, x, y = last_skip
    return math.hypot(here[0] - x, here[1] - y) >= min_move or now - t >= interval


def standee_discs(points, merge_dist: float = 0.6, clearance=None, wall_skip: float = 0.3) -> tuple:
    """A* standee centres from poster target positions (map frame): points within merge_dist of a cluster join
    it (the cluster centre is the mean); clusters within wall_skip of a wall / box (clearance(x, y) in m on the
    static map) are dropped, the map already blocks them. Rounded to 0.1 m, sorted (stable for change checks)."""
    clusters = []                                    # [sum_x, sum_y, n]
    for x, y in points:
        for c in clusters:
            if math.hypot(x - c[0] / c[2], y - c[1] / c[2]) <= merge_dist:
                c[0] += x
                c[1] += y
                c[2] += 1
                break
        else:
            clusters.append([x, y, 1])
    out = set()
    for sx, sy, n in clusters:
        cx, cy = sx / n, sy / n
        if clearance is not None and wall_skip > 0 and clearance(cx, cy) < wall_skip:
            continue
        out.add((round(cx, 1), round(cy, 1)))
    return tuple(sorted(out))


def clearance_lookup(msg, threshold: int = 50):
    """clearance(x, y): metres from (x, y) to the nearest wall / obstacle cell on an OccupancyGrid message (holes
    filled as occupied_lookup), 0 inside one; outside the grid 0. For the reverse check (9 Dec: the old 0.1 m cell
    window needed ~0.4 m instead of rear_clearance 0.25 and refused reverses 0.5-0.7 m from the HOSTAGE box)."""
    i = msg.info
    w, h, res = i.width, i.height, i.resolution
    ox, oy = i.origin.position.x, i.origin.position.y
    import cv2
    grid = fill_enclosed(np.asarray(msg.data, dtype=np.int16).reshape(h, w) >= threshold)
    dist = cv2.distanceTransform((~grid).astype(np.uint8), cv2.DIST_L2, 5) * res

    def clearance(x: float, y: float) -> float:
        c, r = int((x - ox) / res), int((y - oy) / res)
        return float(dist[r, c]) if 0 <= c < w and 0 <= r < h else 0.0
    return clearance

class MissionNode(FastLogMixin, Node):
    cb_lock = threading.RLock()       # see locked(); one mission node per process
    map_occupied = None               # occupied(x, y) on the static map, holes filled (on_map)
    map_clearance = None              # clearance(x, y) in m on the static map (on_map)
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
        # map_mode 'prebuilt': /map was recorded before the run (RTAB-Map localization mode)
        # map_mode 'live':     /map is built during this run (RTAB-Map SLAM, fresh database): it starts
        #                      empty and grows, so the search starts on the lane route at once, A* runs on
        #                      whatever has been mapped so far, and the semantic map is saved for the bonus
        self.map_mode = P('map_mode', 'prebuilt')
        self.live_map = self.map_mode == 'live'
        self.unknown_cost = P('unknown_cost', 3.0)            # A* cost of an unmapped cell (known free = 1)
        self.semantic_map_period = P('semantic_map_period', 10.0)
        self.zone_refresh_period = P('zone_refresh_period', 10.0)   # live map: rebuild exit distances
        # --- arena (v2: ~7 x 10 m court, 1.5 m corner zones; arena frame = court centre, x across, y along)
        self.court_w, self.court_l = (float(v) for v in P('court_size', [7.0, 10.0]))
        zs = P('zone_size', [1.5, 1.5])                  # m: [across, along] (one number = square)
        self.zone_size = zone_wh(zs if isinstance(zs, (int, float)) else list(zs))
        default_zones = zone_centers(self.court_w, self.court_l, self.zone_size)
        self.zones = {z: tuple(float(v) for v in P(f'zone_{z}', list(c))) for z, c in default_zones.items()}
        self.start_zone = P('start_zone', 'green')
        start_yaw_deg = float(P('start_yaw_deg', 999.0))  # 999 = facing the arena centre
        self.start_yaw = None if start_yaw_deg > 360 else math.radians(start_yaw_deg)
        # where the car really stands at the start (arena frame); 999 = the start zone's centre. On 3 Dec the car
        # stood closer to the side wall than the zone centre, which shifts the virtual walls by the same amount
        start_x, start_y = float(P('start_x', 999.0)), float(P('start_y', 999.0))
        self.start_xy = self.zones[self.start_zone] if max(start_x, start_y) > 900 else (start_x, start_y)
        # the glass wall: depth sees through it and its reflections corrupt the visual odometry (3 Dec run 6),
        # so it gets a bigger virtual-wall margin and the search route stays away from it. '' = no glass wall.
        self.glass_wall = str(P('glass_wall', ''))
        self.glass_insets = wall_insets_for(self.glass_wall, float(P('glass_wall_inset', 0.5)))  # bad name: fails here
        self.glass_route_margin = float(P('glass_route_margin', 3.0))
        # Provisional frame (odom origin = start). Re-anchored on the car's real pose before the run starts,
        # so a pre-built map recorded from any spot still lines up with the zones.
        self.arena = ArenaFrame.from_start_zone(self.start_xy, self.start_yaw)
        self.arena_anchored = False
        self.anchor_pose = None
        self.anchor_to_start_pose = P('anchor_arena_to_start_pose', True)
        # PNG map + AMCL (config/png_map.yaml): the map was drawn in the arena frame (png_map.py), so the arena
        # frame is the map frame and is never re-anchored; AMCL is told the start pose instead
        self.map_is_arena = P('map_is_arena', False)
        if self.map_is_arena:
            self.arena = ArenaFrame((0.0, 0.0), 0.0)
            self.anchor_to_start_pose = False
        self.publish_initial_pose = P('publish_initial_pose', False)   # /initialpose (AMCL) from the start zone
        self.initial_pose_done = not self.publish_initial_pose
        self.last_initial_pose = 0.0
        # false: run perception and publish the scan, but never leave WAIT (localisation test, car driven by hand)
        self.drive = P('drive', True)
        self.ring = tuple(P('ring', list(default_ring(self.court_w, self.court_l, self.zone_size))))
        custom = P('custom_route', [0.0])  # flat [x1, y1, x2, y2, ...] in arena frame; [0.0] = use default
        # custom_route_headings (10 Dec tours): deg in the arena frame per custom waypoint (999 = none). After reaching
        # such a waypoint the car turns (forward / reverse arcs) to face that way, then goes on. Keyed by the waypoint
        # itself, so it survives route edits (exit, re-plans) without shifting onto other waypoints.
        self.wp_headings = {}
        if len(custom) >= 2:
            self.route = [(custom[i], custom[i + 1]) for i in range(0, len(custom) - 1, 2)]
            hd = list(P('custom_route_headings', [999.0]))
            for i, w in enumerate(self.route):
                if i < len(hd) and abs(float(hd[i])) < 360.0:
                    self.wp_headings[w] = math.radians(float(hd[i]))
        else:
            self.route = self.off_glass(search_route(self.start_xy, self.ring, P('lanes', [-1.75, 0.0, 1.75]),
                                                     P('lane_half_length', 3.0)))
        # --- coverage search on the pre-built map (route_mode 'lanes' = the fixed route above)
        self.route_mode = P('route_mode', 'coverage') if len(custom) < 2 else 'custom'   # a custom route wins
        # live map: it's empty at the start, so coverage is planned on the known empty court (+ whatever the live
        # map has by then) and re-planned from where the car is every live_coverage_replan s, at a waypoint
        self.live_coverage_replan = P('live_coverage_replan', 30.0)   # s; 0 = plan once at the start
        self.route_end_wall_margin = P('route_end_wall_margin', 0.0)  # coverage waypoints kept this far from the
                                                                       # end walls (live: tracking drifts there)
        self.last_coverage_plan = 0.0
        self.target_zone_clearance = P('target_zone_clearance', 0.8)  # targets are >= 1 m from zones (rules)
        self.target_wall_margin = P('target_wall_margin', 0.2)        # standees can't be inside the wall
        self.drive_wall_margin = P('drive_wall_margin', 0.4)          # gap-filling moves stay this far from walls
        self.cov_params = dict(view_range=P('view_range', 1.5), fov_deg=P('camera_fov_deg', 90.0),
                               lane_spacings=tuple(P('lane_spacings', [1.5, 2.0, 2.5])),
                               target_fraction=P('coverage_target', 0.95),
                               lane_overrun=P('lane_overrun', 0.0),
                               turn_radius=P('turn_radius', 1.5),
                               reverse_turns=P('allow_reverse', False) and P('three_point_turns', True),
                               turn_penalty_s=P('lane_turn_penalty', 10.0),
                               search_budget_s=P('search_budget', 240.0),
                               facing_bins=P('coverage_facing_bins', 8),
                               max_view_angle_deg=P('max_view_angle_deg', 60.0),
                               facing_clearance=P('facing_clearance', 0.4))
        self.map_wait_timeout = P('map_wait_timeout', 20.0)
        self.wp_radius = P('waypoint_radius', 0.8)
        self.exit_zone_radius = P('exit_zone_radius', 0.25)   # final exit waypoint: whole car inside the zone
        self.wp_timeout = P('waypoint_timeout', 30.0)
        # --- timing (s since the car first moves; v2: Tmax 600 s, full time points for an exit <= 300 s)
        self.search_time_limit = P('search_time_limit', 480.0)
        self.exit_decision_time = P('exit_decision_time', 450.0)
        self.exit_deadline = P('exit_deadline', 540.0)         # time budget: be in the exit zone by this
        self.mission_time_limit = P('mission_time_limit', 590.0)
        # time_available (launch argument): s of the session left at this launch. After a restart the 13-min
        # session may have less than Tmax = 600 s left: every deadline moves earlier by the shortfall and the
        # planned search shrinks in proportion, so the car is in the exit zone before the session ends
        self.time_available = float(P('time_available', 600.0))
        self.tmax = float(P('tmax', 600.0))
        short = self.tmax - self.time_available
        self.time_shift = max(0.0, short)     # s of the session used before this launch (session clock - launch clock)
        if short > 0:
            for name in ('search_time_limit', 'exit_decision_time', 'exit_deadline', 'mission_time_limit'):
                setattr(self, name, max(30.0, getattr(self, name) - short))
            self.cov_params['search_budget_s'] *= max(0.1, self.time_available / self.tmax)
        self.early_exit_after = P('early_exit_after', 300.0) - max(0.0, short)   # full time points until here
        self.nominal_speed = P('nominal_speed', 0.3)          # m/s the car really drives at - MEASURE
        self.exit_safety = P('exit_safety', 1.5)              # exit drive time x this ...
        self.exit_margin = P('exit_margin', 20.0)             # ... + this many seconds
        # no exit drive is longer than this (m; 0 = 1.5 x the court diagonal). 10 Dec run_120323: a pose outside the
        # court made the exit '96 m' away (needs 644 s) and the search ended at t = 131 s
        self.max_exit_dist = P('max_exit_dist', 0.0)
        # a reverse's distance ignores odometry steps longer than this (m per control tick): 10 Dec a ZED jump made
        # a 0.3 m reverse 'reversed 2.7 m' in 0.1 s, so the car never backed off
        self.reverse_max_step = P('reverse_max_step', 0.25)
        self.early_exit = P('early_exit_when_all_found', True)
        self.num_targets = P('num_targets', 12)
        # search route done but targets still missing: search on only while the targets it's expected to find
        # are worth more than the exit-time points it costs (v2: 6.67 per target, 1 point per 30 s after 5 min)
        self.extra_search = P('extra_search', True)
        # drive tests (9 Dec): stop (DONE) when the route is done, instead of searching on / heading for an exit
        self.stop_after_route = P('stop_after_route', False)
        # ... but then drive to the exit (the latched exit sign's zone; no sign seen: fallback_exit_color, else the
        # nearest other zone) instead of stopping where the route ended (10 Dec tours: no exit drive at all)
        self.exit_after_route = P('exit_after_route', False)
        # route done, no exit sign yet: true = guess the zone at once (test tours); false = look at the SAFE posters
        # again / loop (EXIT_PENDING) until exit_decision_time or the time budget forces the guess (scored run)
        self.route_done_force_exit = P('route_done_force_exit', True)
        # exit dock (11 Dec): staging point exit_dock_dist out from the mat along y, turn to face the mat there, then
        # straight in (no A* inflation if the straight corridor is clear by exit_dock_clearance); docked when the
        # whole car is exit_inside_margin inside the mat and the camera within exit_centre_tol of its centre.
        # exit_dock_dist 0 = the old exit (diagonal A* approach, arrival with a 5 cm margin or 0.25 m radius)
        self.exit_dock_dist = float(P('exit_dock_dist', 1.2))
        self.exit_dock_clearance = float(P('exit_dock_clearance', 0.18))
        self.exit_inside_margin = float(P('exit_inside_margin', 0.08))
        self.exit_centre_tol = float(P('exit_centre_tol', 0.15))
        # where to dock in each zone (arena frame): the mats as measured on the arena scan (8 Dec court_layout.json),
        # up to 7 cm off the nominal zone_* centres; the right-hand mats are ~10 cm from the scanned right wall
        self.exit_targets = {z: tuple(float(v) for v in P(f'exit_target_{z}', list(self.zones[z]))) for z in self.zones}
        self.extra_search_chunk = P('extra_search_chunk', 120.0)        # s planned per stretch, then decide again
        self.target_detect_prob = P('target_detect_prob', 0.8)          # chance a target in view gets reported
        self.points_per_target = P('points_per_target', 6.67)           # class + position
        self.extra_search_min_net = P('extra_search_min_net', 0.5)      # points it must win by
        self.time_points_full_until = P('time_points_full_until', 300.0)  # run clock (s): full exit points
        self.time_points = P('time_points', 20.0)
        self.answer_fill = P('answer_fill_unconfirmed', True)   # free answer slots: add targets seen 1-2 times
        self.safe_revisit = P('exit_revisit_safe_posters', True)  # no exit sign yet: look at the SAFE posters again
        self.car_body_half_width = P('car_body_half_width', 0.13)  # m, half the real car width - MEASURE
        # --- answer file: (x, y, class) per target in the judges' world frame, given at the start as the
        #     car's start position and heading in that frame (defaults: the car's own start frame)
        self.answer_start = (float(P('answer_start_x', 0.0)), float(P('answer_start_y', 0.0)),
                             math.radians(float(P('answer_start_yaw_deg', 0.0))))
        self.answer_frame = ArenaFrame(self.answer_start[:2], self.answer_start[2])
        # 'court_corner' (default, judges' 11 Dec format): origin at the red corner, x towards yellow, y towards green,
        # straight from the (arena) map position, so no answer_start_* is needed. 'start': the old chain through the
        # car's start pose and answer_start_*.
        self.answer_frame_mode = str(P('answer_frame', 'court_corner'))
        self.answer_court_inset = float(P('answer_court_inset', 0.05))   # court_corner: answers clamped this far inside
        self.start_pose = None        # car pose (odom/map frame) when it first moved
        self.fallback_exit_color = P('fallback_exit_color', '')
        # --- perception
        self.cam_height = P('camera_height', 0.25)
        self.obst_min_h = P('obstacle_min_height', 0.06)            # with a fitted / saved floor plane
        self.obst_min_h_level = P('obstacle_min_height_uncalibrated', 0.10)  # when assuming a level camera
        self.obst_min_h_slope = P('obstacle_min_height_slope', 0.02)  # + this many m per m of range
        self.obst_max_h = P('obstacle_max_height', 1.0)
        self.depth_min_range = P('depth_min_range', 0.3)      # ZED2 min depth: closer readings are noise
        self.depth_check_log_range = P('depth_check_log_range', 1.0)  # log floor-end/colour obstacles closer
        # plain walls/boxes give no depth: obstacle where the floor stops short with no depth after it
        floor_end_range = P('floor_end_range', 3.0)               # m; 0 = off
        self.floor_end = FloorEndCheck(
            floor_end_range, P('floor_end_tol', 0.04), self.obst_min_h_slope, P('floor_end_min_rows', 3),
            P('floor_end_invalid_frac', 0.8), P('floor_end_row_step', 1),
            min_range=self.depth_min_range) if floor_end_range > 0 else None
        # glass / plain walls by colour: obstacle where the coloured court floor ends (floor_colour.py)
        self.floor_colour = P('floor_colour_check', True)
        self.floor_colour_sat_min = P('floor_colour_sat_min', 50)
        self.floor_colour_val_min = P('floor_colour_val_min', 60)
        self.floor_colour_max_range = P('floor_colour_max_range', 2.5)
        self.floor_colour_min_rows = P('floor_colour_min_rows', 3)
        self.floor_colour_max_age = P('floor_colour_max_age', 0.3)   # s between the RGB and depth frames
        # the scan as sensor_msgs/LaserScan for AMCL: depth + floor end + floor colour, before the virtual walls
        # (those come from the pose). Floor-colour edges count out to scan_colour_max_range here (coarse but
        # enough for AMCL; mid-court the side walls are 3.2 m away), avoidance keeps floor_colour_max_range
        self.scan_publish = P('publish_scan', False)
        self.scan_colour_max_range = P('scan_colour_max_range', 3.5)
        self.scan_range_max = P('scan_range_max', 6.0)
        self.scan_frame = P('scan_frame', '')     # '' = the depth image's frame without '_optical'
        # floor plane fitted from the first depth frames (car standing still) so a tilted ZED doesn't
        # see the far floor as an obstacle; false = assume a level camera at camera_height
        self.floor_calib = P('floor_calibration', True)
        self.floor_calib_frames = P('floor_calib_frames', 10)
        self.floor_calib_timeout = P('floor_calib_timeout', 10.0)
        self.floor_max_tilt = P('floor_max_tilt_deg', 15.0)
        self.floor_height_tol = P('floor_height_tolerance', 0.15)
        # the mount doesn't move: a good fit is saved and used when the start-up fit fails (corner start)
        self.floor_calib_file = os.path.expanduser(P('floor_calib_file', '~/sar_reports/floor_calib.json'))
        self.floor_refit = P('floor_refit', True)                  # keep re-fitting while the car stands still
        self.pose_jump_stop = P('pose_jump_stop', 0.0)    # m in one 0.1 s tick = tracking lost: stop (0 = off)
        self.jump_ref = None
        # the driving pose jumping this far in one control tick = relocalised: give the waypoint's manoeuvres back
        self.reloc_dist = P('relocalise_reset_dist', 0.6)                     # m (0 = off)
        self.reloc_yaw = math.radians(P('relocalise_reset_yaw_deg', 35.0))
        # ... and stand still this long (s) first, dropping the reverse / forward arc / turn in progress: they were
        # planned on the old pose. 10 Dec tour_150912: four 0.6-0.7 m jumps next to three standees, 18 reverses
        self.reloc_settle = P('relocalise_settle_s', 1.0)
        self.reloc_hold_until = 0.0
        self.reloc_ref = None
        self.odom_jump = None         # set by on_odom when the ZED odometry jumps
        # pose EKF (pose_ekf.py): ZED odometry steps + ZED gyro + RTAB-Map's corrections.
        #   off:    not run
        #   shadow: runs and logs how far it is from the raw pose; the car still drives on the raw pose
        #   drive:  the car drives on it (and targets are placed with it); a ZED tracking jump is rejected instead of
        #           ending the run, and the car holds still while the ZED is rejected for > ekf_hold_after s
        self.pose_ekf = str(P('pose_ekf', 'off'))
        self.ekf_odom_frame = P('ekf_odom_frame', 'odom')        # the ZED's odometry frame: RTAB-Map's map -> odom
        self.ekf_log_period = P('ekf_log_period', 5.0)
        # 10 Dec: learn the gyro bias only while waiting at the start (motors off), freeze it once the run starts
        self.freeze_bias_when_driving = P('freeze_bias_when_driving', True)
        self.fusion = None
        if self.pose_ekf in ('shadow', 'drive'):
            self.fusion = PoseFusion(EKFParams(loc_pos_std=float(P('ekf_loc_pos_std', 0.10)),
                                               loc_yaw_std=math.radians(float(P('ekf_loc_yaw_std_deg', 3.0))),
                                               odom_v_rel=float(P('ekf_odom_v_rel', 0.15))),
                                     hold_after=float(P('ekf_hold_after', 1.0)))
        elif self.pose_ekf != 'off':
            self.get_logger().warn(f"pose_ekf '{self.pose_ekf}' unknown (off | shadow | drive): off")
            self.pose_ekf = 'off'
        # landmark fusion (landmark_fusion.py, 8 Dec): zone_fix's mat / cone / skyline fixes (zone_fix mode 'fuse')
        # and AMCL's pose go into the EKF as weighted, gated fixes; it notices when it is lost and recovers with
        # several hypotheses. Needs pose_ekf shadow or drive. In drive the car uses its pose, and while lost it stops
        # and looks around (lost_look_around).
        self.lm = None
        self.hm = None
        self.amcl_reset = P('amcl_reset_from_ekf', True)        # EKF sure (< 0.15 m) and AMCL > 0.5 m off -> /initialpose
        self.amcl_reset_interval = P('amcl_reset_interval', 10.0)
        # AMCL's pose inside a wall or box: reset it out of it (not tied to amcl_reset_from_ekf; 9 Dec)
        self.amcl_reset_inside = P('amcl_reset_inside_obstacle', True)
        # the EKF's own pose at least ekf_offmap_depth m inside a wall / box of the map, or off the court, for
        # ekf_offmap_time s -> landmarks LOST (drive: stop and look around). 10 Dec tour_r14yellow_161212: ZED odometry
        # while reversing against the back wall carried the EKF 5-6 m through it in ~10 s; nothing stopped it. 0 = off
        self.ekf_offmap_time = P('ekf_offmap_time', 0.5)
        self.ekf_offmap_depth = P('ekf_offmap_depth', 0.20)
        self.ekf_offmap_since = None
        # also reset on heading alone when AMCL's is this far from the EKF's (deg); 0 = position only (9 Dec)
        self.amcl_reset_max_yaw = P('amcl_reset_max_yaw', 0.0)
        # ... but do reset when AMCL's heading JUMPED: > amcl_reset_jump_yaw deg from a sure EKF though the two were
        # within amcl_reset_agree_yaw deg no more than amcl_reset_jump_window s ago (10 Dec r14yellow_160920). 0 = off
        self.amcl_reset_jump_yaw = P('amcl_reset_jump_yaw', 20.0)
        self.amcl_reset_agree_yaw = P('amcl_reset_agree_yaw', 10.0)
        self.amcl_reset_jump_window = P('amcl_reset_jump_window', 5.0)
        self.amcl_yaw_agree_t = -1e9
        # one-cone fixes also correct the HEADING: the cone's bearing from the EKF position (EKF bearing update), and
        # the position fix is then rebuilt with that heading. 10 Dec r14yellow_161212 (120 sightings): 2.9 deg median
        # from the EKF while AMCL agreed; sided with the EKF 52/52 when AMCL was >= 20 deg off
        self.cone_heading = P('cone_heading', True)
        self.cone_bearing_std = math.radians(P('cone_bearing_std_deg', 2.0))
        self.cone_heading_max_gap = math.radians(P('cone_heading_max_gap_deg', 20.0))
        self.cone_map = load_cones(P('cones_file', ''))     # the same map zone_fix matches cones to
        self.last_amcl_reset = 0.0
        self.lost_look_around = P('lost_look_around', True)
        self.lost_wait = P('lost_wait', 4.0)                     # s standing still for fixes, then
        self.lost_creep_time = P('lost_creep_time', 1.0)         # s creeping on an arc to see something new
        self.lost_creep_speed = P('lost_creep_speed', 0.6)
        self.lost_phase = None                                   # ('wait' | 'creep', until)
        self.lm_logged = 0
        self.last_fstate = 0.0
        # standees as landmarks: each confirmed poster target becomes an upright board (standee_width x
        # standee_height, facing where it was seen from) in the skyline's height map, here (lost check) and in
        # zone_fix (/sar/learned_boards). They don't move during a run.
        self.learn_standees = P('learn_standees', True)
        self.standee_size = (P('standee_width', 0.4), P('standee_height', 1.0))
        self.boards, self.hm_live = [], None
        self.boards_pub = self.create_publisher(String, '/sar/learned_boards', 10)
        if self.fusion is not None and P('landmarks', True):
            self.lm = LandmarkFusion(self.fusion.ekf, LostParams(skyline_lost=bool(P('skyline_lost_check', False))))
            self.fusion.followers = lambda: [h.ekf for h in self.lm.hyps]
            try:
                from sar_mission.skyline import load_heightmap
                self.hm = load_heightmap(P('heightmap_file', ''))
            except Exception as e:  # noqa: BLE001 - no skyline 'lost' check, the rest still works
                self.get_logger().error(f'landmarks: no height map ({e!r}): skyline lost check off')
        self.raw_pose = None          # the pose without the EKF (TF or ZED odometry)
        self.zed_pose = None          # the latest ZED odometry pose (odom -> camera), for map fixes
        self.zed_pose3 = None         # the same in 3D (position, orientation msg): AMCL's pose = map->odom x this
        self.pose_corr = None         # drive: raw pose -> EKF pose, applied to perception lookups too
        self.last_odom_rx = None      # monotonic time of the last ZED odometry message
        self.last_ekf_log = 0.0
        self.floor_imu = P('floor_imu', True)                      # fit failed: floor tilt from the ZED's IMU
        self.floor_imu_wait = P('floor_imu_wait', 6.0)             # s past floor_calib_timeout to wait for IMU samples
        self.imu_acc = deque(maxlen=100)                           # recent accelerometer readings (imu frame)
        self.imu_frame = ''
        self.depth_frame = ''
        self.floor_refit_period = P('floor_refit_period', 1.0)     # s between re-fits
        self.depth_blind_max = P('depth_blind_fraction', 0.5)  # more invalid than this = view blocked: stop
        self.max_target_range = P('max_target_range', 4.0)
        self.min_poster_px = P('min_poster_px', 40.0)        # smaller = too far to trust the class
        self.perception_period = 1.0 / P('perception_hz', 3.0)
        # also recognise posters in WAIT (localisation test with drive:=false: carry the car past posters and read
        # the 'poster ... ->' log lines). They go into the registry like in a run, timed from 0.
        self.perception_in_wait = P('perception_in_wait', False)
        # detector 'matcher': feature matching on the reference JPGs; 'yolo': trained model (detectors.py)
        targets_dir = P('targets_dir', '') or os.path.join(get_package_share_directory('sar_mission'), 'targets')
        self.det_kind = P('detector', 'yolo')
        self.det_kw = dict(
            targets_dir=targets_dir, min_score=P('min_match_score', 0.45),
            yolo_model=os.path.expanduser(P('yolo_model', '')), yolo_conf=P('yolo_conf', 0.5),
            yolo_imgsz=P('yolo_imgsz', 960), yolo_class_map=P('yolo_class_map', ['']),
            yolo_device=P('yolo_device', ''), yolo_class_names=P('yolo_class_names', ['']))
        # detector_process: the per-frame poster analysis runs in a child process (perception_worker.py), so it
        # doesn't hold Python's GIL while the control loop wants to run. If it can't start (or dies 3 times),
        # detection runs in this process as before.
        self.detector, self.det_worker, self.det_worker_fails = None, None, 0
        # 9 Dec: loaded in the background. The TensorRT detector takes ~20 s to load, and the floor calibration and
        # AMCL used to wait for it (launch -> start pose 30-38 s). WAIT doesn't start the run before it is ready.
        self.det_ready = threading.Event()
        threading.Thread(target=self.load_detector, args=(P('detector_process', True),), daemon=True,
                         name='detector_load').start()
        self.registry = TargetRegistry(P('target_merge_radius', 0.6), P('target_min_observations', 3),
                                       P('target_duplicate_radius', 0.4))
        self.registry_lock = threading.Lock()
        # report poster targets on the wall / obstacle face along the line of sight (static map only), <= this far
        self.target_snap = P('target_snap', True)
        self.registry.snap_max_shift = P('target_snap_max_shift', 0.35)
        self.registry.same_class_radius = P('target_same_class_radius', 0.75)
        # skip poster sightings while AMCL's heading (which places them, via map -> odom) and the EKF's disagree by
        # more than this (deg; 0 = off). 10 Dec smooth_yellow_140554: 35-45 deg apart for 5 s smeared one THREAT
        # standee into 5 targets along 2.7 m (4 answers); replay with a 20 deg gate: 17 -> 14 distinct targets
        self.poster_yaw_gate = math.radians(P('poster_yaw_gate_deg', 20.0))
        self.poster_yaw_hold = P('poster_yaw_gate_hold', 1.0)   # s the gate stays shut after they agree again
        self.loc_yaw_gap = (0.0, -1e9)                         # (|AMCL - EKF yaw| rad, time.monotonic() of it)
        self.loc_yaw_bad_until = -1e9
        self.posters_yaw_gated = 0
        # ... but HOLD those sightings (relative to the car + its ZED odometry pose then) and place them once the two
        # headings agree again, re-anchored by the odometry since; dropped after poster_hold_s s or poster_hold_dist
        # m of driving (odometry drift). 0 = skip them as before. 10 Dec: a gap that opens slowly can't be resolved
        # (the 9 Dec heading resets were coin flips), so wait for agreement instead of guessing
        self.poster_hold_s = P('poster_hold_s', 20.0)
        self.poster_hold_dist = P('poster_hold_dist', 2.0)
        self.held_posters = []
        self.posters_held = self.posters_released = self.posters_hold_expired = 0
        # where poster sightings are placed: 'amcl' (TF map -> camera, as before) or 'ekf' (that, moved by the EKF
        # pose's difference from AMCL's). Both are logged per sighting (det rows 'map' / 'map_ekf') to compare
        self.poster_pose = str(P('poster_pose', 'amcl')).lower()
        if self.poster_pose not in ('amcl', 'ekf'):
            self.get_logger().warn(f"poster_pose '{self.poster_pose}' unknown (amcl | ekf): amcl")
            self.poster_pose = 'amcl'
        self.latch = ExitLatch(window=P('sign_vote_window', 10), required=P('sign_votes_needed', 5))
        # 'majority' (11 Dec): count star colours while driving (SEARCH / EXIT_PENDING), pick the most-voted one when
        # it is time to leave. 'latch': the old first-to-sign_votes_needed-of-the-last-window rule, fixed for good.
        self.exit_vote = str(P('exit_vote', 'majority')).lower()
        self.votes = ExitVotes(required=P('sign_votes_needed', 5))
        # --- control
        self.avoid = AvoidParams(half_width=P('car_half_width', 0.30), clear_dist=P('clear_dist', 1.2),
                                 stop_dist=P('stop_dist', 0.45), max_steer=P('max_steer', 0.2),
                                 steer_gain=P('steer_gain', 0.5), speed=P('speed', 0.3),
                                 # room measured along the arc the car can really drive (5 Dec)
                                 turn_radius=P('turn_radius', 1.5) if P('avoid_along_arcs', True) else 0.0,
                                 escape_dist=P('escape_dist', 0.8))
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
        # heading PID (kp defaults to steer_gain, ki = kd = 0 -> same behaviour as the old P-only steering)
        self.heading_pid = HeadingPID(kp=P('heading_kp', self.avoid.steer_gain), ki=P('heading_ki', 0.0),
                                      kd=P('heading_kd', 0.0), max_out=self.avoid.max_steer,
                                      i_limit=P('heading_i_limit', 0.5), d_alpha=P('heading_d_alpha', 0.5),
                                      i_zone=P('heading_i_zone', 0.15), trim=P('steer_trim', 0.0))
        self.steer_log_period = P('steer_log_period', 0.5)   # s between 'steer_debug' log lines (0 = off)
        self.last_steer_log = 0.0
        self.add_on_set_parameters_callback(self.on_set_params)
        self.stuck_time = P('stuck_time', 5.0)
        self.allow_reverse = P('allow_reverse', False)
        # --- turning circle / 3-point turns (car-like steering can't reach a target inside its circle)
        self.turn_radius = P('turn_radius', 1.5)              # m at max_steer - MEASURE (3 Dec: ~1.5 at 0.2)
        # radius when reversing at reverse_steer_frac of lock. 10 Dec, fitted to 45 reverses in the day's logs: ~1.3 m
        # (the code assumed turn_radius / reverse_steer_frac = 2.5 m)
        self.reverse_turn_radius = P('reverse_turn_radius', 1.3)
        # 9 Dec drive test: reversing at full lock went round in a circle. Reverse with this fraction of max_steer
        # (the arc's radius grows ~1/frac); 1.0 = full lock as before
        self.reverse_steer_frac = min(1.0, max(0.1, P('reverse_steer_frac', 1.0)))
        self.reverse_speed = P('reverse_speed', 0.3)          # m/s (car_control reverse PID tuned at 0.3)
        self.three_point_turns = P('three_point_turns', True)  # needs allow_reverse
        self.three_point_min_bearing = math.radians(P('three_point_min_bearing_deg', 60.0))
        self.max_reverse_dist = P('max_reverse_dist', 1.2)    # m per reverse
        self.reverse_coast = P('reverse_coast', 0.20)         # m the car rolls on after a reverse is stopped
        self.stuck_reverse_dist = P('stuck_reverse_dist', 0.5)
        # stuck + the map says no room behind + the pose can't be trusted (lost / unsure / off the court): a short
        # reverse anyway, at most max_blind_reverses_per_waypoint times (10 Dec runs 1 and 2: stuck for minutes)
        self.blind_reverse_dist = P('blind_reverse_dist', 0.35)
        self.max_blind_reverses = P('max_blind_reverses_per_waypoint', 2)
        self.blind_reverses = 0
        # nose to a wall / obstacle ('blocked'): reverse at once, swinging towards the goal, instead of
        # waiting stuck_time and then backing out straight (the car sat at the front wall for 90 s, 3 Dec)
        self.blocked_reverse_after = P('blocked_reverse_after', 1.0)    # s blocked before reversing
        # 9 Dec goto3: the mode flipped clear <-> blocked 9x in 10 s in front of a standee, and every clear tick
        # restarted the blocked timer, so the blocked reverse never came (the 5 s stuck check did instead)
        self.blocked_clear_after = P('blocked_clear_after', 0.5)        # s not blocked before the timer restarts
        self.last_blocked = 0.0
        # depth scan older than this: stop. 9 Dec: depth took up to 300-470 ms while YOLO ran -> 18 stale stops
        # at 0.5 s, each costing the ESC's 1-2.6 s restart
        self.scan_max_age = P('scan_max_age', 0.8)
        self.max_blocked_reverses = P('max_blocked_reverses_per_waypoint', 4)
        # virtual court walls merged into the depth scan: a plain wall can give no depth at all (3 Dec)
        self.virtual_walls = P('virtual_walls', True)
        self.virtual_wall_inset = P('virtual_wall_inset', 0.0)          # m; > 0 pulls the walls in
        # the plain end walls: visual tracking drifts with the camera close to them (3 Dec, run 5)
        self.virtual_end_wall_inset = P('virtual_end_wall_inset', 0.0)
        # impacts the camera can't see (glass): forward commanded, the car was moving and stops -> stop pushing,
        # back off and remember an obstacle just ahead. Doesn't need the pose to be right.
        self.impact_detect = P('impact_detect', True)
        self.stall = StallDetector(moving_speed=P('impact_moving_speed', 0.15),
                                   stopped_speed=P('impact_stopped_speed', 0.05),
                                   impact_time=P('impact_time', 0.6))
        # the motor stalls at full lock (3 Dec): only count it as a hit when steering less than this share of lock
        self.impact_max_steer_frac = P('impact_max_steer_frac', 0.7)
        self.hit_ahead = P('hit_ahead', 0.35)                 # m from the camera to the marked obstacle
        self.hit_radius = P('hit_radius', 0.3)                # m, size of the marked obstacle
        # 9 Dec drive test: standees aren't in the pre-built map and the car drove into one. Recognised posters
        # (confirmed targets) block A* as a disc of this radius (+ inflation_radius); 0 = off
        self.standee_block_radius = P('standee_block_radius', 0.3)
        # 10 Dec run 5: one disc per poster target ringed the car with 7 discs around the middle bar (the same
        # standee seen from several spots, + posters on walls / boxes): no A* path anywhere. Targets closer than
        # standee_merge_dist become one disc; targets this close to a wall / box of the static map are skipped
        # (already blocked there)
        self.standee_merge_dist = P('standee_merge_dist', 0.6)
        self.standee_wall_skip = P('standee_wall_skip', 0.3)
        self.planner_standees = ()                            # the standee positions the current planner blocks
        self.impact_reverse_dist = P('impact_reverse_dist', 0.8)
        # 5 Dec: a stop only counts as an impact with a jolt on the IMU. 4 Dec the car 'hit' things it never
        # touched: the weak throttle stalls, and the pose (-> speed) freezes when a wall fills the camera view
        self.impact_min_jolt = P('impact_min_jolt', 2.5)             # m/s^2; 0 = no jolt needed (old behaviour)
        self.jolt = JoltMeter()
        # A* only inside the court: reflections in the glass make 'free space' beyond the walls (3 Dec)
        self.clip_map_to_court = P('clip_map_to_court', True)
        self.reverse_startup = P('reverse_startup_s', 3.0)    # ESC brake -> reverse takes 1.3-2.6 s (3 Dec)
        self.max_reverse_turns = P('max_reverse_turns_per_waypoint', 3)
        # waypoint headings (custom_route_headings): turn until within tol, give up after timeout s
        self.wp_heading_tol = math.radians(P('waypoint_heading_tol_deg', 15.0))
        self.wp_heading_timeout = P('waypoint_heading_timeout', 20.0)
        self.align_fwd_dist = P('align_forward_dist', 0.35)   # m per forward full-lock arc while turning
        self.align_rev_dist = P('align_reverse_dist', 0.35)   # m per reverse arc (opposite lock) while turning
        # then stand still this long facing the heading (posters, zone_fix / cone landmarks get still frames); only
        # waypoints with a heading dwell. Replaces the look pause there.
        self.wp_dwell = P('waypoint_dwell_s', 1.5)
        # path following (10 Dec: smooth tours planned with the turning radius). custom_path = flat
        # [x, y, heading_deg, stop, ...] in the arena frame, stop = 1 on one point per custom_route waypoint (in order).
        # Pure pursuit along it, forwards and in reverse (cusps where the direction changes). A blocked / stuck /
        # off-path leg falls back to A* to that leg's waypoint, and the path resumes from there.
        self.path_pts = load_path(list(P('custom_path', [0.0])))
        self.path_segs = segments(self.path_pts) if self.path_pts else []
        self.path_stop_idx = [i for i, p in enumerate(self.path_pts) if p[3] > 0]
        self.path_mode = bool(self.path_pts) and len(self.path_stop_idx) == len(self.route)
        if self.path_pts and not self.path_mode:
            self.get_logger().warn(f'custom_path has {len(self.path_stop_idx)} stops but custom_route has '
                                   f'{len(self.route)} waypoints: path following off')
        self.path_lookahead = P('path_lookahead', 0.45)                 # m, pure pursuit forwards
        self.path_lookahead_rev = P('path_lookahead_reverse', 0.35)     # m, in reverse
        self.path_max_offset = P('path_max_offset', 0.6)                # m off the path -> A* for this leg
        self.path_start_offset = P('path_start_offset', 1.0)            # m allowed until the car first joins the path
        self.path_stop_tol = P('path_stop_tol', 0.25)                   # m: at a stop
        self.path_stop_range = P('path_stop_range', 0.35)               # m: depth obstacle this close ahead = blocked
        self.path_blocked_time = P('path_blocked_time', 1.5)            # s blocked -> A* for this leg
        self.path_stuck_time = P('path_stuck_time', 5.0)                # s not moving -> A* (+ reverse_startup)
        self.path_speed = P('path_speed', 0.5)                          # cmd forwards (reverse: reverse_speed)
        self.path_cusp_pause = P('path_cusp_pause', 0.5)                # s still at a direction change
        self.path_min_speed = P('path_min_speed', 0.12)                 # m/s assumed for a leg's time limit
        self.path_trim = P('steer_trim', 0.0)
        self.path_i, self.path_seg, self.path_st, self.path_resume = 0, 0, {}, False
        self.path_odom_key, self.path_odom, self.path_log_t = None, [], 0.0
        # forward escape (10 Dec run 2, after C1): blocked ahead ('blocked' = best heading < escape_dist) and no room
        # behind -> creep forward at full lock towards the side with room instead of standing still until the
        # waypoint is skipped (2 waypoints skipped in 7 s, pinned by a cone 0.3 m ahead and the wall behind)
        self.forward_escape = P('forward_escape', True)
        self.forward_escape_dist = P('forward_escape_dist', 0.35)       # m per escape arc
        self.forward_arc_margin = P('forward_arc_margin', 0.2)          # m of arc that must stay clear beyond it
        self.max_forward_escapes = P('max_forward_escapes_per_waypoint', 2)
        # 10 Dec run 5 (wedged between a wall and a box): short 'shuffle' reverses down to shuffle_min_room when the
        # normal 0.3 m reverse and the forward escape are refused; and no second stuck-skip until the car has moved
        # stuck_skip_min_move since the last one or wedged_skip_interval s have passed (7 skips in 20 s, standing)
        self.max_shuffles = P('max_shuffles_per_waypoint', 8)
        self.shuffle_dist = P('shuffle_dist', 0.2)
        self.shuffle_min_room = P('shuffle_min_room', 0.1)
        # 10 Dec smooth_yellow_140034: wedged nose-on to a standee with the bumper 0.28 m from a box: rear_clearance
        # 0.25 refused even 0.1 m, so the shuffle never moved (held, then skipped 3 waypoints). 0.1-0.2 m moves
        # need less margin.
        self.shuffle_rear_clearance = P('shuffle_rear_clearance', 0.12)
        self.stuck_skip_min_move = P('stuck_skip_min_move', 0.3)
        self.wedged_skip_interval = P('wedged_skip_interval', 20.0)
        self.last_stuck_skip = None   # (t, x, y) odom at the last stuck-skip
        self.shuffles = 0             # wedged shuffles at the current waypoint
        # search waypoints blocked / cut off on the A* map move to the nearest reachable free cell (0 = off)
        self.wp_relocate_max = P('waypoint_relocate_max', 1.0)
        self.car_rear_offset = P('car_rear_offset', 0.45)     # camera -> rear bumper (m) - MEASURE
        self.rear_clearance = P('rear_clearance', 0.25)       # no map obstacle / wall this close to the bumper
        self.report_dir = os.path.expanduser(P('report_dir', '~/sar_reports'))
        self.answer_path = os.path.expanduser(P('answer_file', '~/sar_reports/answers.csv'))
        self.backup_old_answers()

        # --- state
        self.state = 'WAIT'
        self.t0 = None
        self.pose = None              # (x, y, yaw) in odom
        self.scan = None              # (ranges, angles, stamp)
        self.floor = None             # FloorPlane in the depth optical frame (set by calibrate_floor)
        saved = load_floor(self.floor_calib_file, self.cam_height, self.floor_max_tilt, self.floor_height_tol)
        if saved is not None:
            self.get_logger().info(f'Saved floor calibration {self.floor_calib_file}: camera {saved.height:.3f} m up, '
                                   f'pitch {saved.pitch_down_deg:+.1f} deg, roll {saved.roll_deg:+.1f} deg '
                                   '(used if the start-up fit fails)')
        self.floor_cal = FloorCalibrator(self.cam_height, self.floor_calib_frames, self.floor_calib_timeout,
                                         self.floor_max_tilt, self.floor_height_tol, fallback=saved)
        self.floor_source = ''        # 'fit' | 'saved' | 'level'
        self.floor_refitter = FloorRefitter()
        self.last_refit = 0.0
        self.refit_stop = 0           # counts stops: fits replacing a saved/level plane must span 2 of them
        self.refit_moving = True
        self.refit_rng = np.random.default_rng()
        self.K = None
        self.wp_index, self.wp_start = 0, None
        self.exit_color = None
        self.depth = None             # latest depth image (metres) for locating posters
        self.latest_rgb = None        # latest RGB message, processed by the perception thread
        self.progress_ref = None      # (time, x, y) for stuck detection
        self.reversing = None         # active reverse manoeuvre (dict), see start_reverse()
        self.forward_seg = None       # active forward full-lock arc (dict), see start_forward_arc()
        self.aligning = None          # turning to a waypoint heading (dict), see start_align()
        self.forward_escapes = 0      # forward escapes at the current waypoint
        self.reverse_turns_used = 0   # 3-point turns at the current waypoint
        self.blocked_since = None     # time the avoidance first reported 'blocked'
        self.blocked_reverses = 0     # blocked -> reverse manoeuvres at the current waypoint
        self.hit_points = []          # (x, y) map frame: where the car ran into something it couldn't see
        self.plan_busy = False        # an A* plan is running in the background
        self.mode = ''
        self.report_path = None
        self.planner = None           # GridPlanner built from the map
        # current A* plan: (waypoint index, goal in the map frame, path). One tuple, swapped in whole, so the
        # control loop never pairs a path with another waypoint or goal (the planner runs in a thread)
        self.plan = None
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
        self.last_map = None          # latest OccupancyGrid (live map: saved as the semantic map)
        self.last_zone_refresh = 0.0
        self.trail = []               # car path in the map frame, for the semantic map picture
        self.look_trail = []          # (x, y, yaw) along it: where the camera has looked (re-planning)
        self.map_prefix = os.path.join(self.report_dir, time.strftime('sar_map_%Y%m%d_%H%M%S'))
        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        qos = qos_profile_sensor_data
        self.create_subscription(Odometry, P('odom_topic', '/zed/zed_node/odom'), self.on_odom, qos)
        self.create_subscription(CameraInfo, P('depth_info_topic', '/zed/zed_node/depth/camera_info'),
                                 self.on_info, qos)
        self.create_subscription(Image, P('depth_topic', '/zed/zed_node/depth/depth_registered'), self.on_depth, qos)
        self.create_subscription(Image, P('rgb_topic', '/zed/zed_node/rgb/image_rect_color'), self.on_rgb, qos)
        if self.floor_imu or (self.impact_detect and self.impact_min_jolt > 0) or self.fusion is not None:
            # the ZED IMU runs at a few hundred Hz and depth processing blocks this thread for tens of ms: a deep
            # queue keeps the samples (the sensor-data default of 5 dropped them and shrank crash spikes)
            imu_qos = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.imu_sub = self.create_subscription(Imu, P('imu_topic', '/zed/zed_node/imu/data'), self.on_imu,
                                                    imu_qos)
        if self.use_planner:
            map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(OccupancyGrid, P('map_topic', '/map'), self.on_map, map_qos)
            self.create_timer(P('replan_period', 1.0), self.replan)
        self.create_subscription(PointStamped, '/clicked_point', self.on_clicked_point, 10)
        self.cmd_pub = self.create_publisher(Twist, P('cmd_vel_topic', '/cmd_vel'), 10)
        self.report_pub = self.create_publisher(String, '/sar/report', 10)
        self.nav_pub = self.create_publisher(String, '/sar/nav', 5)   # route + A* path for loc_viz (9 Dec)
        # every recognised poster per frame (box, class, score, depth, map position) for loc_viz.py
        self.det_pub = self.create_publisher(String, '/sar/detections', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/sar/markers', 10)
        self.steer_debug_pub = self.create_publisher(Float32MultiArray, '/sar/steer_debug', 10)
        self.scan_pub = self.create_publisher(LaserScan, P('scan_topic', '/sar/scan'), 10) \
            if self.scan_publish else None
        self.initial_pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10) \
            if self.publish_initial_pose or self.lm is not None else None
        if self.lm is not None:
            self.create_subscription(String, '/sar/landmark_fix', self.on_landmark_fix, 20)
            self.create_subscription(String, '/sar/skyline_obs', self.on_skyline_obs, 5)
            self.fstate_pub = self.create_publisher(String, '/sar/fusion_state', 10)
            # each fix's outcome + lost / recovered / AMCL reset events, for loc_viz's session record (loc_report.py)
            self.lm_result_pub = self.create_publisher(String, '/sar/landmark_result', 50)
            self.fused_pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/sar/fused_pose', 10)
        # control_thread: the 10 Hz control loop in its own thread instead of an executor timer, so it no longer
        # waits behind the depth callback (50-260 ms) and the rest; callbacks that touch what it uses are @locked
        self.control_thread = P('control_thread', True)
        self.stopping, self.control_thr = False, None
        self.cov_thread, self.extra_job = None, None    # coverage planning in the background (WAIT, extra search)
        if not self.control_thread:
            self.create_timer(0.1, self.control_loop)
        self.create_timer(2.0, self.publish_report)
        self.timing = LoopTiming(control_period=0.1)
        timing_period = P('timing_log_period', 10.0)
        if timing_period > 0:
            self.create_timer(timing_period, self.log_timing)
        if self.live_map:
            if self.pose_source != 'tf' or self.odom_frame != 'map':
                self.get_logger().warn('map_mode live works best with pose_source: tf, odom_frame: map '
                                       '(pose from the SLAM map, corrected by loop closures)')
            if not self.use_planner:
                self.get_logger().warn('map_mode live with use_global_planner false: /map is not '
                                       'subscribed, so no semantic map will be saved')
            # saved during the run too, so a crash or an e-stop still leaves a map on board
            self.create_timer(self.semantic_map_period, self.save_semantic_map)
        threading.Thread(target=self.perception_loop, daemon=True).start()
        if self.control_thread:                       # last: everything it uses exists now
            self.control_thr = threading.Thread(target=self.control_thread_loop, daemon=True, name='control')
            self.control_thr.start()
        self.get_logger().info(f'Start zone {self.start_zone}, {len(self.route)} search waypoints: {self.route}')

    def _param(self, name, default):
        # a setting may be read in more than one place (e.g. allow_reverse): declare it only once,
        # ROS raises ParameterAlreadyDeclaredException on the second declare
        if not self.has_parameter(name):
            self.declare_parameter(name, default)
        return self.get_parameter(name).value

    LIVE_PID_PARAMS = {'heading_kp': 'kp', 'heading_ki': 'ki', 'heading_kd': 'kd',
                       'heading_i_limit': 'i_limit', 'heading_d_alpha': 'd_alpha', 'heading_i_zone': 'i_zone'}

    def on_set_params(self, params):
        """Live tuning: `ros2 param set /sar_mission heading_kp 0.6` takes effect on the next control tick."""
        for prm in params:
            attr = self.LIVE_PID_PARAMS.get(prm.name)
            if attr is not None:
                setattr(self.heading_pid, attr, float(prm.value))
                self.heading_pid.reset()
                self.get_logger().info(f'{prm.name} = {float(prm.value)}')
        return SetParametersResult(successful=True)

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
        self.raw_pose = (tr.x, tr.y, yaw_from_quat(tf.transform.rotation))
        if self.pose_ekf != 'drive':
            self.pose = self.raw_pose

    @locked
    def on_odom(self, msg: Odometry):
        p = msg.pose.pose
        self.last_odom_rx = time.monotonic()
        if self.fusion is not None:
            zed = (p.position.x, p.position.y, yaw_from_quat(p.orientation))
            self.zed_pose = zed
            self.zed_pose3 = (np.array([p.position.x, p.position.y, p.position.z]), p.orientation)
            if self.pose_source == 'odom':
                self.raw_pose = zed
            try:
                t_odom = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                self.fusion.on_odom(t_odom, zed, self.raw_pose)
                if self.lm is not None and self.fusion.ekf.initialised:
                    self.lm.tick(t_odom)
            except Exception as e:  # noqa: BLE001 - the filter must never end the run
                self.get_logger().error(f'pose EKF (odometry) failed: {e!r}', throttle_duration_sec=5.0)
        if self.pose_jump_stop > 0:
            # the raw ZED odometry (no loop-closure corrections) can't move more than a few cm per message
            now = time.monotonic()
            last, self.jump_ref = self.jump_ref, (now, p.position.x, p.position.y)
            if last is not None and now - last[0] < 0.5 and self.state != 'WAIT':
                d = math.dist(last[1:], self.jump_ref[1:])
                if d > self.pose_jump_stop:
                    self.odom_jump = d
        if self.pose_source != 'odom':
            return
        self.raw_pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))
        if self.pose_ekf != 'drive':
            self.pose = self.raw_pose

    @guarded
    @locked
    def on_map(self, msg: OccupancyGrid):
        i = msg.info
        if i.width == 0 or i.height == 0:
            return                       # a live map can be empty for the first second
        self.last_map = msg
        if not self.live_map:
            self.map_occupied = occupied_lookup(msg)
            self.map_clearance = clearance_lookup(msg)
            if self.target_snap:
                self.registry.occupied = self.map_occupied
        self.planner = self.prepare_planner(GridPlanner(
            msg.data, i.width, i.height, i.resolution, (i.origin.position.x, i.origin.position.y),
            self.inflation_radius, self.plan_resolution, unknown_cost=self.unknown_cost))
        now = time.monotonic()
        if self.cov_grid is None or (self.live_map and now - self.last_zone_refresh >= self.zone_refresh_period):
            if self.cov_grid is None:
                self.get_logger().info(f'Map received ({self.map_mode}): '
                                       f'{i.width * i.resolution:.1f} x {i.height * i.resolution:.1f} m')
            self.last_zone_refresh = now
            self.build_zone_distances()
        if self.route_mode == 'coverage' and not self.coverage_planned and self.arena_anchored:
            self.plan_coverage_in_background()
        self.relocate_route_waypoints()

    def relocate_route_waypoints(self):
        """Move the remaining search waypoints that are blocked on the A* map (inflated wall / box, a learned
        standee's disc) or cut off from the car to the nearest free cell the car can reach (within
        waypoint_relocate_max m), keeping their heading. 10 Dec run 3: R1 (2.29, 4.19) was 0.41 m from the INJURED
        standee at (2.0, 3.9) (blocked disc 0.6 m); A*'s own goal snap landed in a pocket between that disc and the
        inflated walls: 'No path to waypoint 8 - driving reactively' + turning-circle reverses with no room."""
        pl = getattr(self, 'planner', None)
        max_move = getattr(self, 'wp_relocate_max', 0.0)
        if (not isinstance(pl, GridPlanner) or not isinstance(max_move, (int, float)) or max_move <= 0
                or getattr(self, 'state', '') not in ('WAIT', 'SEARCH')
                or not hasattr(self, 'route') or self.wp_index >= len(self.route)):
            return
        import cv2
        ok = ~pl.blocked
        if self.pose is not None:
            s = pl.nearest_free(pl.to_cell(tuple(self.pose[:2])))
            if s is not None:
                _, labels = cv2.connectedComponents(ok.astype(np.uint8), connectivity=4)
                reach = labels == labels[s]
                if reach.sum() >= 0.2 * ok.sum():   # the car in a tiny pocket = a bad pose: don't follow it
                    ok = reach
        k = int(math.ceil(max_move / pl.res))
        moved_current = False
        for i in range(self.wp_index, len(self.route)):
            w = self.route[i]
            if i == self.wp_index and (self.aligning is not None or (
                    self.pose is not None and math.dist(self.arena_pose()[:2], w) <= self.wp_radius)):
                # reached (turning to its heading / dwelling): moving it now made it a new goal (10 Dec run 6:
                # C1 moved 0.10 m mid-turn -> 'No path to waypoint 5' from 0.1 m away)
                continue
            c = pl.to_cell(self.arena.arena_to_odom(*w))
            if pl.inside(c) and ok[c]:
                continue
            r0, c0 = max(0, c[0] - k), max(0, c[1] - k)
            rr, cc = np.nonzero(ok[r0:max(r0, c[0] + k + 1), c0:max(c0, c[1] + k + 1)])
            if not len(rr):
                self.get_logger().warn(f'Waypoint {i} {w} is blocked on the A* map and nothing free is within '
                                       f'{max_move:.1f} m - left as it is', throttle_duration_sec=10.0)
                continue
            d2 = (rr + r0 - c[0]) ** 2 + (cc + c0 - c[1]) ** 2
            j = int(np.argmin(d2))
            if d2[j] > k * k:
                continue
            nx, ny = pl.to_world((int(rr[j] + r0), int(cc[j] + c0)))
            ax, ay, _ = self.arena.odom_to_arena(nx, ny)
            new = (round(float(ax), 2), round(float(ay), 2))
            heads = getattr(self, 'wp_headings', {})
            if w in heads:
                heads[new] = heads.pop(w)
            self.route[i] = new
            moved_current |= i == self.wp_index
            self.get_logger().info(f'Waypoint {i} ({w[0]:+.2f}, {w[1]:+.2f}) is blocked or cut off on the A* map '
                                   f'(walls / standees): moved {math.dist(w, new):.2f} m to ({new[0]:+.2f}, '
                                   f'{new[1]:+.2f})' + (' - heading kept' if new in heads else ''))
        if moved_current:
            self.plan = None
            if hasattr(self, 'plan_busy'):
                self.replan()

    def planning_now(self) -> bool:
        return self.cov_thread is not None and self.cov_thread.is_alive()

    def plan_coverage_in_background(self):
        """WAIT: the coverage plan takes ~4 s on the Jetson (3.8 s on 8 Dec, a 4.4 s control stall). Plan in a thread
        so the control loop (EKF, landmarks, AMCL start, look-around) keeps running; the run doesn't start until it
        is done (control_step waits while planning_now())."""
        if self.planning_now():
            return

        def work():
            try:
                self.plan_coverage_route()
            except Exception as e:  # noqa: BLE001 - keep the lane route rather than re-planning every tick
                self.get_logger().error(f'coverage planning failed: {e!r}: keeping the current route')
                self.coverage_planned = True
        self.cov_thread = threading.Thread(target=work, daemon=True, name='coverage')
        self.cov_thread.start()

    def extra_search_async(self, t: float):
        """Route done: try_extra_search() (a ~4 s plan) in a thread. None while it runs (the car holds still), then
        its answer once."""
        if self.extra_job is None:
            res = {}

            def work():
                try:
                    res['ok'] = self.try_extra_search(t)
                except Exception as e:  # noqa: BLE001 - a failed plan means exiting, as with no plan
                    self.get_logger().error(f'extra search failed: {e!r}')
                    res['ok'] = False
            th = threading.Thread(target=work, daemon=True, name='extra_search')
            self.extra_job = (th, res)
            th.start()
            return None
        th, res = self.extra_job
        if th.is_alive():
            return None
        self.extra_job = None
        return res.get('ok', False)

    def start_pose_arena(self):
        """(x, y, yaw) of the car at the start, arena frame (start_yaw unset = facing the court centre)."""
        sx, sy = self.start_xy
        yaw = self.start_yaw if self.start_yaw is not None else math.atan2(-sy, -sx)
        return sx, sy, yaw

    def send_initial_pose(self) -> bool:
        """Tell AMCL the car is at its start pose (map frame = arena frame). True once AMCL's pose agrees."""
        sx, sy, syaw = self.start_pose_arena()
        if self.pose is not None and math.dist(self.pose[:2], (sx, sy)) < 0.5 \
                and abs(wrap_angle(self.pose[2] - syaw)) < math.radians(20):
            self.initial_pose_done = True
            self.get_logger().info(f'AMCL has the start pose: ({self.pose[0]:.2f}, {self.pose[1]:.2f}, '
                                   f'{math.degrees(self.pose[2]):.0f} deg)')
            return True
        now = time.monotonic()
        if now - self.last_initial_pose >= 1.0:
            self.last_initial_pose = now
            m = PoseWithCovarianceStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.header.frame_id = self.odom_frame
            m.pose.pose.position.x, m.pose.pose.position.y = float(sx), float(sy)
            m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(syaw / 2), math.cos(syaw / 2)
            cov = [0.0] * 36
            cov[0] = cov[7] = 0.15 ** 2             # m: the car stands roughly at the zone centre
            cov[35] = math.radians(10) ** 2         # rad
            m.pose.covariance = cov
            self.initial_pose_pub.publish(m)
            self.get_logger().info(f'Initial pose -> AMCL: {self.start_zone} zone ({sx:.2f}, {sy:.2f}, '
                                   f'{math.degrees(syaw):.0f} deg); waiting for AMCL (needs /sar/scan and '
                                   f'the ZED odom TF)', throttle_duration_sec=5.0)
        return False

    def anchor_arena(self):
        """Fix the arena frame on the car's current pose: it stands in the start zone facing start_yaw."""
        if self.anchor_to_start_pose:
            self.arena = ArenaFrame.from_start_zone(self.start_xy, self.start_yaw, tuple(self.pose))
        self.anchor_pose = tuple(self.pose)
        self.arena_anchored = True
        self.get_logger().info(
            f'Arena frame anchored: {self.start_zone} zone, car at {self.start_xy} = {self.odom_frame} pose '
            f'({self.pose[0]:.2f}, {self.pose[1]:.2f}, {math.degrees(self.pose[2]):.0f} deg), arena heading '
            f'{math.degrees(self.arena.syaw):.0f} deg'
            + (f', glass wall {self.glass_wall}' if self.glass_wall else ''))
        if self.planner is not None:
            self.prepare_planner(self.planner)     # a pre-built map may have arrived before the anchor
            self.build_zone_distances()

    def off_glass(self, route):
        """Search waypoints kept glass_route_margin from the glass wall (exit routes are not changed)."""
        return keep_route_off_wall(route, self.glass_wall, self.glass_route_margin, self.court_w, self.court_l)

    def prepare_planner(self, pl: GridPlanner) -> GridPlanner:
        """Block cells outside the court (once the arena frame is known) and around remembered hit points."""
        if self.clip_map_to_court and self.arena_anchored:
            xs = pl.origin[0] + (np.arange(pl.w) + 0.5) * pl.res
            ys = pl.origin[1] + (np.arange(pl.h) + 0.5) * pl.res
            X, Y = np.meshgrid(xs, ys)                   # row = y, col = x, like the planner grid
            ax, ay, _ = self.arena.odom_to_arena(X, Y)
            pl.blocked |= ~in_court(ax, ay, self.court_w, self.court_l)
        k = max(1, int(math.ceil((self.hit_radius + self.inflation_radius) / pl.res)))
        for hx, hy in self.hit_points:
            r, c = pl.to_cell((hx, hy))
            pl.blocked[max(0, r - k):max(0, r + k + 1), max(0, c - k):max(0, c + k + 1)] = True
        self.planner_standees = self.standee_points()
        if self.planner_standees:
            rad = self.standee_block_radius + self.inflation_radius
            k = int(math.ceil(rad / pl.res))
            dr, dc = np.mgrid[-k:k + 1, -k:k + 1]
            disc = np.hypot(dr, dc) * pl.res <= rad
            for sx, sy in self.planner_standees:
                r, c = pl.to_cell((sx, sy))
                r0, c0 = r - k, c - k
                rr, cc = np.nonzero(disc)
                rr, cc = rr + r0, cc + c0
                ok = (rr >= 0) & (rr < pl.blocked.shape[0]) & (cc >= 0) & (cc < pl.blocked.shape[1])
                pl.blocked[rr[ok], cc[ok]] = True
        return pl

    def standee_points(self) -> tuple:
        """Confirmed poster targets (map frame, rounded to 0.1 m) that A* keeps away from."""
        if self.standee_block_radius <= 0:
            return ()
        with self.registry_lock:
            raw = [(float(t.map_x), float(t.map_y)) for t in self.registry.targets
                   if t.n_obs >= self.registry.min_obs and t.map_x is not None]
        return standee_discs(raw, self.standee_merge_dist, self.map_clearance, self.standee_wall_skip)

    def refresh_planner_standees(self):
        """Rebuild the planner when the recognised standees changed (called with the 2 s report)."""
        if self.last_map is None or self.planner is None or self.live_map:
            return
        if self.standee_points() != self.planner_standees:
            self.on_map(self.last_map)
            self.get_logger().info(f'A* map: {len(self.planner_standees)} standees blocked '
                                   + ' '.join(f'({x:+.1f}, {y:+.1f})' for x, y in self.planner_standees))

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

    def coverage_planner(self) -> GridPlanner:
        """The map to plan coverage on: the pre-built map, or (live) the empty court + what's mapped so far."""
        if not self.live_map:
            return self.planner
        grid, w, h, origin = court_occupancy(self.arena, self.court_w, self.court_l, 0.05)
        m = self.last_map
        if m is not None and m.info.width and m.info.height:
            i = m.info
            overlay_occupied(grid, origin, 0.05, m.data, i.width, i.height, i.resolution,
                             (i.origin.position.x, i.origin.position.y))
        return self.prepare_planner(GridPlanner(grid.ravel().tolist(), w, h, 0.05, origin, self.inflation_radius,
                                                self.plan_resolution, unknown_cost=self.unknown_cost))

    def maybe_replan_live_coverage(self):
        """Live map: at a waypoint, re-plan the rest of the search from here (gap filling only, counting what the
        camera has already seen) on the court + the obstacles mapped so far."""
        now = time.monotonic()
        if (not self.live_map or self.route_mode != 'coverage' or self.state != 'SEARCH'
                or self.live_coverage_replan <= 0 or now - self.last_coverage_plan < self.live_coverage_replan):
            return
        budget = self.cov_params['search_budget_s'] - self.elapsed()
        seen = list(self.look_trail)
        start = keep = None
        if self.pose is not None and self.wp_index < len(self.route):
            # plan on from the waypoint the car is already turning to, and keep it: planning from here would
            # send it straight back behind itself (everything ahead is 'seen') - a 3-point turn every re-plan
            nx, ny = self.arena.arena_to_odom(*self.route[self.wp_index])
            yaw = math.atan2(ny - self.pose[1], nx - self.pose[0])
            start, keep = ((nx, ny), yaw), self.wp_index + 1
            seen.append((nx, ny, yaw))
            budget -= math.hypot(nx - self.pose[0], ny - self.pose[1]) / self.nominal_speed + self.look_pause
        if budget < 20.0:
            return
        self.plan_coverage_route(seen=seen, use_lanes=False, budget=budget, start=start, keep=keep)

    def plan_coverage_route(self, seen=(), use_lanes=True, budget=None, start=None, keep=None,
                            overrides=None, accept=None) -> bool:
        """Plan the search route on the map: lanes + gap filling that let the camera see the search area.
        Mid-run re-plans (live map) pass the poses already looked from, no lanes, the time left, where to plan
        from (((x, y), yaw), map frame) and how many waypoints of the current route to keep.
        overrides: CoverageParams fields to change for this plan. accept(plan) -> bool: last say before the
        route is used. Returns True if the route was changed."""
        if self.state != 'WAIT':
            self.send(0.0, 0.0)          # planning blocks the control loop for a moment
        t_start = time.monotonic()
        self.last_coverage_plan = t_start
        if start is not None:
            start, yaw = start
        else:
            start, yaw = (self.pose[:2], self.pose[2]) if self.pose else (self.arena.arena_to_odom(
                *self.zones[self.start_zone]), 0.0)

        def region(test):
            def inside(X, Y):
                ax, ay, _ = self.arena.odom_to_arena(X, Y)
                return test(ax, ay)
            return inside
        target_area = region(lambda ax, ay: in_target_area(ax, ay, self.court_w, self.court_l, self.zone_size,
                                                           self.target_zone_clearance, self.target_wall_margin))
        def drivable(ax, ay):
            # the walls the route keeps off go in the plan itself, so it only counts what the car will see
            ok = in_court(ax, ay, self.court_w, self.court_l, self.drive_wall_margin)
            ok &= away_from_wall(ax, ay, self.glass_wall, self.glass_route_margin, self.court_w, self.court_l)
            for wall in ('-y', '+y'):
                ok &= away_from_wall(ax, ay, wall, self.route_end_wall_margin, self.court_w, self.court_l)
            return ok
        drive_area = region(drivable)

        try:
            params = CoverageParams(speed=self.nominal_speed, pause=self.look_pause,
                                    **dict(self.cov_params, **({'search_budget_s': budget} if budget else {}),
                                           **(overrides or {})))
            plan = plan_coverage(self.coverage_planner(), start, yaw, target_area, drive_area, params,
                                 lane_angle=-self.arena.theta, seen=seen, use_lanes=use_lanes)
        except Exception as e:  # noqa: BLE001 - never lose the run to the planner: keep the current route
            self.get_logger().error(f'coverage planning failed ({e}): keeping the current route')
            self.coverage_planned = True
            return False
        self.coverage_planned = True
        if not plan.viewpoints:
            self.get_logger().warn('coverage planner found no route: keeping the current route')
            return False
        if accept is not None and not accept(plan):
            return False
        if self.state not in ('WAIT', 'SEARCH'):
            return False                 # planned in the background and the run moved on (exit): keep its route
        route = [self.arena.odom_to_arena(*w)[:2] for w in plan.waypoints()]
        route = self.off_glass([(round(float(x), 2), round(float(y), 2)) for x, y in route])
        if self.route_end_wall_margin > 0:
            for wall in ('-y', '+y'):
                route = keep_route_off_wall(route, wall, self.route_end_wall_margin, self.court_w, self.court_l)
        if self.state == 'WAIT':
            self.route = route
        else:
            self.route = self.route[:keep if keep is not None else self.wp_index] + route
        self.coverage_pts = plan.waypoints()
        self.plan = None
        self.get_logger().info(
            f'Coverage route: {len(route)} waypoints, sees {plan.covered_fraction:.0%} of {plan.area_m2:.0f} m2'
            f'{" (poster fronts, all facings)" if params.facing_bins > 1 else ""}, '
            f'{plan.length_m:.0f} m, ~{plan.est_time_s / 60:.1f} min at {self.nominal_speed} m/s '
            f'(planned in {time.monotonic() - t_start:.1f} s): {route}')
        return True

    def try_extra_search(self, t: float) -> bool:
        """The search route is done. If targets are still missing, plan a stretch over ground the camera hasn't
        seen and take it only if the points it's expected to find beat the exit-time points it costs.
        Returns True if the car keeps searching (route extended). The exit time budget still wins: time_to_leave
        cuts the stretch short."""
        if not self.extra_search or self.pose is None or self.planner is None:
            return False
        if self.route_mode != 'coverage':
            return False        # a fixed lanes / custom route was asked for: when it's done, exit as before
        with self.registry_lock:
            found = len(self.registry.distinct())
        missing = self.num_targets - found
        if missing <= 0:
            return False
        # s of search left: before the exit budget forces the exit, and before search_time_limit starts it
        budget = extra_search_budget(t, self.extra_search_chunk, self.exit_deadline, self.exit_need or 0.0,
                                     self.search_time_limit)
        if budget < 20.0:
            self.get_logger().info(f'Extra search: {missing} targets missing but only {budget:.0f} s to spare: exiting')
            return False
        v = max(self.speed_ref(), 0.05)
        exit_now_s = self.exit_distance() / v * self.exit_safety       # exit drive if it leaves now
        slow = self.nominal_speed / v                                  # plans assume nominal_speed; real is slower
        verdict = {}

        def worth_it(plan) -> bool:
            extra_s = plan.est_time_s * max(1.0, slow)
            wps = plan.waypoints()
            exit_after_s = self.exit_distance(wps[-1]) / v * self.exit_safety if wps else exit_now_s
            n = expected_new_targets(missing, plan.start_fraction, plan.covered_fraction, self.target_detect_prob)
            gain = n * self.points_per_target
            cost = extra_search_cost(t, extra_s, exit_now_s, exit_after_s, self.time_points_full_until, self.tmax,
                                     self.time_points, self.time_shift)
            ok = gain - cost >= self.extra_search_min_net
            verdict.update(ok=ok)
            self.get_logger().info(
                f'Extra search: {found}/{self.num_targets} found, seen {plan.start_fraction:.0%} -> '
                f'{plan.covered_fraction:.0%} of the area in ~{extra_s:.0f} s: +{gain:.1f} pts expected '
                f'({n:.2f} targets) vs -{cost:.1f} pts exit time -> {"searching on" if ok else "exiting"}')
            return ok

        changed = self.plan_coverage_route(seen=list(self.look_trail), use_lanes=False, budget=budget,
                                           overrides={'target_fraction': 1.0}, accept=worth_it)
        if changed:
            self.reset_goal_state()
            self.replan()
        elif 'ok' not in verdict:
            self.get_logger().info('Extra search: no unseen ground the car can reach in time: exiting')
        return changed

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
        if self.plan_busy:
            return                       # the previous plan is still running; the timer tries again
        # A* takes up to ~0.9 s on a big map on the Jetson: run it in the background so the 10 Hz control
        # loop (and the depth scan) keep going. Snapshot what it needs; drop the result if the waypoint changed.
        pl, start, wp = self.planner, tuple(self.pose[:2]), self.wp_index
        goal = self.current_goal()
        dock_leg = (self.exit_dock_dist > 0 and self.state == 'EXIT' and wp == len(self.route) - 1)
        self.plan_busy = True

        def work():
            try:
                try:
                    path = None
                    if dock_leg:
                        if segment_clear(pl, start, goal, self.exit_dock_clearance):
                            path = [start, goal]
                            self.get_logger().info('Exit dock: straight in to the zone centre')
                        else:
                            self.get_logger().warn('Exit dock: straight line to the zone centre blocked on the map '
                                                   '- using A*')
                    if path is None:
                        path = pl.plan(start, goal)
                except Exception as e:  # noqa: BLE001 - a failed plan just means driving reactively
                    self.get_logger().error(f'A* failed: {e}', throttle_duration_sec=5.0)
                    path = None
                if wp != self.wp_index or self.current_goal() != goal:
                    return                   # the waypoint or the route changed while planning: drop it
                if path is None:
                    self.get_logger().warn(f'No path to waypoint {wp} - driving reactively',
                                           throttle_duration_sec=5.0)
                self.plan = (wp, goal, path)
            finally:
                self.plan_busy = False

        threading.Thread(target=work, daemon=True).start()

    def current_goal(self):
        """The current waypoint in the map frame, or None past the end of the route."""
        if self.wp_index >= len(self.route):
            return None
        return tuple(self.arena.arena_to_odom(*self.route[self.wp_index]))

    def current_path(self, goal):
        """The A* path for this waypoint and goal, or None (not planned yet, no path, or planned for another)."""
        plan = self.plan
        if plan is None or plan[0] != self.wp_index or plan[1] != goal:
            return None
        return plan[2] or None

    def on_info(self, msg: CameraInfo):
        self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])

    def log_timing(self):
        line, warnings = self.timing.summary()
        self.get_logger().info(line)
        for w in warnings:
            self.get_logger().warn(w)

    def on_depth(self, msg: Image):
        t_start = time.monotonic()
        try:
            self.process_depth(msg)
        except Exception as e:  # noqa: BLE001 - skip the frame: the scan goes stale and the car stops safely
            self.get_logger().error(f'depth processing failed: {e!r}\n{traceback.format_exc()}',
                                    throttle_duration_sec=5.0)
        finally:
            self.timing.add('depth', time.monotonic() - t_start)

    def process_depth(self, msg: Image):
        if self.K is None:
            return
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
        self.depth = depth
        self.depth_frame = msg.header.frame_id
        fx, fy, cx, cy = self.K
        if self.floor is None and not self.calibrate_floor(depth, fx, fy, cx, cy):
            return                    # no scan yet -> WAIT holds the car still while calibrating
        self.maybe_refit_floor(depth, fx, fy, cx, cy)
        measured = self.floor_source in ('fit', 'imu', 'saved')
        min_h = self.obst_min_h if measured else self.obst_min_h_level
        ranges, angles = depth_to_scan(depth, fx, fy, cx, cy, self.cam_height, min_h, self.obst_max_h,
                                       min_points=self.depth_min_points, floor=self.floor,
                                       min_range=self.depth_min_range, min_height_slope=self.obst_min_h_slope)
        extra = {}                    # depth-free checks: plain walls (floor end) and glass (floor colour)
        far_colour = None             # floor-colour edges out to scan_colour_max_range, for the AMCL scan only
        if self.floor_end is not None and measured:
            # needs a measured plane: with the level guess on a tilted camera (4 Dec: ~6 deg up) the floor
            # 'ends' ~0.7 m ahead, because farther floor is more than floor_end_tol off the guessed plane
            extra['floor end'] = self.floor_end.ranges(depth, fx, fy, cx, cy, self.floor)
        if self.floor_colour:
            far = max(self.floor_colour_max_range, self.scan_colour_max_range) if self.scan_pub \
                else self.floor_colour_max_range
            cr = self.colour_ranges(msg, depth.shape, fx, fy, cx, cy, far)
            if cr is not None:
                far_colour = cr
                extra['floor colour'] = np.where(cr <= self.floor_colour_max_range, cr, np.inf).astype(np.float32)
        for name, r in extra.items():
            # untested on the car: log when one of them alone puts something close ahead (stop or phantom?)
            alone = (r < self.depth_check_log_range) & (r < ranges)
            if alone.any():
                i = int(np.argmin(np.where(alone, r, np.inf)))
                self.get_logger().info(f'{name} check: obstacle {r[i]:.2f} m at {math.degrees(angles[i]):+.0f} deg '
                                       f'that depth doesn\'t see ({int(alone.sum())} beams)',
                                       throttle_duration_sec=1.0)
            ranges = np.minimum(ranges, r)
        blind = blind_fraction(depth, self.depth_min_range) >= self.depth_blind_max
        if self.scan_pub is not None and not blind:
            self.publish_laser_scan(ranges if far_colour is None else np.minimum(ranges, far_colour),
                                    angles, msg.header)
        if blind:
            self.get_logger().warn('Depth view blocked (too close to measure) - treating as obstacle',
                                   throttle_duration_sec=2.0)
            ranges = np.zeros_like(ranges)  # every beam blocked -> avoidance stops ('blocked')
        if self.scans and self.scans[-1].shape != ranges.shape:
            self.scans.clear()
        self.scans.append(ranges)
        # Median over the last few frames: an obstacle must persist to count, a hole must persist to vanish
        filtered = np.median(np.stack(self.scans), axis=0) if len(self.scans) > 1 else ranges
        self.scan = (filtered, angles, time.monotonic())

    def publish_laser_scan(self, ranges, angles, header):
        r, a_min, inc = uniform_scan(ranges, angles)
        r = np.where(np.isfinite(r) & (r <= self.scan_range_max), r, np.inf)
        m = LaserScan()
        m.header.stamp = header.stamp
        m.header.frame_id = self.scan_frame or header.frame_id.replace('_optical_frame', '_frame')
        m.angle_min = a_min
        m.angle_max = a_min + inc * (len(r) - 1)
        m.angle_increment = inc
        m.range_min = float(self.depth_min_range)
        m.range_max = float(self.scan_range_max)
        m.ranges = [float(v) for v in r]
        self.scan_pub.publish(m)

    def colour_ranges(self, depth_msg, depth_shape, fx, fy, cx, cy, max_range=None):
        """Floor-colour edge per scan beam (glass, plain walls), or None if no usable RGB frame."""
        rgb = self.latest_rgb
        if rgb is None:
            return None
        t = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if abs(t(rgb) - t(depth_msg)) > self.floor_colour_max_age:
            return None
        try:
            mask = floor_mask(self.bridge.imgmsg_to_cv2(rgb, desired_encoding='bgr8'),
                                 self.floor_colour_sat_min, self.floor_colour_val_min)
        except Exception as e:  # noqa: BLE001 - a bad frame must not stop the depth scan
            self.get_logger().warn(f'floor colour check: {e}', throttle_duration_sec=5.0)
            return None
        if not nose_on_floor(mask):
            self.get_logger().warn('Floor colour check: the floor in front does not look like the court floor - '
                                   'check skipped (off the court? lighting?)', throttle_duration_sec=10.0)
            return None
        return colour_floor_ranges(mask, mask.shape[0] / depth_shape[0], scan_columns(depth_shape[1]),
                                   fx, fy, cx, cy, self.floor,
                                   self.floor_colour_max_range if max_range is None else max_range,
                                   min_rows=self.floor_colour_min_rows)

    def calibrate_floor(self, depth, fx, fy, cx, cy) -> bool:
        """Fit the floor plane on the first depth frames (car standing still). True once self.floor is set."""
        if not self.floor_calib:
            self.floor, self.floor_source = FloorPlane.level(self.cam_height), 'level'
            return True
        cal = self.floor_cal
        now = time.monotonic()
        if not cal.add(depth, fx, fy, cx, cy, now):
            self.get_logger().info('Calibrating floor plane - keep the car still with open floor in front...',
                                   throttle_duration_sec=2.0)
            return False
        if (self.floor_imu and len(self.imu_acc) < 20 and cal._t0 is not None
                and now - cal._t0 < cal.timeout + self.floor_imu_wait):
            # 10 Dec: the depth fit fails on this court in ~90 % of starts (and is wrong when it 'works': 0.031-0.24 m);
            # the IMU is the real calibration, but it had < 20 samples at the timeout in 8 runs, so the saved file (or
            # a bad fit) was used silently - tour_r14blue_160539 loaded 'camera 0.031 m up' and was stuck at the start
            cal.plane, cal.fell_back, cal.source = None, False, ''
            self.get_logger().info(f'Floor: waiting for the IMU ({len(self.imu_acc)} samples so far) before using the '
                                   f'{"depth fit" if cal.fits else "saved / level plane"}', throttle_duration_sec=2.0)
            return False
        self.floor, self.floor_source = cal.plane, cal.source
        imu = self.imu_floor(depth, fx, fy, cx, cy)
        if imu is not None and not (cal.source == 'fit' and planes_agree(cal.plane, imu, 2.0, 0.03)):
            # the IMU measures the tilt directly; a depth fit on the shiny court can be 5 deg off (4 Dec:
            # fit 12.1 deg up / 0.116 m vs IMU 7.0 deg / 0.141 m -> phantom walls 0.4 m ahead)
            why = (f'depth fit disagrees (pitch {cal.plane.pitch_down_deg:+.1f} deg, {cal.plane.height:.3f} m)'
                   if cal.source == 'fit' else f'floor fit failed ({len(cal.fits)} good frames)')
            self.floor, self.floor_source = imu, 'imu'
            self.get_logger().info(
                f'Floor from the IMU ({why}): camera {imu.height:.3f} m up, pitch {imu.pitch_down_deg:+.1f} deg '
                f'(+ = down), roll {imu.roll_deg:+.1f} deg')
            self.save_floor_calibration('IMU gravity')
            return True
        if cal.source == 'saved':
            self.get_logger().warn(f'Floor fit failed ({len(cal.fits)} good frames in {cal.timeout:.0f} s): '
                                   f'using the saved calibration, pitch {self.floor.pitch_down_deg:+.1f} deg')
        elif cal.source == 'level':
            self.get_logger().warn(f'Floor fit failed ({len(cal.fits)} good frames in {cal.timeout:.0f} s) and no '
                                   f'saved calibration: assuming a level camera at camera_height, obstacles from '
                                   f'{self.obst_min_h_level:.2f} m up. Start once on open floor to save one.')
        else:
            self.get_logger().info(
                f'Floor calibrated from {len(cal.fits)} frames: camera {self.floor.height:.3f} m up, '
                f'pitch {self.floor.pitch_down_deg:+.1f} deg (+ = down), roll {self.floor.roll_deg:+.1f} deg '
                f'(camera_height in mission.yaml is {self.cam_height:.3f})')
            self.save_floor_calibration('start-up fit')
        return True

    @locked
    def on_imu(self, msg: Imu):
        a = msg.linear_acceleration
        self.imu_acc.append((a.x, a.y, a.z))
        self.imu_frame = msg.header.frame_id
        if self.fusion is not None:
            g = msg.angular_velocity
            try:
                self.fusion.on_imu(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, (g.x, g.y, g.z),
                                   (a.x, a.y, a.z))
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f'pose EKF (IMU) failed: {e!r}', throttle_duration_sec=5.0)
        if self.impact_detect and self.impact_min_jolt > 0:
            self.jolt.add(time.monotonic(), a.x, a.y, a.z)
        elif self.fusion is not None:
            pass                                       # the EKF needs the gyro all run
        elif self.floor is not None and self.floor_source != 'level' and len(self.imu_acc) == self.imu_acc.maxlen:
            self.destroy_subscription(self.imu_sub)    # only needed at the start (calibration)

    def imu_floor(self, depth, fx, fy, cx, cy):
        """Floor plane from gravity (the car stands still during calibration), or None. 4 Dec: the shiny court
        gives too little depth for the RANSAC fit; the ZED's IMU measured the camera 6.4 deg UP, 1 deg roll."""
        if not self.floor_imu or len(self.imu_acc) < 20 or not self.imu_frame or not self.depth_frame:
            return None
        acc = np.array(self.imu_acc)
        g = acc.mean(axis=0)
        if not 8.8 < np.linalg.norm(g) < 10.8 or acc.std(axis=0).max() > 0.3:     # not still / not gravity
            self.get_logger().warn(f'IMU floor: car not still or odd readings (|a| {np.linalg.norm(g):.2f}, '
                                   f'std {acc.std(axis=0).max():.2f})')
            return None
        try:
            tf = self.tf_buffer.lookup_transform(self.depth_frame, self.imu_frame, Time(), Duration(seconds=0.5))
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'IMU floor: no TF {self.imu_frame} -> {self.depth_frame}: {e}')
            return None
        up = quat_to_matrix(tf.transform.rotation) @ g     # accelerometer at rest reads +g pointing UP
        return floor_from_gravity(up, self.cam_height, depth, fx, fy, cx, cy, max_tilt_deg=self.floor_max_tilt)

    def save_floor_calibration(self, note):
        try:
            save_floor(self.floor_calib_file, self.floor, f'{note}, {time.strftime("%Y-%m-%d %H:%M:%S")}')
        except OSError as e:
            self.get_logger().warn(f'Could not save the floor calibration: {e}')

    def maybe_refit_floor(self, depth, fx, fy, cx, cy):
        """While the car stands still, re-fit the floor: refines a fitted plane, replaces a saved/level one.
        Off with floor_calibration: false (level camera on purpose)."""
        if not (self.floor_refit and self.floor_calib) or self.state == 'WAIT':
            return
        if self.speed_est > self.still_speed:
            self.refit_moving = True
            return
        if self.refit_moving:         # a new stop
            self.refit_moving, self.refit_stop = False, self.refit_stop + 1
        now = time.monotonic()
        if now - self.last_refit < self.floor_refit_period:
            return
        self.last_refit = now
        if self.floor_source in ('fit', 'imu'):    # already near: least squares on its inliers (~1 ms)
            fit = refine_floor_plane(depth, fx, fy, cx, cy, self.floor)
        else:                             # saved / level may be well off: full RANSAC, fresh samples each time
            fit = fit_floor_plane(depth, fx, fy, cx, cy, self.cam_height, self.floor_max_tilt,
                                  self.floor_height_tol, rng=self.refit_rng)
        new = self.floor_refitter.update(self.floor, 'fit' if self.floor_source == 'imu' else self.floor_source,
                                         fit, self.refit_stop)
        if new is None:
            return
        if self.floor_source not in ('fit', 'imu'):
            self.get_logger().info(f'Floor re-fitted while stopped (was {self.floor_source}): camera '
                                   f'{new.height:.3f} m up, pitch {new.pitch_down_deg:+.1f} deg, '
                                   f'roll {new.roll_deg:+.1f} deg')
            self.floor, self.floor_source = new, 'fit'
            self.save_floor_calibration('re-fit while stopped')
        else:
            self.floor = new

    def on_rgb(self, msg: Image):
        self.latest_rgb = msg         # the perception thread picks up the newest frame

    def perception_loop(self):
        """Background thread: recognise posters and look for the exit star on the newest frame."""
        last = None
        prof = ThreadProfile('perception')
        while rclpy.ok():
            if prof.active and prof.poll():
                self.get_logger().info('perception thread profile saved')
            t_start = time.monotonic()
            msg = self.latest_rgb
            if msg is not None and msg is not last and (self.state in ('SEARCH', 'EXIT', 'EXIT_PENDING') or
                                                        (self.state == 'WAIT' and self.perception_in_wait)):
                last = msg
                try:
                    self.process_frame(msg)
                except Exception as e:  # noqa: BLE001 - never let perception kill the thread
                    self.get_logger().error(f'perception error: {e}', throttle_duration_sec=5.0)
                self.timing.add('posters', time.monotonic() - t_start)
            time.sleep(max(0.02, self.perception_period - (time.monotonic() - t_start)))

    def load_detector(self, own_process: bool):
        try:
            if own_process:
                self.start_det_worker()
            if self.det_worker is None:
                self.detector = make_detector(self.det_kind, **self.det_kw)
            self.get_logger().info('Poster detector: ' + (f'{self.det_worker.description} [own process]'
                                                          if self.det_worker else self.detector.describe()))
            self.det_ready.set()
        except Exception as e:  # noqa: BLE001 - no detector at all: say so loudly; the run can't find posters
            if self.det_kind == 'matcher':
                self.get_logger().error(f'poster detector failed to load: {e!r} - the run will not start')
                return
            # 9 Dec: YOLO is the default; a missing / broken model must not stop the run: the matcher still finds
            # posters, at short range (~1 m)
            self.get_logger().error(f'poster detector {self.det_kind} failed to load: {e!r} - FALLING BACK to the '
                                    f'feature matcher (posters only up to ~1 m)')
            self.det_kind, self.det_worker = 'matcher', None
            try:
                self.detector = make_detector('matcher', **self.det_kw)
                self.get_logger().info('Poster detector: ' + self.detector.describe())
                self.det_ready.set()
            except Exception as e2:  # noqa: BLE001
                self.get_logger().error(f'the matcher failed to load too: {e2!r} - the run will not start')

    def start_det_worker(self):
        try:
            self.det_worker = PerceptionWorker(self.det_kind, self.det_kw)
        except Exception as e:  # noqa: BLE001 - any failure: detect in this process instead
            self.det_worker = None
            self.det_worker_fails += 1
            self.get_logger().error(f'poster detector process failed to start: {e}')

    def find_posters(self, bgr):
        """-> (matches, {index: star on that SAFE poster}, stars in the whole frame): in the detector process, or here
        if there is none. A dead or stuck process is replaced (3 failures: detect here from then on)."""
        if not self.det_ready.is_set():
            return [], {}, []                  # still loading
        want_full = self.exit_color is None
        w = self.det_worker
        if w is not None:
            try:
                return w.analyse(bgr, want_full)
            except Exception as e:  # noqa: BLE001 - died, hung or failed on this frame
                self.det_worker = None
                w.close()
                self.det_worker_fails += 1
                self.get_logger().error(f'poster detector process failed ({e}), {self.det_worker_fails} so far: '
                                        + ('restarting it' if self.det_worker_fails < 3 else 'detecting in-process'))
                if self.det_worker_fails < 3:
                    self.start_det_worker()
                if self.det_worker is None:
                    self.detector = make_detector(self.det_kind, **self.det_kw)
                return [], {}, []
        if not hasattr(self, 'designs'):
            self.designs = make_designs(self.det_kind, self.det_kw)
        return find_posters(self.detector, bgr, want_full, self.designs)

    def process_frame(self, msg: Image):
        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        # 1. DETECT: posters in the frame (class + 4-corner outline), from the matcher or YOLO, + exit stars
        matches, poster_stars, frame_stars = self.find_posters(bgr)
        rows = [dict(label=m.label, score=round(float(m.score), 3), name=m.name,
                     quad=[[round(float(u), 1), round(float(v), 1)] for u, v in m.quad], dist=None, map=None,
                     note='') for m in matches]
        try:
            self._process_matches(msg, bgr.shape[1], matches, poster_stars, frame_stars, rows)
        finally:
            if rows and getattr(self, 'det_pub', None) is not None:
                self.det_pub.publish(String(data=json.dumps(dict(
                    t=msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, state=self.state, dets=rows))))

    def _process_matches(self, msg, img_w, matches, poster_stars, frame_stars, rows):

        # --- exit star (prioritise star read directly from any matched SAFE poster, then full-frame)
        if self.exit_color is None and self.exit_vote == 'majority':
            stars = [st for st in list(poster_stars.values()) + list(frame_stars)
                     if st.colour != self.start_zone]          # the start zone is never the exit
            # only while driving: standing still in WAIT, one misread view would add ~3 votes a second
            if stars and self.state in ('SEARCH', 'EXIT_PENDING'):
                self.votes.add(stars)
                self.get_logger().info(f'saw {stars[0].colour} star (votes: {self.votes.summary()})',
                                       throttle_duration_sec=1.0)
        elif self.exit_color is None:
            stars = [st for st in list(poster_stars.values()) + list(frame_stars)
                     if st.colour != self.start_zone]          # the start zone is never the exit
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
            for r in rows:
                r['note'] = 'no depth / pose yet'
            return
        gated = self.poster_yaw_gated()
        hold = gated and getattr(self, 'poster_hold_s', 0.0) > 0 and getattr(self, 'zed_pose', None) is not None
        if gated:
            gap = math.degrees(self.loc_yaw_gap[0])
            if not hold:
                self.posters_yaw_gated = getattr(self, 'posters_yaw_gated', 0) + len(matches)
                for r in rows:
                    r['note'] = f'localisation heading disagreement ({gap:.0f} deg)'
                self.get_logger().info(f'{len(matches)} poster sighting(s) skipped: AMCL and EKF headings {gap:.0f} '
                                       f'deg apart ({self.posters_yaw_gated} skipped so far)', throttle_duration_sec=2.0)
                return
        R, t = self.lookup(msg.header.frame_id, msg.header.stamp)
        if R is None:
            return
        scale = depth.shape[1] / img_w                  # depth may be published at another resolution
        fx, fy, cx, cy = K
        moving = self.speed_est > self.still_speed
        for i, (m, row) in enumerate(zip(matches, rows)):
            # 2. SIZE GATE: a tiny poster is far away, so its class (and depth) can't be trusted yet
            if m.height_px < self.min_poster_px:
                row['note'] = f'too small ({m.height_px:.0f} px)'
                continue
            # 3. DEPTH: median ZED depth over the middle of the poster (edges mix in the background)
            z = depth_at(depth, m.quad, scale)
            row['dist'] = None if z is None else round(float(z), 2)
            if z is None:
                row['note'] = 'no depth'
                self.get_logger().info(f'poster {m.name} seen but no depth', throttle_duration_sec=2.0)
                continue
            # 4. PIXEL -> CAMERA 3D -> ODOM/MAP frame (TF from the camera frame at this image)
            u, v = m.center
            p_cam = pixel_to_camera(u * scale, v * scale, z, fx, fy, cx, cy)
            pos = R @ p_cam + t
            row['map'] = [round(float(pos[0]), 3), round(float(pos[1]), 3)]
            # the same sighting placed with the EKF pose (logged for comparison; used with poster_pose: ekf)
            ekf_place = self.ekf_placement()
            if ekf_place is not None:
                c, s = math.cos(ekf_place[2]), math.sin(ekf_place[2])
                pos_e = (ekf_place[0] + c * pos[0] - s * pos[1], ekf_place[1] + s * pos[0] + c * pos[1])
                row['map_ekf'] = [round(float(pos_e[0]), 3), round(float(pos_e[1]), 3)]
            # 5. RANGE GATE: depth error grows with distance squared
            if math.hypot(pos[0] - pose[0], pos[1] - pose[1]) > self.max_target_range:
                row['note'] = 'too far'
                continue
            # 6. MERGE into the registry (median position, confidence-weighted class votes);
            #    sightings made while moving count less (motion blur, image/pose timing)
            conf = m.score * (self.moving_conf_scale if moving else 1.0)  # motion blur: trust less
            seen = (float(pose[0]), float(pose[1]))
            if getattr(self, 'poster_pose', 'amcl') == 'ekf' and ekf_place is not None:
                pos = np.array([pos_e[0], pos_e[1], float(pos[2])])
                c, s = math.cos(ekf_place[2]), math.sin(ekf_place[2])
                seen = (ekf_place[0] + c * seen[0] - s * seen[1], ekf_place[1] + s * seen[0] + c * seen[1])
            ps = poster_stars.get(i)
            poster_name = f'{m.name} ({ps.colour.upper()} Star)' if ps else m.name
            if hold:
                n = self.hold_poster(m.label, conf, pos, (seen[0], seen[1], self.poster_place_pose()[2]), poster_name)
                row['note'] = f'held: localisation heading disagreement ({gap:.0f} deg)'
                self.get_logger().info(f'poster "{poster_name}" -> {m.label} held until AMCL and EKF headings agree '
                                       f'({gap:.0f} deg apart; {n} held)', throttle_duration_sec=2.0)
                continue
            ax, ay, _ = self.arena.odom_to_arena(pos[0], pos[1])
            with self.registry_lock:
                tg = self.registry.add(m.label, conf, ax, ay, self.elapsed(), poster=poster_name,
                                       map_x=float(pos[0]), map_y=float(pos[1]),
                                       seen_from=self.arena.odom_to_arena(seen[0], seen[1])[:2],
                                       map_seen_from=seen)
            row['note'], row['target'] = 'added', tg.id
            self.get_logger().info(
                f'poster "{poster_name}" -> {m.label} (dist={z:.2f} m, map=({pos[0]:.2f}, {pos[1]:.2f}), '
                f'arena=({ax:.2f}, {ay:.2f}), score={m.score:.2f}, {m.inliers} inl) '
                f'[target {tg.id}, {tg.n_obs} obs]',
                throttle_duration_sec=1.0,
            )

    def lookup(self, frame: str, stamp=None):
        """Rotation + translation from `frame` into the odom frame.

        With `stamp` (the image's capture time) the camera pose is taken at that moment, so a poster seen
        while turning isn't placed using where the car is now (perception runs ~0.1-0.4 s behind).
        Falls back to the latest transform if TF has nothing at that time.
        """
        if not frame or frame == self.odom_frame:
            return np.eye(3), np.zeros(3)
        tf, err = None, None
        for when in ([Time.from_msg(stamp)] if stamp is not None else []) + [Time()]:
            try:
                tf = self.tf_buffer.lookup_transform(self.odom_frame, frame, when, Duration(seconds=0.1))
                break
            except Exception as e:  # noqa: BLE001 - any TF failure: try the next option
                err = e
        if tf is None:
            self.get_logger().warn(f'TF {frame}->{self.odom_frame} unavailable: {err}', throttle_duration_sec=5.0)
            return None, None
        tr = tf.transform.translation
        R, t = quat_to_matrix(tf.transform.rotation), np.array([tr.x, tr.y, tr.z])
        C = self.pose_corr
        if C is not None and self.pose_ekf == 'drive':
            R, t = apply_correction(C, R, t)       # same correction as the car's pose: targets stay consistent
        return R, t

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

    def control_thread_loop(self):
        """control_thread: control_loop every 0.1 s on its own clock (a late tick doesn't make the next one late)."""
        period, nxt = 0.1, time.monotonic()
        prof = ThreadProfile('control')
        while rclpy.ok() and not self.stopping:
            self.control_loop()
            if prof.active and prof.poll():
                self.get_logger().info('control thread profile saved')
            nxt += period
            d = nxt - time.monotonic()
            if d > 0:
                time.sleep(d)
            else:
                nxt = time.monotonic()               # fell behind: don't try to catch up with a burst

    def control_loop(self):
        if self.stopping:
            return
        self.timing.tick()
        try:
            with self.cb_lock:
                self.control_step()
        except Exception as e:  # noqa: BLE001 - on Foxy an exception would end the run: stop for this tick only
            self.get_logger().error(f'control loop failed: {e!r}\n{traceback.format_exc()}',
                                    throttle_duration_sec=5.0)
            self.send(0.0, 0.0)

    @locked
    def on_landmark_fix(self, msg: String):
        """A fix from zone_fix (mode 'fuse'): into the EKF (landmark_fusion)."""
        if self.lm is None or not self.fusion.ekf.initialised:
            return
        try:
            fix, note = fix_from_json(msg.data)
            kept = [p for p in fix.poses if not self.pose_in_obstacle(p)]
            if not kept:
                self.get_logger().info(f'LANDMARK {fix.kind}{" " + note if note else ""}: every candidate is inside a '
                                       f'wall or box on the map: not used', throttle_duration_sec=2.0)
                return
            if len(kept) < len(fix.poses):
                fix = dataclasses.replace(fix, poses=kept)
            if (getattr(self, 'cone_heading', False) is True and fix.kind == 'cone' and len(fix.poses) == 1
                    and note in self.cone_map):
                fix = self.cone_heading_fix(fix, note)
            before = self.lm.pose()
            res = self.lm.fix(fix, self.fusion.ekf.t)
            after = self.lm.pose()
            sp, _ = self.lm.ekf.std()
            self.lm_result(what='fix', t=self.fusion.ekf.t, t_img=fix.t, kind=fix.kind, note=note, poses=fix.poses,
                           res=res, before=before, after=after, std=sp, state=self.lm.state())
            self.get_logger().info(
                f'LANDMARK {fix.kind}{" " + note if note else ""} ({len(fix.poses)} candidate'
                f'{"s" if len(fix.poses) > 1 else ""}, {self.fusion.ekf.t - fix.t:.1f} s old): {res}; EKF '
                f'({after[0]:+.2f}, {after[1]:+.2f}) yaw {math.degrees(after[2]):+.0f}, moved '
                f'{math.dist(before[:2], after[:2]):.2f} m, sd {sp:.2f} [{self.lm.state()}]')
            self.log_lm()
        except Exception as e:  # noqa: BLE001 - never end the run
            self.get_logger().error(f'landmark fix failed: {e!r}', throttle_duration_sec=5.0)

    @locked
    def on_skyline_obs(self, msg: String):
        """A skyline observation from zone_fix: does the camera match the map at the EKF pose (lost check)?"""
        if self.lm is None or self.hm is None or not self.fusion.ekf.initialised:
            return
        try:
            t_img, obs, K, floor = obs_from_json(msg.data)
            if obs.n_valid < 30:
                return
            scorer = scorer_for(self.hm_live or self.hm, obs, K, floor, self.lm.hist, t_img)
            if scorer is None:
                return
            res = self.lm.skyline_mismatch(scorer, self.fusion.ekf.t)
            self.lm_result(what='skyline_check', t=self.fusion.ekf.t, t_img=t_img, res=res, cols=int(obs.n_valid),
                           frac=self.lm.__dict__.pop('last_sky_frac', None),
                           state=self.lm.state())
            if res != 'ok' or self.lm.lost:
                self.get_logger().info(f'SKYLINE check: {res} [{self.lm.state()}, {len(self.lm.hyps)} hypotheses]')
            self.log_lm()
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'skyline check failed: {e!r}', throttle_duration_sec=5.0)

    def cone_heading_fix(self, fix, name):
        """A one-cone fix: the cone's bearing corrects the EKF heading first, then the position candidate is rebuilt
        with the corrected heading (zone_fix built it with its prior heading, which may be AMCL's wrong one)."""
        lm = self.lm
        cx, cy = self.cone_map[name]
        px, py, pyaw = fix.poses[0]
        c, s = math.cos(pyaw), math.sin(pyaw)
        dx, dy = cx - px, cy - py
        fwd, left = c * dx + s * dy, -s * dx + c * dy        # the sighting (exact: the pose is cone - R(yaw) (fwd, left))
        before = lm.ekf.pose[2]
        res, dyaw = lm.cone_heading(fix.t, (cx, cy), fwd, left, self.cone_bearing_std, self.cone_heading_max_gap)
        self.lm_result(what='cone_heading', t=self.fusion.ekf.t, t_img=fix.t, cone=name, res=res,
                       range=math.hypot(fwd, left), dyaw=dyaw, yaw_before=before, yaw_sd=lm.ekf.std()[1])
        self.get_logger().info(f'LANDMARK {name} heading: {res}' + (f', heading {math.degrees(dyaw):+.1f} deg'
                                                                     if res == 'accepted' else ''),
                               throttle_duration_sec=1.0)
        then = lm.hist.at(fix.t)
        if res != 'accepted' or then is None:
            return fix
        yaw = wrap_angle(then[2] + dyaw)
        c, s = math.cos(yaw), math.sin(yaw)
        return dataclasses.replace(fix, poses=[(cx - (c * fwd - s * left), cy - (s * fwd + c * left), yaw)])

    def lm_result(self, **d):
        pub = getattr(self, 'lm_result_pub', None)
        if pub is not None:
            def r(v):
                return [r(x) for x in v] if isinstance(v, (list, tuple)) else (round(float(v), 4)
                                                                           if isinstance(v, (float, np.floating)) else v)
            pub.publish(String(data=json.dumps({k: r(v) for k, v in d.items()})))

    def log_lm(self):
        for line in self.lm.log[self.lm_logged:]:
            self.get_logger().warn(f'LOCALISATION {line}')
            self.lm_result(what='event', t=self.fusion.ekf.t, text=line, state=self.lm.state())
        self.lm_logged = len(self.lm.log)

    def landmark_tick(self, corr, amcl_pose):
        """Every control tick with landmarks on: AMCL's pose as a fix (when map -> odom changes), the AMCL reset,
        and the fused state for zone_fix / rviz."""
        f, lm = self.fusion, self.lm
        if corr is not None and amcl_pose is not None:
            last, f.last_corr = f.last_corr, tuple(corr)
            inside = self.pose_in_obstacle(amcl_pose)
            changed = last is None or math.dist(last[:2], corr[:2]) > 1e-3 or abs(wrap_angle(last[2] - corr[2])) > 1e-3
            if changed and inside:
                # 9 Dec: the car can't be in a box; AMCL scores poses only by where the scan lands, so it can drift
                # into one (and in pose_ekf: shadow the car drives on it). Not a fix; AMCL is reset out of it below.
                self.get_logger().warn(f'LOCALISATION AMCL ({amcl_pose[0]:+.2f}, {amcl_pose[1]:+.2f}) is inside a '
                                       f'wall or box on the map: not used as a fix', throttle_duration_sec=2.0)
                self.lm_result(what='fix', t=f.ekf.t, t_img=f.ekf.t, kind='amcl', note='inside an obstacle',
                               poses=[amcl_pose], res='inside obstacle', before=lm.pose(), after=lm.pose(),
                               std=lm.ekf.std()[0], state=lm.state())
            elif changed:
                before = lm.pose()
                res = lm.fix(Fix(f.ekf.t, 'amcl', [tuple(amcl_pose)]), f.ekf.t)
                p = lm.pose()
                self.lm_result(what='fix', t=f.ekf.t, t_img=f.ekf.t, kind='amcl', note='', poses=[amcl_pose], res=res,
                               before=before, after=p, std=lm.ekf.std()[0], state=lm.state())
                self.get_logger().info(f'LANDMARK amcl ({amcl_pose[0]:+.2f}, {amcl_pose[1]:+.2f}) yaw '
                                       f'{math.degrees(amcl_pose[2]):+.0f}: {res}; EKF ({p[0]:+.2f}, {p[1]:+.2f}) yaw '
                                       f'{math.degrees(p[2]):+.0f}, moved {math.dist(before[:2], p[:2]):.2f} m, sd '
                                       f'{lm.ekf.std()[0]:.2f} [{lm.state()}]')
                self.log_lm()
            if not lm.lost and abs(wrap_angle(lm.ekf.pose[2] - amcl_pose[2])) < math.radians(
                    getattr(self, 'amcl_reset_agree_yaw', 10.0)):
                self.amcl_yaw_agree_t = f.ekf.t
            if inside:
                reset, why = self.out_of_obstacle(amcl_pose) if self.amcl_reset_inside else (None, '')
            elif not self.amcl_reset:
                reset, why = None, ''
            else:
                reset = amcl_reset_needed(lm, amcl_pose, max_yaw=math.radians(self.amcl_reset_max_yaw)
                                          if self.amcl_reset_max_yaw > 0 else math.inf)
                jumped = ''
                if reset is None and getattr(self, 'amcl_reset_jump_yaw', 0.0) > 0:
                    reset = amcl_heading_jump(lm, amcl_pose, getattr(self, 'amcl_yaw_agree_t', -1e9), f.ekf.t,
                                              math.radians(self.amcl_reset_jump_yaw), self.amcl_reset_jump_window)
                    if reset is not None:
                        jumped = f' (its heading jumped: within {self.amcl_reset_agree_yaw:.0f} deg ' \
                                 f'{f.ekf.t - self.amcl_yaw_agree_t:.1f} s ago)'
                why = '' if reset is None else (
                    f'{math.dist(reset[:2], amcl_pose[:2]):.2f} m and '
                    f'{abs(math.degrees(wrap_angle(reset[2] - amcl_pose[2]))):.0f} deg from the EKF, which is sure'
                    + jumped)
            now = time.monotonic()
            if reset is not None and now - self.last_amcl_reset > self.amcl_reset_interval \
                    and self.initial_pose_pub is not None:
                self.last_amcl_reset = now
                self.get_logger().warn(f'LOCALISATION AMCL ({amcl_pose[0]:+.2f}, {amcl_pose[1]:+.2f}) is {why}: '
                                       f'resetting AMCL to ({reset[0]:+.2f}, {reset[1]:+.2f}) yaw '
                                       f'{math.degrees(reset[2]):+.0f}')
                self.publish_pose(self.initial_pose_pub, reset, 0.1, math.radians(5))
                self.lm_result(what='amcl_reset', t=f.ekf.t, amcl=amcl_pose, to=reset)
        now = time.monotonic()
        if now - self.last_fstate >= 0.5:
            self.last_fstate = now
            self.fstate_pub.publish(String(data=state_to_json(lm, f.ekf.t)))
            sp, sy = lm.ekf.std()
            self.publish_pose(self.fused_pose_pub, lm.pose(), sp, sy)

    def ekf_placement(self):
        """The 2D correction (x, y, yaw) that moves a point placed with the AMCL pose (TF map -> camera) to where the
        EKF pose puts it: EKF pose x AMCL pose^-1, both current (it changes slowly except at AMCL jumps). None without
        an initialised EKF. In pose_ekf: drive the TF placement already uses the EKF (lookup): identity."""
        try:
            f = getattr(self, 'fusion', None)
            if f is None or not f.ekf.initialised or self.raw_pose is None:
                return None
            if self.pose_ekf == 'drive':
                return (0.0, 0.0, 0.0)
            e = self.lm.pose() if getattr(self, 'lm', None) is not None else f.ekf.pose
            return correction(tuple(e), tuple(self.raw_pose))
        except Exception:  # noqa: BLE001 - logging only must never lose a sighting
            return None

    def poster_place_pose(self):
        """The car's pose in the frame posters are placed in now: self.pose (TF / the EKF in drive), moved by the
        EKF placement with poster_pose: ekf. In drive mode the EKF's own pose: it is predicted in on_odom with the same
        message that sets zed_pose, so the pair is in step (self.pose is set later in the tick)."""
        f = getattr(self, 'fusion', None)
        if getattr(self, 'pose_ekf', 'shadow') == 'drive' and f is not None and f.ekf.initialised:
            lm = getattr(self, 'lm', None)
            p = tuple(lm.pose() if lm is not None else f.ekf.pose)
        else:
            p = tuple(self.pose)
        if getattr(self, 'poster_pose', 'amcl') == 'ekf':
            c = self.ekf_placement()
            if c is not None:
                return compose(c, p)
        return p

    def hold_poster(self, label, conf, pos, place_pose, poster_name) -> int:
        """Keep a sighting made while the headings disagree: the poster relative to the car (both in the same,
        maybe wrong, frame, so the frame's error cancels) and the raw ZED odometry pose at that moment."""
        rel = lf_relative(place_pose, (float(pos[0]), float(pos[1]), 0.0))
        with self.registry_lock:
            if len(self.held_posters) >= 60:
                self.held_posters.pop(0)
                self.posters_hold_expired += 1
            self.held_posters.append(dict(label=label, conf=float(conf), rel=(rel[0], rel[1]),
                                          odom=tuple(self.zed_pose), t=time.monotonic(), dist=self.dist_travelled,
                                          poster=poster_name))
            self.posters_held += 1
            return len(self.held_posters)

    def release_held_posters(self):
        """Every EKF tick: drop held sightings that are too old (time / driving: odometry drift), and once the
        headings agree again place the rest: the car's pose then = its pose now x the odometry's motion since.
        Never raises (it runs inside step_ekf)."""
        try:
            held = getattr(self, 'held_posters', None)
            if not held:
                return
            now = time.monotonic()
            with self.registry_lock:
                keep = [h for h in held if now - h['t'] <= self.poster_hold_s
                        and abs(self.dist_travelled - h['dist']) <= self.poster_hold_dist]
                dropped = len(held) - len(keep)
                lm = getattr(self, 'lm', None)
                ready = (keep and not self.poster_yaw_gated() and not (lm is not None and lm.lost)
                         and self.pose is not None and getattr(self, 'zed_pose', None) is not None)
                placed = []
                if ready:
                    a_now, o_now = self.poster_place_pose(), tuple(self.zed_pose)
                    for h in keep:
                        a_then = compose(a_now, lf_relative(o_now, h['odom']))
                        x, y, _ = compose(a_then, (h['rel'][0], h['rel'][1], 0.0))
                        ax, ay, _ = self.arena.odom_to_arena(x, y)
                        tg = self.registry.add(h['label'], h['conf'], ax, ay, self.elapsed(), poster=h['poster'],
                                               map_x=float(x), map_y=float(y),
                                               seen_from=self.arena.odom_to_arena(a_then[0], a_then[1])[:2],
                                               map_seen_from=(a_then[0], a_then[1]))
                        placed.append((h['poster'], x, y, tg.id))
                    keep = []
                self.held_posters[:] = keep
                self.posters_hold_expired += dropped
                self.posters_released += len(placed)
            if dropped:
                self.get_logger().info(f'{dropped} held poster sighting(s) dropped: the headings did not agree within '
                                       f'{self.poster_hold_s:.0f} s / {self.poster_hold_dist:.1f} m '
                                       f'({self.posters_hold_expired} dropped so far)')
            if placed:
                self.get_logger().info(f'{len(placed)} held poster sighting(s) placed now that AMCL and EKF headings '
                                       f'agree: ' + ', '.join(f'{n} ({x:.2f}, {y:.2f}) [target {i}]'
                                                              for n, x, y, i in placed))
        except Exception as e:  # noqa: BLE001 - must never break the EKF tick
            self.get_logger().error(f'held posters failed: {e!r}', throttle_duration_sec=5.0)

    def note_loc_yaw_gap(self, amcl_yaw: float, ekf_yaw: float):
        """Record how far AMCL's heading (the one posters are placed with) is from the EKF's. Never raises: it runs
        inside step_ekf, where an exception would skip the rest of the EKF tick."""
        try:
            now = time.monotonic()
            gap = abs(wrap_angle(amcl_yaw - ekf_yaw))
            self.loc_yaw_gap = (gap, now)
            gate = getattr(self, 'poster_yaw_gate', 0.0)
            if gate > 0 and gap > gate:
                self.loc_yaw_bad_until = now + getattr(self, 'poster_yaw_hold', 1.0)
        except Exception:  # noqa: BLE001
            pass

    def poster_yaw_gated(self) -> bool:
        """True while poster sightings would be placed with a heading AMCL and the EKF disagree on. Off without the
        EKF (no second heading) or when the last comparison is older than 2 s."""
        gate = getattr(self, 'poster_yaw_gate', 0.0)
        if gate <= 0 or getattr(self, 'fusion', None) is None:
            return False
        gap, t = getattr(self, 'loc_yaw_gap', (0.0, -1e9))
        now = time.monotonic()
        return now - t < 2.0 and (gap > gate or now < getattr(self, 'loc_yaw_bad_until', -1e9))

    def check_ekf_on_floor(self, now: float):
        """The car can't be inside a wall or box or off the court: an EKF pose there for ekf_offmap_time s means the
        filter is wrong (bad odometry it didn't reject), so declare the landmarks LOST (drive mode: stop, look
        around for cones / mats, relocalise) and drop that pose as a hypothesis."""
        lm = getattr(self, 'lm', None)
        if (lm is None or lm.lost or self.map_occupied is None or getattr(self, 'ekf_offmap_time', 0.0) <= 0
                or self.state not in ('SEARCH', 'EXIT', 'EXIT_PENDING')):
            self.ekf_offmap_since = None
            return
        e = lm.ekf.pose
        occ = (court_bounded(self.map_occupied, self.court_w, self.court_l) if self.map_is_arena
               else self.map_occupied)
        if not inside_obstacle(occ, e[0], e[1], self.ekf_offmap_depth):
            self.ekf_offmap_since = None
            return
        if self.ekf_offmap_since is None:
            self.ekf_offmap_since = now
        if now - self.ekf_offmap_since < self.ekf_offmap_time:
            return
        self.ekf_offmap_since = None
        why = (f'EKF pose ({e[0]:+.2f}, {e[1]:+.2f}) has been inside a wall / box or off the court for '
               f'{self.ekf_offmap_time:.1f} s')
        lm.go_lost(lm.ekf.t, why, keep_ekf=False)
        self.get_logger().warn(f'LOCALISATION LOST: {why} - ' + ('stopping to look around' if self.pose_ekf == 'drive'
                                                                 else 'landmark fusion reset'))

    def pose_in_obstacle(self, p) -> bool:
        """p (map frame) is at least 5 cm inside a wall or box of the static map: the car can't be there."""
        return self.map_occupied is not None and inside_obstacle(self.map_occupied, p[0], p[1])

    def out_of_obstacle(self, amcl_pose):
        """(pose to reset AMCL to, why) for an AMCL pose inside a wall or box: the EKF pose if the EKF is sure and on
        free floor, else the nearest free point (AMCL's heading); (None, '') if there is no free point near."""
        lm = self.lm
        e = lm.ekf.pose
        # map_is_arena: the map frame is the court-centred frame, so off the court counts as a wall (10 Dec)
        occ = (court_bounded(self.map_occupied, self.court_w, self.court_l) if self.map_is_arena
               else self.map_occupied)
        if not lm.lost and lm.ekf.std()[0] <= 0.15 and not inside_obstacle(occ, e[0], e[1]):
            return tuple(e), 'inside a wall or box on the map (the EKF is sure)'
        q = way_out(occ, amcl_pose[0], amcl_pose[1])
        if q is None:
            return None, ''
        return (q[0], q[1], amcl_pose[2]), 'inside a wall or box on the map'

    def publish_pose(self, pub, pose, pos_sd, yaw_sd):
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = float(pose[0]), float(pose[1])
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
        cov = [0.0] * 36
        cov[0] = cov[7] = float(pos_sd) ** 2
        cov[35] = float(yaw_sd) ** 2
        m.pose.covariance = cov
        pub.publish(m)

    def look_around(self, now: float):
        """Drive mode, localisation lost: stand still for fixes (lost_wait s); if still lost, creep forward on a
        full-lock arc for lost_creep_time s (only if the depth scan ahead is clear) to see something new; repeat.
        The pose is not trusted, so only the raw depth scan is used (no virtual walls)."""
        self.progress_ref = None
        self.wp_start += 0.1                  # doesn't count towards the waypoint timeout
        ph = self.lost_phase
        if ph is None or (ph[0] == 'creep' and now >= ph[1]):
            self.lost_phase = ('wait', now + self.lost_wait)
            self.get_logger().warn('LOCALISATION lost: stopping to look', throttle_duration_sec=2.0)
            return self.send(0.0, 0.0)
        if ph[0] == 'wait' and now < ph[1]:
            return self.send(0.0, 0.0)
        if ph[0] == 'wait':
            clear = False
            if self.scan is not None and now - self.scan[2] < 0.5:
                r, a = np.nan_to_num(np.asarray(self.scan[0], float), nan=np.inf), np.asarray(self.scan[1], float)
                ahead = np.abs(a) < math.radians(35)
                clear = bool(ahead.any()) and float(np.min(r[ahead])) > self.avoid.stop_dist + 0.35
            if not clear:
                self.lost_phase = ('wait', now + 1.0)
                self.get_logger().warn('LOCALISATION lost and the way ahead is not clear: waiting',
                                       throttle_duration_sec=3.0)
                return self.send(0.0, 0.0)
            self.lost_phase = ('creep', now + self.lost_creep_time)
            self.get_logger().warn('LOCALISATION still lost: creeping on an arc to look around')
        return self.send(self.lost_creep_speed, self.avoid.max_steer)

    def step_ekf(self) -> bool:
        """RTAB-Map corrections into the EKF, its log line, and in 'drive' the pose. False = hold the car still."""
        f = self.fusion
        if f is None:
            return True
        try:
            if self.pose_source == 'tf' and self.odom_frame != self.ekf_odom_frame and self.raw_pose is not None:
                try:
                    tf = self.tf_buffer.lookup_transform(self.odom_frame, self.ekf_odom_frame, Time())
                except Exception:  # noqa: BLE001 - no map -> odom yet (RTAB-Map starting)
                    tf = None
                if tf is not None:
                    tr = tf.transform.translation
                    corr = (tr.x, tr.y, yaw_from_quat(tf.transform.rotation))
                    # the fix = this exact map -> odom x the latest ZED pose. (raw_pose comes from a lookup through the
                    # whole chain, which interpolates AMCL's future-stamped map -> odom between its old and new
                    # value: right after a jump it holds only part of it, and the EKF never saw the rest. 8 Dec.)
                    fix = self.raw_pose
                    if self.zed_pose3 is not None:
                        # in 3D, as TF chains them: AMCL computes map -> odom against the tilted camera link, so
                        # map -> odom carries some roll / pitch, and a 2D compose(corr, zed_pose) is off by
                        # ~0.3 m when the ZED's odom origin is ~2 m away (8 Dec smoke test, camera roll -3 deg)
                        R1 = quat_to_matrix(tf.transform.rotation)
                        R = R1 @ quat_to_matrix(self.zed_pose3[1])
                        t = R1 @ self.zed_pose3[0] + np.array([tr.x, tr.y, tr.z])
                        fix = (float(t[0]), float(t[1]), math.atan2(R[1, 0], R[0, 0]))
                    elif self.zed_pose is not None:
                        fix = compose(corr, self.zed_pose)
                    if f.ekf.initialised:
                        self.note_loc_yaw_gap(fix[2], (self.lm.pose() if self.lm is not None else f.ekf.pose)[2])
                        self.release_held_posters()
                    if self.lm is not None:
                        if f.ekf.initialised:
                            self.landmark_tick(corr, fix)
                        res = ''
                    elif self.pose_in_obstacle(fix):
                        res = ''
                        self.get_logger().warn(f'EKF: map fix ({fix[0]:+.2f}, {fix[1]:+.2f}) is inside a wall or box '
                                               f'on the map: not used', throttle_duration_sec=2.0)
                    else:
                        res = f.on_map_correction(corr, fix)
                    if res in ('rejected', 'forced'):
                        self.get_logger().warn(f'EKF: map fix (AMCL / RTAB-Map) {res} (pose {fix[0]:.2f}, '
                                               f'{fix[1]:.2f}; filter {f.ekf.pose[0]:.2f}, {f.ekf.pose[1]:.2f})')
            now = time.monotonic()
            if f.ekf.initialised:
                self.check_ekf_on_floor(now)
            if f.ekf.initialised and self.ekf_log_period > 0 and now - self.last_ekf_log >= self.ekf_log_period:
                self.last_ekf_log = now
                lm = ''
                if self.lm is not None:
                    st, p = self.lm.stats, self.lm.pose()
                    lm = (f'; landmarks {self.lm.state().upper()}: pose ({p[0]:+.2f}, {p[1]:+.2f}) yaw '
                          f'{math.degrees(p[2]):+.0f}, fixes {st["accepted"]} used / {st["gated"]} gated, lost '
                          f'{st["lost"]}x, recovered {st["recovered"]}x'
                          + (f', {len(self.lm.hyps)} hypotheses' if self.lm.lost else ''))
                self.get_logger().info(f'{f.summary(self.raw_pose)}{lm} [{self.pose_ekf}]')
            if self.pose_ekf != 'drive' or not f.ekf.initialised:
                return True
            self.pose = self.lm.pose() if self.lm is not None else f.ekf.pose
            if self.raw_pose is not None:
                self.pose_corr = correction(self.pose, self.raw_pose)
            stale = self.last_odom_rx is None or now - self.last_odom_rx > 0.5
            if (f.lost() or stale) and self.state in ('SEARCH', 'EXIT', 'EXIT_PENDING'):
                self.get_logger().warn('EKF: ZED odometry ' + ('stale' if stale else 'rejected') +
                                       ' for too long: holding still until it recovers', throttle_duration_sec=2.0)
                return False
            return True
        except Exception as e:  # noqa: BLE001 - fall back to the raw pose, never end the run
            self.get_logger().error(f'pose EKF failed: {e!r}: using the raw pose', throttle_duration_sec=5.0)
            if self.pose_ekf == 'drive':
                self.pose, self.pose_corr = self.raw_pose, None
            return True

    def control_step(self):
        if self.pose_source == 'tf':
            self.update_pose_from_tf()
        ekf_ok = self.step_ekf()
        if self.odom_jump is not None and self.pose_ekf == 'drive':
            self.get_logger().warn(f'ZED odometry jumped {self.odom_jump:.1f} m: the EKF drops that step, driving on')
            self.odom_jump = None
        if self.odom_jump is not None and self.state != 'DONE':
            self.finish(f'ZED odometry jumped {self.odom_jump:.1f} m between two messages - tracking lost '
                        f'(camera against a wall?), stopping (pose_jump_stop)')
            return
        self.update_speed_estimate()
        self.check_relocalised()
        if self.t0 is not None and self.pose is not None and (
                not self.trail or math.dist(self.trail[-1], self.pose[:2]) > 0.2):
            self.trail.append((float(self.pose[0]), float(self.pose[1])))
            self.look_trail.append((float(self.pose[0]), float(self.pose[1]), float(self.pose[2])))
        if self.state == 'DONE':
            self.send(0.0, 0.0)
            return
        if self.state == 'WAIT':
            if not self.initial_pose_done and not self.send_initial_pose():
                return                    # AMCL doesn't have the start pose yet: don't anchor or plan on it
            if self.pose is not None and not self.arena_anchored:
                self.anchor_arena()
            if self.arena_anchored and (self.planner is not None or self.live_map) \
                    and self.route_mode == 'coverage' and not self.coverage_planned:
                self.plan_coverage_in_background()
            if self.planning_now():
                self.get_logger().info('Planning the coverage route...', throttle_duration_sec=3.0)
                return
            if self.route_mode == 'coverage' and not self.coverage_planned and self.use_planner:
                now = time.monotonic()
                self.wait_since = self.wait_since or now
                if now - self.wait_since < self.map_wait_timeout:
                    self.get_logger().info('Waiting for the map to plan the coverage route...', throttle_duration_sec=3.0)
                    return
                self.get_logger().warn(f'No map after {self.map_wait_timeout:.0f} s: starting on the lane route',
                                       throttle_duration_sec=60.0)
            if not self.drive:
                self.get_logger().info('drive: false - localisation test, not starting the run',
                                       throttle_duration_sec=10.0)
                return
            if not self.det_ready.is_set():
                self.get_logger().info('Waiting for the poster detector to load...', throttle_duration_sec=3.0)
                return
            if self.pose is not None and self.scan is not None:
                ax, ay, ayaw = self.anchor_pose
                if self.anchor_to_start_pose and (math.dist(self.pose[:2], (ax, ay)) > 0.2 or
                                                  abs(wrap_angle(self.pose[2] - ayaw)) > math.radians(5)):
                    # localisation jumped while waiting (e.g. RTAB-Map relocalised): the anchor was wrong
                    self.get_logger().warn('Pose moved since the arena frame was anchored: re-anchoring')
                    self.anchor_arena()
                    if self.route_mode == 'coverage' and (self.planner is not None or self.live_map):
                        self.coverage_planned = False
                        self.plan_coverage_in_background()
                        return                    # start once the new route is planned
                self.t0 = time.monotonic()
                self.start_pose = tuple(self.pose)
                self.get_logger().info(
                    f'Answer frame: {self.answer_frame_text()}. Time available {self.time_available:.0f} s: exit by {self.exit_deadline:.0f} s, '
                    f'hard stop {self.mission_time_limit:.0f} s')
                self.write_answers()      # a (re)start clears the answer file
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
                all_found = len(self.registry.distinct()) >= self.num_targets   # one per standee
            # before ~5 min an earlier exit earns nothing more, and more searching may find a missed target.
            # Not with stop_after_route (tours / goal drives): the route is the test (10 Dec run 6: duplicate targets
            # counted as 'all 12 found' at t=252 s and cut the tour 2 waypoints short)
            if (self.early_exit and not self.stop_after_route and all_found and self.exit_color
                    and t + (self.exit_need or 0.0) >= self.early_exit_after):
                self.start_exit(f'all {self.num_targets} targets found')
            elif t > self.search_time_limit:
                self.start_exit('search time limit')
            elif self.stop_after_route and self.wp_index >= len(self.route):
                sk = tuple(self.wp_skipped)
                if self.exit_after_route:
                    return self.start_exit('route done' + (f' ({len(sk)} waypoints skipped)' if sk else ''),
                                           force=self.route_done_force_exit)
                return self.finish('route done (stop_after_route)' if not sk else
                                   f'route ended (stop_after_route) with {len(sk)} of {len(self.route)} waypoints '
                                   'SKIPPED: ' + ', '.join(f'{i} {why}' for i, why in sk))
            elif self.wp_index >= len(self.route) or self.extra_job is not None:
                more = self.extra_search_async(t)
                if more is None:
                    self.get_logger().info('Route done: planning an extra search stretch...', throttle_duration_sec=3.0)
                    return self.send(0.0, 0.0)
                if not more:
                    sk = tuple(self.wp_skipped)
                    self.start_exit('search route complete' + (f' ({len(sk)} waypoints skipped: ' + ', '.join(
                        f'{i} {why}' for i, why in sk) + ')' if sk else ''))
        if self.state == 'EXIT_PENDING':
            self.start_exit('retry')

        if self.state in ('SEARCH', 'EXIT', 'EXIT_PENDING'):
            if not ekf_ok:
                self.send(0.0, 0.0)
                return
            if self.lm is not None and self.lost_look_around and self.pose_ekf == 'drive' and self.lm.lost \
                    and self.reversing is None:
                return self.look_around(time.monotonic())
            if self.lost_phase is not None:
                self.lost_phase = None
                self.get_logger().info('LOCALISATION found again: back on the route')
                self.plan = None                  # the pose moved: plan the path again from where the car is
                self.progress_ref = None
                self.heading_pid.soft_reset()
            self.follow_route()

    # ------------------------------------------------------------------ time budget
    def speed_ref(self) -> float:
        """Speed to plan the exit with: the measured average (pauses and detours included) once there is
        a minute of data, never more than nominal_speed."""
        t = self.elapsed()
        if t > 60.0 and self.dist_travelled > 0.5:
            return min(self.nominal_speed, max(0.05, self.dist_travelled / t))
        return self.nominal_speed

    def exit_distance(self, from_xy=None) -> float:
        """Driving distance to the exit from the car (or from `from_xy`, map frame); if the exit colour is unknown
        yet, to the farthest possible one."""
        zones = [self.exit_color] if self.exit_color else [z for z in ZONES if z != self.start_zone]
        xy = tuple(from_xy) if from_xy is not None else tuple(self.pose[:2])
        here_arena = self.arena.odom_to_arena(*xy)[:2] if from_xy is not None else self.arena_pose()[:2]
        dists = []
        for z in zones:
            d = None
            if z in self.zone_dist and self.cov_grid is not None:
                d = field_distance(self.cov_grid, self.zone_dist[z], xy)
            dists.append(d if d is not None else 1.4 * math.dist(here_arena, self.zones[z]))
        return max(dists)

    def time_to_leave(self, t: float) -> bool:
        now = time.monotonic()
        if self.exit_need is None or now - self.last_budget_check >= 1.0:
            self.last_budget_check = now
            dist, v = self.exit_distance(), self.speed_ref()
            cap = self.max_exit_dist or 1.5 * math.hypot(self.court_w, self.court_l)
            if dist > cap:
                self.get_logger().warn(f'Exit {dist:.0f} m away? More than the court allows (pose off?): using {cap:.0f} m',
                                       throttle_duration_sec=10.0)
                dist = cap
            self.exit_need = exit_time_needed(dist, v, self.exit_safety, self.exit_margin)
            if now - self.last_budget_log >= 30.0:
                self.last_budget_log = now
                self.get_logger().info(
                    f'Time budget: t={t:.0f} s, exit {dist:.1f} m away at {v:.2f} m/s -> needs {self.exit_need:.0f} s, '
                    f'{self.exit_deadline - t - self.exit_need:.0f} s of search left')
        return t + self.exit_need >= self.exit_deadline

    def start_exit(self, why: str, force: bool = False):
        """force: time is up, so guess the exit now if the sign hasn't been seen."""
        color = self.exit_color
        if color is None and self.exit_vote == 'majority':
            color = self.votes.decide()
            if color:
                self.exit_color = color
                self.get_logger().info(f'EXIT SIGN by majority vote: {color.upper()} (votes: {self.votes.summary()}, '
                                       f't={self.elapsed():.0f}s)')
        if color is None:
            if not force and self.elapsed() < self.exit_decision_time:
                if self.state != 'EXIT_PENDING':
                    self.get_logger().warn(f'{why}, but no exit sign seen yet: repeating the corridor loop')
                    here = self.arena_pose()[:2]
                    looks = self.safe_revisit_route(here) if self.safe_revisit else []
                    ring = self.off_glass(search_route(here, self.ring)[:5])
                    if looks:
                        self.get_logger().info(f'Looking at the SAFE posters again for the exit star: {looks}')
                    self.route = self.route[:self.wp_index] + looks + ring
                    self.set_state('EXIT_PENDING')
                    self.reset_goal_state()
                    self.replan()
                if self.wp_index >= len(self.route):
                    self.route += self.route[-5:]
                return
            color = self.fallback_exit_color or min(
                (z for z in ZONES if z != self.start_zone),
                key=lambda z: math.dist(self.zones[z], self.arena_pose()[:2]))
            self.get_logger().warn(f'No exit sign by t={self.elapsed():.0f}s: guessing exit {color}')
            self.exit_color = color
        here = self.arena_pose()[:2]
        zone = self.exit_targets.get(color, tuple(self.zones[color]))
        self.route = self.route[:self.wp_index] + exit_route(here, zone, self.ring, self.exit_dock_dist)
        if self.exit_dock_dist > 0:
            self.wp_headings[dock_point(zone, self.exit_dock_dist)] = dock_heading(zone)   # face the mat there
        self.reset_goal_state()
        self.get_logger().info(f'{why}: heading to {color.upper()} exit via {self.route[self.wp_index:]}')
        self.set_state('EXIT')
        self.replan()

    def safe_revisit_route(self, here) -> list:
        """Waypoints that look square on at each SAFE poster found so far (nearest first): the exit star is on
        one of them."""
        with self.registry_lock:
            safe = [(t.x, t.y, list(t.seen_from)) for t in self.registry.distinct(1) if t.label == 'SAFE']
        route, pos = [], tuple(here)
        while safe:
            k = min(range(len(safe)), key=lambda i: math.dist(pos, safe[i][:2]))
            tx, ty, seen = safe.pop(k)
            pts = revisit_points((tx, ty), seen, width=self.court_w, length=self.court_l)
            if pts:
                route += pts
                pos = pts[-1]
        return route

    def finish(self, why: str):
        self.send(0.0, 0.0)
        self.set_state('DONE')
        self.get_logger().info(f'MISSION DONE ({why}) at t={self.elapsed():.0f}s')
        self.publish_report()
        self.save_semantic_map(final=True)
        self.get_logger().info('FINAL REPORT:\n' + self.report_json())

    def set_state(self, s: str):
        if s != self.state:
            self.get_logger().info(f'State {self.state} -> {s} (t={self.elapsed():.0f}s)')
            if self.state == 'WAIT':
                self.freeze_gyro_bias()
            self.state = s

    def freeze_gyro_bias(self):
        """The run starts: keep the gyro bias learned standing on the start mat (10 Dec: learning it while driving ran
        it to -0.5 deg/s in every run). All filters, including the recovery hypotheses."""
        if self.fusion is None or not self.freeze_bias_when_driving:
            return
        from sar_mission.pose_ekf import B
        filters = [self.fusion.ekf] + ([h.ekf for h in self.lm.hyps] if self.lm is not None else [])
        for e in filters:
            e.freeze_bias(True)
        self.get_logger().info(f'Gyro bias frozen at {math.degrees(self.fusion.ekf.s[B]):+.3f} deg/s for the run '
                               f'(learned while waiting; freeze_bias_when_driving)')

    def arena_pose(self):
        return self.arena.odom_to_arena(*self.pose)

    def follow_route(self):
        now = time.monotonic()
        if self.scan is None or now - self.scan[2] > self.scan_max_age:
            self.get_logger().warn('Depth scan stale - stopping', throttle_duration_sec=2.0)
            return self.send(0.0, 0.0)
        if now < getattr(self, 'reloc_hold_until', 0.0):  # the pose just jumped: let it settle (check_relocalised)
            self.wp_start += 0.1
            self.progress_ref = None
            return self.send(0.0, 0.0)
        if self.path_mode and self.state == 'SEARCH' and self.wp_index < len(self.route):
            return self.follow_path(now)
        if self.wp_index >= len(self.route):
            if self.state == 'EXIT':
                return self.finish('reached exit zone')
            return self.send(0.0, 0.0)

        if self.aligning is not None:
            return self.align_step(now)   # reached the waypoint, turning to its heading

        x, y, yaw = self.pose
        gx, gy = self.route[self.wp_index]
        waypoint = self.current_goal()
        path = self.current_path(waypoint)
        goal = path[-1] if path else waypoint   # waypoint snapped out of an obstacle by the planner
        final_exit = self.state == 'EXIT' and self.wp_index == len(self.route) - 1
        # final exit: done once the whole car is inside the zone square (or the camera at its centre). Not the
        # snapped A* goal: that can be well outside the zone
        if final_exit:
            ax, ay, ayaw = self.arena_pose()
            if self.exit_dock_dist > 0:
                arrived = exit_arrived(ax, ay, ayaw, self.route[-1], self.zone_size, self.car_rear_offset,
                                       self.car_body_half_width, self.exit_inside_margin, self.exit_centre_tol)
            else:
                arrived = (car_inside_zone(ax, ay, ayaw, self.route[-1], self.zone_size, self.car_rear_offset,
                                           self.car_body_half_width)
                           or math.dist(waypoint, (x, y)) < self.exit_zone_radius)
        else:
            arrived = math.dist(goal, (x, y)) < self.wp_radius
        if arrived:
            self.get_logger().info(f'Reached waypoint {self.wp_index} ({gx}, {gy})')
            h = self.wp_headings.get((gx, gy)) if self.state in ('SEARCH', 'EXIT') and not final_exit else None
            if h is not None:
                return self.start_align(now, h)
            return self.next_waypoint()
        if now - self.wp_start > self.wp_timeout and not final_exit:   # never 'skip' into the exit zone
            self.get_logger().warn(f'Waypoint {self.wp_index} ({gx}, {gy}) timed out - skipping')
            return self.next_waypoint(skipped='timed out')

        if self.reversing is not None:
            return self.continue_reverse(now, path, goal)
        if self.forward_seg is not None:
            return self.continue_forward(now)

        # Stop-and-look: the camera blurs while moving, so pause regularly for sharp frames
        if now < self.pause_until:
            self.wp_start += 0.1          # pauses don't count towards the waypoint timeout
            self.progress_ref = None
            return self.send(0.0, 0.0)
        if self.look_interval > 0 and now - self.last_pause > self.look_interval:
            return self.start_pause(now)

        tx, ty = lookahead_point(path, (x, y), self.lookahead) if path else goal
        # 3-point turn: the target is inside the full-lock circle -> reverse with opposite lock first
        if self.allow_reverse and self.three_point_turns and self.reverse_turns_used < self.max_reverse_turns:
            side = reverse_turn_side(x, y, yaw, tx, ty, self.turn_radius, self.three_point_min_bearing)
            if side and self.start_reverse(now, wheel=-side, side=side, dist=self.max_reverse_dist,
                                           why=f'waypoint {self.wp_index} inside the turning circle'):
                self.reverse_turns_used += 1
                return
        bearing = wrap_angle(math.atan2(ty - y, tx - x) - yaw)
        ranges, angles = self.scan_with_walls()
        # near the waypoint only the stretch up to it must be clear: a zone centre is 0.75 m from two
        # walls, and asking for the full clear_dist there would make the car swerve away from the zone
        avoid = self.avoid
        need = math.dist(goal, (x, y)) + avoid.stop_dist
        if need < avoid.clear_dist:
            avoid = dataclasses.replace(avoid, clear_dist=need)
        v, _, mode, heading = choose_command(bearing, ranges, angles, avoid)
        if mode != self.mode:
            self.get_logger().info(f'Drive mode: {mode}')
            self.mode = mode
            self.heading_pid.soft_reset()  # the target heading jumps: no derivative kick (trim kept)
        if mode == 'blocked':
            steer = 0.0
            self.heading_pid.soft_reset()
            self.last_blocked = now
            if self.reverse_when_blocked(now, bearing, ranges, angles):
                return
        else:
            if now - self.last_blocked > self.blocked_clear_after:
                self.blocked_since = None
            # the trim is learned only while moving (9 Dec: standing ~2 s at the start wound it up to the left)
            steer = self.steer_filter(self.heading_pid(heading, now, integrate=self.speed_est > self.still_speed),
                                      now)
            self.publish_steer_debug(heading, steer)
            if self.steer_log_period > 0 and now - self.last_steer_log >= self.steer_log_period:
                self.last_steer_log = now
                p_, i_, d_ = self.heading_pid.terms
                self.get_logger().info(
                    f'steer_debug: mode {mode} heading err {math.degrees(heading):+.1f} deg, P {p_:+.3f} I {i_:+.3f} '
                    f'D {d_:+.3f} -> steer {steer:+.3f}, v {v:.2f}, speed {self.speed_est:.2f} m/s')
        if self.handle_impact(now, v, steer, bearing, ranges, angles):
            return                        # ran into something unseen: stopped / backing off
        if self.check_stuck(now, v, steer, bearing, ranges, angles):
            return                        # started reversing or skipped the waypoint
        self.send(v, steer)

    def scan_with_walls(self):
        """Depth scan, with the court walls added as obstacles (virtual_walls)."""
        ranges, angles = self.scan[0], self.scan[1]
        if self.hit_points:
            x, y, yaw = self.pose
            ranges = np.minimum(np.nan_to_num(ranges, nan=np.inf),
                                obstacle_ranges(x, y, yaw, angles, self.hit_points, self.hit_radius))
        if not self.virtual_walls:
            return ranges, angles
        ax, ay, ayaw = self.arena_pose()
        if not in_court(ax, ay, self.court_w, self.court_l, -0.5):
            # well outside the court: the arena frame is off (wrong start zone / pose jump), don't trust it
            self.get_logger().warn(f'Pose ({ax:.1f}, {ay:.1f}) is outside the court: virtual walls off',
                                   throttle_duration_sec=5.0)
            return ranges, angles
        final_exit = self.state == 'EXIT' and self.wp_index == len(self.route) - 1
        end_inset = 0.0 if final_exit else self.virtual_end_wall_inset   # the exit zone is near an end wall
        walls = court_wall_ranges(ax, ay, ayaw, angles, self.court_w, self.court_l, self.virtual_wall_inset,
                                  end_inset=end_inset,
                                  wall_insets=(0.0, 0.0, 0.0, 0.0) if final_exit else self.glass_insets)
        return np.minimum(np.nan_to_num(ranges, nan=np.inf), walls), angles

    def handle_impact(self, now: float, v: float, steer: float, bearing: float, ranges, angles) -> bool:
        """Forward commanded, the car was moving and stopped: it hit something the camera can't see (glass).
        Mark an obstacle just ahead (scan + planner avoid it from now on) and back off. True if handled."""
        if not self.impact_detect:
            return False
        forward = v > 0.0 and abs(steer) < self.impact_max_steer_frac * self.avoid.max_steer
        if self.stall.update(now, forward, self.speed_est) != 'impact':
            return False                  # 'no start' is left to check_stuck (ESC start-up, full-lock stalls)
        self.stall.reset()
        # 'impact' fires ~1-1.5 s after the contact (speed estimate window + impact_time): look back 2.5 s
        jolt = self.jolt.peak(now, 2.5) if self.impact_min_jolt > 0 else None
        if jolt is not None and jolt < self.impact_min_jolt:
            # logged every time: these numbers set impact_min_jolt
            self.get_logger().info(f'Stopped while driving forward, but no jolt ({jolt:.1f} < {self.impact_min_jolt:.1f} '
                                   f'm/s^2): a stall or a frozen pose, not an impact - left to the stuck check')
            return False
        if jolt is None and self.impact_min_jolt > 0:
            self.get_logger().warn('Impact check: no IMU data - deciding on the speed alone', throttle_duration_sec=10.0)
        x, y, yaw = self.pose
        hit = (x + self.hit_ahead * math.cos(yaw), y + self.hit_ahead * math.sin(yaw))
        self.hit_points = (self.hit_points + [hit])[-20:]
        if self.planner is not None:
            self.prepare_planner(self.planner)
        self.plan = None
        self.progress_ref = None
        ax, ay, _ = self.arena.odom_to_arena(*hit)
        self.get_logger().warn(f'IMPACT: driving forward but stopped' + (f' with a {jolt:.1f} m/s^2 jolt' if jolt
                               else '') + f' - unseen obstacle (glass?) marked at map ({hit[0]:.2f}, {hit[1]:.2f}) '
                               f'= arena ({ax:.2f}, {ay:.2f})')
        if self.allow_reverse:
            side = blocked_turn_side(bearing, ranges, angles)
            if self.start_reverse(now, wheel=-side, side=0, dist=self.impact_reverse_dist, why='Impact: backing off'):
                return True
        self.send(0.0, 0.0)               # can't reverse: at least stop pushing
        return True

    def reverse_when_blocked(self, now: float, bearing: float, ranges, angles) -> bool:
        """Blocked for blocked_reverse_after s: back out at full lock so the nose swings towards the goal
        (or the open side). True if a reverse started."""
        if not self.allow_reverse or self.blocked_reverses >= self.max_blocked_reverses:
            return False                  # check_stuck skips the waypoint after stuck_time
        self.blocked_since = self.blocked_since or now
        if now - self.blocked_since < self.blocked_reverse_after:
            return False
        self.blocked_since = None
        side = blocked_turn_side(bearing, ranges, angles)
        if not self.start_reverse(now, wheel=-side, side=0, dist=self.max_reverse_dist,
                                  why=f'Blocked ahead ({self.blocked_reverses + 1}/{self.max_blocked_reverses}), '
                                      f'swinging {"left" if side > 0 else "right"}'):
            return False
        self.blocked_reverses += 1
        return True

    def publish_steer_debug(self, error, out):
        """/sar/steer_debug = [heading error (rad), P, I, D, steering sent] - plot with rqt_plot."""
        p, i, d = self.heading_pid.terms
        self.steer_debug_pub.publish(Float32MultiArray(data=[float(error), p, i, d, float(out)]))

    def start_pause(self, now):
        self.steer_filter.reset()
        self.heading_pid.soft_reset()
        self.pause_until = now + self.look_pause
        self.last_pause = self.pause_until
        self.send(0.0, 0.0)

    # ------------------------------------------------------------------ reversing (no rear camera)
    def rear_point_clear(self, px: float, py: float, clearance: float = None) -> bool:
        """Bumper position (odom/map) away from the court walls and from obstacles on the pre-built map, by
        `clearance` (default rear_clearance)."""
        cl = self.rear_clearance if clearance is None else clearance
        ax, ay, _ = self.arena.odom_to_arena(px, py)
        if not in_court(ax, ay, self.court_w, self.court_l, cl):
            return False
        if self.map_clearance is not None:          # static map: the true distance, at the map's resolution
            return self.map_clearance(px, py) >= cl
        pl = self.planner
        if pl is None:
            return True
        r, c = pl.to_cell((px, py))
        k = max(1, int(math.ceil(cl / pl.res)))
        win = pl.occupied[max(0, r - k):max(0, r + k + 1), max(0, c - k):max(0, c + k + 1)]
        return not win.any()

    def reverse_room(self, wheel: int, dist: float, clearance: float = None) -> float:
        """How far (m, up to dist) the car can reverse at full lock `wheel` with the bumper staying clear (by
        `clearance`, default rear_clearance)."""
        x, y, yaw = self.pose
        room, s = 0.0, 0.0
        while s < dist - 1e-6:
            s = min(dist, s + 0.1)
            px, py, pyaw = arc_pose(x, y, yaw, self.reverse_turn_radius, wheel, -s)
            if not self.rear_point_clear(px - self.car_rear_offset * math.cos(pyaw),
                                         py - self.car_rear_offset * math.sin(pyaw), clearance):
                break
            room = s
        return room

    def start_reverse(self, now: float, wheel: int, side: int, dist: float, why: str, blind: bool = False,
                      min_room: float = 0.3, clearance: float = None) -> bool:
        """Reverse at full lock `wheel` (+1 left) for up to dist m; side != 0 = 3-point turn towards that
        side (ends early once a forward turn reaches the target). False if there's no room behind.
        blind: skip the map's room check (the pose is untrusted; see blind_reverse_allowed).
        min_room: the least room worth reversing (0.3; the wedged shuffle goes down to shuffle_min_room).
        clearance: bumper clearance for the room check (default rear_clearance; the shuffle uses less)."""
        room = dist if blind else (self.reverse_room(wheel, dist) if clearance is None else
                                   self.reverse_room(wheel, dist, clearance))
        if room < min_room - 1e-6:
            self.get_logger().warn(f'{why}, but no room to reverse ({room:.1f} m clear behind)',
                                   throttle_duration_sec=3.0)
            return False
        self.reversing = dict(t0=now, start=self.odom_xy(), wheel=wheel, side=side, dist=room, blind=blind,
                              deadline=now + self.reverse_startup + 1.5 * room / max(0.1, self.reverse_speed))
        self.get_logger().info(f'{why}: reversing up to {room:.1f} m, wheels {"left" if wheel > 0 else "right"}')
        self.steer_filter.reset()
        self.heading_pid.soft_reset()
        self.send(-self.reverse_speed, wheel * self.avoid.max_steer * self.reverse_steer_frac)
        return True

    def pose_trusted(self) -> bool:
        """False when the map can't be believed around the car: the fused pose is lost / unsure, or the pose is
        well outside the court."""
        if self.lm is not None and self.lm.state() != 'ok':
            return False
        try:
            ax, ay, _ = self.arena_pose()
        except Exception:  # noqa: BLE001 - no arena frame yet
            return True
        return bool(in_court(ax, ay, self.court_w, self.court_l, -0.5))

    def odom_xy(self) -> tuple:
        """Position for measuring how far the car moved: the raw ZED odometry when there is one (smooth, no lag),
        else the pose. 9 Dec drives: on AMCL's pose a 0.7 m reverse became 1.2 m (AMCL updates late, in steps) and a
        moving car was called stuck."""
        zp = getattr(self, 'zed_pose', None)
        return (zp[0], zp[1]) if zp is not None else tuple(self.pose[:2])

    def continue_reverse(self, now: float, path, goal):
        r = self.reversing
        x, y, yaw = self.pose
        here = self.odom_xy()
        step = math.dist(here, r.get('last', r['start']))
        r['last'] = here
        if step > self.reverse_max_step:       # an odometry jump, not driving
            self.get_logger().warn(f'Reverse: odometry jumped {step:.1f} m in one tick - not counted')
        else:
            r['moved'] = r.get('moved', 0.0) + step
        moved = r['moved'] if 'moved' in r else 0.0
        why = None
        # stop early by the coast, so the car ends up `dist` back (never less than 0.1 m of commanded reverse)
        if moved >= max(0.1, r['dist'] - self.reverse_coast):
            why = f'reversed {moved:.1f} m'
        elif now > r['deadline']:
            why = f'reverse timed out after {moved:.1f} m'
        elif r['side']:
            tx, ty = lookahead_point(path, (x, y), self.lookahead) if path else goal
            if reverse_turn_done(x, y, yaw, tx, ty, self.turn_radius, r['side']):
                why = f'lined up after {moved:.1f} m'
        if why is None and not r.get('blind') and moved > 0.05 and self.reverse_room(r['wheel'], 0.2) < 0.2:
            why = f'rear blocked after {moved:.1f} m'
        if why is None:
            return self.send(-self.reverse_speed, r['wheel'] * self.avoid.max_steer * self.reverse_steer_frac)
        self.get_logger().info(f'Reverse done: {why}')
        self.reversing = None
        self.wp_start += now - r['t0']    # manoeuvring doesn't count towards the waypoint timeout
        self.progress_ref = None
        self.steer_filter.reset()
        self.heading_pid.soft_reset()
        self.send(0.0, 0.0)

    # ------------------------------------------------------------------ forward arcs (escape, turning to a heading)
    def arc_clear(self, ranges, angles, side: int, length: float) -> float:
        """Free length (m, up to `length`) of the full-lock forward arc to `side` (+1 left) in the scan: the same
        arc model choose_command uses (path_clearance at the candidate span's edge)."""
        span = math.radians(getattr(self.avoid, 'candidate_span_deg', 50.0))
        r = path_clearance(ranges, angles, [side * span], self.avoid.half_width, self.turn_radius, max_len=length)
        return float(r[0])

    def escape_side(self, bearing: float, ranges, angles) -> int:
        """Forward escape: the side with the longer free arc; the goal side on a tie (within 0.1 m)."""
        look = self.forward_escape_dist + self.forward_arc_margin + 0.5
        left, right = self.arc_clear(ranges, angles, 1, look), self.arc_clear(ranges, angles, -1, look)
        if abs(left - right) < 0.1:
            return 1 if bearing >= 0 else -1
        return 1 if left > right else -1

    def start_forward_arc(self, now: float, ranges, angles, side: int, dist: float, why: str) -> bool:
        """Drive forward up to dist m at full lock towards `side`, if that arc is free for dist + forward_arc_margin.
        False (nothing sent) if it isn't."""
        room = self.arc_clear(ranges, angles, side, dist + self.forward_arc_margin + 0.05)
        go = min(dist, room - self.forward_arc_margin)
        if go < 0.1:
            self.get_logger().warn(f'{why}, but no room ahead ({room:.2f} m free on the '
                                   f'{"left" if side > 0 else "right"} arc)', throttle_duration_sec=3.0)
            return False
        start = self.odom_xy()
        self.forward_seg = dict(t0=now, start=start, last=start, moved=0.0, side=side, dist=go,
                                deadline=now + self.reverse_startup + 1.5 * go / max(0.1, self.avoid.speed))
        self.get_logger().info(f'{why}: forward {go:.2f} m at full lock {"left" if side > 0 else "right"}')
        self.steer_filter.reset()
        self.heading_pid.soft_reset()
        self.send(self.avoid.speed, side * self.avoid.max_steer)
        return True

    def continue_forward(self, now: float):
        f = self.forward_seg
        here = self.odom_xy()
        step = math.dist(here, f['last'])
        f['last'] = here
        if step <= self.reverse_max_step:      # a bigger step is an odometry jump, not driving
            f['moved'] += step
        why = None
        if f['moved'] >= f['dist']:
            why = f'moved {f["moved"]:.2f} m'
        elif now > f['deadline']:
            why = f'timed out after {f["moved"]:.2f} m'
        elif self.scan is not None:
            ranges, angles = self.scan_with_walls()
            if self.arc_clear(ranges, angles, f['side'], self.forward_arc_margin + 0.1) < self.forward_arc_margin:
                why = f'arc blocked after {f["moved"]:.2f} m'
        if why is None:
            return self.send(self.avoid.speed, f['side'] * self.avoid.max_steer)
        self.get_logger().info(f'Forward arc done: {why}')
        self.forward_seg = None
        self.wp_start += now - f['t0']    # manoeuvring doesn't count towards the waypoint timeout
        self.progress_ref = None
        self.steer_filter.reset()
        self.heading_pid.soft_reset()
        self.send(0.0, 0.0)

    # ------------------------------------------------------------------ waypoint headings (custom_route_headings)
    def start_align(self, now: float, heading: float):
        """Reached a waypoint with a heading (arena frame, rad): turn to face it before the next waypoint."""
        self.aligning = dict(target=heading, t0=now, deadline=now + self.wp_heading_timeout, last='', state=self.state)
        _, _, ayaw = self.arena_pose()
        self.get_logger().info(f'Waypoint {self.wp_index}: turning to face {math.degrees(heading):+.0f} deg '
                               f'(now {math.degrees(ayaw):+.0f})')
        self.send(0.0, 0.0)

    def align_step(self, now: float):
        """One control tick of turning in place-ish (Ackermann: alternate forward and reverse full-lock arcs, both
        rotate the car the same way) until within waypoint_heading_tol_deg, or waypoint_heading_timeout s."""
        a = self.aligning
        if self.state != a.get('state', 'SEARCH'):   # exit started meanwhile: the route was rebuilt from here
            self.aligning = self.forward_seg = None
            return self.send(0.0, 0.0)
        if 'dwell_until' in a:                    # facing the heading: stand still for sharp frames that way
            if now < a['dwell_until']:
                return self.send(0.0, 0.0)
            self.aligning = None
            self.next_waypoint()
            self.pause_until = self.last_pause = now   # the dwell was the look pause: don't stop twice
            return
        if self.reversing is not None:
            return self.continue_reverse(now, None, tuple(self.pose[:2]))
        if self.forward_seg is not None:
            return self.continue_forward(now)
        _, _, ayaw = self.arena_pose()
        err = wrap_angle(a['target'] - ayaw)
        done = None
        if abs(err) <= self.wp_heading_tol:
            done = f'facing {math.degrees(a["target"]):+.0f} deg (off by {math.degrees(err):+.0f}) after {now - a["t0"]:.0f} s'
        elif now > a['deadline']:
            done = (f'heading {math.degrees(a["target"]):+.0f} deg not reached in {self.wp_heading_timeout:.0f} s '
                    f'(off by {math.degrees(err):+.0f}) - going on')
        if done is None and self.scan is not None:
            side = 1 if err > 0 else -1
            ranges, angles = self.scan_with_walls()
            # just enough arc to turn the rest of the way (forward radius turn_radius, reverse turn_radius/frac)
            fwd = max(0.15, min(self.align_fwd_dist, self.turn_radius * abs(err)))
            rev = max(0.3, min(self.align_rev_dist, self.reverse_turn_radius * abs(err)))
            why = f'Turning to the waypoint heading ({math.degrees(err):+.0f} deg to go)'
            # alternate (a K-turn stays near the waypoint); forward first, and forward only for the last bit
            if (a['last'] != 'fwd' or abs(err) < math.radians(30)) and \
                    self.start_forward_arc(now, ranges, angles, side, fwd, why):
                a['last'] = 'fwd'
                return
            if self.allow_reverse and self.start_reverse(now, wheel=-side, side=0, dist=rev, why=why):
                a['last'] = 'rev'
                return
            if a['last'] == 'fwd' and self.start_forward_arc(now, ranges, angles, side, fwd, why):
                return
            done = f'no room to turn (off by {math.degrees(err):+.0f} deg) - going on'
        if done is None:
            return self.send(0.0, 0.0)            # no scan yet
        self.get_logger().info(f'Waypoint {self.wp_index} heading: {done}')
        if self.wp_dwell > 0 and self.state == 'SEARCH':   # no dwell at the exit staging point
            a['dwell_until'] = now + self.wp_dwell
            self.get_logger().info(f'dwell at waypoint {self.wp_index} ({self.wp_dwell:.1f} s, facing '
                                   f'{math.degrees(ayaw):+.0f} deg)')
            return self.send(0.0, 0.0)
        self.aligning = None
        return self.next_waypoint()

    # ------------------------------------------------------------------ path following (custom_path)
    def seg_of(self, i: int) -> int:
        """Index of the path segment that point i starts / lies in (at a cusp: the segment leaving it)."""
        for n, (s0, s1, _) in enumerate(self.path_segs):
            if s0 <= i < s1:
                return n
        return len(self.path_segs) - 1

    def path_leg_timeout(self, wp: int) -> float:
        """Time allowed for the path leg into stop wp: waypoint_timeout + the leg at path_min_speed + each cusp's
        pause and ESC reverse start-up (r14 tours: legs up to ~8 m with 3 direction changes, > 90 s)."""
        b = self.path_stop_idx[wp]
        a = self.path_stop_idx[wp - 1] if wp > 0 else 0
        pts = self.path_pts[a:b + 1]
        length = sum(math.dist(p[:2], q[:2]) for p, q in zip(pts, pts[1:]))
        cusps = sum(1 for s0, _, _ in self.path_segs if a < s0 <= b)
        return (self.wp_timeout + length / max(0.05, self.path_min_speed)
                + cusps * (self.path_cusp_pause + self.reverse_startup))

    def path_points_odom(self):
        a = self.arena
        key = (a.ox, a.oy, a.sx, a.sy, a._c, a._s)
        if key != self.path_odom_key:
            self.path_odom = [a.arena_to_odom(p[0], p[1]) for p in self.path_pts]
            self.path_odom_key = key
        return self.path_odom

    def path_obstacle_ahead(self):
        """Nearest depth return (m, along the car) in the car's corridor ahead; None = nothing."""
        r, a = np.asarray(self.scan[0], dtype=float), np.asarray(self.scan[1], dtype=float)
        if r.size == 0:
            return None
        along, side = r * np.cos(a), r * np.sin(a)
        m = np.isfinite(r) & (r > 0.05) & (along > 0) & (np.abs(side) < self.avoid.half_width)
        return float(along[m].min()) if m.any() else None

    def path_fallback(self, why: str):
        self.get_logger().warn(f'Path: {why} - driving to waypoint {self.wp_index} with A* instead; the path '
                               f'resumes there')
        self.path_mode, self.path_resume, self.path_st = False, True, {}
        self.reset_goal_state()
        self.replan()
        self.send(0.0, 0.0)

    def follow_path(self, now: float):
        """One control tick along custom_path (pure pursuit, forwards / reverse, dwell at stops)."""
        st = self.path_st
        x, y, yaw = self.pose
        pos = (x, y)
        pts = self.path_points_odom()
        stop_i = self.path_stop_idx[self.wp_index]
        if 'dwell_until' in st:
            if now < st['dwell_until']:
                return self.send(0.0, 0.0)
            self.path_st = {}
            self.path_i = stop_i
            old_dir = self.path_segs[self.path_seg][2]
            self.path_seg = self.seg_of(stop_i)
            if self.path_segs[self.path_seg][2] != old_dir:      # the stop is a cusp (the dwell was the pause)
                self.get_logger().info(f'Path: cusp at point {stop_i}, now '
                                       f'{"forward" if self.path_segs[self.path_seg][2] > 0 else "reversing"}')
            self.next_waypoint()
            return self.send(0.0, 0.0)
        if now < st.get('cusp_until', 0.0):
            return self.send(0.0, 0.0)
        s0, s1, d = self.path_segs[self.path_seg]
        i, off = nearest_on(pts, pos, max(self.path_i, s0), min(s1, max(self.path_i, s0) + 12))
        self.path_i = i
        if st.get('joining', True) and off <= self.path_max_offset:
            st['joining'] = False
        limit = self.path_start_offset if st.get('joining', True) else self.path_max_offset
        if off > limit:
            return self.path_fallback(f'{off:.2f} m off the path')
        if now - self.wp_start > self.path_leg_timeout(self.wp_index):
            return self.path_fallback(f'waypoint {self.wp_index} timed out')
        # the stop: close to it, or driven past it within its segment (or its segment already left behind)
        if stop_i < s0 or (stop_i <= s1 and (
                (math.dist(pts[stop_i], pos) < self.path_stop_tol and i >= stop_i - 2)
                or (i >= stop_i and passed_point(pos, yaw, d, pts[stop_i])))):
            _, _, ayaw = self.arena_pose()
            self.get_logger().info(
                f'Reached waypoint {self.wp_index} on the path (point {stop_i}, '
                f'{math.dist(pts[stop_i], pos):.2f} m off, facing {math.degrees(ayaw):+.0f} deg, planned '
                f'{math.degrees(self.path_pts[stop_i][2]):+.0f})')
            self.get_logger().info(f'dwell at waypoint {self.wp_index} ({self.wp_dwell:.1f} s, facing '
                                   f'{math.degrees(ayaw):+.0f} deg)')
            self.path_st = {'dwell_until': now + max(0.0, self.wp_dwell)}
            return self.send(0.0, 0.0)
        # end of this segment: on to the next (a cusp = stop, change direction)
        if i >= s1 - 1 and (math.dist(pts[s1], pos) < 0.15 or passed_point(pos, yaw, d, pts[s1])):
            if self.path_seg + 1 >= len(self.path_segs):
                return self.path_fallback('path ended before the waypoint')
            self.path_seg += 1
            self.path_i = s1
            nd = self.path_segs[self.path_seg][2]
            st.pop('still_since', None)
            st.pop('blocked_since', None)
            if nd != d:
                st['cusp_until'] = now + self.path_cusp_pause + (self.reverse_startup * 0.5 if nd < 0 else 0.0)
                self.get_logger().info(f'Path: cusp at point {s1}, now {"forward" if nd > 0 else "reversing"}')
            return self.send(0.0, 0.0)
        if d > 0:
            ahead = self.path_obstacle_ahead()
            if ahead is not None and ahead < self.path_stop_range:
                st.setdefault('blocked_since', now)
                st.pop('still_since', None)
                if now - st['blocked_since'] > self.path_blocked_time:
                    return self.path_fallback(f'blocked {ahead:.2f} m ahead')
                return self.send(0.0, 0.0)
        st.pop('blocked_since', None)
        if self.speed_est < self.still_speed:
            st.setdefault('still_since', now)
            if now - st['still_since'] > self.path_stuck_time + (self.reverse_startup if d < 0 else 0.0):
                return self.path_fallback('not moving')
        else:
            st.pop('still_since', None)
        tgt, _ = lookahead_target(pts, pos, i, s1, self.path_lookahead if d > 0 else self.path_lookahead_rev)
        k = pursuit_curvature(pos, yaw, d, tgt)
        f = steer_fraction(k, d, self.turn_radius, self.reverse_turn_radius, self.reverse_steer_frac)
        steer = f * self.avoid.max_steer + self.path_trim
        v = self.path_speed if d > 0 else -self.reverse_speed
        if now - self.path_log_t > 2.0:
            self.path_log_t = now
            self.get_logger().info(f'path: seg {self.path_seg} {"fwd" if d > 0 else "rev"} point {i}/{s1}, '
                                   f'{off:.2f} m off, curvature {k:+.2f} -> steer {steer:+.3f}, v {v:+.2f}, '
                                   f'speed {self.speed_est:.2f} m/s')
        self.send(v, steer)

    def check_relocalised(self):
        """The driving pose jumped (AMCL / landmark correction): the 3-point turns, blocked reverses etc. spent
        at this waypoint were spent on the wrong pose, so give them back and re-plan. route_yellow_135558: three
        3-point turns were used up while AMCL was 1.7 m off; after the (right) correction the goal was behind
        the car, but with none left it drove a forward arc away from it and got wedged in a corner."""
        prev, self.reloc_ref = self.reloc_ref, self.pose
        if self.reloc_dist <= 0 or prev is None or self.pose is None or self.state not in ('SEARCH', 'EXIT'):
            return
        d = math.dist(prev[:2], self.pose[:2])
        dyaw = abs(wrap_angle(self.pose[2] - prev[2]))
        if d < self.reloc_dist and dyaw < self.reloc_yaw:
            return
        settle = getattr(self, 'reloc_settle', 0.0)
        self.get_logger().info(f'Pose jumped {d:.2f} m, {math.degrees(dyaw):.0f} deg (relocalised): re-planning, '
                               f'the manoeuvres at waypoint {self.wp_index} start again'
                               + (f'; holding still {settle:.1f} s' if settle > 0 else ''))
        if settle > 0:
            self.reloc_hold_until = time.monotonic() + settle
            self.reversing = None
            self.forward_seg = None
            self.aligning = None
        self.reverse_turns_used = 0
        self.blocked_reverses = 0
        self.blind_reverses = 0
        self.forward_escapes = 0
        self.shuffles = 0
        self.blocked_since = None
        self.progress_ref = None
        self.plan = None

    def reset_goal_state(self):
        """A new goal at the current waypoint index (next waypoint, or the route changed): forget the old path
        and the per-waypoint counters."""
        self.reverse_turns_used = 0
        self.blocked_reverses = 0
        self.blind_reverses = 0
        self.forward_escapes = 0
        self.shuffles = 0
        self.forward_seg = None
        self.aligning = None
        self.blocked_since = None
        self.wp_start = time.monotonic()
        self.progress_ref = None
        self.plan = None

    wp_skipped = ()          # (index, why) of the waypoints given up on (9 Dec: 'route done' hid a stuck one)

    def next_waypoint(self, skipped: str = ''):
        if skipped:
            self.wp_skipped = tuple(self.wp_skipped) + ((self.wp_index, skipped),)
        if self.look_pause > 0:
            self.start_pause(time.monotonic())
        self.wp_index += 1
        self.reset_goal_state()
        if self.path_resume and self.state == 'SEARCH' and 0 < self.wp_index < len(self.route):
            # an A* leg reached (or skipped) its waypoint: back on the path from that stop
            self.path_resume, self.path_mode, self.path_st = False, True, {'joining': True}
            self.path_i = self.path_stop_idx[self.wp_index - 1]
            self.path_seg = self.seg_of(self.path_i)
            self.get_logger().info(f'Path: resuming at stop {self.wp_index - 1} (point {self.path_i})')
        self.maybe_replan_live_coverage()
        self.relocate_route_waypoints()
        self.replan()

    def check_stuck(self, now, v, steer, bearing=0.0, ranges=None, angles=None) -> bool:
        # progress from the raw ZED odometry when we have it (9 Dec drive tests): it moves as soon as the car does,
        # while AMCL's pose lagged 0.3-0.5 m behind at the start and the car was called stuck 7 s in, mid-drive
        x, y = self.odom_xy()
        if self.progress_ref is None or math.hypot(x - self.progress_ref[1], y - self.progress_ref[2]) > 0.15:
            self.progress_ref = (now, x, y)
            return False
        if now - self.progress_ref[0] > self.stuck_time:
            self.progress_ref = (now, x, y)
            final_exit = self.state == 'EXIT' and self.wp_index >= len(self.route) - 1
            if abs(steer) > 1e-3 or ranges is None:
                wheel = -1 if steer > 0 else 1      # back out with the wheels turned the other way
            else:                                   # blocked (steer 0): swing the nose to the goal / open side
                wheel = -blocked_turn_side(bearing, ranges, angles)
            # stuck reverses count towards the blocked-reverse limit, then the waypoint is skipped (5 Dec: a
            # blocked car reversed every 5 s until the waypoint timeout). The exit zone is never given up on.
            may_reverse = self.allow_reverse and (final_exit or self.blocked_reverses < self.max_blocked_reverses)
            if may_reverse and self.start_reverse(now, wheel, 0, self.stuck_reverse_dist, 'Stuck'):
                self.blocked_reverses += 1
            elif (self.allow_reverse
                  and blind_reverse_allowed(self.reverse_room(wheel, self.blind_reverse_dist), self.pose_trusted(),
                                            self.blind_reverses, self.max_blind_reverses)
                  and self.start_reverse(now, wheel, 0, self.blind_reverse_dist,
                                         'Stuck, no room behind on the map but the pose is untrusted: blind',
                                         blind=True)):
                self.blind_reverses += 1
            elif (self.forward_escape and ranges is not None and self.forward_escapes < self.max_forward_escapes
                  and self.start_forward_arc(now, ranges, angles, self.escape_side(bearing, ranges, angles),
                                             self.forward_escape_dist, 'Stuck, no room behind: forward escape')):
                self.forward_escapes += 1
            elif self.allow_reverse and self.shuffles < self.max_shuffles and any(
                    self.start_reverse(now, w, 0, self.shuffle_dist, 'Stuck, wedged: shuffle',
                                       min_room=self.shuffle_min_room, clearance=self.shuffle_rear_clearance)
                    for w in (wheel, -wheel)):
                # 10 Dec run 5: wedged between the left wall and a box, both the 0.3 m reverse and the forward
                # escape were refused and 7 waypoints were skipped in 20 s without the car moving. Short reverses
                # (whatever room there is, >= shuffle_min_room) + the next forward arc turn it a few degrees each
                self.shuffles += 1
            else:
                if final_exit:
                    # skipping the last exit waypoint would end the mission wherever the car is
                    self.get_logger().warn('Stuck short of the exit zone, no room to reverse - still trying',
                                           throttle_duration_sec=2.0)
                    self.send(0.0, 0.0)             # stop pushing (a bump costs a point); try again next tick
                elif not stuck_skip_allowed(self.last_stuck_skip, self.odom_xy(), now, self.stuck_skip_min_move,
                                            self.wedged_skip_interval):
                    # skipping changes nothing while the car can't move: hold, and keep trying the shuffle
                    self.get_logger().warn('Stuck and wedged (has not moved since the last skip) - holding, not '
                                           'skipping', throttle_duration_sec=3.0)
                    self.send(0.0, 0.0)
                    self.shuffles = max(0, self.max_shuffles - 1)   # one more shuffle try next time
                else:
                    self.get_logger().warn('Stuck (no progress) - skipping waypoint')
                    self.last_stuck_skip = (now, *self.odom_xy())
                    self.next_waypoint(skipped='stuck')
            return True
        return False

    def send(self, v: float, steer: float):
        if v <= 0.0:
            # stopped or reversing: 'was moving' must not survive into the next forward start, or the ESC's
            # 1-2.6 s start-up delay after a pause / reverse reads as an impact (5 Dec review)
            self.stall.reset()
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(steer)
        self.cmd_pub.publish(cmd)

    # ------------------------------------------------------------------ reporting
    def to_answer_frame(self, mx: float, my: float):
        """odom/map position -> judges' world frame in metres (court_corner: red corner origin; start: via the car's
        pose when it first moved and answer_start_*)."""
        if self.answer_frame_mode == 'court_corner':
            ax, ay, _ = self.arena.odom_to_arena(mx, my)
            return judges_xy(ax, ay, self.court_w, self.court_l, self.answer_court_inset)
        lx, ly = to_local(self.start_pose, mx, my)
        wx, wy, _ = self.answer_frame.odom_to_arena(lx, ly)
        return wx, wy

    def answer_frame_text(self) -> str:
        if self.answer_frame_mode == 'court_corner':
            return ("judges' frame, metres: origin at the red corner, x towards yellow (6.38 m), y towards green "
                    "(9.72 m); the answer file has the same in cm")
        return (f'world: car started at ({self.answer_start[0]:.2f}, {self.answer_start[1]:.2f}) heading '
                f'{math.degrees(self.answer_start[2]):.0f} deg')

    def answers(self):
        if self.start_pose is None:
            return []
        with self.registry_lock:
            return self.registry.answers(self.to_answer_frame, self.num_targets, fill=self.answer_fill)

    def backup_old_answers(self):
        """A new launch starts an empty answer file (only the last run is scored); the old one is kept as
        answers_<time>.csv in case this launch was a mistake."""
        try:
            if os.path.exists(self.answer_path) and os.path.getsize(self.answer_path) > 0:
                stem, ext = os.path.splitext(self.answer_path)
                old = f'{stem}_{time.strftime("%Y%m%d_%H%M%S", time.localtime(os.path.getmtime(self.answer_path)))}{ext}'
                os.replace(self.answer_path, old)
                self.get_logger().info(f'Previous answer file kept as {old}')
            self.write_answers()
        except Exception as e:  # noqa: BLE001 - never stop the launch over this
            self.get_logger().error(f'could not reset the answer file: {e}')

    def write_answers(self):
        """The judged answer file: one 'CLASS, x, y' line per target (x, y in cm, judges' frame), most-seen first,
        at most num_targets."""
        os.makedirs(os.path.dirname(self.answer_path) or '.', exist_ok=True)
        tmp = self.answer_path + '.tmp'
        with open(tmp, 'w') as f:
            for x, y, cls in self.answers():
                f.write(answer_line(cls, x, y) + '\n')
        os.replace(tmp, self.answer_path)       # judges never see a half-written file

    def report_json(self) -> str:
        answers = [{'x': x, 'y': y, 'class': c} for x, y, c in self.answers()]
        with self.registry_lock:
            return self.registry.to_json(exit_color=self.exit_color, state=self.state,
                                         elapsed_s=round(self.elapsed(), 1), start_zone=self.start_zone,
                                         frame='arena: origin at court centre, x across, y along, metres',
                                         answers=answers,
                                         answer_frame=self.answer_frame_text())

    @guarded
    def standee_boards(self) -> list:
        """Confirmed poster targets as boards for the skyline height map: (x, y, facing, width, height) in the pose
        (map) frame. The registry's facing is in the arena frame: turned back by the arena rotation."""
        out = []
        with self.registry_lock:
            for t in self.registry.targets:
                if t.n_obs < self.registry.min_obs or t.map_x is None:
                    continue
                f = t.facing()
                if f is None:
                    continue
                out.append((round(float(t.map_x), 2), round(float(t.map_y), 2),
                            round(wrap_angle(f - self.arena.theta), 2), *self.standee_size))
        return out

    def update_boards(self):
        if not self.learn_standees or self.lm is None:
            return
        b = self.standee_boards()
        if b != self.boards:
            self.boards = b
            if self.hm is not None:
                from sar_mission.skyline import add_boards
                self.hm_live = add_boards(self.hm, b) if b else None
            self.get_logger().info(f'LOCALISATION standees in the skyline map: {len(b)} '
                                   + ' '.join(f'({x:+.2f}, {y:+.2f})' for x, y, *_ in b))
        self.boards_pub.publish(String(data=json.dumps(self.boards)))

    @guarded
    def publish_nav(self):
        """/sar/nav (JSON, map frame): state, the waypoints still to drive, the current goal and its A* path."""
        goal = self.current_goal()
        path = self.current_path(goal) if goal is not None else None
        if path is not None and len(path) > 80:
            path = path[::int(math.ceil(len(path) / 80))] + [path[-1]]
        r2 = lambda p: [round(float(p[0]), 2), round(float(p[1]), 2)]  # noqa: E731
        self.nav_pub.publish(String(data=json.dumps(dict(
            state=self.state, wp=self.wp_index, goal=r2(goal) if goal is not None else None,
            route=[r2(self.arena.arena_to_odom(*w)) for w in self.route[self.wp_index:]],
            path=[r2(p) for p in path] if path else []))))

    def publish_report(self):
        self.update_boards()
        self.refresh_planner_standees()
        if self.arena_anchored:
            self.publish_nav()
        if self.t0 is None:
            if self.arena_anchored:
                self.publish_markers([])  # not started (or drive: false): show the route on the map anyway
            if self.perception_in_wait:   # localisation test: targets for loc_viz (no report / answer files)
                self.report_pub.publish(String(data=self.report_json()))
            return
        js = self.report_json()
        self.report_pub.publish(String(data=js))
        os.makedirs(self.report_dir, exist_ok=True)
        if self.report_path is None:
            self.report_path = os.path.join(self.report_dir, time.strftime('sar_report_%Y%m%d_%H%M%S.json'))
        with open(self.report_path, 'w') as f:
            f.write(js)
        self.write_answers()
        self.publish_markers(json.loads(js)['targets'])

    @guarded
    def save_semantic_map(self, final: bool = False):
        """Live SLAM only: save the map built during this run with every target's class and location."""
        if not self.live_map or self.t0 is None:
            return
        msg = self.last_map
        if msg is None:
            if final:
                self.get_logger().error('No /map received from RTAB-Map: semantic map NOT saved')
            return
        i = msg.info
        grid = dict(data=msg.data, width=i.width, height=i.height, resolution=i.resolution,
                    origin=(i.origin.position.x, i.origin.position.y, yaw_from_quat(i.origin.orientation)))
        with self.registry_lock:
            targets = self.registry.report(distinct=True)       # one per standee, as in the answer file
        try:
            # this run's set, plus semantic_map_latest.* (a fixed name: no hunting for the right run's files)
            paths = []
            for prefix in (self.map_prefix, os.path.join(self.report_dir, 'semantic_map_latest')):
                paths += save_semantic_map(
                    prefix, grid, targets, self.trail,
                    to_world=self.to_answer_frame if self.start_pose is not None else None,
                    extra=dict(map_frame=msg.header.frame_id, exit_color=self.exit_color, state=self.state,
                               elapsed_s=round(self.elapsed(), 1), start_zone=self.start_zone,
                               world_frame=self.answer_frame_text()))
        except Exception as e:  # noqa: BLE001 - never lose the run over a file write
            self.get_logger().error(f'semantic map save failed: {e}')
            return
        if final:
            self.get_logger().info(f'Semantic map saved ({len(targets)} targets): ' + ', '.join(paths))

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
        if self.route:                    # the waypoints being driven (custom route: the patrol), numbered
            pts = [self.arena.arena_to_odom(float(x), float(y)) for x, y in self.route]
            line = Marker()
            line.header.frame_id, line.header.stamp = self.odom_frame, stamp
            line.ns, line.id, line.type, line.action = 'sar_route', 0, Marker.LINE_STRIP, Marker.ADD
            line.pose.orientation.w = 1.0
            line.scale.x = 0.03
            line.color.r, line.color.g, line.color.b, line.color.a = 1.0, 0.6, 0.0, 0.9
            line.points = [Point(x=float(x), y=float(y), z=0.04) for x, y in pts]
            arr.markers.append(line)
            for i, (x, y) in enumerate(pts):
                t = Marker()
                t.header.frame_id, t.header.stamp = self.odom_frame, stamp
                t.ns, t.id, t.type, t.action = 'sar_route_ids', i, Marker.TEXT_VIEW_FACING, Marker.ADD
                t.pose.position.x, t.pose.position.y, t.pose.position.z = float(x), float(y), 0.2
                t.pose.orientation.w = 1.0
                t.scale.z = 0.25
                done = i < self.wp_index
                t.color.r, t.color.g, t.color.b, t.color.a = (0.5, 0.5, 0.5, 0.8) if done else (1.0, 0.6, 0.0, 1.0)
                t.text = str(i)
                arr.markers.append(t)
        self.marker_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()
    prof = ThreadProfile('main')         # SAR_PROFILE_S=<s>: cProfile the ROS callbacks (profiling.py)
    if prof.active:
        def save_profile():
            path = prof.poll()
            if path:
                node.get_logger().info(f'main thread profile saved: {path}')
        node.create_timer(1.0, save_profile)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Ctrl-C usually arrives twice (the terminal signals the whole process group and ros2 launch
        # forwards it again): ignore the repeats so the stop commands, report and map save finish
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.stopping = True             # the control thread sends nothing more
        if node.control_thr is not None:
            node.control_thr.join(timeout=1.0)
        if node.det_worker is not None:
            node.det_worker.close()
        for _ in range(5):
            node.send(0.0, 0.0)
        time.sleep(0.2)                  # let the stop commands go out before the node is destroyed
        if node.t0 is not None:
            node.publish_report()
            node.save_semantic_map(final=True)
            print(node.report_json())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
