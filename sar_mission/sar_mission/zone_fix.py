"""zone_fix: the coloured zone mats as landmarks for AMCL (8 Dec 2026). See zone_landmarks.py for the method.

Every `period` s it looks for zone mats in the ZED colour image. From a clean sighting (whole mat, within
`max_range`, rectangular, mat-sized) it works out where the car must be, and once `agree_n` fixes in a row agree
it compares that with /amcl_pose (zone_landmarks.reset_decision):
  mode 'log'   (default): only logs.
  mode 'reset': AMCL unsure or > max_disagree off -> /initialpose with the fix.
                AMCL lost (sd > max_lost_sd)     -> restart AMCL's filter (lifecycle deactivate, cleanup,
                configure, activate), then /initialpose. (An in-place reset from a lost state was followed by AMCL
                crashing on 8 Dec.)
When no clean whole mat is in view but the floor just ahead of the camera is mat (the car is at or on a zone),
an 'at the mat' fix: good to ~half a mat, so AMCL is only reset when it is lost or > on_mat_disagree off.
Red cones (cone_landmarks.py; `cones` True, positions from `cones_file`, default the 8 Dec scan): each clean cone
(whole, within cone_max_range, tip and base distances agreeing) is matched to the mapped cone nearest to where
AMCL puts it. Two or more give position + heading, one gives position from the heading prior. With AMCL unsure,
only two or more cones whose spacing matches the map are used. Same agreement / reset / restart rules as the mats.
Heading prior for the fix: AMCL's heading while it is confident; otherwise the last confident AMCL heading plus
how far the odometry has turned since (the mats only give heading modulo 90 deg).

mode 'fuse' (with the mission node's pose_ekf on, 8 Dec): no resets and no agreement wait here. Every clean fix
goes to the mission's EKF (/sar/landmark_fix, landmark_fusion.Fix as JSON, stamped with its image's time), which
weighs it, gates it, and resets AMCL itself when it is sure and AMCL is far off. The prior comes from the EKF
(/sar/fusion_state), AMCL only until that arrives. While the EKF is lost, a fix offers every candidate pose (each
fit of 2+ cones near any hypothesis; for one cone, each mapped cone). Plus the skyline (skyline.py, `skyline` True):
a background thread takes the newest frame every `skyline_period` s, publishes the observation (/sar/skyline_obs,
for the EKF's 'am I lost' check) and searches for the pose around the EKF pose (and the top hypotheses when lost);
a fix that passes skyline_ok goes out like the others. ~1.5 s per search on the Jetson.

Also, in any mode:
  - measures the real mat centres: while AMCL is confident, the median of where its pose puts each clean mat.
    Logged every 10 s and written to `centres_out`. Copy that file to `zone_centres_file` to use the values.
  - brings AMCL back if it dies and the launch respawns it (revive_amcl): configure + activate, then its last
    confident pose. (png_map.launch.py starts AMCL with respawn.)
Never publishes /cmd_vel.

  ros2 run sar_mission zone_fix --ros-args -p mode:=log      (or png_map.launch.py zone_fix:=log|reset)
"""

import json
import math
import os
import threading
import time

# One OpenBLAS thread (9 Dec): our matrices are tiny, and OpenBLAS's worker threads spin against the other
# processes on the Jetson (a 3x3 inv took 1.4 ms in the profiled run, 33 us single-threaded). Before numpy.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseWithCovarianceStamped
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from sar_mission.fast_log import FastLogMixin
from sar_mission.profiling import ThreadProfile
from sar_mission.cone_landmarks import (cone_decision, cone_fix_std, cone_ok, depth_range, detect_cones, load_cones,
                                        localise_from_cones, match_cones, pairs_consistent, pose_from_cones,
                                        tip_only, with_depth)
from sar_mission.depth_scan import FloorPlane, load_floor
from sar_mission.landmark_fusion import Fix, fix_to_json, obs_to_json
from sar_mission.zone_landmarks import (CentreEstimator, FixAgreement, analyse_frame, car_pose_from_sighting,
                                        car_pose_on_mat, clean_sighting, implied_zone_centre, load_zone_centres,
                                        mat_fix_std,
                                        on_mat_decision, reset_decision, revive_pose, wrap)


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


RESTART = [Transition.TRANSITION_DEACTIVATE, Transition.TRANSITION_CLEANUP, Transition.TRANSITION_CONFIGURE,
           Transition.TRANSITION_ACTIVATE]
REVIVE = [Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE]


class ZoneFix(FastLogMixin, Node):
    def __init__(self):
        super().__init__('zone_fix')
        P = lambda n, d: self.declare_parameter(n, d).value  # noqa: E731
        self.mode = P('mode', 'log')
        self.colours = list(P('colours', ['green', 'blue', 'red', 'yellow']))
        self.zones = load_zone_centres(P('zone_centres_file', '~/sar_reports/zone_centres.json'))
        self.centres_out = os.path.expanduser(P('centres_out', '~/sar_reports/zone_centres_measured.json'))
        self.period = P('period', 0.5)
        self.gate = dict(max_sd=P('max_sd', 0.6), max_disagree=P('max_disagree', 0.5), max_range=P('max_range', 2.0),
                         min_fill=P('min_fill', 0.75), area_range=(P('min_area', 0.3), P('max_area', 1.0)),
                         max_lost_sd=P('max_lost_sd', 1.5))
        # fuse mode (the EKF weighs each fix): looser than the AMCL-reset gates above, with a range-dependent std
        # (mat_fix_std). 10 Dec r14yellow_161212: 62 mat sightings, 0 fixes (45 cut off, 14 > 2.0 m, 3 at fill
        # 0.72-0.74; whole real mats read fill 0.59-0.81); these gates give 7, 0.15-0.55 m (<= 1.5 sd) from the EKF.
        # max area stays 1.0: the two 1.12-1.13 m2 blobs (a mat is 0.65) were the furthest off (0.69, 0.76 m)
        self.fuse_gate = (P('fuse_max_range', 2.5), P('fuse_min_fill', 0.6),
                          (P('fuse_min_area', 0.3), P('fuse_max_area', 1.0)))
        # 'at the mat' (floor just ahead is mat) into the EKF: off. It takes the strip ahead as the mat centre, ~0.4 m
        # off (9 Dec: y 4.68-4.78 vs 4.18-4.32), and at the start the EKF already has the start pose
        self.fuse_on_mat = P('fuse_on_mat', False)
        agree_n, agree_window, agree_spread = P('agree_n', 3), P('agree_window', 2.5), P('agree_spread', 0.2)
        self.agree = FixAgreement(n=agree_n, window=agree_window, max_spread=agree_spread)
        self.agree_on = FixAgreement(n=agree_n, window=agree_window, max_spread=0.3)
        self.use_cones = P('cones', True)
        self.cones = load_cones(P('cones_file', ''))
        self.cone_max_range = P('cone_max_range', 4.0)
        # fuse: a fix from a cone further than cone_far_range is only used while the EKF is unsure (sd >
        # cone_far_min_sd). 9 Dec drive 1: a 3.5 m cone read 0.65 m short at the start, where the pose was known.
        self.cone_far_range, self.cone_far_min_sd = P('cone_far_range', 2.5), P('cone_far_min_sd', 0.3)
        # a cone whose tip and base distances disagree is still used from its tip alone within this range (m; 0 =
        # off). 10 Dec: the base read 0.3-1.5 m nearer than the tip on most cones past 2 m (pitch error, red lines
        # under them), so cones further than ~2 m were never clean (cone_landmarks.cone_ok)
        self.cone_tip_only_range = P('cone_tip_only_range', 2.5)
        # cone distance from the ZED's stereo depth where it has one (cone_landmarks.depth_range); off until it is
        # checked on the car (CPU: a depth image every frame, ~0.9 MB at 11 Hz)
        self.cone_depth = P('cone_depth', False)
        self.depth_msg = None
        self.agree_cone = FixAgreement(n=agree_n, window=agree_window, max_spread=agree_spread)   # (declared once)
        self.on_mat_disagree = P('on_mat_disagree', 0.9)      # m: an 'at the mat' fix is only good to ~half a mat
        self.on_mat_sd = P('on_mat_sd', 0.35)                 # m, that reset's position spread
        self.reset_interval = P('reset_interval', 5.0)
        self.fix_sd = P('fix_sd', 0.15)                       # m, the reset's position spread
        self.good_sd = P('good_sd', 0.3)                      # AMCL this sure = a pose to fall back on
        self.revive = P('revive_amcl', True)
        # the court (arena-centred map frame): a revive pose outside it is never used (10 Dec tour_150912)
        cw, cl = (float(v) for v in P('court_size', [6.38, 9.72]))
        self.court_half = (cw / 2 + 0.1, cl / 2 + 0.1)
        self.amcl_last = None                                 # (x, y, yaw, sd, monotonic time, odom_yaw then)
        cam_h = P('camera_height', 0.15)
        self.floor = load_floor(P('floor_file', '~/sar_reports/floor_calib.json'), cam_h) or FloorPlane.level(cam_h)
        self.centres = CentreEstimator()
        self.bridge = CvBridge()
        self.K, self.amcl, self.odom_yaw = None, None, None
        self.last_good = None                                 # (x, y, yaw, odom_yaw then) from a confident AMCL
        self.last_run, self.last_reset = 0.0, 0.0
        self.frames, self.seen = 0, {}
        self.busy = False                                     # an AMCL restart is under way
        self.pending = []                                     # /initialpose messages still to send
        self.amcl_active_seen, self.amcl_down, self.state_asked, self.busy_since = False, False, None, 0.0
        self.pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.amcl_state = self.create_client(ChangeState, '/amcl/change_state')
        self.amcl_get = self.create_client(GetState, '/amcl/get_state')
        # map_server: the launch respawns it too (10 Dec runs 1 and 2: a Ctrl-C reached map_server, AMCL and the
        # lifecycle manager but not the mission; AMCL respawned and waited for a map that never came, so the map ->
        # odom TF stopped and the car stood still). A respawned map_server is unconfigured: configure + activate it.
        self.revive_map = P('revive_map_server', True)
        self.map_get = self.create_client(GetState, '/map_server/get_state')
        self.map_set = self.create_client(ChangeState, '/map_server/change_state')
        self.map_active_seen, self.map_busy, self.map_busy_since, self.map_asked = False, False, 0.0, None
        self.create_subscription(CameraInfo, P('info_topic', '/zed/zed_node/rgb/camera_info'), self.on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, P('rgb_topic', '/zed/zed_node/rgb/image_rect_color'), self.on_rgb,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, P('odom_topic', '/zed/zed_node/odom'), self.on_odom, qos_profile_sensor_data)
        if self.use_cones and self.cone_depth:
            self.create_subscription(Image, P('depth_topic', '/zed/zed_node/depth/depth_registered'), self.on_depth,
                                     qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.on_amcl,
                                 QoSProfile(depth=5, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                            reliability=ReliabilityPolicy.RELIABLE))
        self.create_timer(10.0, self.status)
        self.create_timer(2.0, self.watch_amcl)
        if self.revive_map:
            self.create_timer(2.0, self.watch_map)
        self.create_timer(0.4, self.send_pending)
        # mode 'fuse': fixes to the mission's EKF
        self.fuse = self.mode == 'fuse'
        self.use_skyline = self.fuse and P('skyline', True)
        # the observation (cheap, feeds the mission's 'am I lost' check) goes out every skyline_period s; the pose
        # search (~1.5-3.8 s of CPU) only every skyline_search_ok s while the EKF is fine, and on every observation
        # while it is lost (9 Dec: the search was zone_fix's main CPU load)
        self.skyline_period = P('skyline_period', 2.0)
        self.skyline_search_ok = P('skyline_search_ok', 4.0)
        # fixes locate the colour image's camera (the ZED's left lens); the EKF and AMCL track zed_camera_link.
        # The lens in the link's frame (x forward, y left), from TF on the car 8 Dec: (-0.010, +0.060)
        self.lens_in_link = tuple(P('lens_in_link', [-0.010, 0.060]))
        self.fstate, self.fstate_rx, self.img_stamp, self.latest_msg = None, 0.0, 0.0, None
        if self.fuse:
            self.fix_pub = self.create_publisher(String, '/sar/landmark_fix', 10)
            self.obs_pub = self.create_publisher(String, '/sar/skyline_obs', 10)
            self.create_subscription(String, '/sar/fusion_state', self.on_fstate, 10)
            self.create_subscription(String, '/sar/detections', self.on_dets, 10)
            self.create_subscription(String, '/sar/learned_boards', self.on_boards, 5)
        self.dets = []                                         # recent (stamp, [(x0, x1), ...]) poster boxes
        self.hm = None
        self.hm_live, self.boards = None, []                   # + the standees the mission has placed
        if self.use_skyline:
            from sar_mission.skyline import load_heightmap
            try:
                self.hm = load_heightmap(P('heightmap_file', ''))
                threading.Thread(target=self.skyline_loop, daemon=True).start()
            except Exception as e:  # noqa: BLE001 - no height map: cones and mats only
                self.get_logger().error(f'skyline off: no height map ({e!r})')
        self.get_logger().info(f'zone_fix mode {self.mode}; zones {self.zones}; '
                               f'cones {self.cones if self.use_cones else "off"}; gate {self.gate}; floor '
                               f'{self.floor.height:.3f} m up, pitch {self.floor.pitch_down_deg:+.1f} deg')

    # ---- inputs
    def on_info(self, m):
        self.K = list(m.k)

    def on_odom(self, m):
        self.odom_yaw = yaw_of(m.pose.pose.orientation)

    def on_dets(self, m):
        """Posters the mission just recognised: their columns are skipped by the skyline (standees aren't in the
        height map)."""
        try:
            d = json.loads(m.data)
            boxes = [(min(p[0] for p in q['quad']), max(p[0] for p in q['quad'])) for q in d.get('dets', [])]
            self.dets = ([(float(d['t']), boxes)] + self.dets)[:10]
        except (ValueError, KeyError, TypeError):
            pass

    def on_boards(self, m):
        try:
            b = [tuple(map(float, v)) for v in json.loads(m.data)]
        except (ValueError, TypeError):
            return
        if b != self.boards and self.hm is not None:
            from sar_mission.skyline import add_boards
            self.boards = b
            self.hm_live = add_boards(self.hm, b) if b else None
            self.get_logger().info(f'skyline map: {len(b)} standees added')

    def on_fstate(self, m):
        try:
            self.fstate, self.fstate_rx = json.loads(m.data), time.monotonic()
        except ValueError:
            pass

    # ---- mode 'fuse'
    def fprior(self):
        """Prior for a fix: (x, y, yaw, sd, lost, hypotheses, source), from the EKF, or AMCL until the EKF runs."""
        d = self.fstate
        if d is not None and time.monotonic() - self.fstate_rx < 2.0:
            return (*d['pose'], d['std'], d['state'] == 'lost', d.get('hyps', []), 'EKF ' + d['state'])
        if self.amcl is not None:
            ax, ay, _, asd, _ = self.amcl
            yaw, src = self.prior_yaw()
            return ax, ay, yaw, asd, False, [], src
        return None

    def publish_fix(self, kind, poses, pos_std=0.0, yaw_std=0.0, note='', stamp=None):
        lx, ly = self.lens_in_link
        link = []
        for p in poses:                                # lens pose -> link pose: step back by the lens offset
            x, y, yaw = map(float, p[:3])
            c, s = math.cos(yaw), math.sin(yaw)
            link.append((x - c * lx + s * ly, y - s * lx - c * ly, yaw))
        f = Fix(self.img_stamp if stamp is None else stamp, kind, link, pos_std, yaw_std)
        self.fix_pub.publish(String(data=fix_to_json(f, note)))

    def skyline_loop(self):
        """Background: every skyline_period s, the newest frame -> observation + a pose search near the EKF."""
        from sar_mission.skyline import mask_columns, observe, search, skyline_ok
        log, last_stamp, last_search = self.get_logger(), None, 0.0
        prof = ThreadProfile('zf_skyline')       # SAR_PROFILE_S (profiling.py)
        nxt = time.monotonic()
        while rclpy.ok():
            if prof.active and prof.poll():
                log.info('skyline thread profile saved')
            # every skyline_period s from the START of the last round (9 Dec: it slept the full period after the
            # work, so while lost - up to 3 searches - a round came every ~4 s instead of every 2 s)
            nxt = max(nxt + self.skyline_period, time.monotonic() + 0.05)
            time.sleep(nxt - time.monotonic())
            m, K = self.latest_msg, self.K
            if m is None or K is None:
                continue
            stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if stamp == last_stamp:
                continue
            last_stamp = stamp
            try:
                t0 = time.monotonic()
                bgr = self.bridge.imgmsg_to_cv2(m, desired_encoding='bgr8')
                obs = observe(bgr, K, self.floor)
                boxes = [b for t, bs in self.dets if abs(t - stamp) < 0.3 for b in bs]
                masked = 0
                if boxes:
                    obs, masked = mask_columns(obs, boxes)
                self.obs_pub.publish(String(data=obs_to_json(stamp, obs, K, self.floor)))
                pr = self.fprior()
                if pr is None or obs.n_valid < 10:
                    continue
                if not pr[4] and pr[6].startswith('EKF') and time.monotonic() - last_search < self.skyline_search_ok:
                    continue                          # the EKF is fine: search every skyline_search_ok s
                last_search = time.monotonic()
                seeds = [tuple(pr[:3])] + ([tuple(h[:3]) for h in pr[5][:2]] if pr[4] else [])
                found, notes = [], []
                for sd in seeds:
                    r = search(self.hm_live or self.hm, obs, sd, K, self.floor)
                    ok, why = skyline_ok(r)
                    notes.append(why if not ok else f"({r['x']:+.2f}, {r['y']:+.2f}) yaw {math.degrees(r['yaw']):+.0f} "
                                                    f"{r['score']:.1f} px vs {r['runner_up']:.1f}")
                    if ok and not any(math.dist((r['x'], r['y']), q[:2]) < 0.1 for q in found):
                        found.append((r['x'], r['y'], r['yaw']))
                if found:
                    self.publish_fix('skyline', found, stamp=stamp)
                self.seen['skyline'] = self.seen.get('skyline', 0) + len(found)
                log.info(f'SKYLINE {obs.n_valid} columns{f" ({masked} behind posters skipped)" if masked else ""}, {len(seeds)} search(es) in {time.monotonic() - t0:.1f} s '
                         f'[prior: {pr[6]}]: ' + ' | '.join(notes))
            except Exception as e:  # noqa: BLE001 - never kill the thread
                log.error(f'skyline failed: {e!r}', throttle_duration_sec=10.0)

    def on_amcl(self, m):
        p, c = m.pose.pose, m.pose.covariance
        self.amcl = (p.position.x, p.position.y, yaw_of(p.orientation), math.sqrt(max(c[0], c[7], 0.0)),
                     math.sqrt(max(c[35], 0.0)))
        self.amcl_last = (self.amcl[0], self.amcl[1], self.amcl[2], self.amcl[3], time.monotonic(), self.odom_yaw)
        if self.amcl[3] <= self.good_sd and self.amcl[4] <= math.radians(15) and self.odom_yaw is not None:
            self.last_good = (self.amcl[0], self.amcl[1], self.amcl[2], self.odom_yaw)

    def prior_yaw(self):
        """AMCL's heading if it is sure of it, else the last sure heading + the odometry's turn since."""
        ax, ay, ayaw, asd, ayaw_sd = self.amcl
        if asd <= self.gate['max_sd'] and ayaw_sd <= math.radians(20):
            return ayaw, 'AMCL'
        if self.last_good is not None and self.odom_yaw is not None:
            return wrap(self.last_good[2] + self.odom_yaw - self.last_good[3]), 'last good AMCL + odom'
        return ayaw, 'AMCL (unsure)'

    # ---- per frame
    def on_rgb(self, m):
        now = time.monotonic()
        self.latest_msg = m                           # for the skyline thread
        if self.K is None or now - self.last_run < self.period:
            return
        self.last_run = now
        self.img_stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        bgr = self.bridge.imgmsg_to_cv2(m, desired_encoding='bgr8')
        self.frames += 1
        rng = max(self.gate['max_range'], self.fuse_gate[0]) if self.fuse else self.gate['max_range']
        sightings, on = analyse_frame(bgr, self.K, self.floor, colours=self.colours, max_range=rng + 1.0)
        used = [self.on_sighting(s, now) for s in sightings]
        if on is not None and not any(used):          # a clean whole-mat fix beats 'at the mat'
            self.on_mat(on, now)
        elif on is None:
            self.agree_on.clear()
        if self.use_cones:
            cones = detect_cones(bgr, self.K, self.floor)
            if cones and self.depth_msg is not None:
                cones = self.cones_with_depth(cones, bgr.shape[1])
            self.on_cones(cones, now)

    def on_depth(self, m):
        self.depth_msg = m                            # converted only when a cone is in view

    def cones_with_depth(self, cones, img_w):
        """Cone sightings moved to their stereo distance, where the depth image is from (about) the same moment."""
        m = self.depth_msg
        if abs(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 - self.img_stamp) > 0.15:
            return cones
        try:
            depth = self.bridge.imgmsg_to_cv2(m, desired_encoding='passthrough')
            scale = depth.shape[1] / img_w
            return [with_depth(c, depth_range(c, depth, self.K, self.floor, scale)) for c in cones]
        except Exception as e:  # noqa: BLE001 - a bad depth frame: keep the image-row distances
            self.get_logger().warn(f'cone depth failed: {e}', throttle_duration_sec=10.0)
            return cones

    def on_sighting(self, s, now) -> bool:   # (not "handle": that is rclpy Node's own attribute). True = clean
        self.seen[s.colour] = self.seen.get(s.colour, 0) + 1
        log = self.get_logger()
        seen = (f'ZONE {s.colour}: {s.fwd:+.2f} fwd {s.left:+.2f} left ({s.range:.2f} m), {s.area_m2:.2f} m2, '
                f'fill {s.fill:.2f}, {"whole" if s.complete else "cut off"}')
        if self.fuse:
            pr = self.fprior()
            if pr is None:
                log.info(seen + ' | no prior yet (EKF / AMCL)')
                return False
            x, y, yaw, from_edges = car_pose_from_sighting(s, self.zones[s.colour], pr[2])
            clean, why = clean_sighting(s, *self.fuse_gate)
            sd = mat_fix_std(s.range)
            if clean:
                self.publish_fix('mat', [(x, y, yaw)], sd, math.radians(8) if from_edges else math.radians(15),
                                 s.colour)
            log.info(f'{seen} | fix ({x:+.2f}, {y:+.2f}) yaw {math.degrees(yaw):+.0f} [prior: {pr[6]}] | '
                     + (f'-> EKF (sd {sd:.2f} m)' if clean else f'not used: {why}'))
            return clean
        if self.amcl is None:
            log.info(seen + ' | no AMCL pose yet')
            return False
        ax, ay, ayaw, asd, _ = self.amcl
        prior, prior_src = self.prior_yaw()
        x, y, yaw, from_edges = car_pose_from_sighting(s, self.zones[s.colour], prior)
        action, why = reset_decision((ax, ay), asd, (x, y), s, **self.gate)
        clean, _ = clean_sighting(s, self.gate['max_range'], self.gate['min_fill'], self.gate['area_range'])
        zx, zy = implied_zone_centre(s, (ax, ay), ayaw)
        if clean and self.centres.add(s.colour, (zx, zy), asd):
            seen += f' | {s.colour} centre by AMCL ({zx:+.2f}, {zy:+.2f})'
        agreed = self.agree.add(now, s.colour, x, y, yaw) if clean else None   # (it keeps colours apart)
        log.info(f'{seen} | fix ({x:+.2f}, {y:+.2f}) yaw {math.degrees(yaw):+.0f}{" (edges)" if from_edges else ""}'
                 f' [prior: {prior_src}] | AMCL ({ax:+.2f}, {ay:+.2f}) yaw {math.degrees(ayaw):+.0f} sd {asd:.2f} | '
                 f'{action.upper() if action != "keep" else "keep"}: {why}'
                 f'{"" if action == "keep" or agreed else " (waiting for agreeing frames)"}')
        if agreed is not None:
            self.act(action, agreed, f'the {s.colour} mat', self.fix_sd,
                     math.radians(8) if from_edges else math.radians(15), now)
        return clean

    def on_mat(self, on, now):
        """The floor just ahead is mat: the car is at that zone. Only good to about half a mat."""
        seen = f'AT {on.colour} mat ({on.fraction:.0%} of the floor just ahead)'
        if self.fuse:
            pr = self.fprior()
            if not getattr(self, 'fuse_on_mat', False):
                self.get_logger().info(seen + ' | not used (fuse_on_mat off: ~0.4 m biased)', throttle_duration_sec=5.0)
                return
            if pr is not None:
                x, y = car_pose_on_mat(on, self.zones[on.colour], pr[2])
                self.publish_fix('mat', [(x, y, pr[2])], self.on_mat_sd, math.radians(15), 'at ' + on.colour)
                self.get_logger().info(f'{seen} | fix ({x:+.2f}, {y:+.2f}) [prior: {pr[6]}] -> EKF')
            return
        if self.amcl is None:
            self.get_logger().info(seen + ' | no AMCL pose yet')
            return
        ax, ay, ayaw, asd, _ = self.amcl
        prior, prior_src = self.prior_yaw()
        x, y = car_pose_on_mat(on, self.zones[on.colour], prior)
        action, why = on_mat_decision((ax, ay), asd, (x, y), self.on_mat_disagree, self.gate['max_lost_sd'])
        agreed = self.agree_on.add(now, on.colour, x, y, prior)
        self.get_logger().info(f'{seen} | fix ({x:+.2f}, {y:+.2f}) yaw {math.degrees(prior):+.0f} [prior: {prior_src}]'
                               f' | AMCL ({ax:+.2f}, {ay:+.2f}) sd {asd:.2f} | '
                               f'{action.upper() if action != "keep" else "keep"}: {why}'
                               f'{"" if action == "keep" or agreed else " (waiting for agreeing frames)"}')
        if agreed is not None:
            self.act(action, agreed, f'being at the {on.colour} mat', self.on_mat_sd, math.radians(15), now)

    def on_cones(self, sightings, now):
        """Red cones in view: match them to the mapped cones and locate the car from them."""
        if not sightings:
            return
        self.seen['cone'] = self.seen.get('cone', 0) + len(sightings)
        log = self.get_logger()
        good, notes = [], []
        for s in sightings:
            ok, why = cone_ok(s, self.cone_max_range, tip_only_range=self.cone_tip_only_range)
            dr = f' stereo {s.depth_range:.2f}' if math.isfinite(s.depth_range) else ''
            tip = ok and why.startswith('clean (tip only')
            notes.append(f'{s.range:.2f} m at {math.degrees(s.bearing):+.0f} deg '
                         f'(tip {s.range_top:.2f} base {s.range_base:.2f}{dr})'
                         f'{": tip only" if tip else "" if ok else ": " + why}')
            if ok:
                good.append(tip_only(s) if tip else s)
        seen = f'CONES {len(good)}/{len(sightings)} clean: ' + '; '.join(notes)
        if not good:
            log.info(seen)
            return
        if self.fuse:
            return self.fuse_cones(good, seen)
        if self.amcl is None:
            log.info(seen + ' | no AMCL pose yet')
            return
        ax, ay, ayaw, asd, _ = self.amcl
        prior, prior_src = self.prior_yaw()
        # two or more cones: every assignment whose spacing fits the map; AMCL only picks between the fits
        two = localise_from_cones(good, self.cones, (ax, ay, prior)) if len(good) >= 2 else None
        if two is not None:
            x, y, yaw, rms, m = two
            from_cones = True
        else:
            m = match_cones(good, (ax, ay, prior), self.cones, pos_sd=min(asd, 1.0))
            if not m:
                log.info(seen + f' | no mapped cone where AMCL ({ax:+.2f}, {ay:+.2f}) puts them')
                return
            if len(m) >= 2 and not pairs_consistent(m):
                log.info(seen + f' | {", ".join(n for _, n, _ in m)}: spacing does not match the map, not used')
                return
            if asd > self.gate['max_sd'] and len(m) < 2:
                log.info(seen + f' | only {m[0][1]} with AMCL unsure (sd {asd:.2f}): need two cones')
                return
            x, y, yaw, from_cones, rms = pose_from_cones(m, prior)
        names = ', '.join(n for _, n, _ in m)
        action, why = cone_decision((ax, ay), asd, (x, y), len(m), rms, self.gate['max_sd'],
                                    self.gate['max_disagree'], self.gate['max_lost_sd'])
        agreed = self.agree_cone.add(now, names, x, y, yaw)
        log.info(f'{seen} | {names}: fix ({x:+.2f}, {y:+.2f}) yaw {math.degrees(yaw):+.0f}'
                 f'{" (cones)" if from_cones else ""} rms {rms:.2f} [prior: {prior_src}] | AMCL ({ax:+.2f}, '
                 f'{ay:+.2f}) yaw {math.degrees(ayaw):+.0f} sd {asd:.2f} | '
                 f'{action.upper() if action != "keep" else "keep"}: {why}'
                 f'{"" if action == "keep" or agreed else " (waiting for agreeing frames)"}')
        if agreed is not None:
            self.act(action, agreed, f'cones {names}', self.fix_sd if len(m) >= 2 else 0.25,
                     math.radians(6) if from_cones else math.radians(15), now)

    def fuse_cones(self, good, seen):
        """Mode 'fuse': cone fixes for the EKF. 2+ cones: every spacing-consistent fit near the EKF pose or a
        hypothesis. 1 cone: matched within the EKF's spread; while lost, one candidate per mapped cone."""
        log, pr = self.get_logger(), self.fprior()
        if pr is None:
            log.info(seen + ' | no prior yet (EKF / AMCL)')
            return
        x0, y0, yaw0, sd, lost, hyps, src = pr
        far = [s for s in good if s.range > self.cone_far_range and not math.isfinite(s.depth_range)]
        if far and not lost and sd < self.cone_far_min_sd:
            good = [s for s in good if s not in far]
            if not good:
                log.info(seen + f' | only cones > {self.cone_far_range:.1f} m and the EKF is sure (sd {sd:.2f} m):'
                         ' not used')
                return
        if len(good) >= 2:
            fits = []
            for prior in [(x0, y0, yaw0)] + [tuple(h[:3]) for h in hyps[:3]]:
                r = localise_from_cones(good, self.cones, prior)
                if r and not any(math.dist(r[:2], q[:2]) < 0.1 for q in fits):
                    fits.append(r)
            if fits:
                ps, ys = cone_fix_std(fits[0][4])          # 9 Dec: trust far cones less (range error ~ r^2)
                self.publish_fix('cones', [f[:3] for f in fits], ps, ys, note=', '.join(n for _, n, _ in fits[0][4]))
                log.info(seen + f' [prior: {src}] | ' + ' or '.join(
                    f"{', '.join(n for _, n, _ in f[4])}: ({f[0]:+.2f}, {f[1]:+.2f}) yaw {math.degrees(f[2]):+.0f} "
                    f"rms {f[3]:.2f}" for f in fits) + f' -> EKF (sd {ps:.2f} m, {math.degrees(ys):.0f} deg)')
                return
            log.info(seen + ' | spacing matches no part of the map: not used')
            return
        if lost:
            cands = [pose_from_cones([(good[0], n, xy)], yaw0)[:3] for n, xy in self.cones.items()]
            ps, ys = cone_fix_std([(good[0], '', (0.0, 0.0))])
            self.publish_fix('cone', cands, ps, ys, note='any cone (lost)')
            log.info(seen + f' [prior: {src}] | lost: {len(cands)} candidates -> EKF')
            return
        m = match_cones(good, (x0, y0, yaw0), self.cones, pos_sd=max(0.3, min(sd, 1.0)))
        if not m:
            log.info(seen + f' | no mapped cone where the EKF ({x0:+.2f}, {y0:+.2f}) puts it')
            return
        x, y, yaw, _, _ = pose_from_cones(m[:1], yaw0)
        ps, ys = cone_fix_std(m[:1])
        self.publish_fix('cone', [(x, y, yaw)], ps, ys, note=m[0][1])
        log.info(seen + f' [prior: {src}] | {m[0][1]}: ({x:+.2f}, {y:+.2f}) -> EKF (sd {ps:.2f} m)')

    def act(self, action, agreed, what, fix_sd, yaw_sd, now):
        """Carry out a reset / restart decision (mode reset only, rate-limited, not during a restart)."""
        if action == 'keep' or self.mode != 'reset' or self.busy or now - self.last_reset < self.reset_interval:
            return
        self.last_reset = now
        self.agree.clear()
        self.agree_on.clear()
        self.agree_cone.clear()
        fx, fy, fyaw = agreed
        if action == 'restart':
            self.get_logger().warn(f'AMCL lost: restarting it, then setting it from {what}: '
                                   f'({fx:+.2f}, {fy:+.2f}) yaw {math.degrees(fyaw):+.0f}')
            self.run_transitions(RESTART, (fx, fy, fyaw, yaw_sd, fix_sd), 'restart')
        else:
            self.get_logger().warn(f'AMCL reset from {what}: ({fx:+.2f}, {fy:+.2f}) yaw {math.degrees(fyaw):+.0f}')
            self.queue_pose(fx, fy, fyaw, yaw_sd, 1, fix_sd)

    # ---- AMCL lifecycle: restart its filter, or bring a respawned AMCL back
    def run_transitions(self, ids, pose, what):
        if not self.amcl_state.service_is_ready():
            self.get_logger().error(f'AMCL {what}: /amcl/change_state not available')
            return
        self.busy, self.busy_since = True, time.monotonic()
        self.amcl = None
        self._next_transition(list(ids), pose, what)

    def _next_transition(self, ids, pose, what):
        if not ids:
            self.busy = False
            self.get_logger().warn(f'AMCL {what} done' + (f'; pose ({pose[0]:+.2f}, {pose[1]:+.2f}) '
                                                          f'yaw {math.degrees(pose[2]):+.0f}' if pose else ''))
            if pose:
                self.queue_pose(*pose[:4], 3, pose[4])
            return
        req = ChangeState.Request()
        req.transition.id = ids[0]
        fut = self.amcl_state.call_async(req)
        fut.add_done_callback(lambda f: self._transition_done(f, ids, pose, what))

    def _transition_done(self, fut, ids, pose, what):
        ok = fut.result() is not None and fut.result().success
        if not ok and ids[0] in (Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE):
            self.busy = False
            self.get_logger().error(f'AMCL {what}: transition {ids[0]} failed; AMCL may be inactive')
            return
        self._next_transition(ids[1:], pose, what)     # deactivate/cleanup may fail harmlessly (already there)

    def watch_amcl(self):
        """Every 2 s ask AMCL for its lifecycle state. Unconfigured after having been active = it died and the launch
        respawned it: configure + activate it and give it its last confident pose. (Asking the state, not looking
        for the node name: a dead node can stay listed for ~20 s, longer than the 2 s respawn.)"""
        now = time.monotonic()
        if self.busy:
            if now - self.busy_since > 15.0:
                self.busy = False
                self.get_logger().error('AMCL lifecycle change got no answer in 15 s; giving up on it')
            return
        if self.state_asked is not None:
            if now - self.state_asked < 3.0:
                return
            self.state_asked = None                    # no answer: ask again
            if self.amcl_active_seen and not self.amcl_down:
                self.amcl_down = True
                self.amcl = None
                self.get_logger().error('AMCL is not answering (died?)')
        if not self.amcl_get.service_is_ready():
            return
        self.state_asked = now
        self.amcl_get.call_async(GetState.Request()).add_done_callback(self._on_amcl_state)

    def _on_amcl_state(self, fut):
        self.state_asked = None
        r = fut.result()
        if r is None:
            return
        sid = r.current_state.id
        if sid == State.PRIMARY_STATE_ACTIVE:
            if self.amcl_down:
                self.get_logger().warn('AMCL active again')
            self.amcl_active_seen, self.amcl_down = True, False
        elif sid == State.PRIMARY_STATE_UNCONFIGURED and self.amcl_active_seen and self.revive and not self.busy:
            # the mission's fused pose if it is fresh and not lost, else the last confident AMCL pose (10 Dec run 1:
            # that one was minutes old and the revived AMCL sat 4.8 m off for the rest of the run)
            la = self.amcl_last
            last_amcl = None if la is None else (la[0], la[1], la[2], la[3], time.monotonic() - la[4], la[5])
            hx, hy = self.court_half
            pose, src = revive_pose(self.fstate, time.monotonic() - self.fstate_rx, self.last_good, self.odom_yaw,
                                    self.fix_sd, last_amcl=last_amcl,
                                    on_court=lambda x, y: abs(x) <= hx and abs(y) <= hy)
            self.get_logger().warn('AMCL is unconfigured after having been active (respawned): configuring + '
                                   f'activating it; pose from {src}')
            self.amcl = None
            self.run_transitions(REVIVE, pose, 'revive')

    def watch_map(self):
        """Every 2 s ask map_server for its lifecycle state; unconfigured after having been active = respawned:
        configure + activate it, so AMCL gets its map again."""
        now = time.monotonic()
        if self.map_busy:
            if now - self.map_busy_since > 15.0:
                self.map_busy = False
                self.get_logger().error('map_server lifecycle change got no answer in 15 s; will try again')
            return
        if self.map_asked is not None and now - self.map_asked < 3.0:
            return
        self.map_asked = None
        if not self.map_get.service_is_ready():
            return
        self.map_asked = now
        self.map_get.call_async(GetState.Request()).add_done_callback(self._on_map_state)

    def _on_map_state(self, fut):
        self.map_asked = None
        r = fut.result()
        if r is None:
            return
        sid = r.current_state.id
        if sid == State.PRIMARY_STATE_ACTIVE:
            if not self.map_active_seen:
                self.map_active_seen = True
        elif sid == State.PRIMARY_STATE_UNCONFIGURED and self.map_active_seen and not self.map_busy:
            if not self.map_set.service_is_ready():
                return
            self.get_logger().warn('map_server is unconfigured after having been active (respawned): configuring + '
                                   'activating it')
            self.map_busy, self.map_busy_since = True, time.monotonic()
            self._map_transition(list(REVIVE))

    def _map_transition(self, ids):
        if not ids:
            self.map_busy = False
            self.get_logger().warn('map_server revive done: AMCL gets its map again')
            return
        req = ChangeState.Request()
        req.transition.id = ids[0]

        def done(f, rest=ids[1:]):
            if f.result() is None or not f.result().success:
                self.map_busy = False
                self.get_logger().error(f'map_server revive: transition {ids[0]} failed')
                return
            self._map_transition(rest)
        self.map_set.call_async(req).add_done_callback(done)

    # ---- output
    def queue_pose(self, x, y, yaw, yaw_sd, times, fix_sd=None):
        self.pending = [(x, y, yaw, yaw_sd, self.fix_sd if fix_sd is None else fix_sd)] * times
        self.send_pending()

    def send_pending(self):
        if not self.pending:
            return
        x, y, yaw, yaw_sd, fix_sd = self.pending.pop(0)
        m = PoseWithCovarianceStamped()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x, m.pose.pose.position.y = float(x), float(y)
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        cov = np.zeros(36)
        cov[0] = cov[7] = fix_sd ** 2
        cov[35] = yaw_sd ** 2
        m.pose.covariance = cov.tolist()
        self.pub.publish(m)

    def status(self):
        est = self.centres.estimates()
        self.get_logger().info(f'{self.frames} frames checked in 10 s (camera_info {"ok" if self.K else "MISSING"}, '
                               f'AMCL {"ok" if self.amcl else "none"}); mats / cones seen: {self.seen or "none"}'
                               + (f'; mat centres measured: {est}' if est else ''))
        self.frames, self.seen = 0, {}
        if est:
            try:
                os.makedirs(os.path.dirname(self.centres_out), exist_ok=True)
                with open(self.centres_out, 'w') as f:
                    json.dump(est, f, indent=1)
            except OSError as e:
                self.get_logger().warn(f'could not write {self.centres_out}: {e}')


def main():
    rclpy.init()
    node = ZoneFix()
    prof = ThreadProfile('zf_main')              # SAR_PROFILE_S: cProfile the ROS callbacks (profiling.py)
    if prof.active:
        node.create_timer(1.0, prof.poll)
    rclpy.spin(node)


if __name__ == '__main__':
    main()
