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
Heading prior for the fix: AMCL's heading while it is confident; otherwise the last confident AMCL heading plus
how far the odometry has turned since (the mats only give heading modulo 90 deg).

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
import time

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

from sar_mission.depth_scan import FloorPlane, load_floor
from sar_mission.zone_landmarks import (CentreEstimator, FixAgreement, analyse_frame, car_pose_from_sighting,
                                        car_pose_on_mat, clean_sighting, implied_zone_centre, load_zone_centres,
                                        on_mat_decision, reset_decision, wrap)


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


RESTART = [Transition.TRANSITION_DEACTIVATE, Transition.TRANSITION_CLEANUP, Transition.TRANSITION_CONFIGURE,
           Transition.TRANSITION_ACTIVATE]
REVIVE = [Transition.TRANSITION_CONFIGURE, Transition.TRANSITION_ACTIVATE]


class ZoneFix(Node):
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
        agree_n, agree_window = P('agree_n', 3), P('agree_window', 2.5)
        self.agree = FixAgreement(n=agree_n, window=agree_window, max_spread=P('agree_spread', 0.2))
        self.agree_on = FixAgreement(n=agree_n, window=agree_window, max_spread=0.3)
        self.on_mat_disagree = P('on_mat_disagree', 0.9)      # m: an 'at the mat' fix is only good to ~half a mat
        self.on_mat_sd = P('on_mat_sd', 0.35)                 # m, that reset's position spread
        self.reset_interval = P('reset_interval', 5.0)
        self.fix_sd = P('fix_sd', 0.15)                       # m, the reset's position spread
        self.good_sd = P('good_sd', 0.3)                      # AMCL this sure = a pose to fall back on
        self.revive = P('revive_amcl', True)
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
        self.create_subscription(CameraInfo, P('info_topic', '/zed/zed_node/rgb/camera_info'), self.on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(Image, P('rgb_topic', '/zed/zed_node/rgb/image_rect_color'), self.on_rgb,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, P('odom_topic', '/zed/zed_node/odom'), self.on_odom, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self.on_amcl,
                                 QoSProfile(depth=5, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                            reliability=ReliabilityPolicy.RELIABLE))
        self.create_timer(10.0, self.status)
        self.create_timer(2.0, self.watch_amcl)
        self.create_timer(0.4, self.send_pending)
        self.get_logger().info(f'zone_fix mode {self.mode}; zones {self.zones}; gate {self.gate}; floor '
                               f'{self.floor.height:.3f} m up, pitch {self.floor.pitch_down_deg:+.1f} deg')

    # ---- inputs
    def on_info(self, m):
        self.K = list(m.k)

    def on_odom(self, m):
        self.odom_yaw = yaw_of(m.pose.pose.orientation)

    def on_amcl(self, m):
        p, c = m.pose.pose, m.pose.covariance
        self.amcl = (p.position.x, p.position.y, yaw_of(p.orientation), math.sqrt(max(c[0], c[7], 0.0)),
                     math.sqrt(max(c[35], 0.0)))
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
        if self.K is None or now - self.last_run < self.period:
            return
        self.last_run = now
        bgr = self.bridge.imgmsg_to_cv2(m, desired_encoding='bgr8')
        self.frames += 1
        sightings, on = analyse_frame(bgr, self.K, self.floor, colours=self.colours,
                                      max_range=self.gate['max_range'] + 1.0)
        used = [self.on_sighting(s, now) for s in sightings]
        if on is not None and not any(used):          # a clean whole-mat fix beats 'at the mat'
            self.on_mat(on, now)
        elif on is None:
            self.agree_on.clear()

    def on_sighting(self, s, now) -> bool:   # (not "handle": that is rclpy Node's own attribute). True = clean
        self.seen[s.colour] = self.seen.get(s.colour, 0) + 1
        log = self.get_logger()
        seen = (f'ZONE {s.colour}: {s.fwd:+.2f} fwd {s.left:+.2f} left ({s.range:.2f} m), {s.area_m2:.2f} m2, '
                f'fill {s.fill:.2f}, {"whole" if s.complete else "cut off"}')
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

    def act(self, action, agreed, what, fix_sd, yaw_sd, now):
        """Carry out a reset / restart decision (mode reset only, rate-limited, not during a restart)."""
        if action == 'keep' or self.mode != 'reset' or self.busy or now - self.last_reset < self.reset_interval:
            return
        self.last_reset = now
        self.agree.clear()
        self.agree_on.clear()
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
            pose = None
            if self.last_good is not None:
                yaw = self.last_good[2]
                if self.odom_yaw is not None:          # it may have turned since
                    yaw = wrap(yaw + self.odom_yaw - self.last_good[3])
                pose = (self.last_good[0], self.last_good[1], yaw, math.radians(15), self.fix_sd)
            self.get_logger().warn('AMCL is unconfigured after having been active (respawned): configuring + '
                                   'activating it' + ('' if pose else '; no confident pose to give it'))
            self.amcl = None
            self.run_transitions(REVIVE, pose, 'revive')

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
                               f'AMCL {"ok" if self.amcl else "none"}); mats seen: {self.seen or "none"}'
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
    rclpy.spin(ZoneFix())


if __name__ == '__main__':
    main()
