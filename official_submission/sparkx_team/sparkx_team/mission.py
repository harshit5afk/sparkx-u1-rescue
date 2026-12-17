"""TEAM FILE 3 of 4 - mission.py

Full autonomous Search-and-Rescue state machine for SparkX (Rules v1.6):
  - Frontier exploration on SLAM /map with obstacle clearance + periodic 57-deg thermal/ArUco street sweeps
  - Stand-off approach (> 2.0 m) -> roll into 2.0 m -> >= 2.2 s stationary dwell -> ReportSurvivor within 10 s window
  - Clue-led search areas (<= 8 m, max 1 jump) via sparkx_team.memory.resolve (+50 Clue Bonus)
  - Anti-idle (60 s) & aftershock recovery, time-reserved Return to Base (<= 3.0 m), SubmitMissionRecord -> EndMission
"""
import json
import math

import cv2
import numpy as np
import rclpy
import tf2_ros
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from sparkx_interfaces.msg import (
    BehaviorState, ClueArray, ClueStatus, Hint, MissionEvent, MissionStatus, SemanticMap, SemanticObject
)
from sparkx_interfaces.srv import EndMission, GetMissionInfo, ReportSurvivor, SubmitMissionRecord
from sparkx_team.memory import resolve

RUNNING = MissionStatus.RUNNING


class Mission(Node):
    def __init__(self):
        super().__init__('sparkx_mission')
        self.demo = bool(self.declare_parameter('demo', False).value)
        self.standoff_m = float(self.declare_parameter('standoff_m', 2.35).value)
        self.report_dist_m = float(self.declare_parameter('report_dist_m', 1.55).value)
        self.dwell_extra_s = float(self.declare_parameter('dwell_extra_s', 0.45).value)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)

        # ---- Referee subscriptions & clients
        self.status = None
        self.info = None
        self.hints = {}                 # hint_id -> Hint
        self.clue_cache = {}            # hint_id -> dict(status, center, radius, jumps, note, matched_id)
        self.rescue_order = []          # official referee survivor_ids
        self.latest_snapshot = None

        self.create_subscription(MissionStatus, '/sparkx/mission/status', self.on_status, 5)
        self.create_subscription(MissionEvent, '/sparkx/mission/events', self.on_event, 20)
        self.create_subscription(
            Hint, '/sparkx/mission/hints', self.on_hint,
            QoSProfile(depth=50, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        )
        self.create_subscription(CompressedImage, '/perception/snapshot', lambda m: setattr(self, 'latest_snapshot', m), 2)

        self.cli_info = self.create_client(GetMissionInfo, '/sparkx/mission/get_info')
        self.cli_report = self.create_client(ReportSurvivor, '/sparkx/mission/report_survivor')
        self.cli_submit = self.create_client(SubmitMissionRecord, '/sparkx/mission/submit_record')
        self.cli_end = self.create_client(EndMission, '/sparkx/mission/end')

        # ---- Own stack topics
        self.grid = None
        self.objects = []
        self.create_subscription(OccupancyGrid, '/map', lambda m: setattr(self, 'grid', m), latched)
        self.create_subscription(SemanticMap, '/team/semantic_map', lambda m: setattr(self, 'objects', list(m.objects)), 5)
        self.tf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf, self)

        # ---- Publishers & Nav2 action client
        self.pub_state = self.create_publisher(BehaviorState, '/team/behavior_state', 5)
        self.pub_clues = self.create_publisher(ClueArray, '/team/clues', 5)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 5)
        self.pub_mem_upd = self.create_publisher(String, '/team/memory/update', 10)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.nav_handle = None
        self.nav_result = None

        # ---- State machine bookkeeping
        self.state, self.detail, self.target = 'WAIT_START', '', (0.0, 0.0)
        self.busy = False
        self.state_entered_s = 0.0
        self.last_report_s = -10.0

        self.active_survivor_id = None
        self.survivor_attempts = {}     # object.id -> attempt count
        self.survivor_cooldowns = {}    # object.id -> elapsed_s until retry
        self.done_survivor_oids = set() # synchronous guard against async semantic_map lag
        self.rescued_centers = []       # list of (x, y) already confirmed rescued
        self.dwell_started_s = None

        self.active_clue_id = None
        self.clue_waypoints = []
        self.clue_wp_idx = 0

        self.active_frontier = None
        self.failed_targets = []        # list of (x, y, expire_elapsed_s)
        self.visited_points = []
        self.last_sweep_pose = None
        self.last_move_pose = None
        self.last_move_s = 0.0
        self.goal_sent_s = 0.0
        self.submitted_record = False

        self.create_timer(0.5, self.step)
        self.get_logger().info('sparkx_mission ready (autonomous search, rescue, clue-following & return).')

    # ------------------------------------------------------------------ Referee callbacks
    def on_status(self, msg):
        self.status = msg

    def on_event(self, msg):
        self.get_logger().info(f'referee event {msg.type}: {msg.description} ({msg.score_delta:+d})')
        if msg.type == MissionEvent.AFTERSHOCK:
            # Clear temporary failed frontiers so Nav2 replans around newly blocked roads
            self.failed_targets = []
            if self.state in ('EXPLORE_NAV', 'FOLLOW_CLUE'):
                self.cancel_navigation()
                self.active_frontier = None
                self.set_state('EXPLORE_PLAN', 'replanning after aftershock')

    def on_hint(self, hint):
        if hint.hint_id not in self.hints:
            self.hints[hint.hint_id] = hint
            self.clue_cache[hint.hint_id] = {
                'status': ClueStatus.LANDMARK_UNKNOWN,
                'center': (0.0, 0.0),
                'radius': 8.0,
                'jumps': 0,
                'note': 'waiting for marker/landmark',
            }
            self.get_logger().info(f'clue {hint.hint_id}: {hint.text}')

    def _sim_elapsed(self) -> float:
        return float(self.status.elapsed_s) if self.status is not None else 0.0

    def _update_clues(self):
        """Resolve unseen clues continuously before approaching them (+50 CLUE_BONUS)."""
        start_h = float(self.info.start_heading_enu_rad) if self.info is not None else 0.0
        for hid, hint in self.hints.items():
            c = self.clue_cache.get(hid)
            if c is None or c['status'] in (ClueStatus.RESOLVED, ClueStatus.FAILED):
                continue
            res = resolve(hint, self.objects, start_h)
            if res is None:
                continue
            cx, cy, rad = res
            rad = min(float(rad), 8.0)
            if c['status'] != ClueStatus.SEARCHING:
                c['status'] = ClueStatus.SEARCHING
                c['center'] = (cx, cy)
                c['radius'] = rad
                c['note'] = f'resolved around marker {hint.marker_id}' if hint.marker_id >= 0 else 'resolved from landmark'
            else:
                # Rules v1.6: only 1 centre jump > 3m allowed per clue
                ox, oy = c['center']
                if math.hypot(cx - ox, cy - oy) > 3.0:
                    if c['jumps'] < 1:
                        c['jumps'] += 1
                        c['center'] = (cx, cy)
                        c['radius'] = rad
                else:
                    c['center'] = (cx, cy)
                    c['radius'] = rad

    def clue_statuses(self):
        out = []
        for hid in self.hints:
            c = self.clue_cache.get(hid, {})
            cs = ClueStatus()
            cs.hint_id = hid
            cs.status = c.get('status', ClueStatus.PENDING)
            cs.search_center.x = float(c.get('center', (0.0, 0.0))[0])
            cs.search_center.y = float(c.get('center', (0.0, 0.0))[1])
            cs.search_radius_m = float(c.get('radius', 8.0))
            cs.note = str(c.get('note', ''))
            out.append(cs)
        return out

    # ------------------------------------------------------------------ Referee service calls
    def ask_info(self):
        if not self.cli_info.service_is_ready():
            return
        self.busy = True
        self.cli_info.call_async(GetMissionInfo.Request()).add_done_callback(self._on_info)

    def _on_info(self, future):
        self.busy = False
        self.info = future.result()
        i = self.info
        self.get_logger().info(
            f'mission info: world={i.world_name}, limit={i.time_limit_s:.0f}s, rescue_r={i.rescue_radius_m}m, '
            f'dwell={i.stop_dwell_s}s, markers={i.markers_total}'
        )

    def report_survivor(self, x, y, confidence=0.9, source='thermal+depth+rgb_mlp'):
        req = ReportSurvivor.Request()
        req.estimated_position = PointStamped()
        req.estimated_position.header.frame_id = 'map'
        req.estimated_position.header.stamp = self.get_clock().now().to_msg()
        req.estimated_position.point.x, req.estimated_position.point.y = float(x), float(y)
        req.detection_source, req.confidence = source, float(confidence)
        if self.latest_snapshot is not None:
            req.evidence = self.latest_snapshot
        self.last_report_s = self._sim_elapsed()
        self.busy = True
        self.cli_report.call_async(req).add_done_callback(self.on_report)

    def _update_memory_object(self, oid: str, status: str, survivor_id: str = ''):
        m = String()
        payload = {'id': oid, 'status': status}
        if survivor_id:
            payload['survivor_id'] = survivor_id
        m.data = json.dumps(payload)
        self.pub_mem_upd.publish(m)

    def _mark_survivor_done(self, oid, survivor_id: str = '', mark_nearby_rescued: bool = False):
        if oid:
            self.done_survivor_oids.add(oid)
        obj = self._find_object(oid) if oid else None
        if mark_nearby_rescued and obj is not None:
            sx, sy = float(obj.position.x), float(obj.position.y)
            self.rescued_centers.append((sx, sy))
            for o in self.objects:
                if o.object_class == 'survivor' and math.hypot(o.position.x - sx, o.position.y - sy) <= 3.2:
                    self.done_survivor_oids.add(o.id)
                    if o.status != SemanticObject.STATUS_RESCUED:
                        self._update_memory_object(o.id, SemanticObject.STATUS_RESCUED, survivor_id)

    def on_report(self, future):
        self.busy = False
        res = future.result()
        self.get_logger().info(f'report answered ({res.result_code}): {res.message} ({res.score_delta:+d})')
        oid = self.active_survivor_id

        if res.success:
            if res.survivor_id and res.survivor_id not in self.rescue_order:
                self.rescue_order.append(res.survivor_id)
            if oid:
                self._update_memory_object(oid, SemanticObject.STATUS_RESCUED, res.survivor_id)
            self._mark_survivor_done(oid, res.survivor_id, mark_nearby_rescued=True)
            # Mark any matching SEARCHING clue as RESOLVED if we rescued inside its search circle
            obj = self._find_object(oid)
            if obj is not None:
                for c in self.clue_cache.values():
                    if c['status'] == ClueStatus.SEARCHING:
                        if math.hypot(obj.position.x - c['center'][0], obj.position.y - c['center'][1]) <= c['radius'] + 3.0:
                            c['status'] = ClueStatus.RESOLVED
                            c['note'] = f'confirmed {res.survivor_id}'
            self.active_survivor_id = None
            self.active_clue_id = None
            self.set_state('EXPLORE_PLAN', 'rescue confirmed')
            return

        # Handle specific failure codes cleanly without spamming -25/-50 penalties
        if res.result_code == ReportSurvivor.Request.NOT_STOPPED:
            self.dwell_started_s = self._sim_elapsed()
            self.set_state('STOP_DWELL', 'waiting full dwell time')
            return
        if res.result_code == ReportSurvivor.Request.RATE_LIMITED:
            self.set_state('STOP_DWELL', 'rate limit wait')
            return
        if res.result_code == ReportSurvivor.Request.ALREADY_RESCUED:
            if oid:
                self._update_memory_object(oid, SemanticObject.STATUS_RESCUED)
            self._mark_survivor_done(oid, '', mark_nearby_rescued=True)
            self.active_survivor_id = None
            self.set_state('EXPLORE_PLAN', 'already rescued')
            return

        # NO_SURVIVOR_IN_RANGE (not close enough, view blocked, or decoy/error)
        if oid:
            cnt = self.survivor_attempts.get(oid, 0) + 1
            self.survivor_attempts[oid] = cnt
            if cnt >= 2:
                self._update_memory_object(oid, SemanticObject.STATUS_REJECTED)
                self._mark_survivor_done(oid, '', mark_nearby_rescued=False)
                self.active_survivor_id = None
                self.set_state('EXPLORE_PLAN', 'rejected after max retries')
                return
            self.survivor_cooldowns[oid] = self._sim_elapsed() + 5.0
        self.set_state('APPROACH_STEP', 're-centering for clearer view')

    def submit_record(self):
        req = SubmitMissionRecord.Request()
        if self.grid is not None:
            req.map = self.grid
        req.objects = list(self.objects)
        req.clues = self.clue_statuses()
        req.rescue_order = list(self.rescue_order)
        req.record_json = json.dumps({'rescued': len(self.rescue_order)})
        self.busy = True
        self.cli_submit.call_async(req).add_done_callback(self._on_submit_done)

    def _on_submit_done(self, future):
        self.busy = False
        self.submitted_record = True
        self.get_logger().info(f'submit_record: {future.result().message}')

    def end_mission(self, reason='COMPLETED'):
        self.busy = True
        self.cli_end.call_async(EndMission.Request(reason=reason)).add_done_callback(self._on_simple_answer)

    def _on_simple_answer(self, future):
        self.busy = False
        self.get_logger().info(f'end_mission: {future.result().message}')

    # ------------------------------------------------------------------ Helpers
    def pose(self):
        try:
            t = self.tf.lookup_transform('map', 'base_link', rclpy.time.Time()).transform
        except Exception:
            return None
        q = t.rotation
        return float(t.translation.x), float(t.translation.y), math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def go_to(self, x, y, yaw=0.0):
        if not self.nav.server_is_ready():
            self.nav_result = False
            return
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        self.nav_result, self.nav_handle, self.target = None, None, (float(x), float(y))
        self.goal_sent_s = self._sim_elapsed()
        self.nav.send_goal_async(goal).add_done_callback(self._on_goal_answer)

    def _on_goal_answer(self, future):
        handle = future.result()
        if not handle or not handle.accepted:
            self.nav_result = False
            return
        self.nav_handle = handle
        handle.get_result_async().add_done_callback(
            lambda f: setattr(self, 'nav_result', f.result().status == GoalStatus.STATUS_SUCCEEDED)
        )

    def cancel_navigation(self):
        if self.nav_handle is not None:
            try:
                self.nav_handle.cancel_goal_async()
            except Exception:
                pass
            self.nav_handle = None
        self.nav_result = None

    def drive(self, v, w):
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(v), float(w)
        self.pub_cmd.publish(cmd)

    def set_state(self, state, detail=''):
        if state != self.state:
            self.get_logger().info(f'{self.state} -> {state} {detail}')
            self.state_entered_s = self._sim_elapsed()
        self.state, self.detail = state, detail

    def _find_object(self, oid):
        for o in self.objects:
            if o.id == oid:
                return o
        return None

    def _next_survivor_target(self, rx, ry):
        now_s = self._sim_elapsed()
        cands = []
        for o in self.objects:
            if o.object_class != 'survivor':
                continue
            if o.id in self.done_survivor_oids:
                continue
            if o.status in (SemanticObject.STATUS_RESCUED, SemanticObject.STATUS_REJECTED, SemanticObject.STATUS_UNREACHABLE):
                continue
            if any(math.hypot(o.position.x - cx, o.position.y - cy) <= 3.2 for cx, cy in self.rescued_centers):
                continue
            if o.num_observations < 2 and o.confidence < 0.86:
                continue
            if now_s < self.survivor_cooldowns.get(o.id, 0.0):
                continue
            d = math.hypot(o.position.x - rx, o.position.y - ry)
            cands.append((d, o))
        if not cands:
            return None
        cands.sort(key=lambda item: item[0])
        return cands[0][1]

    def _next_searching_clue(self):
        for hid, c in self.clue_cache.items():
            if c['status'] == ClueStatus.SEARCHING:
                return hid, c
        return None

    def _pick_frontier(self, rx, ry):
        g = self.grid
        if g is None or g.info.width < 12 or g.info.height < 12:
            return None
        res = float(g.info.resolution)
        ox = float(g.info.origin.position.x)
        oy = float(g.info.origin.position.y)
        arr = np.array(g.data, dtype=np.int8).reshape((g.info.height, g.info.width))

        free = (arr == 0).astype(np.uint8)
        unknown = (arr == -1).astype(np.uint8)
        occ = (arr > 50).astype(np.uint8)

        # Keep Husky (~0.67 m wide) >= 0.75 m clear of walls/obstacles
        pad_px = max(3, int(0.75 / max(res, 0.02)))
        occ_pad = cv2.dilate(occ, np.ones((2 * pad_px + 1, 2 * pad_px + 1), np.uint8))
        k4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        unk_adj = cv2.dilate(unknown, k4, iterations=1)
        frontier = (free == 1) & (unk_adj == 1) & (occ_pad == 0)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(frontier.astype(np.uint8), connectivity=8)
        now_s = self._sim_elapsed()
        self.failed_targets = [(fx, fy, exp) for fx, fy, exp in self.failed_targets if exp > now_s]

        best_score = -1.0
        best_pt = None
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < 4:
                continue
            cx_px, cy_px = float(centroids[idx][0]), float(centroids[idx][1])
            wx = ox + (cx_px + 0.5) * res
            wy = oy + (cy_px + 0.5) * res
            dist = math.hypot(wx - rx, wy - ry)
            if dist < 2.2:
                continue
            if any(math.hypot(wx - fx, wy - fy) < 3.0 for fx, fy, _ in self.failed_targets):
                continue
            if self.visited_points:
                min_v = min(math.hypot(wx - vx, wy - vy) for vx, vy in self.visited_points)
                if min_v < 2.0:
                    continue
            else:
                min_v = 5.0
            score = (min(area, 40) * min(min_v, 8.0)) / max(dist, 4.0)
            if score > best_score:
                best_score = score
                best_pt = (wx, wy)
        return best_pt

    # ------------------------------------------------------------------ Main loop (2 Hz)
    def step(self):
        self._update_clues()
        b = BehaviorState()
        b.header.stamp = self.get_clock().now().to_msg()
        b.state, b.detail = self.state, self.detail
        b.target.x, b.target.y = float(self.target[0]), float(self.target[1])
        self.pub_state.publish(b)

        c = ClueArray()
        c.header = b.header
        c.clues = self.clue_statuses()
        self.pub_clues.publish(c)

        if self.status is None or self.status.state != RUNNING or self.busy:
            return
        self.decide()

    def decide(self):
        if self.state == 'WAIT_START':
            if self.info is None:
                return self.ask_info()
            self.last_move_s = self._sim_elapsed()
            self.set_state('LOOK_SWEEP', 'initial 360 thermal & ArUco sweep')
            return

        p = self.pose()
        if p is None:
            return
        rx, ry, ryaw = p
        now_s = self._sim_elapsed()

        # Record explored waypoints & anti-idle tracking
        if not self.visited_points or math.hypot(rx - self.visited_points[-1][0], ry - self.visited_points[-1][1]) >= 2.0:
            self.visited_points.append((rx, ry))
        if self.last_move_pose is None or math.hypot(rx - self.last_move_pose[0], ry - self.last_move_pose[1]) >= 0.55:
            self.last_move_pose = (rx, ry)
            self.last_move_s = now_s

        # 1. Global time-left safety margin for guaranteed base return (+100 + time bonus)
        remaining_s = float(self.status.remaining_s) if self.status is not None else 600.0
        dist_home = math.hypot(rx, ry)
        reserve_s = max(95.0, dist_home * 2.4 + 45.0)
        all_rescued = (
            self.info is not None and self.status is not None
            and self.status.survivors_total > 0
            and self.status.survivors_rescued >= self.status.survivors_total
        )
        if (all_rescued or remaining_s <= reserve_s) and self.state not in ('RETURN_TO_BASE', 'SUBMIT', 'DONE'):
            self.cancel_navigation()
            self.drive(0.0, 0.0)
            self.set_state('RETURN_TO_BASE', 'returning inside base zone')
            self.go_to(0.0, 0.0, math.pi)
            return

        # 2. Anti-idle protection (avoid -10 IDLE penalty at 60 s)
        if self.state not in ('STOP_DWELL', 'LOOK_SWEEP', 'SUBMIT', 'DONE') and (now_s - self.last_move_s) >= 40.0:
            self.cancel_navigation()
            if self.active_frontier is not None:
                self.failed_targets.append((self.active_frontier[0], self.active_frontier[1], now_s + 90.0))
                self.active_frontier = None
            self.last_move_s = now_s
            self.set_state('UNSTUCK_NUDGE', 'breaking 40s idle threshold')
            return

        if self.state == 'UNSTUCK_NUDGE':
            if now_s - self.state_entered_s < 2.2:
                self.drive(0.45, 0.5)
                return
            self.drive(0.0, 0.0)
            self.set_state('EXPLORE_PLAN', 'resuming after nudge')
            return

        # 3. Handle survivor confirmation priority whenever exploring/sweeping
        if self.state in ('EXPLORE_PLAN', 'EXPLORE_NAV', 'LOOK_SWEEP', 'FOLLOW_CLUE'):
            surv = self._next_survivor_target(rx, ry)
            if surv is not None:
                self.cancel_navigation()
                self.active_survivor_id = surv.id
                self.set_state('APPROACH_STANDOFF', f'approaching {surv.id}')
                sx, sy = float(surv.position.x), float(surv.position.y)
                d = math.hypot(sx - rx, sy - ry)
                if d <= float(self.info.rescue_radius_m if self.info else 2.0) - 0.15:
                    self.drive(0.0, 0.0)
                    self.dwell_started_s = now_s
                    self.set_state('STOP_DWELL', f'already inside rescue radius for {surv.id}')
                elif d <= self.standoff_m + 0.2:
                    self.set_state('APPROACH_STEP', f'rolling into 2m zone for {surv.id}')
                else:
                    ang = math.atan2(ry - sy, rx - sx)
                    gx, gy = sx + self.standoff_m * math.cos(ang), sy + self.standoff_m * math.sin(ang)
                    self.go_to(gx, gy, math.atan2(sy - gy, sx - gx))
                return

        if self.state == 'LOOK_SWEEP':
            # Spin gently for ~4.8s (~340 deg) so 57-deg Thermal FOV + RGB ArUco inspect down every street
            if now_s - self.state_entered_s < 4.8:
                self.drive(0.0, 1.25)
                return
            self.drive(0.0, 0.0)
            self.last_sweep_pose = (rx, ry)
            self.set_state('EXPLORE_PLAN', 'sweep complete')
            return

        if self.state == 'APPROACH_STANDOFF':
            obj = self._find_object(self.active_survivor_id)
            if obj is None:
                self.set_state('EXPLORE_PLAN', 'survivor missing')
                return
            sx, sy = float(obj.position.x), float(obj.position.y)
            d = math.hypot(sx - rx, sy - ry)
            if d <= self.standoff_m + 0.15 or self.nav_result is True:
                self.cancel_navigation()
                self.set_state('APPROACH_STEP', f'entering 2m rescue zone for {obj.id}')
                return
            if self.nav_result is False or (now_s - self.goal_sent_s) > 35.0:
                self.cancel_navigation()
                self.survivor_cooldowns[obj.id] = now_s + 20.0
                self.active_survivor_id = None
                self.set_state('EXPLORE_PLAN', 'standoff unreachable')
            return

        if self.state == 'APPROACH_STEP':
            obj = self._find_object(self.active_survivor_id)
            if obj is None:
                self.drive(0.0, 0.0)
                self.set_state('EXPLORE_PLAN', 'survivor vanished')
                return
            sx, sy = float(obj.position.x), float(obj.position.y)
            d = math.hypot(sx - rx, sy - ry)
            rescue_r = float(self.info.rescue_radius_m) if self.info else 2.0
            if d <= min(rescue_r - 0.10, 1.88):
                self.cancel_navigation()
                self.drive(0.0, 0.0)
                self.dwell_started_s = now_s
                self.set_state('STOP_DWELL', f'dwelling 2s at {obj.id}')
                return
            # Align heading and creep into 1.88 m zone safely
            target_yaw = math.atan2(sy - ry, sx - rx)
            err = math.atan2(math.sin(target_yaw - ryaw), math.cos(target_yaw - ryaw))
            if abs(err) > 0.30:
                self.drive(0.0, 0.95 if err > 0 else -0.95)
            else:
                self.drive(0.50, 0.6 * err)
            if now_s - self.state_entered_s > 24.0:
                self.drive(0.0, 0.0)
                self.survivor_cooldowns[obj.id] = now_s + 15.0
                self.active_survivor_id = None
                self.set_state('EXPLORE_PLAN', 'approach timeout')
            return

        if self.state == 'STOP_DWELL':
            self.drive(0.0, 0.0)
            obj = self._find_object(self.active_survivor_id)
            if obj is None:
                self.set_state('EXPLORE_PLAN', 'survivor lost')
                return
            dwell_need = (float(self.info.stop_dwell_s) if self.info else 2.0) + self.dwell_extra_s
            if self.dwell_started_s is None:
                self.dwell_started_s = now_s
            if (now_s - self.dwell_started_s) >= dwell_need and (now_s - self.last_report_s) >= 3.2:
                self.report_survivor(obj.position.x, obj.position.y, obj.confidence)
            return

        if self.state == 'EXPLORE_PLAN':
            # Prioritize any clue whose marker/landmark is resolved (SEARCHING)
            clue_item = self._next_searching_clue()
            if clue_item is not None:
                hid, c = clue_item
                self.active_clue_id = hid
                cx, cy = c['center']
                r = min(float(c['radius']) * 0.55, 4.0)
                self.clue_waypoints = [
                    (cx, cy),
                    (cx + r, cy),
                    (cx, cy + r),
                    (cx - r, cy),
                ]
                self.clue_wp_idx = 0
                self.set_state('FOLLOW_CLUE', f'investigating {hid}')
                wx, wy = self.clue_waypoints[0]
                self.go_to(wx, wy, math.atan2(wy - ry, wx - rx))
                return

            # Periodic sweep every ~16m driven
            if self.last_sweep_pose is None or math.hypot(rx - self.last_sweep_pose[0], ry - self.last_sweep_pose[1]) >= 16.0:
                self.set_state('LOOK_SWEEP', 'junction thermal sweep')
                return

            ft = self._pick_frontier(rx, ry)
            if ft is not None:
                self.active_frontier = ft
                self.set_state('EXPLORE_NAV', f'frontier ({ft[0]:.1f}, {ft[1]:.1f})')
                self.go_to(ft[0], ft[1], math.atan2(ft[1] - ry, ft[0] - rx))
                return

            # No frontier right now: if we still have time and unresolved clues or low exploration, spin once then return
            if now_s < 75.0:
                self.set_state('LOOK_SWEEP', 'scanning for unexplored routes')
                return
            self.set_state('RETURN_TO_BASE', 'no frontiers remaining')
            self.go_to(0.0, 0.0, math.pi)
            return

        if self.state == 'EXPLORE_NAV':
            if self.nav_result is True:
                self.active_frontier = None
                self.set_state('LOOK_SWEEP', 'arrived frontier sweep')
                return
            if self.nav_result is False or (now_s - self.goal_sent_s) > 42.0:
                self.cancel_navigation()
                if self.active_frontier is not None:
                    self.failed_targets.append((self.active_frontier[0], self.active_frontier[1], now_s + 120.0))
                    self.active_frontier = None
                self.set_state('EXPLORE_PLAN', 'frontier aborted, replanning')
            return

        if self.state == 'FOLLOW_CLUE':
            if self.nav_result is True:
                # Sweep inside clue search zone before advancing waypoint
                self.clue_wp_idx += 1
                if self.clue_wp_idx < len(self.clue_waypoints):
                    wx, wy = self.clue_waypoints[self.clue_wp_idx]
                    self.go_to(wx, wy, math.atan2(wy - ry, wx - rx))
                else:
                    if self.active_clue_id in self.clue_cache:
                        self.clue_cache[self.active_clue_id]['status'] = ClueStatus.FAILED
                    self.active_clue_id = None
                    self.set_state('EXPLORE_PLAN', 'clue area searched')
                return
            if self.nav_result is False or (now_s - self.goal_sent_s) > 40.0:
                self.cancel_navigation()
                self.clue_wp_idx += 1
                if self.clue_wp_idx < len(self.clue_waypoints):
                    wx, wy = self.clue_waypoints[self.clue_wp_idx]
                    self.go_to(wx, wy, math.atan2(wy - ry, wx - rx))
                else:
                    if self.active_clue_id in self.clue_cache:
                        self.clue_cache[self.active_clue_id]['status'] = ClueStatus.FAILED
                    self.active_clue_id = None
                    self.set_state('EXPLORE_PLAN', 'clue waypoints unreachable')
            return

        if self.state == 'RETURN_TO_BASE':
            base_r = float(self.info.base_zone_radius_m) if self.info else 3.0
            if dist_home <= max(1.8, base_r - 0.7) or self.nav_result is True or remaining_s <= 14.0:
                self.cancel_navigation()
                self.drive(0.0, 0.0)
                self.set_state('SUBMIT', 'submitting final map & semantic record')
                self.submit_record()
                return
            if self.nav_result is False or (now_s - self.goal_sent_s) > 45.0:
                self.cancel_navigation()
                self.go_to(0.0, 0.0, math.pi)
            return

        if self.state == 'SUBMIT':
            self.drive(0.0, 0.0)
            self.set_state('DONE', 'ending mission cleanly')
            self.end_mission('COMPLETED')
            return

        if self.state == 'DONE':
            self.drive(0.0, 0.0)


def main():
    rclpy.init()
    node = Mission()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
