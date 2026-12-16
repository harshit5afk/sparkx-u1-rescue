import json
import math
import os
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
from explore_lite_msgs.msg import ExploreStatus
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener

from sparkx_rescue.rescue_interface import RescueInterfaceAdapter
from sparkx_rescue.semantic_memory import SemanticMemory


def yaw_to_quaternion(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


class MissionController(Node):
    """Autonomous Search-and-Rescue state machine integrating Explore, Perception, ML, Memory, and Hints."""

    def __init__(self) -> None:
        super().__init__('mission_controller')

        self.declare_parameter('output_dir', os.path.expanduser('~/sparkx_outputs'))
        self.declare_parameter('approach_standoff_m', 0.95)
        self.declare_parameter('assist_distance_m', 1.35)
        self.declare_parameter('mission_timeout_sec', 900.0)
        self.declare_parameter('min_explore_sec', 60.0)
        self.declare_parameter('explore_stagnant_sec', 90.0)
        self.declare_parameter('auto_start', False)
        self.declare_parameter('resume_memory', False)

        self.output_dir = os.path.expanduser(
            self.get_parameter('output_dir').get_parameter_value().string_value
        )
        self.standoff_m = self.get_parameter('approach_standoff_m').get_parameter_value().double_value
        self.assist_dist_m = self.get_parameter('assist_distance_m').get_parameter_value().double_value
        self.mission_timeout = self.get_parameter('mission_timeout_sec').get_parameter_value().double_value
        self.min_explore_sec = self.get_parameter('min_explore_sec').get_parameter_value().double_value
        self.explore_stagnant_sec = self.get_parameter('explore_stagnant_sec').get_parameter_value().double_value
        self.auto_start = self.get_parameter('auto_start').get_parameter_value().bool_value
        resume_memory = self.get_parameter('resume_memory').get_parameter_value().bool_value

        self.memory = SemanticMemory()
        if resume_memory and self.memory.load(self.output_dir, 'semantic_memory.json'):
            self.get_logger().info('Restored previous semantic_memory.json state.')
        self.rescue_iface = RescueInterfaceAdapter(self)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.explore_resume_pub = self.create_publisher(Bool, '/explore/resume', 10)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.status_pub = self.create_publisher(String, '/sparkx/mission_status', 10)

        self.create_subscription(String, '/sparkx/detections', self._detections_cb, 10)
        self.create_subscription(String, '/sparkx/scene_decision', self._scene_cb, 10)
        self.create_subscription(ExploreStatus, '/explore/status', self._explore_status_cb, 10)
        self.create_subscription(OccupancyGrid, '/map', self._map_cb, 10)
        self.create_subscription(Bool, '/sparkx/return_to_base', self._force_return_cb, 10)
        self.create_subscription(String, '/sparkx/mission_command', self._command_cb, 10)

        self.state: str = 'INIT'
        self.paused_from_state: Optional[str] = None
        self.pause_started_wall: Optional[float] = None
        self.mission_started: bool = self.auto_start
        self.start_wall: float = time.monotonic()
        self.completed_elapsed_sec: Optional[float] = None
        self.logged_survivor_ids: set = set()
        self.state_entered_wall: float = time.monotonic()
        self.blocked_since_wall: Optional[float] = None
        self.last_motion_wall: float = time.monotonic()
        self.last_motion_pose: Optional[Tuple[float, float]] = None
        self.explore_status_str: str = ''
        self.latest_map: Optional[OccupancyGrid] = None
        self.failed_frontiers: List[Tuple[float, float]] = []
        self.active_frontier: Optional[Tuple[float, float]] = None
        self.last_unstuck_wall: float = time.monotonic()
        self.unstuck_attempts: int = 0
        self.last_save_wall: float = time.monotonic()
        self.last_scene_decision: Dict[str, Any] = {}

        self.active_survivor: Optional[Dict[str, Any]] = None
        self.active_clue: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None
        self.approach_angle_idx: int = 0
        self.nav_goal_handle = None
        self.nav_in_flight: bool = False
        self.nav_result_status: Optional[int] = None
        self._goal_seq: int = 0
        self.rescue_req_sent_wall: float = 0.0
        self.force_return: bool = False
        self.final_saved: bool = False

        self.create_timer(0.5, self._loop)
        self.get_logger().info('MissionController initialized. Waiting for TF & Nav2...')

    def _elapsed(self) -> float:
        if not self.mission_started and self.state in ('INIT', 'READY'):
            return 0.0
        if self.completed_elapsed_sec is not None:
            return self.completed_elapsed_sec
        return round(time.monotonic() - self.start_wall, 1)

    def _log_event(self, text: str) -> None:
        self.memory.log_event(text, self._elapsed())

    def _set_state(self, new_state: str) -> None:
        if self.state != new_state:
            self.get_logger().info(f'STATE: {self.state} -> {new_state}')
            self.state = new_state
            self.state_entered_wall = time.monotonic()
            if new_state == 'EXPLORE' and self.mission_started and not self.memory.events:
                self._log_event('Mission started — autonomous exploration active')
            elif new_state == 'RETURN_TO_BASE':
                self._log_event('Returning to Rescue Base')
            elif new_state in ('MISSION_COMPLETE', 'MISSION_INCOMPLETE') and self.completed_elapsed_sec is None:
                self.completed_elapsed_sec = round(time.monotonic() - self.start_wall, 1)
                self._log_event(f'Mission finished ({new_state})')

    def _get_robot_pose(self) -> Optional[Tuple[float, float, float]]:
        for base_frame in ('base_footprint', 'base_link'):
            try:
                tf_msg = self.tf_buffer.lookup_transform('map', base_frame, Time())
                tr = tf_msg.transform.translation
                q = tf_msg.transform.rotation
                yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
                return float(tr.x), float(tr.y), yaw
            except TransformException:
                continue
        return None

    def _set_explore(self, active: bool) -> None:
        msg = Bool()
        msg.data = bool(active)
        self.explore_resume_pub.publish(msg)

    def _stop_robot(self) -> None:
        self.cmd_vel_pub.publish(Twist())

    def _detections_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        for det in data.get('detections', []):
            cat = det.get('category')
            label = str(det.get('label', 'unknown'))
            mx = det.get('map_x')
            my = det.get('map_y')
            conf = float(det.get('confidence', 0.5))
            source = str(det.get('source', 'unknown'))
            if mx is None or my is None:
                continue
            if cat == 'survivor':
                sid, is_new = self.memory.record_survivor(float(mx), float(my), conf, source)
                surv_obj = next((s for s in self.memory.survivors if s['id'] == sid), None)
                if surv_obj is not None and sid not in self.logged_survivor_ids:
                    if surv_obj.get('observations', 1) >= 2 or source == 'yolo':
                        self.logged_survivor_ids.add(sid)
                        self.get_logger().info(f'Verified survivor candidate: {sid} at ({mx:.2f}, {my:.2f}) via {source}')
                        self._log_event(f'Detected {sid} at ({mx:.2f}, {my:.2f}) via {source} (conf {conf:.2f})')
            else:
                if source == 'yolo' and any(
                    math.hypot(float(mx) - s['x'], float(my) - s['y']) <= 1.2
                    for s in self.memory.survivors
                ):
                    continue
                prev = label in self.memory.landmarks
                lm_key = self.memory.record_landmark(label, float(mx), float(my), conf, source)
                if not prev:
                    self._log_event(f'Mapped landmark {lm_key} at ({mx:.2f}, {my:.2f}) via {source}')

    def _scene_cb(self, msg: String) -> None:
        try:
            self.last_scene_decision = json.loads(msg.data)
        except Exception:
            return
        now = time.monotonic()
        if self.last_scene_decision.get('is_blocked') and self.state in ('EXPLORE', 'APPROACH_SURVIVOR', 'NAVIGATE_CLUE'):
            if self.blocked_since_wall is None:
                self.blocked_since_wall = now
            elif now - self.blocked_since_wall >= 2.5:
                pose = self._get_robot_pose()
                if pose is not None:
                    before = len(self.memory.blocked_routes)
                    self.memory.record_blocked_route(pose[0], pose[1], 'ml_blocked_passage')
                    if len(self.memory.blocked_routes) > before:
                        self._log_event(f'Blocked passage detected near ({pose[0]:.2f}, {pose[1]:.2f}) — replanning')
        else:
            self.blocked_since_wall = None

    def _explore_status_cb(self, msg: ExploreStatus) -> None:
        self.explore_status_str = str(msg.status).strip().lower()

    def _map_cb(self, msg: OccupancyGrid) -> None:
        self.latest_map = msg

    def _find_safe_frontier(self, rx: float, ry: float) -> Optional[Tuple[float, float]]:
        """Find largest safe free-to-unknown frontier centroid on /map >= 0.45m clear of walls."""
        m = self.latest_map
        if m is None or m.info.width < 10 or m.info.height < 10:
            return None
        res = float(m.info.resolution)
        ox = float(m.info.origin.position.x)
        oy = float(m.info.origin.position.y)
        grid = np.array(m.data, dtype=np.int8).reshape((m.info.height, m.info.width))

        free = (grid == 0).astype(np.uint8)
        unknown = (grid == -1).astype(np.uint8)
        occ = (grid > 50).astype(np.uint8)

        # Close 1-4 pixel radial LiDAR gaps inside scanned free space without crossing walls
        k5 = np.ones((5, 5), dtype=np.uint8)
        free_closed = cv2.morphologyEx(free, cv2.MORPH_CLOSE, k5) & (occ == 0)

        k4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        unk_adj = cv2.dilate(unknown, k4, iterations=1)
        safe_rad = max(2, int(0.42 / max(res, 0.01)))
        occ_pad = cv2.dilate(occ, np.ones((2 * safe_rad + 1, 2 * safe_rad + 1), dtype=np.uint8))

        frontier = (free_closed == 1) & (unk_adj == 1) & (occ_pad == 0)
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(frontier.astype(np.uint8), connectivity=8)

        win = max(12, int(1.2 / max(res, 0.01)))
        best_score = -1.0
        best_pt: Optional[Tuple[float, float]] = None
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < 5:
                continue
            cx_px, cy_px = float(centroids[idx][0]), float(centroids[idx][1])
            ix, iy = int(round(cx_px)), int(round(cy_px))
            y0, y1 = max(0, iy - win), min(m.info.height, iy + win)
            x0, x1 = max(0, ix - win), min(m.info.width, ix + win)
            unk_gain = int(np.count_nonzero(unknown[y0:y1, x0:x1]))
            if unk_gain < 130:
                continue
            wx = ox + (cx_px + 0.5) * res
            wy = oy + (cy_px + 0.5) * res
            dist = math.hypot(wx - rx, wy - ry)
            if dist < 1.1:
                continue
            if any(math.hypot(wx - fx, wy - fy) < 1.3 for fx, fy in self.failed_frontiers):
                continue
            if self.memory.explored_waypoints:
                min_visited = min(
                    math.hypot(wx - w['x'], wy - w['y']) for w in self.memory.explored_waypoints
                )
            else:
                min_visited = 2.0
            if min_visited < 0.7:
                continue
            score = (unk_gain * min(min_visited, 2.5)) / max(dist, 2.0)
            if score > best_score:
                best_score = score
                best_pt = (wx, wy)
        return best_pt

    def _force_return_cb(self, msg: Bool) -> None:
        if msg.data:
            self.force_return = True

    def _command_cb(self, msg: String) -> None:
        cmd = msg.data.strip().lower()
        now = time.monotonic()
        if cmd == 'start':
            if self.state in ('INIT', 'READY', 'PAUSED'):
                if not self.mission_started:
                    self.start_wall = now
                    self.mission_started = True
                self.completed_elapsed_sec = None
                self.final_saved = False
                self.explore_status_str = ''
                self._stop_robot()
                self.last_motion_wall = now
                self._set_explore(True)
                self._set_state('EXPLORE')
        elif cmd == 'pause':
            if self.state not in ('INIT', 'READY', 'PAUSED', 'MISSION_COMPLETE', 'MISSION_INCOMPLETE'):
                self.paused_from_state = self.state
                self.pause_started_wall = now
                self._set_explore(False)
                self._cancel_nav_goal()
                self._stop_robot()
                self._log_event(f'Mission paused (saved state: {self.paused_from_state})')
                self._set_state('PAUSED')
        elif cmd == 'resume':
            if self.state == 'PAUSED':
                if self.pause_started_wall is not None:
                    paused_dur = max(0.0, now - self.pause_started_wall)
                    self.start_wall += paused_dur
                    self.state_entered_wall += paused_dur
                    self.last_motion_wall += paused_dur
                    self.pause_started_wall = None
                target_state = self.paused_from_state or 'EXPLORE'
                self.paused_from_state = None
                self.nav_in_flight = False
                self.nav_result_status = None
                self._stop_robot()
                self._set_explore(target_state == 'EXPLORE')
                self._log_event(f'Mission resumed -> {target_state}')
                self._set_state(target_state)
            elif self.state == 'READY':
                if not self.mission_started:
                    self.start_wall = now
                    self.mission_started = True
                self._stop_robot()
                self.last_motion_wall = now
                self._set_explore(True)
                self._set_state('EXPLORE')
        elif cmd == 'return_to_base':
            self.force_return = True

    def _compute_approach_pose(
        self, tx: float, ty: float, rx: float, ry: float, angle_offset_deg: float = 0.0
    ) -> Tuple[float, float, float]:
        base_ang = math.atan2(ry - ty, rx - tx) + math.radians(angle_offset_deg)
        gx = tx + self.standoff_m * math.cos(base_ang)
        gy = ty + self.standoff_m * math.sin(base_ang)
        yaw_to_target = math.atan2(ty - gy, tx - gx)
        return gx, gy, yaw_to_target

    def _send_nav_goal(self, gx: float, gy: float, yaw: float) -> bool:
        if not self.nav_client.wait_for_server(timeout_sec=0.5):
            return False
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(gx)
        goal.pose.pose.position.y = float(gy)
        qx, qy, qz, qw = yaw_to_quaternion(yaw)
        goal.pose.pose.orientation.x = qx
        goal.pose.pose.orientation.y = qy
        goal.pose.pose.orientation.z = qz
        goal.pose.pose.orientation.w = qw

        self._goal_seq += 1
        seq = self._goal_seq
        self.nav_in_flight = True
        self.nav_result_status = None
        future = self.nav_client.send_goal_async(goal)
        future.add_done_callback(lambda fut, s=seq: self._goal_response_cb(fut, s))
        return True

    def _goal_response_cb(self, future, seq: int) -> None:
        if seq != self._goal_seq:
            return
        handle = future.result()
        if not handle or not handle.accepted:
            self.nav_in_flight = False
            self.nav_result_status = 6  # ABORTED
            return
        self.nav_goal_handle = handle
        res_future = handle.get_result_async()
        res_future.add_done_callback(lambda fut, s=seq: self._goal_result_cb(fut, s))

    def _goal_result_cb(self, future, seq: int) -> None:
        if seq != self._goal_seq:
            return
        res = future.result()
        self.nav_in_flight = False
        self.nav_goal_handle = None
        self.nav_result_status = int(res.status) if res else 6

    def _cancel_nav_goal(self) -> None:
        self._goal_seq += 1
        if self.nav_goal_handle is not None:
            try:
                self.nav_goal_handle.cancel_goal_async()
            except Exception:
                pass
            self.nav_goal_handle = None
        self.nav_in_flight = False
        self.nav_result_status = None

    def _save_final_outputs(self) -> None:
        if self.final_saved:
            return
        self.final_saved = True
        mem_path = self.memory.save(self.output_dir, 'semantic_memory.json')
        self.get_logger().info(f'Saved semantic memory to {mem_path}')
        map_prefix = os.path.join(self.output_dir, 'final_map')
        try:
            subprocess.Popen(
                ['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', map_prefix],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.get_logger().info(f'Triggered final SLAM map save to {map_prefix}.yaml/.pgm')
        except Exception as exc:
            self.get_logger().warn(f'Could not save final map automatically: {exc}')

    def _publish_status(self) -> None:
        if not self.mission_started and self.state in ('INIT', 'READY'):
            elapsed = 0.0
        elif self.completed_elapsed_sec is not None:
            elapsed = self.completed_elapsed_sec
        else:
            elapsed = round(time.monotonic() - self.start_wall, 1)
        msg = String()
        msg.data = json.dumps({
            'state': self.state,
            'elapsed_sec': elapsed,
            'scene': self.last_scene_decision.get('scene_class', 'unknown'),
            'summary': self.memory.to_dict()['summary'],
        })
        self.status_pub.publish(msg)

    def _finish_mission(self) -> None:
        self.memory.prune_stale_candidates(0.0)
        summary = self.memory.to_dict()['summary']
        all_done = (
            summary['total_survivors_rescued'] >= summary['total_survivors_detected']
            and summary['pending_clues_unresolved'] == 0
        )
        self._set_state('MISSION_COMPLETE' if all_done else 'MISSION_INCOMPLETE')

    def _loop(self) -> None:
        now = time.monotonic()
        pose = self._get_robot_pose()
        if pose is not None:
            self.memory.set_rescue_base(pose[0], pose[1])
            self.memory.record_explored_waypoint(pose[0], pose[1])
            if self.last_motion_pose is None or math.hypot(
                pose[0] - self.last_motion_pose[0], pose[1] - self.last_motion_pose[1]
            ) >= 0.25:
                self.last_motion_pose = (pose[0], pose[1])
                self.last_motion_wall = now
                self.unstuck_attempts = 0

        if now - self.last_save_wall >= 5.0:
            self.last_save_wall = now
            self.memory.prune_stale_candidates(12.0)
            self.memory.save(self.output_dir, 'semantic_memory.json')

        self._publish_status()

        if self.state == 'INIT':
            self._set_explore(False)
            if pose is not None and self.nav_client.wait_for_server(timeout_sec=0.1):
                if self.mission_started:
                    self.start_wall = now
                    self.last_motion_wall = now
                    self._set_explore(True)
                    self._set_state('EXPLORE')
                else:
                    self.start_wall = now
                    self._set_state('READY')
            return

        if self.state == 'READY':
            self._set_explore(False)
            self.start_wall = now
            self.last_motion_wall = now
            return

        if self.state == 'PAUSED':
            self._set_explore(False)
            self._stop_robot()
            return

        if self.state in ('MISSION_COMPLETE', 'MISSION_INCOMPLETE'):
            self._stop_robot()
            self._save_final_outputs()
            return

        # Global timeout / forced return check (+60s rescue grace, +90s unresolved clue grace)
        has_pending_clues = any(not c.get('resolved') for c in self.memory.pending_clues)
        eff_timeout = self.mission_timeout + (90.0 if has_pending_clues else 0.0)
        timed_out = self.mission_started and (now - self.start_wall >= eff_timeout) and (
            self.state not in ('APPROACH_SURVIVOR', 'CONFIRM_RESCUE')
            or (now - self.start_wall >= eff_timeout + 60.0)
        )
        if (self.force_return or timed_out) and self.state not in (
            'RETURN_TO_BASE', 'MISSION_COMPLETE', 'MISSION_INCOMPLETE', 'CONFIRM_RESCUE'
        ):
            self._set_explore(False)
            self._cancel_nav_goal()
            self._set_state('RETURN_TO_BASE')
            return

        if self.state == 'EXPLORE':
            # 1. Prioritize any newly detected unrescued survivor
            surv = self.memory.get_next_unrescued_survivor()
            if surv is not None and pose is not None:
                self._set_explore(False)
                self.active_survivor = surv
                self.approach_angle_idx = 0
                self.nav_in_flight = False
                self.nav_result_status = None
                self._set_state('APPROACH_SURVIVOR')
                return

            # 2. Check if any pending clue matches a mapped landmark
            clue_match = self.memory.get_actionable_clue()
            if clue_match is not None and pose is not None:
                self._set_explore(False)
                self.active_clue = clue_match
                self.approach_angle_idx = 0
                self.nav_in_flight = False
                self.nav_result_status = None
                self._set_state('NAVIGATE_CLUE')
                return

            # 3. Safe map-frontier fallback if explore_lite stops early or stalls
            explore_done = self.explore_status_str in (
                'exploration_complete',
                'returning_to_origin',
                'returned_to_origin',
            )
            stalled = pose is not None and (now - self.last_motion_wall >= 18.0)
            if pose is not None and (explore_done or stalled):
                safe_pt = self._find_safe_frontier(pose[0], pose[1])
                if safe_pt is not None:
                    self._set_explore(False)
                    self.active_frontier = safe_pt
                    self.nav_in_flight = False
                    self.nav_result_status = None
                    self._set_state('FRONTIER_FALLBACK')
                    return

            # 4. Unstuck nudge if no frontier found yet or explore_lite stopped before moving
            if (
                pose is not None
                and (now - self.last_motion_wall >= 14.0 or (explore_done and len(self.memory.explored_waypoints) < 6))
                and now - self.last_unstuck_wall >= 18.0
                and self.unstuck_attempts < 4
            ):
                self._set_explore(False)
                self.last_unstuck_wall = now
                self.unstuck_attempts += 1
                self.nav_in_flight = False
                self.nav_result_status = None
                self._set_state('NUDGE_EXPLORE')
                return

            # 5. Finish exploration when no reachable safe frontiers remain or all clues resolved & map covered
            clues_all_done = (
                len(self.memory.pending_clues) > 0
                and all(c.get('resolved') for c in self.memory.pending_clues)
                and len(self.memory.explored_waypoints) >= 28
                and (now - self.state_entered_wall >= 15.0)
                and pose is not None
                and self._find_safe_frontier(pose[0], pose[1]) is None
            )
            stagnant_done = (
                (now - self.start_wall >= self.min_explore_sec)
                and (now - self.last_motion_wall >= self.explore_stagnant_sec)
            )
            enough_explored = len(self.memory.explored_waypoints) >= 6 or (now - self.start_wall >= self.min_explore_sec)
            if (explore_done and enough_explored) or stagnant_done or clues_all_done:
                self._set_explore(False)
                self._set_state('RETURN_TO_BASE')
            return

        if self.state == 'FRONTIER_FALLBACK':
            if pose is None or self.active_frontier is None:
                self._set_explore(True)
                self._set_state('EXPLORE')
                return
            surv = self.memory.get_next_unrescued_survivor()
            if surv is not None:
                self._cancel_nav_goal()
                self.active_frontier = None
                self.active_survivor = surv
                self.approach_angle_idx = 0
                self._set_state('APPROACH_SURVIVOR')
                return
            clue_match = self.memory.get_actionable_clue()
            if clue_match is not None:
                self._cancel_nav_goal()
                self.active_frontier = None
                self.active_clue = clue_match
                self.approach_angle_idx = 0
                self._set_state('NAVIGATE_CLUE')
                return

            fx, fy = self.active_frontier
            if math.hypot(pose[0] - fx, pose[1] - fy) <= 0.85:
                self._cancel_nav_goal()
                self.failed_frontiers.append((fx, fy))
                self.active_frontier = None
                self.last_motion_wall = now
                next_pt = self._find_safe_frontier(pose[0], pose[1])
                if next_pt is not None:
                    self.active_frontier = next_pt
                    self.state_entered_wall = now
                    self.nav_in_flight = False
                    self.nav_result_status = None
                else:
                    self._set_explore(True)
                    self._set_state('EXPLORE')
                return

            if not self.nav_in_flight:
                if self.nav_result_status is not None:
                    if self.nav_result_status != 4:
                        self.failed_frontiers.append((fx, fy))
                    self.nav_result_status = None
                    next_pt = self._find_safe_frontier(pose[0], pose[1])
                    if next_pt is not None:
                        self.active_frontier = next_pt
                        self.state_entered_wall = now
                        yaw = math.atan2(next_pt[1] - pose[1], next_pt[0] - pose[0])
                        self._send_nav_goal(next_pt[0], next_pt[1], yaw)
                    else:
                        self.active_frontier = None
                        self._set_explore(True)
                        self._set_state('EXPLORE')
                    return
                yaw = math.atan2(fy - pose[1], fx - pose[0])
                self._send_nav_goal(fx, fy, yaw)
            elif now - self.state_entered_wall > 35.0:
                self._cancel_nav_goal()
                self.failed_frontiers.append((fx, fy))
                self.active_frontier = None
                self._set_explore(True)
                self._set_state('EXPLORE')
            return

        if self.state == 'NUDGE_EXPLORE':
            if pose is None:
                self._set_explore(True)
                self._set_state('EXPLORE')
                return
            surv = self.memory.get_next_unrescued_survivor()
            if surv is not None:
                self._cancel_nav_goal()
                self.active_survivor = surv
                self.approach_angle_idx = 0
                self._set_state('APPROACH_SURVIVOR')
                return
            if not self.nav_in_flight:
                if self.nav_result_status is not None:
                    self.nav_result_status = None
                    safe_pt = self._find_safe_frontier(pose[0], pose[1])
                    if safe_pt is not None:
                        self.active_frontier = safe_pt
                        self.nav_in_flight = False
                        self._set_state('FRONTIER_FALLBACK')
                    else:
                        self._set_explore(True)
                        self._set_state('EXPLORE')
                    return
                nudge_angles = [0.0, 50.0, -50.0, 120.0]
                ang = pose[2] + math.radians(nudge_angles[(self.unstuck_attempts - 1) % len(nudge_angles)])
                gx = pose[0] + 1.8 * math.cos(ang)
                gy = pose[1] + 1.8 * math.sin(ang)
                self._send_nav_goal(gx, gy, ang)
            elif now - self.state_entered_wall > 14.0:
                self._cancel_nav_goal()
                safe_pt = self._find_safe_frontier(pose[0], pose[1])
                if safe_pt is not None:
                    self.active_frontier = safe_pt
                    self.nav_in_flight = False
                    self._set_state('FRONTIER_FALLBACK')
                else:
                    self._set_explore(True)
                    self._set_state('EXPLORE')
            return

        if self.state == 'APPROACH_SURVIVOR':
            if self.active_survivor is None or pose is None:
                self._set_explore(True)
                self._set_state('EXPLORE')
                return

            sx, sy = self.active_survivor['x'], self.active_survivor['y']
            dist = math.hypot(pose[0] - sx, pose[1] - sy)
            if dist <= self.assist_dist_m:
                self._cancel_nav_goal()
                self._stop_robot()
                self.rescue_req_sent_wall = 0.0
                self._set_state('CONFIRM_RESCUE')
                return

            angles = [0.0, 45.0, -45.0, 90.0, -90.0]
            if not self.nav_in_flight:
                if self.nav_result_status is not None and self.nav_result_status != 4:
                    self.memory.record_blocked_route(pose[0], pose[1], 'approach_aborted')
                    self.approach_angle_idx += 1
                    self.nav_result_status = None
                    if self.approach_angle_idx >= len(angles):
                        self.get_logger().warn(f"Could not reach {self.active_survivor['id']}; cooling down 25s and resuming exploration.")
                        self.memory.set_survivor_cooldown(self.active_survivor['id'], 25.0)
                        self.active_survivor = None
                        self._set_explore(True)
                        self._set_state('EXPLORE')
                        return
                gx, gy, gyaw = self._compute_approach_pose(sx, sy, pose[0], pose[1], angles[self.approach_angle_idx])
                self._send_nav_goal(gx, gy, gyaw)
            elif now - self.state_entered_wall > 45.0:
                self._cancel_nav_goal()
                self.approach_angle_idx += 1
                self.state_entered_wall = now
            return

        if self.state == 'CONFIRM_RESCUE':
            self._stop_robot()
            if self.active_survivor is None or pose is None:
                self._set_explore(True)
                self._set_state('EXPLORE')
                return

            if self.rescue_req_sent_wall == 0.0:
                self.rescue_iface.send_rescue_request(
                    self.active_survivor['id'],
                    pose[0],
                    pose[1],
                    self.active_survivor['x'],
                    self.active_survivor['y'],
                )
                self.rescue_req_sent_wall = now
                return

            resp = self.rescue_iface.pop_response()
            if resp is not None:
                if resp.get('confirmed'):
                    hint = resp.get('hint')
                    self.memory.mark_survivor_rescued(self.active_survivor['id'], hint)
                    self._log_event(f"Rescue confirmed for {self.active_survivor['id']}")
                    if hint and hint.get('landmark'):
                        self._log_event(f"Hint received: {hint.get('text', hint.get('landmark'))}")
                    self.memory.save(self.output_dir, 'semantic_memory.json')
                    self.get_logger().info(f"Rescue confirmed for {self.active_survivor['id']}! Hint={hint}")
                    self.active_survivor = None
                    clue_match = self.memory.get_actionable_clue()
                    if clue_match is not None:
                        self.active_clue = clue_match
                        self.approach_angle_idx = 0
                        self.nav_in_flight = False
                        self._log_event(f"Navigating to hint landmark: {clue_match[0]['landmark']}")
                        self._set_state('NAVIGATE_CLUE')
                    else:
                        self._set_explore(True)
                        self._set_state('EXPLORE')
                else:
                    rej_id = self.active_survivor['id']
                    self.get_logger().warn(f"Rescue rejected for {rej_id}; filtering false/distant target and resuming exploration.")
                    self.memory.reject_false_survivor(rej_id)
                    if rej_id in self.logged_survivor_ids:
                        self._log_event(f'Cleared unconfirmed candidate {rej_id}')
                    self.active_survivor = None
                    self._set_explore(True)
                    self._set_state('EXPLORE')
                return

            if now - self.rescue_req_sent_wall > 4.0:
                self.get_logger().warn('Rescue response timeout; retrying request.')
                self.rescue_req_sent_wall = 0.0
                if now - self.state_entered_wall > 10.0:
                    self.active_survivor = None
                    self._set_explore(True)
                    self._set_state('EXPLORE')
            return

        if self.state == 'NAVIGATE_CLUE':
            # If a survivor was spotted en route, rescue them right away!
            surv = self.memory.get_next_unrescued_survivor()
            if surv is not None:
                self._cancel_nav_goal()
                self.active_survivor = surv
                self.approach_angle_idx = 0
                self._set_state('APPROACH_SURVIVOR')
                return

            if self.active_clue is None or pose is None:
                self._set_explore(True)
                self._set_state('EXPLORE')
                return

            clue, lm = self.active_clue
            lx, ly = lm['x'], lm['y']
            dist = math.hypot(pose[0] - lx, pose[1] - ly)
            if dist <= 1.45:
                self._cancel_nav_goal()
                self._stop_robot()
                self._set_state('SEARCH_CLUE_AREA')
                return

            angles = [0.0, 60.0, -60.0, 120.0, -120.0]
            if not self.nav_in_flight:
                if self.nav_result_status is not None and self.nav_result_status != 4:
                    self.memory.record_blocked_route(pose[0], pose[1], f"clue_{clue['landmark']}_blocked")
                    self.approach_angle_idx += 1
                    self.nav_result_status = None
                    if self.approach_angle_idx >= len(angles):
                        self.get_logger().warn(f"All approaches to {clue['landmark']} blocked; retaining clue and resuming explore.")
                        self.active_clue = None
                        self._set_explore(True)
                        self._set_state('EXPLORE')
                        return
                gx, gy, gyaw = self._compute_approach_pose(lx, ly, pose[0], pose[1], angles[self.approach_angle_idx])
                self._send_nav_goal(gx, gy, gyaw)
            elif now - self.state_entered_wall > 50.0:
                self._cancel_nav_goal()
                self.approach_angle_idx += 1
                self.state_entered_wall = now
            return

        if self.state == 'SEARCH_CLUE_AREA':
            surv = self.memory.get_next_unrescued_survivor()
            if surv is not None:
                self._stop_robot()
                if self.active_clue is not None:
                    self.memory.mark_clue_resolved(self.active_clue[0]['landmark'])
                self.active_clue = None
                self.active_survivor = surv
                self.approach_angle_idx = 0
                self._set_state('APPROACH_SURVIVOR')
                return

            # Rotate in place for ~8.5s (at 0.75 rad/s ~ 360 deg) to visually scan around the landmark
            if now - self.state_entered_wall < 8.5:
                tw = Twist()
                tw.angular.z = 0.75
                self.cmd_vel_pub.publish(tw)
                return

            self._stop_robot()
            if self.active_clue is not None:
                self.memory.mark_clue_resolved(self.active_clue[0]['landmark'])
            self.active_clue = None
            self._set_explore(True)
            self._set_state('EXPLORE')
            return

        if self.state == 'RETURN_TO_BASE':
            if pose is None or self.memory.rescue_base is None:
                self._finish_mission()
                return
            bx = self.memory.rescue_base['x']
            by = self.memory.rescue_base['y']
            if math.hypot(pose[0] - bx, pose[1] - by) <= 0.65:
                self._cancel_nav_goal()
                self._stop_robot()
                self._finish_mission()
                return

            if not self.nav_in_flight:
                if self.nav_result_status == 4:
                    self._finish_mission()
                    return
                if self.nav_result_status is not None:
                    self.memory.record_blocked_route(pose[0], pose[1], 'return_to_base_replan')
                    self.nav_result_status = None
                self._send_nav_goal(bx, by, 0.0)
            elif now - self.state_entered_wall > 60.0:
                self._cancel_nav_goal()
                self._finish_mission()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._save_final_outputs()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
