import json
import math
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener


class VirtualSensorsNode(Node):
    """Simulates physically-constrained virtual Thermal, Acoustic, Seismic, and CO2 sensors in Gazebo."""

    def __init__(self) -> None:
        super().__init__('virtual_sensors_node')
        self.declare_parameter(
            'heat_emitters_json',
            json.dumps([
                {'id': 'emitter_1', 'x': 3.6, 'y': -4.0, 'temp_c': 36.6},
                {'id': 'emitter_2', 'x': -2.7, 'y': 4.2, 'temp_c': 36.4},
            ]),
        )
        self.declare_parameter('publish_hz', 3.0)
        self.declare_parameter('camera_fov_deg', 62.2)

        raw_emitters = self.get_parameter('heat_emitters_json').get_parameter_value().string_value
        try:
            self.emitters: List[Dict] = json.loads(raw_emitters) if raw_emitters else []
        except Exception:
            self.emitters = []

        hz = self.get_parameter('publish_hz').get_parameter_value().double_value
        self.half_fov = math.radians(
            self.get_parameter('camera_fov_deg').get_parameter_value().double_value / 2.0
        )

        self.bridge = CvBridge()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.latest_scan: Optional[LaserScan] = None
        self.linear_speed: float = 0.0
        self.angular_speed: float = 0.0
        self.night_mode: bool = False
        self.last_rgb_dets: List[Dict] = []
        self.last_rgb_wall: float = 0.0
        self._tick_seq: int = 0

        self.create_subscription(LaserScan, '/scan', self._scan_cb, 10)
        self.create_subscription(Odometry, '/odom', self._odom_cb, 10)
        self.create_subscription(Bool, '/sparkx/night_mode', self._night_cb, 10)
        self.create_subscription(String, '/sparkx/detections', self._det_cb, 10)

        self.thermal_img_pub = self.create_publisher(Image, '/sparkx/thermal/image_raw', 5)
        self.thermal_det_pub = self.create_publisher(String, '/sparkx/thermal_detections', 10)
        self.acoustic_pub = self.create_publisher(String, '/sparkx/acoustic_cues', 10)
        self.seismic_pub = self.create_publisher(String, '/sparkx/seismic_cues', 10)
        self.co2_pub = self.create_publisher(String, '/sparkx/co2_ppm', 10)

        self.create_timer(1.0 / max(hz, 1.0), self._tick)
        self.get_logger().info(
            'VirtualSensorsNode active (Thermal LWIR + Acoustic Mic + Seismic Probe + Supplementary CO2).'
        )

    def _scan_cb(self, msg: LaserScan) -> None:
        self.latest_scan = msg

    def _odom_cb(self, msg: Odometry) -> None:
        tw = msg.twist.twist
        self.linear_speed = math.hypot(tw.linear.x, tw.linear.y)
        self.angular_speed = abs(tw.angular.z)

    def _night_cb(self, msg: Bool) -> None:
        self.night_mode = bool(msg.data)

    def _det_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            self.last_rgb_dets = [
                d for d in (data.get('detections') or []) if d.get('category') == 'survivor'
            ]
            self.last_rgb_wall = time.monotonic()
        except Exception:
            pass

    def _get_robot_pose(self) -> Optional[Tuple[float, float, float]]:
        for frame in ('base_footprint', 'base_link'):
            try:
                tf_msg = self.tf_buffer.lookup_transform('map', frame, Time())
                tr = tf_msg.transform.translation
                q = tf_msg.transform.rotation
                yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
                return float(tr.x), float(tr.y), yaw
            except TransformException:
                continue
        return None

    def _has_line_of_sight(self, rel_angle: float, target_dist: float) -> bool:
        """Thermal/IR cannot penetrate solid concrete walls; enforce LiDAR occlusion check."""
        if target_dist > 3.6:
            return False
        if self.latest_scan is None:
            return target_dist <= 2.5
        scan = self.latest_scan
        idx = int((rel_angle - scan.angle_min) / max(scan.angle_increment, 1e-6))
        if idx < 0 or idx >= len(scan.ranges):
            return False
        window = scan.ranges[max(0, idx - 2): min(len(scan.ranges), idx + 3)]
        valid = [float(r) for r in window if math.isfinite(r) and r >= scan.range_min]
        if not valid:
            return True
        nearest_wall = min(valid)
        # Allow minor mannequin geometry tolerance (+0.38m) but reject solid walls between robot & target
        return nearest_wall >= (target_dist - 0.38)

    def _active_targets(self) -> List[Dict]:
        """Use configured world emitters or fall back dynamically to recent vision survivor detections."""
        if self.emitters:
            return self.emitters
        if time.monotonic() - self.last_rgb_wall <= 4.0:
            return [
                {'id': 'vision_target', 'x': d['map_x'], 'y': d['map_y'], 'temp_c': 36.5}
                for d in self.last_rgb_dets
                if d.get('map_x') is not None and d.get('map_y') is not None
            ]
        return []

    def _tick(self) -> None:
        self._tick_seq += 1
        pose = self._get_robot_pose()
        is_stationary = self.linear_speed < 0.03 and self.angular_speed < 0.05

        # Baseline thermal map (320x180) representing ambient indoor surfaces (~21-24 C)
        h, w = 180, 320
        amb_c = 19.0 if self.night_mode else 23.0
        therm_c = np.full((h, w), amb_c, dtype=np.float32)
        # Subtle wall/floor gradient for realistic thermal image texture
        y_grad = np.linspace(1.5, -1.0, h, dtype=np.float32)[:, None]
        therm_c += y_grad

        thermal_dets: List[Dict] = []
        acoustic_cues: List[Dict] = []
        seismic_cues: List[Dict] = []
        nearest_dist = 99.0

        targets = self._active_targets()
        if pose is not None:
            rx, ry, ryaw = pose
            for tgt in targets:
                tx, ty = float(tgt['x']), float(tgt['y'])
                dx, dy = tx - rx, ty - ry
                dist = math.hypot(dx, dy)
                nearest_dist = min(nearest_dist, dist)
                world_ang = math.atan2(dy, dx)
                rel_ang = math.atan2(math.sin(world_ang - ryaw), math.cos(world_ang - ryaw))

                # 1. Thermal LWIR (Line-of-sight only; blocked by walls)
                if abs(rel_ang) <= self.half_fov and self._has_line_of_sight(rel_ang, dist):
                    u = int((0.5 - (rel_ang / (2.0 * self.half_fov))) * w)
                    v = int(h * 0.56)
                    rad_x = max(8, int(24 / max(dist, 0.7)))
                    rad_y = max(16, int(44 / max(dist, 0.7)))
                    yy, xx = np.ogrid[:h, :w]
                    ellipse = ((xx - u) / float(rad_x)) ** 2 + ((yy - v) / float(rad_y)) ** 2
                    heat_mask = np.exp(-1.8 * ellipse).astype(np.float32)
                    peak_c = float(tgt.get('temp_c', 36.5))
                    therm_c = np.maximum(therm_c, amb_c + (peak_c - amb_c) * heat_mask)

                    conf = round(min(0.96, max(0.52, 0.96 - 0.11 * dist)), 3)
                    thermal_dets.append({
                        'label': 'thermal_human',
                        'source': 'virtual_thermal',
                        'confidence': conf,
                        'peak_temp_c': round(peak_c, 1),
                        'distance': round(dist, 2),
                        'map_x': round(tx, 3),
                        'map_y': round(ty, 3),
                        'wall_occluded': False,
                    })

                # 2. Acoustic Mic Array (distress knock/voice up to 4.5m; degraded by motor noise)
                if dist <= 4.5:
                    if is_stationary:
                        ac_conf = round(max(0.45, min(0.92, 0.94 - 0.10 * dist)), 3)
                        db_lvl = round(max(42.0, 74.0 - 5.5 * dist), 1)
                    else:
                        ac_conf = round(max(0.20, 0.55 - 0.08 * dist), 3)
                        db_lvl = round(max(48.0, 70.0 - 4.0 * dist), 1)
                    acoustic_cues.append({
                        'source': 'virtual_acoustic',
                        'type': 'distress_call_or_knock',
                        'bearing_rad': round(rel_ang, 3),
                        'distance_est_m': round(dist, 2),
                        'confidence': ac_conf,
                        'sound_db': db_lvl,
                        'motor_interference': not is_stationary,
                        'map_x': round(tx, 3),
                        'map_y': round(ty, 3),
                    })

                # 3. Seismic Ground Vibration (requires stationary coupling)
                if dist <= 4.0 and is_stationary:
                    seis_conf = round(max(0.40, min(0.88, 0.90 - 0.11 * dist)), 3)
                    seismic_cues.append({
                        'source': 'virtual_seismic',
                        'pattern': 'periodic_tap',
                        'distance_est_m': round(dist, 2),
                        'confidence': seis_conf,
                        'stationary_coupled': True,
                        'map_x': round(tx, 3),
                        'map_y': round(ty, 3),
                    })

        # Render false-color INFERNO thermal frame (20C..38C -> 0..255)
        norm = np.clip((therm_c - 18.0) / 20.0 * 255.0, 0, 255).astype(np.uint8)
        thermal_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
        mode_tag = 'LWIR NIGHT' if self.night_mode else 'LWIR THERMAL'
        cv2.putText(thermal_bgr, mode_tag, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if thermal_dets:
            cv2.putText(
                thermal_bgr,
                f"HEAT {thermal_dets[0]['peak_temp_c']}C ({thermal_dets[0]['distance']}m)",
                (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (120, 255, 255),
                1,
            )

        try:
            t_msg = self.bridge.cv2_to_imgmsg(thermal_bgr, encoding='bgr8')
            t_msg.header.stamp = self.get_clock().now().to_msg()
            t_msg.header.frame_id = 'camera_rgb_frame'
            self.thermal_img_pub.publish(t_msg)
        except Exception:
            pass

        now_ts = time.time()
        self._pub_json(self.thermal_det_pub, {
            'timestamp': now_ts,
            'simulated': True,
            'detections': thermal_dets,
        })
        self._pub_json(self.acoustic_pub, {
            'timestamp': now_ts,
            'simulated': True,
            'is_stationary': is_stationary,
            'motor_interference': not is_stationary,
            'cues': acoustic_cues,
        })
        self._pub_json(self.seismic_pub, {
            'timestamp': now_ts,
            'simulated': True,
            'stationary_coupled': is_stationary,
            'motor_vibration_masked': not is_stationary,
            'cues': seismic_cues,
        })

        # 4. Supplementary CO2 sensor (includes biological/plant drift; never confirmatory)
        drift = 14.0 * math.sin(self._tick_seq * 0.15)
        prox_boost = max(0.0, 95.0 - 20.0 * nearest_dist) if nearest_dist < 4.5 else 0.0
        co2_ppm = round(422.0 + abs(drift) + prox_boost, 1)
        self._pub_json(self.co2_pub, {
            'timestamp': now_ts,
            'simulated': True,
            'co2_ppm': co2_ppm,
            'supplementary_only': True,
            'note': 'Cannot confirm survivors independently (plants/ventilation affect CO2)',
        })

    def _pub_json(self, pub, payload: Dict) -> None:
        m = String()
        m.data = json.dumps(payload)
        pub.publish(m)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VirtualSensorsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
