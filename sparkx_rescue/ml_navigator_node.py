import json
import math
import os
import time
from typing import Dict, List, Optional

import cv2
import joblib
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from nav2_msgs.msg import SpeedLimit
from rclpy.node import Node
from sensor_msgs.msg import Image, Imu, LaserScan
from std_msgs.msg import Bool, Float32, String

SPEED_SCALE_MAP: Dict[str, float] = {
    'open_corridor': 100.0,
    'room_junction': 95.0,
    'narrow_debris': 80.0,
    'blocked_passage': 65.0,
}


class MLNavigatorNode(Node):
    """Runs trained RandomForest model on LiDAR + camera features for scene/navigation decisions."""

    def __init__(self) -> None:
        super().__init__('ml_navigator_node')
        self.declare_parameter('model_file', 'scene_nav_model.joblib')
        self.declare_parameter('publish_hz', 4.0)
        self.declare_parameter('enable_speed_limit', True)

        model_file = self.get_parameter('model_file').get_parameter_value().string_value
        if not os.path.isabs(model_file) and not os.path.exists(model_file):
            try:
                pkg_model = os.path.join(
                    get_package_share_directory('sparkx_rescue'), 'models', model_file
                )
                if os.path.exists(pkg_model):
                    model_file = pkg_model
            except Exception:
                pass

        if not os.path.exists(model_file):
            raise FileNotFoundError(
                f'Trained ML model not found at {model_file}. Run scripts/train_nav_model.py first.'
            )

        bundle = joblib.load(model_file)
        self.clf = bundle['model']
        self.labels: List[str] = bundle['labels']
        self.enable_speed_limit = self.get_parameter('enable_speed_limit').get_parameter_value().bool_value
        hz = self.get_parameter('publish_hz').get_parameter_value().double_value

        self.bridge = CvBridge()
        self.latest_scan: Optional[LaserScan] = None
        self.brightness: float = 0.5
        self.clutter: float = 0.08
        self.last_img_wall: float = 0.0
        self.pitch_deg: float = 0.0
        self.roll_deg: float = 0.0
        self.imu_seen: bool = False
        self.forced_night_mode: bool = False
        self.battery_pct: float = 100.0
        self.last_battery_wall: float = time.monotonic()

        self.create_subscription(LaserScan, '/scan', self._scan_cb, 10)
        self.create_subscription(Image, '/camera/image_raw', self._image_cb, 10)
        self.create_subscription(Imu, '/imu', self._imu_cb, 10)
        self.create_subscription(Bool, '/sparkx/night_mode', self._night_cb, 10)

        self.decision_pub = self.create_publisher(String, '/sparkx/scene_decision', 10)
        self.speed_pub = self.create_publisher(SpeedLimit, '/speed_limit', 10)
        self.stability_pub = self.create_publisher(String, '/sparkx/stability', 10)
        self.battery_pub = self.create_publisher(Float32, '/sparkx/battery_level', 10)
        self.create_timer(1.0 / max(hz, 1.0), self._timer_cb)

        self.get_logger().info(f'MLNavigatorNode loaded {model_file} (classes={self.labels}).')

    def _scan_cb(self, msg: LaserScan) -> None:
        self.latest_scan = msg

    def _night_cb(self, msg: Bool) -> None:
        self.forced_night_mode = bool(msg.data)
        self.get_logger().info(f'Night Rescue Mode forced={"ON" if self.forced_night_mode else "AUTO"}')

    def _imu_cb(self, msg: Imu) -> None:
        q = msg.orientation
        sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
        cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        self.roll_deg = math.degrees(math.atan2(sinr_cosp, cosr_cosp))

        sinp = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
        self.pitch_deg = math.degrees(math.asin(sinp))
        self.imu_seen = True

    def _image_cb(self, msg: Image) -> None:
        now = time.monotonic()
        if now - self.last_img_wall < 0.25:
            return
        self.last_img_wall = now
        try:
            gray = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
        except Exception:
            return
        self.brightness = float(np.mean(gray)) / 255.0
        edges = cv2.Canny(gray, 60, 150)
        self.clutter = float(np.count_nonzero(edges)) / float(edges.size)

    def _extract_sector_clearances(self, scan: LaserScan) -> np.ndarray:
        """Compute minimum clearance across 8 sectors: front, fl, left, bl, back, br, right, fr."""
        buckets: List[List[float]] = [[] for _ in range(8)]
        for i, r in enumerate(scan.ranges):
            val = float(r) if (math.isfinite(r) and r >= scan.range_min) else 6.0
            val = min(val, 6.0)
            ang = math.atan2(
                math.sin(scan.angle_min + i * scan.angle_increment),
                math.cos(scan.angle_min + i * scan.angle_increment),
            )
            # Map [-pi, pi] shifted by +pi/8 into 8 sectors centered at 0, 45, 90, ...
            deg = math.degrees(ang)
            if deg < 0:
                deg += 360.0
            sector = int(((deg + 22.5) % 360.0) // 45.0)
            buckets[sector].append(val)

        mins = [min(b) if b else 6.0 for b in buckets]
        return np.array(mins, dtype=np.float32)

    def _timer_cb(self) -> None:
        if self.latest_scan is None:
            return

        sectors = self._extract_sector_clearances(self.latest_scan)
        min_clear = float(np.min(sectors))
        lat_asym = float(abs(sectors[2] - sectors[6]))
        features = np.concatenate([sectors, [min_clear, lat_asym, self.brightness, self.clutter]]).reshape(1, -1)

        probs = self.clf.predict_proba(features)[0]
        cls_idx = int(np.argmax(probs))
        scene_class = self.labels[cls_idx]
        conf = float(probs[cls_idx])
        speed_pct = SPEED_SCALE_MAP.get(scene_class, 80.0)

        tilt_deg = max(abs(self.pitch_deg), abs(self.roll_deg))
        if tilt_deg >= 15.0:
            stability_status = 'UNSTABLE_TILT'
            speed_pct = min(speed_pct, 40.0)
        elif tilt_deg >= 8.0:
            stability_status = 'CAUTION'
            speed_pct = min(speed_pct, 70.0)
        else:
            stability_status = 'STABLE'

        night_active = self.forced_night_mode or (self.brightness < 0.30)
        if night_active:
            speed_pct = min(speed_pct, 60.0)

        now_w = time.monotonic()
        dt_w = max(0.0, now_w - self.last_battery_wall)
        self.last_battery_wall = now_w
        # Gentle simulated drain (~0.04%/s -> ~40 min continuous operation)
        self.battery_pct = max(5.0, self.battery_pct - 0.04 * dt_w)

        scene_severity = (
            'CRITICAL' if (scene_class == 'blocked_passage' or stability_status == 'UNSTABLE_TILT')
            else ('MEDIUM' if (scene_class == 'narrow_debris' or stability_status == 'CAUTION' or night_active)
                  else 'LOW')
        )

        payload = {
            'timestamp': time.time(),
            'scene_class': scene_class,
            'confidence': round(conf, 3),
            'front_clearance_m': round(float(sectors[0]), 3),
            'min_clearance_m': round(min_clear, 3),
            'is_blocked': bool(scene_class == 'blocked_passage'),
            'recommended_speed_pct': speed_pct,
            'pitch_deg': round(self.pitch_deg, 2),
            'roll_deg': round(self.roll_deg, 2),
            'stability_status': stability_status,
            'imu_active': self.imu_seen,
            'ambient_brightness': round(self.brightness, 3),
            'night_rescue_mode': bool(night_active),
            'battery_pct': round(self.battery_pct, 1),
            'severity': scene_severity,
        }
        msg = String()
        msg.data = json.dumps(payload)
        self.decision_pub.publish(msg)

        stab_msg = String()
        stab_msg.data = json.dumps({
            'status': stability_status,
            'pitch_deg': round(self.pitch_deg, 2),
            'roll_deg': round(self.roll_deg, 2),
            'imu_active': self.imu_seen,
        })
        self.stability_pub.publish(stab_msg)

        bat_msg = Float32()
        bat_msg.data = round(self.battery_pct, 1)
        self.battery_pub.publish(bat_msg)

        if self.enable_speed_limit:
            lim = SpeedLimit()
            lim.header.stamp = self.get_clock().now().to_msg()
            lim.percentage = True
            lim.speed_limit = float(speed_pct)
            self.speed_pub.publish(lim)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MLNavigatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
