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
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String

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

        self.create_subscription(LaserScan, '/scan', self._scan_cb, 10)
        self.create_subscription(Image, '/camera/image_raw', self._image_cb, 10)

        self.decision_pub = self.create_publisher(String, '/sparkx/scene_decision', 10)
        self.speed_pub = self.create_publisher(SpeedLimit, '/speed_limit', 10)
        self.create_timer(1.0 / max(hz, 1.0), self._timer_cb)

        self.get_logger().info(f'MLNavigatorNode loaded {model_file} (classes={self.labels}).')

    def _scan_cb(self, msg: LaserScan) -> None:
        self.latest_scan = msg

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

        payload = {
            'timestamp': time.time(),
            'scene_class': scene_class,
            'confidence': round(conf, 3),
            'front_clearance_m': round(float(sectors[0]), 3),
            'min_clearance_m': round(min_clear, 3),
            'is_blocked': bool(scene_class == 'blocked_passage'),
            'recommended_speed_pct': speed_pct,
        }
        msg = String()
        msg.data = json.dumps(payload)
        self.decision_pub.publish(msg)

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
