import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
import rclpy
import torch
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener
from ultralytics import YOLO
from visualization_msgs.msg import Marker, MarkerArray


def transform_point_with_tf(px: float, py: float, pz: float, tf_msg) -> Tuple[float, float, float]:
    """Transform a 3D point using a geometry_msgs/TransformStamped without tf2_geometry_msgs."""
    tr = tf_msg.transform.translation
    q = tf_msg.transform.rotation
    ux, uy, uz, qw = q.x, q.y, q.z, q.w

    # t = 2 * cross(u, v)
    tx = 2.0 * (uy * pz - uz * py)
    ty = 2.0 * (uz * px - ux * pz)
    tz = 2.0 * (ux * py - uy * px)

    # v' = v + qw * t + cross(u, t)
    rx = px + qw * tx + (uy * tz - uz * ty) + tr.x
    ry = py + qw * ty + (uz * tx - ux * tz) + tr.y
    rz = pz + qw * tz + (ux * ty - uy * tx) + tr.z
    return rx, ry, rz


class PerceptionNode(Node):
    """Hybrid YOLO + OpenCV perception node projecting detections into map frame via LiDAR + TF."""

    def __init__(self) -> None:
        super().__init__('perception_node')

        self.declare_parameter('yolo_model', 'yolov8n.pt')
        self.declare_parameter('yolo_conf', 0.45)
        self.declare_parameter('process_hz', 1.2)
        self.declare_parameter('max_detect_range', 3.1)
        self.declare_parameter('low_light_thresh', 90.0)
        self.declare_parameter('enable_opencv_survivor_vest', True)

        model_path = self.get_parameter('yolo_model').get_parameter_value().string_value
        if not os.path.isabs(model_path) and not os.path.exists(model_path):
            try:
                pkg_model = os.path.join(
                    get_package_share_directory('sparkx_rescue'), 'models', model_path
                )
                if os.path.exists(pkg_model):
                    model_path = pkg_model
            except Exception:
                pass
        self.yolo_conf = self.get_parameter('yolo_conf').get_parameter_value().double_value
        process_hz = self.get_parameter('process_hz').get_parameter_value().double_value
        self.min_period = 1.0 / max(process_hz, 0.5)
        self.max_range = self.get_parameter('max_detect_range').get_parameter_value().double_value
        self.low_light_thresh = self.get_parameter('low_light_thresh').get_parameter_value().double_value
        self.enable_vest = self.get_parameter('enable_opencv_survivor_vest').get_parameter_value().bool_value

        self.get_logger().info(f'Loading YOLO model: {model_path}')
        torch.set_num_threads(2)
        self.yolo = YOLO(model_path)
        self.yolo.predict(np.zeros((320, 320, 3), dtype=np.uint8), imgsz=320, verbose=False)
        self.bridge = CvBridge()

        self.fx: Optional[float] = None
        self.cx: Optional[float] = None
        self.img_width: int = 640
        self.latest_scan: Optional[LaserScan] = None
        self.last_process_wall: float = 0.0
        self.forced_night_mode: bool = False
        self.last_low_light: bool = False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(CameraInfo, '/camera/camera_info', self._camera_info_cb, 10)
        self.create_subscription(LaserScan, '/scan', self._scan_cb, 10)
        self.create_subscription(Image, '/camera/image_raw', self._image_cb, 10)
        self.create_subscription(Bool, '/sparkx/night_mode', self._night_cb, 10)

        self.det_pub = self.create_publisher(String, '/sparkx/detections', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/sparkx/detection_markers', 10)
        self.debug_img_pub = self.create_publisher(Image, '/sparkx/debug_image', 10)

        # Persistent visual marker ids per label bucket
        self.marker_seq: int = 0
        self.get_logger().info('PerceptionNode ready (YOLO + OpenCV + LiDAR/TF projection).')

    def _camera_info_cb(self, msg: CameraInfo) -> None:
        if msg.k[0] > 0.0:
            self.fx = float(msg.k[0])
            self.cx = float(msg.k[2])
            self.img_width = int(msg.width)

    def _scan_cb(self, msg: LaserScan) -> None:
        self.latest_scan = msg

    def _night_cb(self, msg: Bool) -> None:
        self.forced_night_mode = bool(msg.data)

    def _enhance_lighting(self, bgr: np.ndarray) -> np.ndarray:
        """Apply CLAHE in LAB space in low-light or Night Rescue Mode."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        is_dark = float(np.mean(gray)) < self.low_light_thresh
        self.last_low_light = is_dark or self.forced_night_mode
        if not self.last_low_light:
            return bgr
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clip = 3.0 if self.forced_night_mode else 2.5
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    def _bearing_from_bbox(self, x1: float, x2: float, img_w: int) -> float:
        u_center = 0.5 * (x1 + x2)
        if self.fx is not None and self.cx is not None:
            return math.atan2(self.cx - u_center, self.fx)
        # Fallback ~62 deg horizontal FOV for TurtleBot3 Waffle camera
        fov_rad = math.radians(62.2)
        fx_est = (img_w / 2.0) / math.tan(fov_rad / 2.0)
        return math.atan2((img_w / 2.0) - u_center, fx_est)

    def _range_at_angle(self, scan: LaserScan, target_angle: float) -> Optional[float]:
        """Return median valid LiDAR range within +/- 1.0 deg, rejecting split doorpost/distant edges."""
        window = math.radians(1.0)
        vals: List[float] = []
        total_beams = 0
        for i, r in enumerate(scan.ranges):
            beam_ang = scan.angle_min + i * scan.angle_increment
            diff = math.atan2(math.sin(beam_ang - target_angle), math.cos(beam_ang - target_angle))
            if abs(diff) <= window:
                total_beams += 1
                if math.isfinite(r) and scan.range_min <= r <= min(scan.range_max - 0.15, self.max_range):
                    vals.append(float(r))
        # Require >= 75% center beams to hit a coherent surface (no doorway edge jumps)
        if not vals or (total_beams > 0 and len(vals) * 4 < total_beams * 3):
            return None
        if max(vals) - min(vals) > 0.35:
            return None
        return float(np.median(vals))

    def _detect_opencv_objects(self, bgr: np.ndarray) -> List[Dict]:
        """Detect color-coded landmarks and high-visibility survivor vests with OpenCV."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, w = bgr.shape[:2]
        min_area = max(320, int(0.0012 * h * w))
        detections: List[Dict] = []

        # Color definitions in HSV: (label, category, list of (lower, upper), min_aspect, max_aspect)
        specs = [
            (
                'red_tank',
                'landmark',
                [
                    (np.array([0, 150, 60]), np.array([7, 255, 255])),
                    (np.array([172, 150, 60]), np.array([180, 255, 255])),
                ],
                0.25,
                2.2,
            ),
            (
                'blue_barrel',
                'landmark',
                [(np.array([102, 150, 60]), np.array([130, 255, 255]))],
                0.25,
                2.2,
            ),
            (
                'yellow_crate',
                'landmark',
                [(np.array([22, 150, 75]), np.array([35, 255, 255]))],
                0.35,
                2.5,
            ),
        ]
        if self.enable_vest:
            specs.append(
                (
                    'survivor',
                    'survivor',
                    [(np.array([11, 175, 100]), np.array([18, 255, 255]))],
                    0.25,
                    2.0,
                )
            )

        kernel = np.ones((5, 5), np.uint8)
        for label, category, ranges, min_ar, max_ar in specs:
            mask = np.zeros((h, w), dtype=np.uint8)
            for low, high in ranges:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, low, high))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            req_area = max(1800, int(0.006 * h * w)) if category == 'survivor' else min_area
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < req_area:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                ar = bw / max(float(bh), 1.0)
                if ar < min_ar or ar > max_ar:
                    continue
                conf = min(0.95, 0.55 + 0.4 * (area / float(h * w * 0.15)))
                detections.append({
                    'label': label,
                    'category': category,
                    'confidence': round(float(conf), 3),
                    'source': 'opencv',
                    'bbox': [int(x), int(y), int(x + bw), int(y + bh)],
                })
        return detections

    def _detect_yolo_objects(self, bgr: np.ndarray) -> List[Dict]:
        """Run YOLO inference and map relevant classes to survivor/landmark labels."""
        results = self.yolo.predict(bgr, conf=self.yolo_conf, imgsz=320, verbose=False)
        detections: List[Dict] = []
        if not results:
            return detections
        names = results[0].names
        allowed_landmarks = {'chair', 'backpack', 'suitcase', 'bottle', 'fire hydrant', 'stop sign', 'bench'}
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            raw_name = str(names.get(cls_id, cls_id)).lower()
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            if raw_name in ('person', 'survivor'):
                label = 'survivor'
                category = 'survivor'
            elif raw_name in allowed_landmarks and conf >= 0.65:
                label = raw_name.replace(' ', '_')
                category = 'landmark'
            else:
                continue
            detections.append({
                'label': label,
                'category': category,
                'confidence': round(conf, 3),
                'source': 'yolo',
                'bbox': [x1, y1, x2, y2],
            })
        return detections

    def _project_to_map(self, det: Dict, img_w: int) -> Optional[Dict]:
        if self.latest_scan is None:
            return None
        x1, _, x2, _ = det['bbox']
        theta = self._bearing_from_bbox(x1, x2, img_w)
        dist = self._range_at_angle(self.latest_scan, theta)
        if dist is None:
            return None

        scan_frame = self.latest_scan.header.frame_id or 'base_scan'
        try:
            tf_msg = self.tf_buffer.lookup_transform('map', scan_frame, Time())
        except TransformException:
            return None

        lx = dist * math.cos(theta)
        ly = dist * math.sin(theta)
        mx, my, mz = transform_point_with_tf(lx, ly, 0.0, tf_msg)

        out = dict(det)
        out['distance'] = round(dist, 3)
        out['bearing_rad'] = round(theta, 4)
        out['map_x'] = round(mx, 3)
        out['map_y'] = round(my, 3)
        out['map_z'] = round(mz, 3)
        return out

    def _publish_markers(self, detections: List[Dict]) -> None:
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        for idx, det in enumerate(detections):
            m = Marker()
            m.header.frame_id = 'map'
            m.header.stamp = stamp
            m.ns = 'sparkx_detections'
            m.id = idx
            m.type = Marker.TEXT_VIEW_FACING
            m.action = Marker.ADD
            m.pose.position.x = float(det['map_x'])
            m.pose.position.y = float(det['map_y'])
            m.pose.position.z = 0.7
            m.pose.orientation.w = 1.0
            m.scale.z = 0.28
            m.text = f"{det['label']} ({det['source']})"
            if det['category'] == 'survivor':
                m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.45, 0.0, 1.0
            else:
                m.color.r, m.color.g, m.color.b, m.color.a = 0.2, 0.85, 1.0, 1.0
            m.lifetime.sec = 2
            arr.markers.append(m)
        if arr.markers:
            self.marker_pub.publish(arr)

    def _image_cb(self, msg: Image) -> None:
        now = time.monotonic()
        if now - self.last_process_wall < self.min_period:
            return
        self.last_process_wall = now

        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().warn(f'cv_bridge conversion failed: {exc}')
            return

        proc = self._enhance_lighting(bgr)
        h, w = proc.shape[:2]

        raw_dets = self._detect_yolo_objects(proc) + self._detect_opencv_objects(proc)
        projected: List[Dict] = []
        annotated = proc.copy()

        overlay_boxes: List[Dict] = []
        for det in raw_dets:
            severity = 'CRITICAL' if det['category'] == 'survivor' else 'INFO'
            det['severity'] = severity
            proj = self._project_to_map(det, w)
            x1, y1, x2, y2 = det['bbox']
            color = (0, 140, 255) if det['category'] == 'survivor' else (255, 200, 0)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            tag = f"{det['label']} {det['confidence']:.2f} [{det['source']}]"
            box_entry = dict(det)
            box_entry['severity'] = severity
            if proj is not None:
                proj['severity'] = severity
                proj['modalities'] = [det['source'], 'lidar_scan']
                box_entry['modalities'] = proj['modalities']
                tag += f" {proj['distance']:.2f}m"
                box_entry['distance'] = proj['distance']
                projected.append(proj)
            else:
                box_entry['modalities'] = [det['source']]
            overlay_boxes.append(box_entry)
            cv2.putText(
                annotated,
                tag,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        payload = {
            'timestamp': time.time(),
            'low_light_enhanced': bool(self.last_low_light),
            'night_mode': bool(self.forced_night_mode),
            'detections': projected,
            'overlay_boxes': overlay_boxes,
        }
        out_msg = String()
        out_msg.data = json.dumps(payload)
        self.det_pub.publish(out_msg)

        self._publish_markers(projected)
        try:
            dbg_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            dbg_msg.header = msg.header
            self.debug_img_pub.publish(dbg_msg)
        except Exception:
            pass


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
