"""TEAM FILE 1 of 4 - perception.py

Multi-sensor perception for SparkX (ROS 2 Jazzy + Gazebo Harmonic):
  1. Thermal (301.8-315.5 K) + aligned Depth + RGB features -> trained Level-1 NumPy MLP (`models/person_mlp.json`)
     to separate real survivors from cold mannequin decoys and smoky-world heated objects (drums/beams/lockers).
  2. Saturated thermal fire detection (>= 380 K) for safe keepout routing.
  3. ArUco marker reading (`DICT_4X4_100`, 0.825 m tags) for clue-led rescues (+50 bonus).
  4. High-precision geometry+color classification of distinct rescue landmarks (`water_tank`, `container`, `tent`).
"""
import json
import math
import os

import cv2
import numpy as np
import rclpy
import tf2_ros
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose


class Perception(Node):
    def __init__(self):
        super().__init__('sparkx_perception')
        self.bridge = CvBridge()
        self.model_dir = self.declare_parameter('model_dir', '').value
        self.person_thresh = float(self.declare_parameter('person_prob_threshold', 0.72).value)
        self.max_detect_range_m = float(self.declare_parameter('max_detect_range_m', 11.2).value)
        self.marker_tag_size_m = float(self.declare_parameter('marker_tag_size_m', 0.825).value)
        self.enable_landmarks = bool(self.declare_parameter('enable_landmark_detection', True).value)

        self.model = self.load_team_model()
        self.hog_svm = self._load_optional_hog_svm()
        if self.hog_svm is not None:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        else:
            self.hog = None

        # Latest synchronized sensor buffers
        self.thermal_k = None
        self.rgb = None
        self.depth_m = None
        self.stamp = None
        self.rgb_stamp = None
        self.K_thermal = None
        self.K_rgb = None
        self._R_ct = None
        self._t_ct = None

        self.create_subscription(Image, '/thermal/image_raw', self.on_thermal, qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/color/image_raw', self.on_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/depth/image_raw', self.on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/thermal/camera_info',
                                 lambda m: setattr(self, 'K_thermal', np.array(m.k, dtype=np.float64).reshape(3, 3)), 5)
        self.create_subscription(CameraInfo, '/camera/color/camera_info',
                                 lambda m: setattr(self, 'K_rgb', np.array(m.k, dtype=np.float64).reshape(3, 3)), 5)
        self.tf = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf, self)

        self.aruco_dict = self._init_aruco_dict()
        self.pub = self.create_publisher(Detection3DArray, '/perception/detections', 10)
        self.pub_snap = self.create_publisher(CompressedImage, '/perception/snapshot', 2)
        self.create_timer(1.0 / float(self.declare_parameter('rate_hz', 5.0).value), self.process)
        self.get_logger().info('sparkx_perception initialized (thermal+depth+RGB MLP + ArUco DICT_4X4_100).')

    @staticmethod
    def _init_aruco_dict():
        if not hasattr(cv2, 'aruco'):
            return None
        try:
            return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
        except Exception:
            try:
                return cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_100)
            except Exception:
                return None

    # ------------------------------------------------------------------ trained model (Level 1 JSON)
    def load_team_model(self):
        if not self.model_dir:
            self.get_logger().warn('model_dir parameter is empty; using physical fallback classifier.')
            return None
        path = os.path.join(self.model_dir, 'person_mlp.json')
        if not os.path.isfile(path):
            self.get_logger().error(f'Trained model missing at {path}; using physical fallback classifier.')
            return None
        try:
            with open(path, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            return {
                'mean': np.asarray(raw['mean'], dtype=np.float64),
                'std': np.where(np.asarray(raw['std'], dtype=np.float64) < 1e-6, 1.0, np.asarray(raw['std'], dtype=np.float64)),
                'W1': np.asarray(raw['W1'], dtype=np.float64),
                'b1': np.asarray(raw['b1'], dtype=np.float64),
                'W2': np.asarray(raw['W2'], dtype=np.float64),
                'b2': float(raw['b2']),
            }
        except Exception as exc:
            self.get_logger().error(f'Failed loading {path}: {exc}')
            return None

    def _load_optional_hog_svm(self):
        """Optionally load OpenCV cv2.ml.SVM model (`survivor_svm.yml`) if trained."""
        if not self.model_dir:
            return None
        path = os.path.join(self.model_dir, 'survivor_svm.yml')
        if not os.path.isfile(path):
            return None
        try:
            svm = cv2.ml.SVM_load(path)
            if svm is not None and not svm.empty() and svm.isTrained():
                self.get_logger().info(f'Loaded auxiliary HOG/SVM classifier: {path}')
                return svm
        except Exception as exc:
            self.get_logger().warn(f'Ignoring invalid survivor_svm.yml: {exc}')
        return None

    def _predict_person_prob(self, feat_vec: np.ndarray) -> float:
        """Run our trained Level-1 NumPy MLP (Day/Night/Smoky invariant)."""
        if self.model is not None:
            n_in = len(self.model['mean'])
            x_vec = feat_vec[:n_in].astype(np.float64)
            z = (x_vec - self.model['mean']) / self.model['std']
            a1 = np.tanh(z @ self.model['W1'] + self.model['b1'])
            logit = float(np.clip(a1 @ self.model['W2'] + self.model['b2'], -25.0, 25.0))
            return 1.0 / (1.0 + math.exp(-logit))
        # Physics fallback: thermal band + thermal gradient + non-box solidity
        temp_k = feat_vec[0] * 15.0 + 300.0
        t_iqr = feat_vec[3] * 6.0
        sol = feat_vec[7]
        if 302.5 <= temp_k <= 314.0 and sol < 0.78 and t_iqr >= 0.9:
            return 0.78
        return 0.15

    # ------------------------------------------------------------------ sensors
    def on_thermal(self, msg):
        raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        self.thermal_k = raw.astype(np.float32) * 0.01
        self.stamp = msg.header.stamp

    def on_rgb(self, msg):
        self.rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
        self.rgb_stamp = msg.header.stamp

    def on_depth(self, msg):
        self.depth_m = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')

    # ------------------------------------------------------------------ geometry helpers
    def _ensure_thermal_to_cam_tf(self) -> bool:
        if self._R_ct is not None:
            return True
        try:
            tf_msg = self.tf.lookup_transform('camera_color_optical_frame', 'thermal_optical_frame', rclpy.time.Time())
            tr = tf_msg.transform.translation
            q = tf_msg.transform.rotation
            x, y, z, w = q.x, q.y, q.z, q.w
            self._R_ct = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ], dtype=np.float64)
            self._t_ct = np.array([tr.x, tr.y, tr.z], dtype=np.float64)
            return True
        except Exception:
            return False

    def pixel_to_map(self, u, v, range_m, K, frame, stamp=None):
        """Transform pixel (u, v) at range_m in `frame` into the `map` frame using image stamp when available."""
        if K is None or K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
            return None
        t = None
        if stamp is not None:
            try:
                t = self.tf.lookup_transform('map', frame, stamp, timeout=Duration(seconds=0.03)).transform
            except Exception:
                t = None
        if t is None:
            try:
                t = self.tf.lookup_transform('map', frame, rclpy.time.Time()).transform
            except Exception:
                return None

        p = np.array([(u - K[0, 2]) / K[0, 0] * range_m, (v - K[1, 2]) / K[1, 1] * range_m, range_m], dtype=np.float64)
        q = t.rotation
        x, y, z, w = q.x, q.y, q.z, q.w
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ], dtype=np.float64)
        m = R @ p + np.array([t.translation.x, t.translation.y, t.translation.z], dtype=np.float64)
        return float(m[0]), float(m[1]), float(m[2])

    def _align_thermal_box_to_rgb(self, tx, ty, tw, th, Kt, Kc):
        """Project thermal bbox center/corners into RGB/Depth pixels iteratively using depth_m."""
        dh, dw = self.depth_m.shape[:2]
        u_c_th = tx + 0.5 * tw
        v_c_th = ty + 0.5 * th
        ray = np.array([(u_c_th - Kt[0, 2]) / Kt[0, 0], (v_c_th - Kt[1, 2]) / Kt[1, 1], 1.0], dtype=np.float64)

        has_tf = self._ensure_thermal_to_cam_tf()
        d_est = 4.0
        d_spread = 0.20
        uc, vc = dw * 0.5, dh * 0.5
        for _ in range(2):
            if has_tf:
                p_cam = self._R_ct @ (ray * d_est) + self._t_ct
                if p_cam[2] <= 0.15:
                    return None
                uc = Kc[0, 0] * (p_cam[0] / p_cam[2]) + Kc[0, 2]
                vc = Kc[1, 1] * (p_cam[1] / p_cam[2]) + Kc[1, 2]
            else:
                uc = Kc[0, 0] * ray[0] + Kc[0, 2]
                vc = Kc[1, 1] * ray[1] + Kc[1, 2]

            u_i, v_i = int(round(uc)), int(round(vc))
            if u_i < 2 or u_i >= dw - 2 or v_i < 2 or v_i >= dh - 2:
                return None
            rad_u = max(4, int(0.35 * tw * (Kc[0, 0] / Kt[0, 0])))
            rad_v = max(4, int(0.35 * th * (Kc[1, 1] / Kt[1, 1])))
            patch = self.depth_m[max(0, v_i - rad_v):min(dh, v_i + rad_v + 1),
                                 max(0, u_i - rad_u):min(dw, u_i + rad_u + 1)]
            valid = patch[np.isfinite(patch) & (patch >= 0.35) & (patch <= 11.8)]
            if valid.size < 4:
                return None
            # Pick foreground percentile (closer than background wall behind person)
            d_est = float(np.percentile(valid, 25))
            fg = valid[valid <= d_est + 0.9]
            if fg.size >= 4:
                d_spread = float(np.percentile(fg, 75) - np.percentile(fg, 25))

        half_w = max(8, int(0.5 * tw * (Kc[0, 0] / Kt[0, 0])))
        half_h = max(8, int(0.5 * th * (Kc[1, 1] / Kt[1, 1])))
        x0 = max(0, int(uc) - half_w)
        y0 = max(0, int(vc) - half_h)
        x1 = min(dw, int(uc) + half_w)
        y1 = min(dh, int(vc) + half_h)
        if x1 - x0 < 6 or y1 - y0 < 6:
            return None
        return float(uc), float(vc), float(d_est), (x0, y0, x1, y1), float(d_spread)

    # ------------------------------------------------------------------ detection modules
    def _detect_thermal_targets(self, Kt, Kc):
        detections = []
        tk = self.thermal_k
        th_h, th_w = tk.shape[:2]

        # 1. Fires (saturated > 380 K) -> route keepout around fire hazard
        fire_mask = (tk >= 380.0).astype(np.uint8)
        if np.count_nonzero(fire_mask) >= 6:
            f_cnts, _ = cv2.findContours(fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in f_cnts:
                if cv2.contourArea(cnt) < 8:
                    continue
                tx, ty, tw, th = cv2.boundingRect(cnt)
                aligned = self._align_thermal_box_to_rgb(tx, ty, tw, th, Kt, Kc)
                if aligned is None:
                    continue
                uc, vc, dist_m, _, _ = aligned
                if dist_m <= 11.5:
                    mp = self.pixel_to_map(uc, vc, dist_m, Kc, 'camera_color_optical_frame', self.rgb_stamp or self.stamp)
                    if mp is not None:
                        detections.append(('fire', mp, 0.95))

        # 2. Warm human-band candidates (301.8 K .. 315.5 K) -> reject mannequins (<301.5) & burnt cars (>320)
        warm = ((tk >= 301.8) & (tk <= 315.5)).astype(np.uint8)
        if np.count_nonzero(warm) < 12:
            return detections
        warm = cv2.morphologyEx(warm, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(warm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        hsv_rgb = None
        frame_bright = max(float(np.mean(self.rgb)), 20.0)
        for cnt in contours:
            area_px = float(cv2.contourArea(cnt))
            if area_px < 14.0:
                continue
            tx, ty, tw, th = cv2.boundingRect(cnt)
            # Ignore full-image sky/ground wash or edge clipping slivers
            if tw >= th_w * 0.85 or th >= th_h * 0.90:
                continue

            roi_t = tk[ty:ty + th, tx:tx + tw]
            warm_vals = roi_t[(roi_t >= 301.5) & (roi_t <= 316.0)]
            if warm_vals.size < 8:
                continue
            mean_t = float(np.mean(warm_vals))
            peak_t = float(np.max(warm_vals))
            t_std = float(np.std(warm_vals))
            t_iqr = float(np.percentile(warm_vals, 90) - np.percentile(warm_vals, 25))
            solidity = float(area_px / max(float(tw * th), 1.0))
            perim = float(cv2.arcLength(cnt, True))
            circ = float(min((4.0 * math.pi * area_px) / max(perim * perim, 1e-5), 1.0))

            aligned = self._align_thermal_box_to_rgb(tx, ty, tw, th, Kt, Kc)
            if aligned is None:
                continue
            uc, vc, dist_m, (rx0, ry0, rx1, ry1), d_spread = aligned
            if dist_m > self.max_detect_range_m:
                continue

            phys_h = (float(th) / float(Kt[1, 1])) * dist_m
            phys_w = (float(tw) / float(Kt[0, 0])) * dist_m
            if phys_h < 0.20 or phys_h > 2.20 or phys_w < 0.18 or phys_w > 2.20:
                continue
            aspect_hw = min(phys_h / max(phys_w, 0.1), 4.5)

            rgb_crop = self.rgb[ry0:ry1, rx0:rx1]
            if rgb_crop.size == 0:
                continue
            if hsv_rgb is None:
                hsv_rgb = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2HSV)
            hsv_crop = hsv_rgb[ry0:ry1, rx0:rx1]
            rel_bright = float(np.mean(rgb_crop)) / frame_bright
            sat = float(np.mean(hsv_crop[:, :, 1])) / 255.0

            feat = np.array([
                (mean_t - 300.0) / 15.0,
                (peak_t - 300.0) / 15.0,
                t_std / 5.0,
                t_iqr / 6.0,
                phys_h,
                phys_w,
                aspect_hw,
                solidity,
                circ,
                rel_bright,
                sat,
                min(d_spread, 0.8) / 0.8,
            ], dtype=np.float64)

            p_person = self._predict_person_prob(feat)
            if self.hog_svm is not None and self.hog is not None and (rx1 - rx0) >= 20 and (ry1 - ry0) >= 48:
                try:
                    patch_bgr = cv2.cvtColor(cv2.resize(rgb_crop, (64, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
                    desc = self.hog.compute(patch_bgr, (8, 8)).reshape(1, -1).astype(np.float32)
                    if int(self.hog_svm.predict(desc)[1].ravel()[0]) == 1:
                        p_person = min(0.99, p_person + 0.08)
                except Exception:
                    pass
            if p_person >= self.person_thresh:
                mp = self.pixel_to_map(uc, vc, dist_m, Kc, 'camera_color_optical_frame', self.rgb_stamp or self.stamp)
                if mp is not None:
                    detections.append(('survivor', mp, round(min(0.99, p_person), 3)))
        return detections

    def _detect_aruco_markers(self, Kc):
        if self.aruco_dict is None:
            return []
        gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        try:
            detector = cv2.aruco.ArucoDetector(self.aruco_dict, cv2.aruco.DetectorParameters())
            corners, ids, _ = detector.detectMarkers(gray)
        except Exception:
            try:
                params = cv2.aruco.DetectorParameters_create()
                corners, ids, _ = cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=params)
            except Exception:
                return []

        if ids is None:
            return []
        dh, dw = self.depth_m.shape[:2]
        out = []
        for c, mid_arr in zip(corners, ids):
            mid = int(mid_arr[0])
            pts = c.reshape((4, 2))
            uc = float(np.mean(pts[:, 0]))
            vc = float(np.mean(pts[:, 1]))
            side_px = float(max(
                np.linalg.norm(pts[0] - pts[1]),
                np.linalg.norm(pts[1] - pts[2]),
                np.linalg.norm(pts[2] - pts[3]),
                np.linalg.norm(pts[3] - pts[0]),
            ))
            if side_px < 10.0:
                continue

            # Combine depth return when < 11.5m with exact 0.825 m tag pinhole geometry beyond 11.5m
            geo_range = float(Kc[0, 0] * self.marker_tag_size_m / side_px)
            range_m = geo_range
            u_i, v_i = int(round(uc)), int(round(vc))
            if 2 <= u_i < dw - 2 and 2 <= v_i < dh - 2:
                patch = self.depth_m[max(0, v_i - 4):min(dh, v_i + 5), max(0, u_i - 4):min(dw, u_i + 5)]
                valid = patch[np.isfinite(patch) & (patch >= 0.4) & (patch <= 11.8)]
                if valid.size >= 4:
                    range_m = float(np.median(valid))

            if 0.5 <= range_m <= 26.0:
                mp = self.pixel_to_map(uc, vc, range_m, Kc, 'camera_color_optical_frame', self.rgb_stamp)
                if mp is not None:
                    out.append((f'marker:{mid}', mp, 0.95))
        return out

    def _detect_color_landmarks(self, Kc):
        """High-precision colored landmark extractor (only emits large, unambiguous objects)."""
        if not self.enable_landmarks:
            return []
        hsv = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2HSV)
        dh, dw = self.depth_m.shape[:2]
        color_specs = [
            ('red', [(np.array([0, 145, 70]), np.array([7, 255, 255])),
                     (np.array([172, 145, 70]), np.array([180, 255, 255]))]),
            ('blue', [(np.array([102, 145, 65]), np.array([130, 255, 255]))]),
            ('green', [(np.array([42, 125, 60]), np.array([82, 255, 255]))]),
            ('yellow', [(np.array([20, 150, 85]), np.array([34, 255, 255]))]),
            ('orange', [(np.array([9, 165, 90]), np.array([19, 255, 255]))]),
        ]
        k5 = np.ones((5, 5), np.uint8)
        out = []
        for cname, ranges in color_specs:
            mask = np.zeros((dh, dw), dtype=np.uint8)
            for lo, hi in ranges:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k5)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < 2200:
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                uc, vc = x + 0.5 * bw, y + 0.5 * bh
                patch = self.depth_m[max(0, int(vc) - 8):min(dh, int(vc) + 9),
                                     max(0, int(uc) - 8):min(dw, int(uc) + 9)]
                valid = patch[np.isfinite(patch) & (patch >= 1.2) & (patch <= 11.5)]
                if valid.size < 6:
                    continue
                dist_m = float(np.median(valid))
                phys_w = (bw / float(Kc[0, 0])) * dist_m
                phys_h = (bh / float(Kc[1, 1])) * dist_m
                mp = self.pixel_to_map(uc, vc, dist_m, Kc, 'camera_color_optical_frame', self.rgb_stamp)
                if mp is None:
                    continue
                # Classify large distinctive landmarks & emergency vehicles from official SparkX specs
                if float(np.std(valid)) > 1.4:
                    continue
                if mp[2] >= 1.5 and 1.4 <= phys_w <= 3.5:
                    out.append((f'water_tank:{cname}', mp, 0.80))
                elif cname == 'red' and 2.3 <= phys_w <= 7.8 and 1.7 <= phys_h <= 3.7 and mp[2] < 2.2:
                    out.append(('fire_truck:red', mp, 0.78))
                elif 2.1 <= phys_w <= 6.8 and 1.7 <= phys_h <= 3.2 and cname in ('red', 'blue', 'green', 'yellow', 'orange'):
                    if 2.3 <= phys_w <= 4.3 and 1.4 <= phys_h <= 3.1 and cname in ('blue', 'orange', 'green', 'yellow'):
                        out.append((f'tent:{cname}', mp, 0.76))
                    else:
                        out.append((f'container:{cname}', mp, 0.78))
                elif cname == 'green' and 1.1 <= phys_w <= 2.4 and 0.9 <= phys_h <= 1.9 and mp[2] < 1.3:
                    out.append(('dumpster:green', mp, 0.75))
                elif 1.4 <= phys_w <= 4.7 and 0.9 <= phys_h <= 1.75 and mp[2] < 1.25 and cname in ('red', 'blue', 'yellow', 'green'):
                    out.append((f'car:{cname}', mp, 0.74))
        return out

    def detect(self):
        if self.K_thermal is None or self.K_rgb is None:
            return []
        if self.K_thermal[0, 0] <= 0.0 or self.K_rgb[0, 0] <= 0.0:
            return []

        results = []
        results.extend(self._detect_thermal_targets(self.K_thermal, self.K_rgb))
        results.extend(self._detect_aruco_markers(self.K_rgb))
        results.extend(self._detect_color_landmarks(self.K_rgb))
        return results

    def process(self):
        if self.thermal_k is None or self.rgb is None or self.depth_m is None:
            return
        out = Detection3DArray()
        out.header.frame_id = 'map'
        out.header.stamp = self.stamp
        for class_id, (x, y, z), score in self.detect():
            d = Detection3D()
            d.header = out.header
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id, h.hypothesis.score = class_id, float(score)
            h.pose.pose.position.x, h.pose.pose.position.y, h.pose.pose.position.z = float(x), float(y), float(z)
            d.results.append(h)
            d.bbox.center.position = h.pose.pose.position
            out.detections.append(d)
        self.pub.publish(out)
        ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(self.rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok:
            snap = CompressedImage()
            snap.header = out.header
            snap.format, snap.data = 'jpeg', jpg.tobytes()
            self.pub_snap.publish(snap)


def main():
    rclpy.init()
    node = Perception()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
