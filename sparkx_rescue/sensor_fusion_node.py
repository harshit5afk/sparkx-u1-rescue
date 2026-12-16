import json
import time
from typing import Any, Dict

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from sparkx_rescue.sensor_fusion_engine import SensorFusionEngine


class SensorFusionNode(Node):
    """ROS 2 Sensor Fusion node combining Vision, LiDAR, Thermal, Acoustic, Seismic, and supplementary CO2."""

    def __init__(self) -> None:
        super().__init__('sensor_fusion_node')
        self.engine = SensorFusionEngine()
        self.latest_acoustic: Dict[str, Any] = {}
        self.latest_seismic: Dict[str, Any] = {}
        self.latest_co2: Dict[str, Any] = {'co2_ppm': 420.0, 'supplementary_only': True}
        self.night_mode: bool = False

        self.create_subscription(String, '/sparkx/detections', self._vision_cb, 10)
        self.create_subscription(String, '/sparkx/thermal_detections', self._thermal_cb, 10)
        self.create_subscription(String, '/sparkx/acoustic_cues', self._acoustic_cb, 10)
        self.create_subscription(String, '/sparkx/seismic_cues', self._seismic_cb, 10)
        self.create_subscription(String, '/sparkx/co2_ppm', self._co2_cb, 10)
        self.create_subscription(String, '/sparkx/scene_decision', self._scene_cb, 10)

        self.fused_pub = self.create_publisher(String, '/sparkx/fused_survivors', 10)
        self.create_timer(1.0, self._publish_fused)
        self.get_logger().info('SensorFusionNode active -> /sparkx/fused_survivors')

    def _scene_cb(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            self.night_mode = bool(d.get('night_rescue_mode', False))
            self.engine.night_mode = self.night_mode
        except Exception:
            pass

    def _vision_cb(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        now = time.time()
        for det in d.get('detections') or []:
            if det.get('category') != 'survivor':
                continue
            mx, my = det.get('map_x'), det.get('map_y')
            if mx is None or my is None:
                continue
            src = str(det.get('source', 'opencv'))
            conf = float(det.get('confidence', 0.6))
            self.engine.add_observation(float(mx), float(my), src, conf, now_ts=now, reliable=True)
            if 'lidar_scan' in (det.get('modalities') or []):
                self.engine.add_observation(float(mx), float(my), 'lidar_scan', 0.85, now_ts=now, reliable=True)

    def _thermal_cb(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        now = time.time()
        for det in d.get('detections') or []:
            mx, my = det.get('map_x'), det.get('map_y')
            if mx is not None and my is not None:
                self.engine.add_observation(
                    float(mx), float(my), 'virtual_thermal',
                    float(det.get('confidence', 0.7)), now_ts=now, reliable=True,
                )

    def _acoustic_cb(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        self.latest_acoustic = d
        now = time.time()
        reliable = not bool(d.get('motor_interference', False))
        for cue in d.get('cues') or []:
            mx, my = cue.get('map_x'), cue.get('map_y')
            if mx is not None and my is not None:
                self.engine.add_observation(
                    float(mx), float(my), 'virtual_acoustic',
                    float(cue.get('confidence', 0.5)), now_ts=now, reliable=reliable,
                )

    def _seismic_cb(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        self.latest_seismic = d
        now = time.time()
        reliable = bool(d.get('stationary_coupled', False))
        for cue in d.get('cues') or []:
            mx, my = cue.get('map_x'), cue.get('map_y')
            if mx is not None and my is not None:
                self.engine.add_observation(
                    float(mx), float(my), 'virtual_seismic',
                    float(cue.get('confidence', 0.5)), now_ts=now, reliable=reliable,
                )

    def _co2_cb(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            self.latest_co2 = d
            self.engine.update_co2(float(d.get('co2_ppm', 420.0)))
        except Exception:
            pass

    def _publish_fused(self) -> None:
        fused = self.engine.evaluate()
        payload = {
            'timestamp': time.time(),
            'fusion_mode': 'NIGHT_MULTI_SENSOR' if self.night_mode else 'DAY_MULTI_SENSOR',
            'co2_ppm': self.latest_co2.get('co2_ppm', 420.0),
            'acoustic_motor_interference': bool(self.latest_acoustic.get('motor_interference', False)),
            'acoustic_cues_count': len(self.latest_acoustic.get('cues') or []),
            'seismic_coupled': bool(self.latest_seismic.get('stationary_coupled', False)),
            'seismic_cues_count': len(self.latest_seismic.get('cues') or []),
            'hypotheses': fused,
        }
        m = String()
        m.data = json.dumps(payload)
        self.fused_pub.publish(m)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SensorFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
