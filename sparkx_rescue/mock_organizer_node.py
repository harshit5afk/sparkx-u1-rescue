import json
import math
from typing import Dict, List

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class MockOrganizerNode(Node):
    """Local mock organizer server for testing rescue confirmation & hint release offline."""

    def __init__(self) -> None:
        super().__init__('mock_organizer_node')
        self.declare_parameter('assist_radius_m', 1.8)
        self.assist_radius = self.get_parameter('assist_radius_m').get_parameter_value().double_value

        self.rescued_count: int = 0
        self.hints: List[Dict] = [
            {
                'landmark': 'red_tank',
                'relation': 'beside',
                'text': 'Another person is in the room beside the red tank.',
            }
        ]

        self.create_subscription(String, '/organizer/rescue_request', self._req_cb, 10)
        self.resp_pub = self.create_publisher(String, '/organizer/rescue_response', 10)
        self.get_logger().info('MockOrganizerNode active (simulating organizer rescue + hint interface).')

    def _req_cb(self, msg: String) -> None:
        try:
            req = json.loads(msg.data)
        except Exception:
            return

        dist = math.hypot(
            float(req['robot_x']) - float(req['survivor_x']),
            float(req['robot_y']) - float(req['survivor_y']),
        )
        if dist <= self.assist_radius:
            hint = self.hints[self.rescued_count] if self.rescued_count < len(self.hints) else None
            self.rescued_count += 1
            resp = {
                'confirmed': True,
                'survivor_id': req['survivor_id'],
                'distance_m': round(dist, 3),
                'hint': hint,
            }
            self.get_logger().info(f"Confirmed rescue for {req['survivor_id']} (dist={dist:.2f}m). Hint={hint}")
        else:
            resp = {
                'confirmed': False,
                'survivor_id': req['survivor_id'],
                'distance_m': round(dist, 3),
                'reason': 'Robot outside assistance distance',
                'hint': None,
            }
            self.get_logger().warn(f"Rejected rescue for {req['survivor_id']} (dist={dist:.2f}m > {self.assist_radius}m)")

        out = String()
        out.data = json.dumps(resp)
        self.resp_pub.publish(out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MockOrganizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
