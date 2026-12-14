import json
import math
from typing import Dict, List, Set

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class MockOrganizerNode(Node):
    """Local mock organizer server verifying robot proximity to true world survivors."""

    def __init__(self) -> None:
        super().__init__('mock_organizer_node')
        self.declare_parameter('assist_radius_m', 2.0)
        self.assist_radius = self.get_parameter('assist_radius_m').get_parameter_value().double_value

        # Evaluator ground truth inside mock organizer only (never exposed to robot autonomy)
        self.true_survivors: List[Dict] = [
            {'name': 'world_survivor_1', 'x': 3.6, 'y': -4.0},
            {'name': 'world_survivor_2', 'x': -2.7, 'y': 4.2},
        ]
        self.rescued_true: Set[str] = set()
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

        rx = float(req['robot_x'])
        ry = float(req['robot_y'])
        best_name = None
        best_dist = 999.0
        for ts in self.true_survivors:
            if ts['name'] in self.rescued_true:
                continue
            d = math.hypot(rx - ts['x'], ry - ts['y'])
            if d < best_dist:
                best_dist = d
                best_name = ts['name']

        if best_name is not None and best_dist <= self.assist_radius:
            idx = len(self.rescued_true)
            hint = self.hints[idx] if idx < len(self.hints) else None
            self.rescued_true.add(best_name)
            resp = {
                'confirmed': True,
                'survivor_id': req['survivor_id'],
                'distance_m': round(best_dist, 3),
                'hint': hint,
            }
            self.get_logger().info(f"Confirmed rescue for {best_name} (dist={best_dist:.2f}m). Hint={hint}")
        else:
            resp = {
                'confirmed': False,
                'survivor_id': req['survivor_id'],
                'distance_m': round(best_dist, 3),
                'reason': 'No unrescued survivor within organizer assistance distance',
                'hint': None,
            }
            self.get_logger().warn(f"Rejected rescue for {req['survivor_id']} (nearest={best_dist:.2f}m)")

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
