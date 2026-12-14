import json
import time
from typing import Any, Callable, Dict, Optional

from rclpy.node import Node
from std_msgs.msg import String


class RescueInterfaceAdapter:
    """Swappable adapter for the organizer's rescue confirmation and hint ROS interface.

    When the organizer releases their official ROS package/topics/services, only this module
    needs to be updated while perception, semantic memory, and mission control stay unchanged.
    """

    def __init__(
        self,
        node: Node,
        request_topic: str = '/organizer/rescue_request',
        response_topic: str = '/organizer/rescue_response',
        on_response: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self._node = node
        self._on_response = on_response
        self._latest_response: Optional[Dict[str, Any]] = None

        self._req_pub = node.create_publisher(String, request_topic, 10)
        self._resp_sub = node.create_subscription(
            String, response_topic, self._response_cb, 10
        )

    def _response_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except Exception as exc:
            self._node.get_logger().warn(f'Invalid organizer response JSON: {exc}')
            return
        self._latest_response = data
        if self._on_response is not None:
            self._on_response(data)

    def send_rescue_request(self, survivor_id: str, robot_x: float, robot_y: float, surv_x: float, surv_y: float) -> None:
        self._latest_response = None
        payload = {
            'survivor_id': survivor_id,
            'robot_x': round(robot_x, 3),
            'robot_y': round(robot_y, 3),
            'survivor_x': round(surv_x, 3),
            'survivor_y': round(surv_y, 3),
            'timestamp': time.time(),
        }
        msg = String()
        msg.data = json.dumps(payload)
        self._req_pub.publish(msg)

    def pop_response(self) -> Optional[Dict[str, Any]]:
        resp = self._latest_response
        self._latest_response = None
        return resp
