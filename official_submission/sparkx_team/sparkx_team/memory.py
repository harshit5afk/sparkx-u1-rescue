"""TEAM FILE 2 of 4 - memory.py

Semantic memory, object fusion, clue resolution (`resolve`), and fire/survivor `/team/keepout` publisher.
"""
import json
import math
import struct

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import String
from vision_msgs.msg import Detection3DArray

from sparkx_interfaces.msg import SemanticMap, SemanticObject

MAX_OBJECTS = 220

CARDINAL_ANGLES_ENU = {
    'east_of': 0.0,
    'north_of': math.pi / 2.0,
    'west_of': math.pi,
    'south_of': -math.pi / 2.0,
}


def resolve(hint, objects, start_heading_enu_rad):
    """Turn a clue into a map-frame search area (cx, cy, radius_m) with radius_m <= 8.0, or None if unseen."""
    # 1. Preferred: exact numbered ArUco marker reference (within 2.5 m of survivor per generator spec)
    mid = int(getattr(hint, 'marker_id', -1))
    if mid >= 0:
        m_label = str(mid)
        matched = [
            o for o in objects
            if o.object_class == 'marker' and str(o.label) == m_label
            and o.status != SemanticObject.STATUS_REJECTED
        ]
        if matched:
            best = max(matched, key=lambda o: (o.num_observations, o.confidence))
            bearing_deg = float(getattr(hint, 'marker_bearing_deg', 0.0))
            dist_m = float(getattr(hint, 'marker_distance_m', 0.0))
            ang = math.pi / 2.0 - math.radians(bearing_deg) - float(start_heading_enu_rad)
            cx = float(best.position.x) + dist_m * math.cos(ang)
            cy = float(best.position.y) + dist_m * math.sin(ang)
            return cx, cy, 5.5

    # 2. Fallback: unambiguous semantic landmark (only when marker not used or not yet observed)
    lref = getattr(hint, 'landmark', None)
    if lref is None or not getattr(lref, 'landmark_class', ''):
        return None
    lcls = str(lref.landmark_class)
    if lcls == 'marker':
        return None
    lcol = str(getattr(lref, 'color', '') or '')
    llbl = str(getattr(lref, 'label', '') or '')

    cands = [
        o for o in objects
        if o.object_class == lcls
        and (not lcol or o.color == lcol)
        and (not llbl or o.label == llbl)
        and o.status != SemanticObject.STATUS_REJECTED
    ]
    if len(cands) != 1:
        return None

    lm = cands[0]
    rel = str(getattr(hint, 'relation', 'near'))
    approx_d = float(getattr(hint, 'approx_distance_m', 0.0) or 0.0)
    cx, cy = float(lm.position.x), float(lm.position.y)
    if rel in CARDINAL_ANGLES_ENU:
        d = approx_d if approx_d > 0.5 else 10.0
        ang = CARDINAL_ANGLES_ENU[rel] - float(start_heading_enu_rad)
        cx += d * math.cos(ang)
        cy += d * math.sin(ang)
        return cx, cy, 7.5
    return cx, cy, 7.5


def _merge_radius(cls_name: str) -> float:
    if cls_name == 'survivor':
        return 2.6
    if cls_name == 'fire':
        return 2.0
    if cls_name == 'marker':
        return 3.0
    return 3.8


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


class SemanticMemory(Node):
    def __init__(self):
        super().__init__('sparkx_semantic_memory')
        self.objects = []
        self._seq_by_cls = {}
        self.create_subscription(Detection3DArray, '/perception/detections', self.on_detections, 20)
        self.create_subscription(String, '/team/memory/update', self.on_update, 20)
        self.pub = self.create_publisher(SemanticMap, '/team/semantic_map', 10)
        self.pub_keepout = self.create_publisher(PointCloud2, '/team/keepout', 5)
        rate = float(self.declare_parameter('publish_rate_hz', 1.0).value)
        self.create_timer(1.0 / max(rate, 0.5), self.publish)
        self.get_logger().info('sparkx_semantic_memory ready (object fusion + clue resolve + keepout).')

    def _find_match(self, cls: str, rest: str, pos) -> int:
        rad = _merge_radius(cls)
        best_idx = -1
        best_d = rad
        for idx, o in enumerate(self.objects):
            if o.object_class != cls:
                continue
            if cls in ('sign', 'marker'):
                if str(o.label) != str(rest):
                    continue
                d = distance(o.position, pos)
                if d <= 5.0:
                    return idx
            else:
                if rest and o.color and o.color != rest:
                    continue
                d = distance(o.position, pos)
                if d <= best_d:
                    best_d = d
                    best_idx = idx
        return best_idx

    def on_detections(self, msg):
        for det in msg.detections:
            if not det.results:
                continue
            h = det.results[0]
            cls, _, rest = h.hypothesis.class_id.partition(':')
            pos = h.pose.pose.position
            conf = float(h.hypothesis.score)

            idx = self._find_match(cls, rest, pos)
            if idx < 0 and cls == 'survivor':
                # Never spawn a duplicate tentative survivor near an already rescued survivor
                for ridx, ro in enumerate(self.objects):
                    if ro.object_class == 'survivor' and ro.status == SemanticObject.STATUS_RESCUED:
                        if distance(ro.position, pos) <= 3.2:
                            idx = ridx
                            break
            if idx >= 0:
                o = self.objects[idx]
                if o.status == SemanticObject.STATUS_RESCUED:
                    o.num_observations = int(o.num_observations) + 1
                    continue
                n = int(o.num_observations)
                # Weighted incremental position fusion (clamp drift by max weight)
                w = min(n, 20)
                o.position.x = (o.position.x * w + float(pos.x)) / (w + 1)
                o.position.y = (o.position.y * w + float(pos.y)) / (w + 1)
                o.position.z = (o.position.z * w + float(pos.z)) / (w + 1)
                o.num_observations = n + 1
                o.confidence = float(max(o.confidence, conf))
                o.position_std_m = float(max(0.10, 0.8 / math.sqrt(o.num_observations)))
                if o.status == SemanticObject.STATUS_TENTATIVE and o.num_observations >= 2:
                    o.status = SemanticObject.STATUS_CONFIRMED
                continue

            if len(self.objects) >= MAX_OBJECTS:
                continue

            seq = self._seq_by_cls.get(cls, 0) + 1
            self._seq_by_cls[cls] = seq
            o = SemanticObject()
            o.id = f'{cls}_{seq}'
            o.object_class = cls
            if cls in ('sign', 'marker'):
                o.label = rest
            else:
                o.color = rest
            o.position.x = float(pos.x)
            o.position.y = float(pos.y)
            o.position.z = float(pos.z)
            o.confidence = conf
            o.num_observations = 1
            o.position_std_m = 0.75
            if cls in ('marker', 'fire') and conf >= 0.85:
                o.status = SemanticObject.STATUS_CONFIRMED
            else:
                o.status = SemanticObject.STATUS_TENTATIVE
            self.objects.append(o)

    def on_update(self, msg):
        try:
            u = json.loads(msg.data)
        except ValueError:
            return
        oid = u.get('id')
        updated_pos = None
        new_status = u.get('status')
        for o in self.objects:
            if o.id == oid:
                if 'status' in u:
                    o.status = new_status
                if 'survivor_id' in u:
                    o.survivor_id = u['survivor_id']
                updated_pos = o.position
                break
        if updated_pos is not None and new_status == SemanticObject.STATUS_RESCUED:
            for o in self.objects:
                if o.object_class == 'survivor' and distance(o.position, updated_pos) <= 3.2:
                    o.status = SemanticObject.STATUS_RESCUED
                    if 'survivor_id' in u and not o.survivor_id:
                        o.survivor_id = u['survivor_id']
        if updated_pos is not None:
            self.publish()

    def _publish_keepout(self, stamp):
        pts = []
        for o in self.objects:
            if o.status == SemanticObject.STATUS_REJECTED:
                continue
            ox, oy = float(o.position.x), float(o.position.y)
            if o.object_class == 'fire':
                # Protect against -2/s & health drain within 2.5m fire hazard radius
                for r in (0.6, 1.5, 2.3):
                    steps = 8 if r < 1.0 else 16
                    for k in range(steps):
                        a = 2.0 * math.pi * k / steps
                        pts.append((ox + r * math.cos(a), oy + r * math.sin(a), 0.35))
            elif o.object_class == 'survivor':
                # Prevent physical contact (-50 penalty) while leaving 1.2-2.0m approach zone clear
                pts.append((ox, oy, 0.35))
                for k in range(6):
                    a = 2.0 * math.pi * k / 6.0
                    pts.append((ox + 0.35 * math.cos(a), oy + 0.35 * math.sin(a), 0.35))

        msg = PointCloud2()
        msg.header.frame_id = 'map'
        msg.header.stamp = stamp
        msg.height = 1
        msg.width = len(pts)
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = 12 * len(pts)
        msg.is_dense = True
        if pts:
            msg.data = b''.join(struct.pack('<fff', x, y, z) for x, y, z in pts)
        else:
            msg.data = b''
        self.pub_keepout.publish(msg)

    def publish(self):
        stamp = self.get_clock().now().to_msg()
        m = SemanticMap()
        m.header.frame_id = 'map'
        m.header.stamp = stamp
        # Prioritize confirmed/rescued items cleanly in map order
        m.objects = list(self.objects)
        self.pub.publish(m)
        self._publish_keepout(stamp)


def main():
    rclpy.init()
    node = SemanticMemory()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
