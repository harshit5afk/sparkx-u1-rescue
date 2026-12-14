import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SparkX U1 — Autonomous Rescue Dashboard</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 18px; }
    h1 { margin: 0 0 6px 0; font-size: 22px; }
    .sub { color: var(--muted); font-size: 13px; margin-bottom: 16px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }
    .card { background: var(--card); border-radius: 10px; padding: 14px; border: 1px solid #334155; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 12px; background: var(--accent); color: #0f172a; }
    .badge.ok { background: var(--ok); }
    .badge.warn { background: var(--warn); }
    .kpis { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 10px; }
    .kpi { background: #0f172a; padding: 10px; border-radius: 8px; }
    .kpi .v { font-size: 20px; font-weight: 700; }
    .kpi .l { font-size: 11px; color: var(--muted); }
    img { width: 100%; border-radius: 8px; background: #020617; min-height: 200px; object-fit: contain; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
    th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #334155; }
    th { color: var(--muted); font-weight: 600; }
    .btns { display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
    button { background: var(--accent); color: #0f172a; border: none; padding: 8px 12px; border-radius: 6px; font-weight: 600; cursor: pointer; }
    button.sec { background: #334155; color: var(--text); }
  </style>
</head>
<body>
  <h1>SparkX U1 — Autonomous Disaster Rescue Monitor</h1>
  <div class="sub">ROS 2 Humble + Gazebo | SLAM + Nav2 + OpenCV/YOLO + RandomForest ML + Semantic Memory</div>
  <div class="grid">
    <div class="card">
      <div>Mission State: <span id="state" class="badge">INIT</span> &nbsp; Elapsed: <b id="elapsed">0s</b></div>
      <div style="margin-top:8px;font-size:13px;">ML Scene Decision: <b id="scene">-</b> (<span id="sceneConf">-</span>)</div>
      <div class="kpis">
        <div class="kpi"><div class="v" id="kSurv">0 / 0</div><div class="l">Rescued / Detected</div></div>
        <div class="kpi"><div class="v" id="kLm">0</div><div class="l">Landmarks Mapped</div></div>
        <div class="kpi"><div class="v" id="kClues">0</div><div class="l">Pending Clues</div></div>
        <div class="kpi"><div class="v" id="kBlk">0</div><div class="l">Blocked Routes</div></div>
      </div>
      <div class="btns">
        <button onclick="downloadJson()">Download Memory JSON</button>
        <button class="sec" onclick="returnBase()">Return to Base</button>
      </div>
    </div>
    <div class="card">
      <div style="font-weight:600;margin-bottom:8px;">Live Robot Camera (10 FPS + Detections)</div>
      <img id="cam" src="/stream.mjpg" alt="Waiting for camera stream..." />
    </div>
    <div class="card">
      <div style="font-weight:600;">Survivors & Hints</div>
      <table><thead><tr><th>ID</th><th>Map (x,y)</th><th>Status</th><th>Conf</th><th>Hint</th></tr></thead><tbody id="tSurv"></tbody></table>
    </div>
    <div class="card">
      <div style="font-weight:600;">Mapped Landmarks & Clues</div>
      <table><thead><tr><th>Label</th><th>Map (x,y)</th><th>Obs</th><th>Source</th></tr></thead><tbody id="tLm"></tbody></table>
      <div id="clueBox" style="margin-top:10px;font-size:12px;color:#cbd5e1;"></div>
    </div>
  </div>
<script>
async function refresh() {
  try {
    const r = await fetch('/api/state');
    const d = await r.json();
    const ms = d.mission_status || {};
    const mem = d.semantic_memory || {};
    const sum = mem.summary || ms.summary || {};
    const st = ms.state || 'WAITING';
    const badge = document.getElementById('state');
    badge.textContent = st;
    badge.className = 'badge ' + (st === 'MISSION_COMPLETE' ? 'ok' : (st === 'MISSION_INCOMPLETE' || st.includes('CLUE') || st.includes('APPROACH') ? 'warn' : ''));
    document.getElementById('elapsed').textContent = (ms.elapsed_sec || 0) + 's';
    const sc = d.scene_decision || {};
    document.getElementById('scene').textContent = sc.scene_class || ms.scene || '-';
    document.getElementById('sceneConf').textContent = sc.confidence ? (Math.round(sc.confidence * 100) + '%') : '-';
    document.getElementById('kSurv').textContent = (sum.total_survivors_rescued || 0) + ' / ' + (sum.total_survivors_detected || 0);
    document.getElementById('kLm').textContent = sum.landmarks_mapped || 0;
    document.getElementById('kClues').textContent = sum.pending_clues_unresolved || 0;
    document.getElementById('kBlk').textContent = sum.blocked_routes_logged || 0;

    const survRows = (mem.survivors || []).map(s =>
      `<tr><td>${s.id}</td><td>(${s.x}, ${s.y})</td><td>${s.status}</td><td>${s.confidence}</td><td>${s.hint ? s.hint.text : '-'}</td></tr>`
    ).join('');
    document.getElementById('tSurv').innerHTML = survRows || '<tr><td colspan="5">None yet</td></tr>';

    const lmRows = Object.values(mem.landmarks || {}).map(l =>
      `<tr><td>${l.label}</td><td>(${l.x}, ${l.y})</td><td>${l.observations}</td><td>${l.source}</td></tr>`
    ).join('');
    document.getElementById('tLm').innerHTML = lmRows || '<tr><td colspan="4">None yet</td></tr>';

    const clues = (mem.pending_clues || []).map(c =>
      `<div>• <b>${c.landmark}</b> (${c.relation}): "${c.text}" — <i>${c.resolved ? 'resolved' : 'pending'}</i></div>`
    ).join('');
    document.getElementById('clueBox').innerHTML = clues ? ('<b>Clues:</b>' + clues) : '';
  } catch (e) {}
}
function downloadJson() { window.location = '/api/memory.json'; }
async function returnBase() { await fetch('/api/return_to_base', {method: 'POST'}); }
setInterval(refresh, 1000);
refresh();
</script>
</body>
</html>
"""


class WebDashboardNode(Node):
    """Lightweight web dashboard streaming smooth 10 FPS camera + detection boxes and mission state."""

    def __init__(self) -> None:
        super().__init__('web_dashboard')
        self.declare_parameter('port', 8080)
        self.declare_parameter('output_dir', os.path.expanduser('~/sparkx_outputs'))

        self.port = int(self.get_parameter('port').get_parameter_value().integer_value)
        self.output_dir = os.path.expanduser(
            self.get_parameter('output_dir').get_parameter_value().string_value
        )
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.mission_status: Dict[str, Any] = {}
        self.scene_decision: Dict[str, Any] = {}
        self.latest_dets: List[Dict[str, Any]] = []
        self.latest_dets_wall: float = 0.0
        self.latest_jpg: Optional[bytes] = None
        self.last_encode_wall: float = 0.0

        self.create_subscription(String, '/sparkx/mission_status', self._status_cb, 10)
        self.create_subscription(String, '/sparkx/scene_decision', self._scene_cb, 10)
        self.create_subscription(String, '/sparkx/detections', self._det_cb, 10)
        self.create_subscription(Image, '/camera/image_raw', self._img_cb, 5)
        self.return_pub = self.create_publisher(Bool, '/sparkx/return_to_base', 10)

        node_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                path = self.path.split('?')[0]
                if path == '/':
                    body = DASHBOARD_HTML.encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == '/api/state':
                    mem = node_ref._read_memory()
                    with node_ref.lock:
                        payload = {
                            'mission_status': node_ref.mission_status,
                            'scene_decision': node_ref.scene_decision,
                            'semantic_memory': mem,
                        }
                    body = json.dumps(payload).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == '/api/memory.json':
                    mem = json.dumps(node_ref._read_memory(), indent=2).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Disposition', 'attachment; filename="semantic_memory.json"')
                    self.send_header('Content-Length', str(len(mem)))
                    self.end_headers()
                    self.wfile.write(mem)
                elif path == '/frame.jpg':
                    with node_ref.lock:
                        jpg = node_ref.latest_jpg
                    if jpg is None:
                        self.send_response(204)
                        self.end_headers()
                    else:
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Content-Length', str(len(jpg)))
                        self.end_headers()
                        self.wfile.write(jpg)
                elif path == '/stream.mjpg':
                    self.send_response(200)
                    self.send_header('Cache-Control', 'no-cache, private')
                    self.send_header('Pragma', 'no-cache')
                    self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                    self.end_headers()
                    try:
                        while rclpy.ok():
                            with node_ref.lock:
                                jpg = node_ref.latest_jpg
                            if jpg is not None:
                                self.wfile.write(b'--frame\r\n')
                                self.wfile.write(b'Content-Type: image/jpeg\r\n')
                                self.wfile.write(f'Content-Length: {len(jpg)}\r\n\r\n'.encode('ascii'))
                                self.wfile.write(jpg)
                                self.wfile.write(b'\r\n')
                            time.sleep(0.1)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if self.path == '/api/return_to_base':
                    msg = Bool()
                    msg.data = True
                    node_ref.return_pub.publish(msg)
                    self.send_response(200)
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

        class ReusableServer(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self.server = ReusableServer(('0.0.0.0', self.port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.get_logger().info(f'WebDashboard live at http://localhost:{self.port}')

    def _status_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            with self.lock:
                self.mission_status = data
        except Exception:
            pass

    def _scene_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            with self.lock:
                self.scene_decision = data
        except Exception:
            pass

    def _det_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            with self.lock:
                self.latest_dets = data.get('detections', [])
                self.latest_dets_wall = time.monotonic()
        except Exception:
            pass

    def _img_cb(self, msg: Image) -> None:
        now = time.monotonic()
        if now - self.last_encode_wall < 0.09:
            return
        self.last_encode_wall = now
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            with self.lock:
                dets = list(self.latest_dets) if (now - self.latest_dets_wall < 1.8) else []
            for det in dets:
                bbox = det.get('bbox')
                if not bbox or len(bbox) != 4:
                    continue
                x1, y1, x2, y2 = [int(v) for v in bbox]
                color = (0, 140, 255) if det.get('category') == 'survivor' else (255, 200, 0)
                cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
                tag = f"{det.get('label', '')} {det.get('distance', '')}m"
                cv2.putText(bgr, tag, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                with self.lock:
                    self.latest_jpg = buf.tobytes()
        except Exception:
            pass

    def _read_memory(self):
        path = os.path.join(self.output_dir, 'semantic_memory.json')
        if not os.path.exists(path):
            return {}
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return {}

    def destroy_node(self) -> None:
        try:
            self.server.shutdown()
            self.server.server_close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WebDashboardNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
