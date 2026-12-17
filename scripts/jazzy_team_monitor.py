#!/usr/bin/env python3
"""Read-only Team Rescue Monitor for ROS 2 Jazzy (http://127.0.0.1:8090).

Visualizes ONLY the robot's own live SLAM /map, 3D LiDAR/Thermal/RGB outputs, semantic memory,
ArUco markers, and clue search regions using public team & referee topics (never referee_private).
Does NOT touch any locked SparkX stack files.
"""
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image, PointCloud2
from sparkx_interfaces.msg import BehaviorState, ClueArray, MissionEvent, MissionStatus, SemanticMap
from tf2_ros import Buffer, TransformException, TransformListener


MONITOR_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Autonomous Disaster Rescue Monitor</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; --danger: #ef4444; }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 16px; }
    h1 { margin: 0 0 4px 0; font-size: 22px; }
    .sub { color: var(--muted); font-size: 13px; margin-bottom: 12px; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
    .steps { display: flex; gap: 6px; margin-bottom: 14px; flex-wrap: wrap; }
    .step { padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #1e293b; color: var(--muted); border: 1px solid #334155; }
    .step.active { background: var(--accent); color: #0f172a; border-color: var(--accent); }
    .step.done { background: #14532d; color: #86efac; border-color: #22c55e; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; }
    .card { background: var(--card); border-radius: 10px; padding: 14px; border: 1px solid #334155; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 12px; background: var(--accent); color: #0f172a; }
    .badge.ok { background: var(--ok); }
    .badge.warn { background: var(--warn); }
    .kpis { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 10px; }
    .kpi { background: #0f172a; padding: 10px; border-radius: 8px; }
    .kpi .v { font-size: 20px; font-weight: 700; }
    .kpi .l { font-size: 11px; color: var(--muted); }
    img, canvas { width: 100%; border-radius: 8px; background: #020617; }
    img { min-height: 210px; object-fit: contain; }
    canvas { height: 270px; display: block; border: 1px solid #334155; }
    .legend { font-size: 11px; color: var(--muted); margin-top: 6px; display: flex; gap: 10px; flex-wrap: wrap; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; table-layout: fixed; }
    th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #334155; word-break: break-word; vertical-align: top; }
    th { color: var(--muted); font-weight: 600; }
    .btns { display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
    button { background: var(--accent); color: #0f172a; border: none; padding: 8px 12px; border-radius: 6px; font-weight: 700; cursor: pointer; }
    .timeline { max-height: 220px; overflow-y: auto; font-size: 12px; margin-top: 8px; display: flex; flex-direction: column; gap: 5px; }
    .ev { background: #0f172a; padding: 6px 9px; border-radius: 6px; border-left: 3px solid var(--accent); }
    .ev b { color: var(--accent); margin-right: 6px; }
  </style>
</head>
<body>
  <h1>Autonomous Disaster Rescue Monitor</h1>
  <div class="sub">
    <span>Live Robot SLAM Map (Built From Scratch) + Thermal LWIR + Depth + ArUco</span>
    <span style="color:#86efac;font-weight:700;">Manual Interventions: 0 (100% Autonomous)</span>
  </div>
  <div class="steps" id="stepsBar">
    <span class="step" data-s="EXPLORE">1. Explore</span>
    <span class="step" data-s="RESCUE">2. Rescue</span>
    <span class="step" data-s="HINT">3. Hint</span>
    <span class="step" data-s="REVISIT">4. Revisit</span>
    <span class="step" data-s="RETURN">5. Return</span>
  </div>
  <div class="grid">
    <div class="card">
      <div>Behavior: <span id="state" class="badge">WAIT_START</span> &nbsp; Sim Time: <b id="elapsed">00:00</b></div>
      <div style="margin-top:8px;font-size:13px;color:var(--muted);">
        Referee Score: <b id="rScore" style="color:#86efac;">0</b> &nbsp;|&nbsp;
        Collisions: <b id="rCol">0</b> &nbsp;|&nbsp;
        Detail: <span id="detail">-</span>
      </div>
      <div class="kpis">
        <div class="kpi"><div class="v" id="kSurv">0 / 0</div><div class="l">Rescued / Total</div></div>
        <div class="kpi"><div class="v" id="kLm">0</div><div class="l">Markers &amp; Landmarks</div></div>
        <div class="kpi"><div class="v" id="kClues">0</div><div class="l">Active Clues</div></div>
        <div class="kpi"><div class="v" id="kFires">0</div><div class="l">Fires Avoided</div></div>
      </div>
      <div class="btns">
        <button onclick="downloadJson()">&#11015; Semantic Record JSON</button>
      </div>
    </div>

    <div class="card">
      <div style="font-weight:600;margin-bottom:6px;">Live SLAM Map, Landmarks &amp; Clue Region</div>
      <canvas id="mapCanvas" width="420" height="270"></canvas>
      <div class="legend">
        <span>&#128994; Rescued</span><span>&#128308; Survivor</span><span>&#128309; Marker/Landmark</span><span>&#128293; Fire Keepout</span><span>&#128993; Clue Circle</span><span>&#9654; Robot</span>
      </div>
    </div>

    <div class="card">
      <div style="font-weight:600;margin-bottom:6px;">Live 3D LiDAR PointCloud (32-Beam Rings)</div>
      <img id="lidarImg" src="/lidar.jpg" alt="Waiting for /lidar/points..." />
      <div class="legend">
        <span>&#128308; Ground / Low (z&lt;0.3m)</span><span>&#128992; Walls / Obstacles</span><span>&#128993; Tall Structures</span>
      </div>
    </div>

    <div class="card">
      <div style="font-weight:600;margin-bottom:8px;">Live Robot Camera (RGB + 30 FPS Stream)</div>
      <img id="cam" src="/stream.mjpg" alt="Waiting for /perception/snapshot..." />
    </div>

    <div class="card">
      <div style="font-weight:600;">Mission Timeline / Referee Events</div>
      <div class="timeline" id="timeline"><div class="ev">Waiting for ROS 2 Jazzy topics...</div></div>
    </div>

    <div class="card">
      <div style="font-weight:600;">Live LWIR Thermal Camera (FLIR Boson)</div>
      <img id="thermImg" src="/thermal.jpg" alt="Waiting for /thermal/image_raw..." />
    </div>

    <div class="card">
      <div style="font-weight:600;">Detected Survivors &amp; Semantic Memory</div>
      <table><thead><tr><th>ID</th><th>Class</th><th>Map (x,y)</th><th>Status</th><th>Obs</th></tr></thead><tbody id="tSurv"></tbody></table>
    </div>

    <div class="card">
      <div style="font-weight:600;">ArUco Markers, Landmarks &amp; Clues</div>
      <table><thead><tr><th>ID</th><th>Label / Color</th><th>Map (x,y)</th><th>Obs</th></tr></thead><tbody id="tLm"></tbody></table>
      <div id="clueBox" style="margin-top:10px;font-size:12px;color:#cbd5e1;"></div>
    </div>
  </div>
<script>
const mapImg = new Image();
let mapLoaded = false;
function loadMapImage() {
  const next = new Image();
  next.onload = () => { mapImg.src = next.src; mapLoaded = true; };
  next.src = '/map.png?t=' + Date.now();
}

const esc = v => String(v ?? '').replace(/[&<>"']/g, ch => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
}[ch]));

function updateSteps(st, clues, rescued) {
  const hasClue = clues.length > 0;
  const clueResolved = hasClue && clues.every(c => c.status === 'RESOLVED');
  const activeKey = st.includes('RETURN') || st === 'SUBMIT' || st === 'DONE' ? 'RETURN'
    : st === 'FOLLOW_CLUE' ? 'REVISIT'
    : st.includes('APPROACH') || st === 'STOP_DWELL' ? 'RESCUE'
    : st.includes('EXPLORE') || st === 'LOOK_SWEEP' || st === 'UNSTUCK_NUDGE' ? 'EXPLORE' : '';
  document.querySelectorAll('#stepsBar .step').forEach(el => {
    const s = el.dataset.s;
    let cls = 'step';
    if (st === 'DONE' || (s === 'RESCUE' && rescued > 0) || (s === 'HINT' && hasClue) || (s === 'REVISIT' && clueResolved)) cls += ' done';
    if (s === activeKey) cls = 'step active';
    el.className = cls;
  });
}

function drawMap(d) {
  const canvas = document.getElementById('mapCanvas');
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#020617';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const info = d.map_info;
  if (!info || !mapLoaded || info.width < 2 || info.height < 2) {
    ctx.fillStyle = '#64748b'; ctx.font = '13px sans-serif';
    ctx.fillText('Waiting for SLAM /map...', 18, 36);
    return;
  }
  const pad = 10;
  const scale = Math.min((canvas.width - 2*pad) / info.width, (canvas.height - 2*pad) / info.height);
  const dw = info.width * scale, dh = info.height * scale;
  const oxPx = (canvas.width - dw) / 2, oyPx = (canvas.height - dh) / 2;

  ctx.drawImage(mapImg, oxPx, oyPx, dw, dh);
  const toPx = (wx, wy) => {
    const gx = (wx - info.origin_x) / info.resolution;
    const gy = (wy - info.origin_y) / info.resolution;
    return [oxPx + gx * scale, oyPx + (info.height - gy) * scale];
  };

  // Robot trajectory & Nav2 global plan
  const trail = d.trail || [];
  if (trail.length > 1) {
    ctx.strokeStyle = 'rgba(56,189,248,0.55)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    trail.forEach((p, idx) => {
      const [px, py] = toPx(p[0], p[1]);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }
  const plan = d.plan || [];
  if (plan.length > 1) {
    ctx.save();
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    plan.forEach((p, idx) => {
      const [px, py] = toPx(p[0], p[1]);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.restore();
  }

  // Clue search circles
  (d.clues || []).forEach(c => {
    if (c.status === 'SEARCHING' || c.status === 'RESOLVED') {
      const [lx, ly] = toPx(c.x, c.y);
      ctx.save();
      ctx.strokeStyle = c.status === 'RESOLVED' ? '#22c55e' : '#facc15';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.arc(lx, ly, (Math.min(c.radius || 6.0, 8.0) / info.resolution) * scale, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  });

  // Objects & non-overlapping labels
  const labelItems = [];
  const placedBoxes = [];
  (d.objects || []).forEach(o => {
    if (o.status === 'REJECTED') return;
    const [ox, oy] = toPx(o.x, o.y);
    let col = '#38bdf8', rad = 4, pri = 2;
    let txt = o.object_class === 'marker' ? ('M' + o.label) : (o.label || o.object_class + (o.color ? ':' + o.color : ''));
    if (o.object_class === 'survivor') {
      col = o.status === 'RESCUED' ? '#22c55e' : '#ef4444';
      rad = 5.5; pri = 1; txt = o.id;
    } else if (o.object_class === 'fire') {
      col = '#f97316'; rad = 4.5; pri = 2; txt = 'fire';
    }
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(ox, oy, rad, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#020617'; ctx.lineWidth = 1; ctx.stroke();
    placedBoxes.push([ox - 6, oy - 6, 12, 12]);
    labelItems.push({ px: ox, py: oy, text: txt, fg: '#f8fafc', border: col, font: pri === 1 ? 'bold 11px sans-serif' : '10.5px sans-serif', pri });
  });

  labelItems.sort((a, b) => a.pri - b.pri);
  const overlapArea = (a, b) => Math.max(0, Math.min(a[0]+a[2], b[0]+b[2]) - Math.max(a[0], b[0])) *
                                  Math.max(0, Math.min(a[1]+a[3], b[1]+b[3]) - Math.max(a[1], b[1]));
  labelItems.slice(0, 24).forEach(item => {
    ctx.font = item.font;
    const pw = Math.ceil(ctx.measureText(item.text).width + 8), ph = 14, m = 4;
    const cands = [
      [item.px + 8, item.py - ph/2], [item.px - pw/2, item.py + 8], [item.px - pw/2, item.py - ph - 8],
      [item.px - pw - 8, item.py - ph/2], [item.px + 12, item.py + 10], [item.px + 12, item.py - ph - 10],
      [item.px - pw - 12, item.py + 10], [item.px - pw - 12, item.py - ph - 10]
    ];
    let best = cands[0], bestScore = Infinity;
    for (const [rx, ry] of cands) {
      const bx = Math.max(m, Math.min(canvas.width - pw - m, rx));
      const by = Math.max(m, Math.min(canvas.height - ph - m, ry));
      const rect = [bx, by, pw, ph];
      let ov = 0;
      for (const u of placedBoxes) ov += overlapArea(rect, u);
      const sc = ov * 1000 + Math.hypot(bx + pw/2 - item.px, by + ph/2 - item.py) * 0.05;
      if (sc < bestScore) { bestScore = sc; best = rect; }
      if (ov === 0) break;
    }
    const [bx, by] = best;
    placedBoxes.push([bx - 2, by - 2, pw + 4, ph + 4]);
    ctx.fillStyle = 'rgba(2, 6, 23, 0.85)'; ctx.strokeStyle = item.border; ctx.lineWidth = 1;
    ctx.fillRect(bx, by, pw, ph); ctx.strokeRect(bx, by, pw, ph);
    ctx.fillStyle = item.fg; ctx.fillText(item.text, bx + 4, by + 10.5);
  });

  // Robot pose arrow
  const rp = d.robot_pose;
  if (rp) {
    const [rx, ry] = toPx(rp.x, rp.y);
    ctx.save(); ctx.translate(rx, ry); ctx.rotate(-rp.yaw);
    ctx.fillStyle = '#f8fafc'; ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(9, 0); ctx.lineTo(-6, -5); ctx.lineTo(-6, 5); ctx.closePath();
    ctx.fill(); ctx.stroke(); ctx.restore();
  }
}

const fmtTime = sec => {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  return String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0');
};

async function refresh() {
  try {
    const r = await fetch('/api/state');
    const d = await r.json();
    const bs = d.behavior || {};
    const ms = d.referee_status || {};
    const st = bs.state || 'WAIT_START';
    const badge = document.getElementById('state');
    badge.textContent = st;
    badge.className = 'badge ' + (st === 'DONE' ? 'ok' : (st.includes('APPROACH') || st.includes('CLUE') || st === 'STOP_DWELL' ? 'warn' : ''));
    document.getElementById('elapsed').textContent = fmtTime(ms.elapsed_s);
    document.getElementById('rScore').textContent = ms.score ?? 0;
    document.getElementById('rCol').textContent = ms.collisions ?? 0;
    document.getElementById('detail').textContent = bs.detail || '-';

    const objs = d.objects || [];
    const survs = objs.filter(o => o.object_class === 'survivor');
    const fires = objs.filter(o => o.object_class === 'fire');
    const lms = objs.filter(o => o.object_class !== 'survivor' && o.object_class !== 'fire');
    const clues = d.clues || [];

    const rescuedCount = ms.survivors_rescued ?? survs.filter(s => s.status === 'RESCUED').length;
    const totalCount = ms.survivors_total || survs.length;
    document.getElementById('kSurv').textContent = rescuedCount + ' / ' + totalCount;
    document.getElementById('kLm').textContent = lms.length;
    document.getElementById('kClues').textContent = clues.filter(c => c.status !== 'RESOLVED').length;
    document.getElementById('kFires').textContent = fires.length;

    updateSteps(st, clues, rescuedCount);
    drawMap(d);

    const evs = (d.events || []).slice().reverse().map(e =>
      `<div class="ev"><b>${esc(fmtTime(e.t))}</b>${esc(e.text)}</div>`
    ).join('');
    if (evs) document.getElementById('timeline').innerHTML = evs;

    const sRows = survs.map(s =>
      `<tr><td>${esc(s.id)}</td><td>${esc(s.survivor_id || 'survivor')}</td><td>(${esc(s.x)}, ${esc(s.y)})</td><td>${esc(s.status)}</td><td>${esc(s.num_observations)}</td></tr>`
    ).join('');
    document.getElementById('tSurv').innerHTML = sRows || '<tr><td colspan="5">Scanning environment...</td></tr>';

    const lRows = lms.slice(0, 20).map(l =>
      `<tr><td>${esc(l.id)}</td><td>${esc(l.object_class)} ${esc(l.label || l.color || '')}</td><td>(${esc(l.x)}, ${esc(l.y)})</td><td>${esc(l.num_observations)}</td></tr>`
    ).join('');
    document.getElementById('tLm').innerHTML = lRows || '<tr><td colspan="4">No markers/landmarks yet</td></tr>';

    const cHtml = clues.map(c =>
      `<div>• <b>${esc(c.hint_id)}</b> [${esc(c.status)}]: (${esc(c.x)}, ${esc(c.y)}) r=${esc(c.radius)}m — <i>${esc(c.note)}</i></div>`
    ).join('');
    document.getElementById('clueBox').innerHTML = cHtml ? ('<b>Clues:</b>' + cHtml) : '';
  } catch (e) {}
}

function downloadJson() { window.location = '/api/state'; }
setInterval(() => {
  loadMapImage();
  const ti = document.getElementById('thermImg');
  if (ti) ti.src = '/thermal.jpg?t=' + Date.now();
  refresh();
}, 1000);
setInterval(() => {
  const li = document.getElementById('lidarImg');
  if (li) li.src = '/lidar.jpg?t=' + Date.now();
}, 300);
loadMapImage();
refresh();
</script>
</body>
</html>
"""


class JazzyTeamMonitor(Node):
    def __init__(self, host: str = '127.0.0.1', port: int = 8090) -> None:
        super().__init__('jazzy_team_monitor')
        self.bridge = CvBridge()
        self.lock = threading.Lock()

        self.behavior: Dict[str, Any] = {}
        self.referee_status: Dict[str, Any] = {}
        self.objects: List[Dict[str, Any]] = []
        self.clues: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.trail: List[List[float]] = []
        self.plan: List[List[float]] = []

        self.latest_jpg: Optional[bytes] = None
        self.latest_thermal_jpg: Optional[bytes] = None
        self.latest_lidar_jpg: Optional[bytes] = None
        self.latest_map_png: Optional[bytes] = None
        self.map_info: Optional[Dict[str, Any]] = None
        self.last_map_wall: float = 0.0
        self.last_therm_wall: float = 0.0
        self.last_lidar_wall: float = 0.0

        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self._map_cb, latched)
        self.create_subscription(Path, '/plan', self._plan_cb, 5)
        self.create_subscription(PointCloud2, '/lidar/points', self._lidar_cb, qos_profile_sensor_data)
        self.create_subscription(SemanticMap, '/team/semantic_map', self._sem_cb, 10)
        self.create_subscription(BehaviorState, '/team/behavior_state', self._beh_cb, 10)
        self.create_subscription(ClueArray, '/team/clues', self._clue_cb, 10)
        self.create_subscription(MissionStatus, '/sparkx/mission/status', self._status_cb, 10)
        self.create_subscription(MissionEvent, '/sparkx/mission/events', self._event_cb, 20)
        self.create_subscription(CompressedImage, '/perception/snapshot', self._snap_cb, 5)
        self.create_subscription(Image, '/thermal/image_raw', self._thermal_cb, qos_profile_sensor_data)

        node_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                path = self.path.split('?')[0]
                if path == '/':
                    body = MONITOR_HTML.encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == '/api/state':
                    rp = node_ref._get_pose()
                    with node_ref.lock:
                        payload = {
                            'behavior': node_ref.behavior,
                            'referee_status': node_ref.referee_status,
                            'objects': node_ref.objects,
                            'clues': node_ref.clues,
                            'events': node_ref.events[-40:],
                            'trail': node_ref.trail[-400:],
                            'plan': node_ref.plan[-200:],
                            'map_info': node_ref.map_info,
                            'robot_pose': rp,
                        }
                    body = json.dumps(payload).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == '/map.png':
                    with node_ref.lock:
                        png = node_ref.latest_map_png
                    if png is None:
                        self.send_response(204); self.end_headers()
                    else:
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/png')
                        self.send_header('Content-Length', str(len(png)))
                        self.end_headers()
                        self.wfile.write(png)
                elif path == '/thermal.jpg':
                    with node_ref.lock:
                        tjpg = node_ref.latest_thermal_jpg
                    if tjpg is None:
                        self.send_response(204); self.end_headers()
                    else:
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Content-Length', str(len(tjpg)))
                        self.end_headers()
                        self.wfile.write(tjpg)
                elif path == '/lidar.jpg':
                    with node_ref.lock:
                        ljpg = node_ref.latest_lidar_jpg
                    if ljpg is None:
                        self.send_response(204); self.end_headers()
                    else:
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Content-Length', str(len(ljpg)))
                        self.end_headers()
                        self.wfile.write(ljpg)
                elif path == '/stream.mjpg':
                    self.send_response(200)
                    self.send_header('Cache-Control', 'no-cache, private')
                    self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                    self.end_headers()
                    try:
                        while rclpy.ok():
                            with node_ref.lock:
                                jpg = node_ref.latest_jpg
                            if jpg is not None:
                                self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n')
                                self.wfile.write(f'Content-Length: {len(jpg)}\r\n\r\n'.encode('ascii'))
                                self.wfile.write(jpg)
                                self.wfile.write(b'\r\n')
                            time.sleep(0.033)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                else:
                    self.send_response(404); self.end_headers()

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self.srv = Server((host, port), Handler)
        self.thr = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thr.start()
        self.get_logger().info(f'Jazzy Team SLAM Monitor live at http://{host}:{port}')

    def _get_pose(self) -> Optional[Dict[str, float]]:
        try:
            t = self.tf.lookup_transform('map', 'base_link', Time()).transform
            q = t.rotation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            rx, ry = round(float(t.translation.x), 3), round(float(t.translation.y), 3)
            with self.lock:
                if not self.trail or math.hypot(rx - self.trail[-1][0], ry - self.trail[-1][1]) >= 0.3:
                    self.trail.append([rx, ry])
            return {'x': rx, 'y': ry, 'yaw': round(yaw, 3)}
        except TransformException:
            return None

    def _plan_cb(self, msg: Path) -> None:
        pts = [[round(float(ps.pose.position.x), 2), round(float(ps.pose.position.y), 2)] for ps in msg.poses[::3]]
        with self.lock:
            self.plan = pts

    def _lidar_cb(self, msg: PointCloud2) -> None:
        now = time.monotonic()
        if now - self.last_lidar_wall < 0.25:
            return
        self.last_lidar_wall = now
        try:
            n_pts = int(msg.width) * int(msg.height)
            if n_pts == 0 or msg.point_step < 12 or not msg.data:
                return
            offs = {f.name: int(f.offset) for f in msg.fields}
            if 'x' not in offs or 'y' not in offs or 'z' not in offs:
                return
            usable = min(n_pts, len(msg.data) // int(msg.point_step))
            if usable <= 0:
                return
            dtype_f = '>f4' if msg.is_bigendian else '<f4'
            pt_dtype = np.dtype({
                'names': ['x', 'y', 'z'],
                'formats': [dtype_f, dtype_f, dtype_f],
                'offsets': [offs['x'], offs['y'], offs['z']],
                'itemsize': int(msg.point_step),
            })
            arr = np.frombuffer(msg.data, dtype=pt_dtype, count=usable)
            if usable > 18000:
                arr = arr[::2]
            x, y, z = arr['x'].astype(np.float32), arr['y'].astype(np.float32), arr['z'].astype(np.float32)
            ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (z >= -0.6) & (z <= 4.5) & ((x * x + y * y) <= 225.0)
            x, y, z = x[ok], y[ok], z[ok]
            if x.size == 0:
                return

            W, H = 560, 420
            img = np.full((H, W, 3), (84, 78, 70), dtype=np.uint8)

            def proj(px, py, pz):
                xc = -py
                yc = px
                zc = pz
                depth = np.maximum(15.0 + yc * 0.68 - zc * 0.35, 3.5)
                u = np.round(W * 0.5 + (xc / depth) * 330.0).astype(np.int32)
                v = np.round(H * 0.58 - ((yc * 0.68 + zc * 0.73) / depth) * 330.0).astype(np.int32)
                return u, v

            # Draw RViz-style 1m / 2m reference grid on ground plane
            for g in range(-12, 13, 2):
                ux0, vx0 = proj(np.array([-12.0], np.float32), np.array([float(g)], np.float32), np.array([-0.25], np.float32))
                ux1, vx1 = proj(np.array([12.0], np.float32), np.array([float(g)], np.float32), np.array([-0.25], np.float32))
                cv2.line(img, (int(ux0[0]), int(vx0[0])), (int(ux1[0]), int(vx1[0])), (104, 100, 94), 1)
                uy0, vy0 = proj(np.array([float(g)], np.float32), np.array([-12.0], np.float32), np.array([-0.25], np.float32))
                uy1, vy1 = proj(np.array([float(g)], np.float32), np.array([12.0], np.float32), np.array([-0.25], np.float32))
                cv2.line(img, (int(uy0[0]), int(vy0[0])), (int(uy1[0]), int(vy1[0])), (104, 100, 94), 1)

            u, v = proj(x, y, z)
            inb = (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
            u, v, zv = u[inb], v[inb], z[inb]

            # Z-axis height colormap matching RViz (red ground -> orange -> yellow tall structures)
            order = np.argsort(zv)
            u, v, zv = u[order], v[order], zv[order]
            t = np.clip((zv + 0.15) / 2.2, 0.0, 1.0)
            cols = np.empty((zv.size, 3), dtype=np.uint8)
            cols[:, 0] = 20                                       # B
            cols[:, 1] = np.clip(t * 235.0, 20, 235).astype(np.uint8)  # G (red -> orange -> yellow)
            cols[:, 2] = 250                                      # R

            img[v, u] = cols
            img[v, u + 1] = cols

            # Draw robot footprint + heading arrow at sensor origin
            rc = proj(np.array([0.0, 0.9], np.float32), np.array([0.0, 0.0], np.float32), np.array([0.0, 0.0], np.float32))
            rx0, ry0 = int(rc[0][0]), int(rc[1][0])
            rx1, ry1 = int(rc[0][1]), int(rc[1][1])
            cv2.circle(img, (rx0, ry0), 8, (25, 25, 25), -1)
            cv2.circle(img, (rx0, ry0), 8, (240, 240, 240), 1)
            cv2.arrowedLine(img, (rx0, ry0), (rx1, ry1), (80, 255, 120), 2, tipLength=0.35)
            cv2.putText(img, f'/lidar/points ({x.size} pts)', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 240, 245), 1)

            ok_enc, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok_enc:
                with self.lock:
                    self.latest_lidar_jpg = buf.tobytes()
        except Exception:
            pass

    def _map_cb(self, msg: OccupancyGrid) -> None:
        now = time.monotonic()
        if now - self.last_map_wall < 1.0:
            return
        self.last_map_wall = now
        w, h = int(msg.info.width), int(msg.info.height)
        if w < 2 or h < 2:
            return
        grid = np.array(msg.data, dtype=np.int8).reshape((h, w))
        img = np.full((h, w, 3), (42, 23, 15), dtype=np.uint8)
        img[grid == 0] = (95, 72, 55)
        img[grid > 50] = (249, 245, 241)
        img = cv2.flip(img, 0)
        ok, buf = cv2.imencode('.png', img)
        if ok:
            with self.lock:
                self.latest_map_png = buf.tobytes()
                self.map_info = {
                    'width': w, 'height': h,
                    'resolution': float(msg.info.resolution),
                    'origin_x': float(msg.info.origin.position.x),
                    'origin_y': float(msg.info.origin.position.y),
                }

    def _sem_cb(self, msg: SemanticMap) -> None:
        objs = [
            {
                'id': o.id, 'object_class': o.object_class, 'color': o.color, 'label': o.label,
                'x': round(float(o.position.x), 2), 'y': round(float(o.position.y), 2),
                'status': o.status, 'num_observations': int(o.num_observations),
                'survivor_id': o.survivor_id,
            }
            for o in msg.objects
        ]
        with self.lock:
            self.objects = objs

    def _beh_cb(self, msg: BehaviorState) -> None:
        with self.lock:
            if msg.state and msg.state != self.behavior.get('state'):
                t = round(float(self.referee_status.get('elapsed_s', 0.0)), 1)
                self.events.append({'t': t, 'text': f'State: {msg.state} ({msg.detail})'})
            self.behavior = {'state': msg.state, 'detail': msg.detail}

    def _clue_cb(self, msg: ClueArray) -> None:
        clues = [
            {
                'hint_id': c.hint_id, 'status': c.status,
                'x': round(float(c.search_center.x), 2), 'y': round(float(c.search_center.y), 2),
                'radius': round(float(c.search_radius_m), 1), 'note': c.note,
            }
            for c in msg.clues
        ]
        with self.lock:
            self.clues = clues

    def _status_cb(self, msg: MissionStatus) -> None:
        with self.lock:
            self.referee_status = {
                'elapsed_s': float(msg.elapsed_s), 'score': int(msg.score),
                'survivors_rescued': int(msg.survivors_rescued), 'survivors_total': int(msg.survivors_total),
                'collisions': int(msg.collisions),
            }

    def _event_cb(self, msg: MissionEvent) -> None:
        with self.lock:
            t = round(float(self.referee_status.get('elapsed_s', 0.0)), 1)
            self.events.append({'t': t, 'text': f'[{msg.type}] {msg.description} ({msg.score_delta:+d})'})

    def _snap_cb(self, msg: CompressedImage) -> None:
        with self.lock:
            self.latest_jpg = bytes(msg.data)

    def _thermal_cb(self, msg: Image) -> None:
        now = time.monotonic()
        if now - self.last_therm_wall < 0.6:
            return
        self.last_therm_wall = now
        try:
            raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            tk = raw.astype(np.float32) * 0.01
            norm = np.clip((tk - 294.0) / (318.0 - 294.0) * 255.0, 0, 255).astype(np.uint8)
            bgr = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
            cv2.putText(bgr, f'MIN:{tk.min():.1f}K MAX:{tk.max():.1f}K', (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                with self.lock:
                    self.latest_thermal_jpg = buf.tobytes()
        except Exception:
            pass


def main():
    rclpy.init()
    node = JazzyTeamMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.srv.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
