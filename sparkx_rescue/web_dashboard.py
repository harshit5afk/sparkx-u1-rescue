import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener

LANDING_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Autonomous Disaster Rescue Monitor</title>
  <style>
    :root {
      --bg: #020617;
      --surface: rgba(15, 23, 42, 0.78);
      --border: rgba(56, 189, 248, 0.18);
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: system-ui, -apple-system, 'Segoe UI', sans-serif;
      background:
        radial-gradient(circle at 15% 15%, rgba(56, 189, 248, 0.16), transparent 42%),
        radial-gradient(circle at 85% 20%, rgba(34, 197, 94, 0.12), transparent 40%),
        linear-gradient(180deg, #020617 0%, #0b1224 100%);
      color: var(--text);
      display: flex;
      flex-direction: column;
      padding: 24px;
    }
    .grid-bg {
      position: fixed; inset: 0; pointer-events: none; z-index: 0;
      background-image:
        linear-gradient(rgba(56, 189, 248, 0.04) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56, 189, 248, 0.04) 1px, transparent 1px);
      background-size: 44px 44px;
      mask-image: radial-gradient(circle at center, black 35%, transparent 90%);
    }
    .wrap { position: relative; z-index: 1; max-width: 1120px; width: 100%; margin: 0 auto; }
    .topbar {
      display: flex; justify-content: space-between; align-items: center;
      flex-wrap: wrap; gap: 12px; margin-bottom: 42px;
    }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 16px; letter-spacing: 0.3px; }
    .dot {
      width: 10px; height: 10px; border-radius: 50%; background: var(--ok);
      box-shadow: 0 0 12px var(--ok); animation: pulse 2s infinite;
    }
    @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.45; } }
    .pill {
      display: inline-flex; align-items: center; gap: 8px;
      background: var(--surface); border: 1px solid var(--border);
      padding: 7px 14px; border-radius: 999px; font-size: 12px; color: var(--muted);
      backdrop-filter: blur(10px);
    }
    .pill b { color: var(--text); }
    .hero {
      background: linear-gradient(135deg, rgba(15, 23, 42, 0.9), rgba(30, 41, 59, 0.72));
      border: 1px solid rgba(56, 189, 248, 0.24);
      border-radius: 20px; padding: 44px 36px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
      backdrop-filter: blur(14px);
      margin-bottom: 26px;
    }
    .tag {
      display: inline-block; padding: 5px 12px; border-radius: 999px;
      background: rgba(56, 189, 248, 0.14); color: var(--accent);
      font-size: 12px; font-weight: 700; letter-spacing: 0.5px; margin-bottom: 16px;
      border: 1px solid rgba(56, 189, 248, 0.3);
    }
    h1 {
      margin: 0 0 14px 0; font-size: clamp(28px, 4.4vw, 46px); line-height: 1.12;
      background: linear-gradient(90deg, #f8fafc, #7dd3fc 55%, #86efac);
      -webkit-background-clip: text; background-clip: text; color: transparent;
    }
    .lead { margin: 0 0 28px 0; max-width: 720px; font-size: 16px; line-height: 1.6; color: #cbd5e1; }
    .cta-row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; }
    .btn {
      display: inline-flex; align-items: center; gap: 8px;
      padding: 13px 22px; border-radius: 10px; font-weight: 700; font-size: 14px;
      text-decoration: none; border: none; cursor: pointer; transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .btn:hover { transform: translateY(-1px); }
    .btn-primary {
      background: linear-gradient(135deg, #38bdf8, #0ea5e9); color: #020617;
      box-shadow: 0 10px 28px rgba(56, 189, 248, 0.3);
    }
    .btn-go {
      background: linear-gradient(135deg, #22c55e, #16a34a); color: #052e16;
      box-shadow: 0 10px 28px rgba(34, 197, 94, 0.25);
    }
    .live-strip {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 12px; margin-top: 28px; padding-top: 22px;
      border-top: 1px solid rgba(148, 163, 184, 0.16);
    }
    .stat { background: rgba(2, 6, 23, 0.55); padding: 12px 14px; border-radius: 10px; border: 1px solid rgba(51, 65, 85, 0.7); }
    .stat .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
    .stat .v { font-size: 18px; font-weight: 700; margin-top: 4px; color: #f8fafc; }
    .cards {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 14px; margin-bottom: 24px;
    }
    .fcard {
      background: var(--surface); border: 1px solid rgba(51, 65, 85, 0.75);
      border-radius: 14px; padding: 18px 20px; backdrop-filter: blur(8px);
    }
    .fcard h3 { margin: 0 0 6px 0; font-size: 15px; color: #e0f2fe; }
    .fcard p { margin: 0; font-size: 13px; line-height: 1.5; color: var(--muted); }
    .pipeline {
      background: var(--surface); border: 1px solid rgba(51, 65, 85, 0.75);
      border-radius: 14px; padding: 16px 20px; display: flex; justify-content: space-between;
      align-items: center; flex-wrap: wrap; gap: 10px;
    }
    .pstep {
      display: flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 600; color: #cbd5e1;
      background: rgba(2, 6, 23, 0.6); padding: 7px 12px; border-radius: 999px; border: 1px solid #334155;
    }
    .pstep span { color: var(--accent); font-weight: 800; }
  </style>
</head>
<body>
  <div class="grid-bg"></div>
  <div class="wrap">
    <div class="topbar">
      <div class="brand"><span class="dot"></span><span>Autonomous Disaster Rescue Monitor</span></div>
      <div class="pill">System Status: <b id="lState">CONNECTING...</b> &nbsp;|&nbsp; <b id="lAuto" style="color:#86efac;">100% Autonomous</b></div>
    </div>

    <section class="hero">
      <div class="tag">AUTONOMOUS SEARCH &amp; RESCUE SYSTEM</div>
      <h1>Autonomous Disaster Rescue Monitor</h1>
      <p class="lead">
        Real-time autonomous indoor exploration, SLAM mapping, multi-sensor survivor verification,
        semantic clue reasoning, and safe return-to-base — engineered with zero manual teleoperation.
      </p>
      <div class="cta-row">
        <a class="btn btn-primary" href="/monitor">Open Live Monitor &rarr;</a>
        <button class="btn btn-go" onclick="startAndOpen()">&#9654; Start Mission &amp; Open Monitor</button>
      </div>
      <div class="live-strip">
        <div class="stat"><div class="k">Mission State</div><div class="v" id="kSt">-</div></div>
        <div class="stat"><div class="k">Survivors Rescued</div><div class="v" id="kRes">-</div></div>
        <div class="stat"><div class="k">Landmarks Mapped</div><div class="v" id="kLm">-</div></div>
        <div class="stat"><div class="k">IMU Stability</div><div class="v" id="kImu">STABLE</div></div>
      </div>
    </section>

    <div class="cards">
      <div class="fcard">
        <h3>Autonomous SLAM &amp; Frontier Recovery</h3>
        <p>Builds occupancy maps live with zero prior floorplan, navigating corridors and doorways with safe unknown-gain frontier fallback.</p>
      </div>
      <div class="fcard">
        <h3>Hybrid Vision + LiDAR Localization</h3>
        <p>Combines YOLOv8n human detection, OpenCV HSV color cues, Night CLAHE contrast boost, and coherent LiDAR ray projection into map coordinates.</p>
      </div>
      <div class="fcard">
        <h3>Virtual Multi-Sensor Fusion AI</h3>
        <p>Fuses vision, LiDAR, wall-occluded LWIR thermal, acoustic mic, stationary seismic probe, and supplementary CO2 into candidate vs. verified scores.</p>
      </div>
      <div class="fcard">
        <h3>ML Scene &amp; IMU Stability Guard</h3>
        <p>Trained RandomForest scene classifier and live IMU pitch/roll monitor dynamically adapt navigation speed limits around narrow debris and blocked routes.</p>
      </div>
      <div class="fcard">
        <h3>Semantic Memory &amp; Hint Reasoning</h3>
        <p>Stores deduplicated survivors, mapped landmarks, and blocked passages while resolving structured natural-language clues to find secondary rooms.</p>
      </div>
      <div class="fcard">
        <h3>Safe Autonomous Mission Loop</h3>
        <p>Supports Pause/Resume state preservation, Night Rescue Mode, JSON telemetry export, and automated return to the green Rescue Base pad.</p>
      </div>
    </div>

    <div class="pipeline">
      <div class="pstep"><span>01</span> Explore Unknown Map</div>
      <div class="pstep"><span>02</span> Detect &amp; Verify Survivors</div>
      <div class="pstep"><span>03</span> Decode Organizer Hint</div>
      <div class="pstep"><span>04</span> Revisit Clue Landmark</div>
      <div class="pstep"><span>05</span> Return to Base</div>
    </div>
  </div>
<script>
async function pollLanding() {
  try {
    const r = await fetch('/api/state');
    const d = await r.json();
    const ms = d.mission_status || {};
    const mem = d.semantic_memory || {};
    const sum = mem.summary || ms.summary || {};
    const sc = d.scene_decision || {};
    const st = ms.state || 'WAITING';
    document.getElementById('lState').textContent = st;
    document.getElementById('kSt').textContent = st;
    document.getElementById('kRes').textContent = (sum.total_survivors_rescued || 0) + ' / ' + (sum.total_survivors_detected || 0);
    document.getElementById('kLm').textContent = sum.landmarks_mapped || 0;
    document.getElementById('kImu').textContent = sc.stability_status || 'STABLE';
  } catch (e) {}
}
async function startAndOpen() {
  try {
    await fetch('/api/command', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({cmd: 'start'})});
  } catch (e) {}
  window.location = '/monitor';
}
setInterval(pollLanding, 2000);
pollLanding();
</script>
</body>
</html>
"""

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Autonomous Disaster Rescue Monitor</title>
  <style>
    :root { --bg: #0f172a; --card: #1e293b; --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e; --warn: #f59e0b; --danger: #ef4444; }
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
    button.go { background: var(--ok); color: #052e16; }
    button.sec { background: #334155; color: var(--text); }
    .timeline { max-height: 210px; overflow-y: auto; font-size: 12px; margin-top: 8px; display: flex; flex-direction: column; gap: 5px; }
    .ev { background: #0f172a; padding: 6px 9px; border-radius: 6px; border-left: 3px solid var(--accent); }
    .ev b { color: var(--accent); margin-right: 6px; }
  </style>
</head>
<body>
  <h1>Autonomous Disaster Rescue Monitor</h1>
  <div class="sub" style="justify-content: space-between;">
    <a href="/" style="color:#38bdf8;text-decoration:none;font-weight:600;">&larr; Overview</a>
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
      <div>Mission State: <span id="state" class="badge">INIT</span> &nbsp; Elapsed: <b id="elapsed">0s</b></div>
      <div style="margin-top:8px;font-size:13px;">ML Scene Decision: <b id="scene">-</b> (<span id="sceneConf">-</span>)</div>
      <div style="margin-top:6px;font-size:12px;color:var(--muted);display:flex;gap:10px;flex-wrap:wrap;">
        <span>IMU: <b id="imuStat" style="color:#86efac;">STABLE</b> (<span id="imuAngles">0°/0°</span>)</span>
        <span>Light: <b id="nightStat">DAY</b></span>
        <span>Battery(sim): <b id="batPct">100%</b></span>
      </div>
      <div class="kpis">
        <div class="kpi"><div class="v" id="kSurv">0 / 0</div><div class="l">Rescued / Detected</div></div>
        <div class="kpi"><div class="v" id="kLm">0</div><div class="l">Landmarks Mapped</div></div>
        <div class="kpi"><div class="v" id="kClues">0</div><div class="l">Pending Clues</div></div>
        <div class="kpi"><div class="v" id="kBlk">0</div><div class="l">Blocked Routes</div></div>
      </div>
      <div class="btns">
        <button class="go" onclick="sendCmd('start')">▶ Start Mission</button>
        <button class="sec" onclick="sendCmd('pause')">⏸ Pause</button>
        <button class="sec" onclick="sendCmd('resume')">▶ Resume</button>
        <button class="sec" onclick="returnBase()">🏠 Return to Base</button>
        <button class="sec" id="nightBtn" onclick="toggleNight()">🌙 Night Mode</button>
        <button onclick="downloadJson()">⬇ Memory JSON</button>
      </div>
    </div>

    <div class="card">
      <div style="font-weight:600;margin-bottom:6px;">Live SLAM Map, Landmarks & Clue Region</div>
      <canvas id="mapCanvas" width="420" height="270"></canvas>
      <div class="legend">
        <span>🟢 Rescued</span><span>🔴 Detected</span><span>🔵 Landmark</span><span>🟡 Clue Search Circle</span><span>▶ Robot</span>
      </div>
    </div>

    <div class="card">
      <div style="font-weight:600;margin-bottom:8px;">Live Robot Camera (30 FPS + YOLO/OpenCV Labels)</div>
      <img id="cam" src="/stream.mjpg" alt="Waiting for camera stream..." />
    </div>

    <div class="card">
      <div style="font-weight:600;">Mission Timeline / Event Log</div>
      <div class="timeline" id="timeline"><div class="ev">Waiting for mission start...</div></div>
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

    <div class="card">
      <div style="font-weight:600;margin-bottom:6px;">Virtual Multi-Sensor &amp; Fusion AI <small style="color:var(--muted);">(Simulated)</small></div>
      <div style="font-size:12px;color:var(--muted);display:flex;gap:10px;flex-wrap:wrap;margin-bottom:8px;">
        <span>Acoustic: <b id="acStat">QUIET</b></span>
        <span>Seismic: <b id="seisStat">STANDBY</b></span>
        <span>CO2: <b id="co2Stat">420 ppm</b> <small>(supp.)</small></span>
      </div>
      <img id="thermImg" style="min-height:110px;max-height:145px;object-fit:contain;" src="/thermal.jpg" alt="Waiting for virtual thermal camera..." />
      <table style="margin-top:8px;"><thead><tr><th>Fused ID</th><th>Class</th><th>Likelihood</th><th>Sensors</th></tr></thead><tbody id="tFused"></tbody></table>
    </div>
  </div>
<script>
const mapImg = new Image();
let mapLoaded = false;
function loadMapImage() {
  const next = new Image();
  next.onload = () => {
    mapImg.src = next.src;
    mapLoaded = true;
  };
  next.src = '/map.png?t=' + Date.now();
}

function updateSteps(st, mem) {
  const sum = mem.summary || {};
  const hasRescued = (sum.total_survivors_rescued || 0) > 0;
  const hasClue = (mem.pending_clues || []).length > 0;
  const clueResolved = hasClue && (sum.pending_clues_unresolved || 0) === 0;
  const activeKey = st === 'RETURN_TO_BASE' ? 'RETURN'
    : (st === 'NAVIGATE_CLUE' || st === 'SEARCH_CLUE_AREA') ? 'REVISIT'
    : (st === 'APPROACH_SURVIVOR' || st === 'CONFIRM_RESCUE') ? 'RESCUE'
    : (st === 'EXPLORE' || st === 'FRONTIER_FALLBACK' || st === 'NUDGE_EXPLORE') ? 'EXPLORE' : '';
  document.querySelectorAll('#stepsBar .step').forEach(el => {
    const s = el.dataset.s;
    let cls = 'step';
    if (st === 'MISSION_COMPLETE' || (s === 'RESCUE' && hasRescued) || (s === 'HINT' && hasClue) || (s === 'REVISIT' && clueResolved)) cls += ' done';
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
    ctx.fillStyle = '#64748b';
    ctx.font = '13px sans-serif';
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

  const mem = d.semantic_memory || {};
  // Explored path
  const wps = mem.explored_waypoints || [];
  if (wps.length > 1) {
    ctx.strokeStyle = 'rgba(56,189,248,0.45)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    wps.forEach((p, idx) => {
      const [px, py] = toPx(p.x, p.y);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }
  // Clue search circle around referenced landmark
  (mem.pending_clues || []).forEach(c => {
    const lm = (mem.landmarks || {})[c.landmark];
    if (lm) {
      const [lx, ly] = toPx(lm.x, lm.y);
      ctx.save();
      ctx.strokeStyle = c.resolved ? '#22c55e' : '#facc15';
      ctx.lineWidth = 2;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.arc(lx, ly, (1.8 / info.resolution) * scale, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  });
  // Collect markers (draw dots first, then place non-overlapping label pills)
  const labelItems = [];
  const placedBoxes = [];

  Object.values(mem.landmarks || {})
    .sort((a, b) => (b.observations || 1) - (a.observations || 1))
    .forEach(l => {
      const [lx, ly] = toPx(l.x, l.y);
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath(); ctx.arc(lx, ly, 4.5, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#020617'; ctx.lineWidth = 1; ctx.stroke();
      placedBoxes.push([lx - 6, ly - 6, 12, 12]);
      labelItems.push({
        px: lx, py: ly, text: l.label,
        fg: '#e0f2fe', border: 'rgba(56,189,248,0.55)',
        font: '11px sans-serif', priority: 2
      });
    });

  (mem.survivors || []).forEach(s => {
    const [sx, sy] = toPx(s.x, s.y);
    const col = s.status === 'rescued' ? '#22c55e' : '#ef4444';
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(sx, sy, 5.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#020617'; ctx.lineWidth = 1.2; ctx.stroke();
    placedBoxes.push([sx - 7, sy - 7, 14, 14]);
    labelItems.push({
      px: sx, py: sy, text: s.id,
      fg: '#ffffff', border: col,
      font: 'bold 11px sans-serif', priority: 1
    });
  });

  // Sort survivors first so key labels stay closest to their true coordinates
  labelItems.sort((a, b) => a.priority - b.priority);

  const overlapArea = (a, b) => {
    const ix = Math.max(0, Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]));
    const iy = Math.max(0, Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]));
    return ix * iy;
  };

  labelItems.forEach(item => {
    ctx.font = item.font;
    const tw = ctx.measureText(item.text).width;
    const pw = Math.ceil(tw + 8);
    const ph = 15;
    const margin = 4;

    const candidates = [
      [item.px + 9, item.py - ph / 2],
      [item.px - pw / 2, item.py + 9],
      [item.px - pw / 2, item.py - ph - 9],
      [item.px - pw - 9, item.py - ph / 2],
      [item.px + 8, item.py + 8],
      [item.px + 8, item.py - ph - 8],
      [item.px - pw - 8, item.py + 8],
      [item.px - pw - 8, item.py - ph - 8],
      [item.px + 18, item.py - ph - 18],
      [item.px - pw - 18, item.py - ph - 18],
      [item.px + 18, item.py + 18],
      [item.px - pw - 18, item.py + 18],
      [item.px - pw / 2, item.py + 24],
      [item.px - pw / 2, item.py - ph - 24],
      [item.px + 26, item.py - ph / 2],
      [item.px - pw - 26, item.py - ph / 2],
    ];

    let best = null;
    let bestScore = Infinity;
    for (const [rawX, rawY] of candidates) {
      const bx = Math.max(margin, Math.min(canvas.width - pw - margin, rawX));
      const by = Math.max(margin, Math.min(canvas.height - ph - margin, rawY));
      const rect = [bx, by, pw, ph];
      let overlap = 0;
      for (const used of placedBoxes) {
        overlap += overlapArea(rect, used);
      }
      // Prefer zero overlap first, then closeness to marker
      const cx = bx + pw / 2, cy = by + ph / 2;
      const score = overlap * 1000 + Math.hypot(cx - item.px, cy - item.py) * 0.05;
      if (score < bestScore) {
        bestScore = score;
        best = rect;
      }
      if (overlap === 0) break;
    }

    const [bx, by] = best;
    placedBoxes.push([bx - 2, by - 2, pw + 4, ph + 4]);

    // Draw subtle leader line if label moved away from its dot
    const nearX = Math.max(bx, Math.min(bx + pw, item.px));
    const nearY = Math.max(by, Math.min(by + ph, item.py));
    if (Math.hypot(nearX - item.px, nearY - item.py) > 8) {
      ctx.save();
      ctx.strokeStyle = item.border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(item.px, item.py);
      ctx.lineTo(nearX, nearY);
      ctx.stroke();
      ctx.restore();
    }

    ctx.fillStyle = 'rgba(2, 6, 23, 0.86)';
    ctx.strokeStyle = item.border;
    ctx.lineWidth = 1;
    ctx.fillRect(bx, by, pw, ph);
    ctx.strokeRect(bx, by, pw, ph);
    ctx.fillStyle = item.fg;
    ctx.fillText(item.text, bx + 4, by + 11);
  });
  // Robot pose arrow
  const rp = d.robot_pose;
  if (rp) {
    const [rx, ry] = toPx(rp.x, rp.y);
    ctx.save();
    ctx.translate(rx, ry);
    ctx.rotate(-rp.yaw);
    ctx.fillStyle = '#f8fafc';
    ctx.strokeStyle = '#0f172a';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(9, 0); ctx.lineTo(-6, -5); ctx.lineTo(-6, 5); ctx.closePath();
    ctx.fill(); ctx.stroke();
    ctx.restore();
  }
}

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
    badge.className = 'badge ' + (st === 'MISSION_COMPLETE' ? 'ok' : (st === 'MISSION_INCOMPLETE' || st === 'PAUSED' || st.includes('CLUE') || st.includes('APPROACH') ? 'warn' : ''));
    document.getElementById('elapsed').textContent = (ms.elapsed_sec || 0) + 's';
    const sc = d.scene_decision || {};
    document.getElementById('scene').textContent = sc.scene_class || ms.scene || '-';
    document.getElementById('sceneConf').textContent = sc.confidence ? (Math.round(sc.confidence * 100) + '%') : '-';
    const imuEl = document.getElementById('imuStat');
    const imuSt = sc.stability_status || 'STABLE';
    imuEl.textContent = imuSt;
    imuEl.style.color = imuSt === 'STABLE' ? '#86efac' : (imuSt === 'CAUTION' ? '#fde047' : '#fca5a5');
    document.getElementById('imuAngles').textContent = (sc.pitch_deg || 0) + '°/' + (sc.roll_deg || 0) + '°';
    const nMode = Boolean(sc.night_rescue_mode);
    document.getElementById('nightStat').textContent = nMode ? 'NIGHT RESCUE' : 'DAY / NORMAL';
    document.getElementById('nightStat').style.color = nMode ? '#fde047' : '#cbd5e1';
    if (sc.battery_pct !== undefined) document.getElementById('batPct').textContent = sc.battery_pct + '%';
    document.getElementById('kSurv').textContent = (sum.total_survivors_rescued || 0) + ' / ' + (sum.total_survivors_detected || 0);
    document.getElementById('kLm').textContent = sum.landmarks_mapped || 0;
    document.getElementById('kClues').textContent = sum.pending_clues_unresolved || 0;
    document.getElementById('kBlk').textContent = sum.blocked_routes_logged || 0;

    updateSteps(st, mem);
    drawMap(d);

    const esc = v => String(v ?? '').replace(/[&<>"']/g, ch => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    }[ch]));

    const evs = (mem.events || []).slice().reverse().map(e =>
      `<div class="ev"><b>${esc(e.elapsed_sec)}s</b>${esc(e.text)}</div>`
    ).join('');
    if (evs) document.getElementById('timeline').innerHTML = evs;

    const survRows = (mem.survivors || []).map(s => {
      const ver = s.verification || ((s.observations || 1) >= 2 || s.status === 'rescued' ? 'verified' : 'candidate');
      const mods = (s.modalities || [s.source || 'cv']).join('+');
      return `<tr><td>${esc(s.id)}</td><td>(${esc(s.x)}, ${esc(s.y)})</td><td>${esc(s.status)} <small style="color:#94a3b8;">(${esc(ver)}, ${esc(mods)})</small></td><td>${esc(s.confidence)}</td><td>${esc(s.hint ? s.hint.text : '-')}</td></tr>`;
    }).join('');
    document.getElementById('tSurv').innerHTML = survRows || '<tr><td colspan="5">None yet</td></tr>';

    const lmRows = Object.values(mem.landmarks || {}).map(l =>
      `<tr><td>${esc(l.label)}</td><td>(${esc(l.x)}, ${esc(l.y)})</td><td>${esc(l.observations)}</td><td>${esc(l.source)}</td></tr>`
    ).join('');
    document.getElementById('tLm').innerHTML = lmRows || '<tr><td colspan="4">None yet</td></tr>';

    const clues = (mem.pending_clues || []).map(c =>
      `<div>• <b>${esc(c.landmark)}</b> (${esc(c.relation)}): "${esc(c.text)}" — <i>${c.resolved ? 'resolved' : 'pending'}</i></div>`
    ).join('');
    document.getElementById('clueBox').innerHTML = clues ? ('<b>Clues:</b>' + clues) : '';

    const fs = d.fused_survivors || {};
    const acNoise = Boolean(fs.acoustic_motor_interference);
    const acEl = document.getElementById('acStat');
    acEl.textContent = (acNoise ? 'MOTOR NOISE' : 'QUIET') + ' (' + (fs.acoustic_cues_count || 0) + ')';
    acEl.style.color = acNoise ? '#fde047' : '#86efac';
    const seisEl = document.getElementById('seisStat');
    const seisCoupled = Boolean(fs.seismic_coupled);
    seisEl.textContent = (seisCoupled ? 'COUPLED' : 'MASKED') + ' (' + (fs.seismic_cues_count || 0) + ')';
    seisEl.style.color = seisCoupled ? '#86efac' : '#94a3b8';
    document.getElementById('co2Stat').textContent = (fs.co2_ppm || 420) + ' ppm';
    const fRows = (fs.hypotheses || []).map(h => {
      const sList = (h.contributing_sensors || []).map(s => s.replace('virtual_', '').replace('_scan', '')).join(', ');
      return `<tr><td>${esc(h.id)}</td><td>${esc(h.classification)}</td><td>${Math.round((h.fused_confidence || 0) * 100)}%</td><td>${esc(sList)}</td></tr>`;
    }).join('');
    document.getElementById('tFused').innerHTML = fRows || '<tr><td colspan="4">No candidates yet</td></tr>';
  } catch (e) {}
}
async function sendCmd(cmd) {
  await fetch('/api/command', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({cmd})});
  refresh();
}
let nightOverride = false;
async function toggleNight() {
  nightOverride = !nightOverride;
  await fetch('/api/night_mode', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({enabled: nightOverride})});
  document.getElementById('nightBtn').textContent = nightOverride ? '☀ Day / Auto' : '🌙 Night Mode';
  refresh();
}
function downloadJson() { window.location = '/api/memory.json'; }
async function returnBase() { await fetch('/api/return_to_base', {method: 'POST'}); }
setInterval(() => {
  loadMapImage();
  const ti = document.getElementById('thermImg');
  if (ti) ti.src = '/thermal.jpg?t=' + Date.now();
  refresh();
}, 1200);
loadMapImage();
refresh();
</script>
</body>
</html>
"""


class WebDashboardNode(Node):
    """Lightweight web dashboard streaming 2D SLAM map, 10 FPS camera + labels, and timeline."""

    def __init__(self) -> None:
        super().__init__('web_dashboard')
        self.declare_parameter('host', '127.0.0.1')
        self.declare_parameter('port', 8080)
        self.declare_parameter('output_dir', os.path.expanduser('~/sparkx_outputs'))

        self.host = str(self.get_parameter('host').get_parameter_value().string_value).strip() or '127.0.0.1'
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
        self.low_light_active: bool = False
        self.latest_jpg: Optional[bytes] = None
        self.latest_thermal_jpg: Optional[bytes] = None
        self.latest_fused: Dict[str, Any] = {}
        self.latest_map_png: Optional[bytes] = None
        self.map_info: Optional[Dict[str, Any]] = None
        self.last_encode_wall: float = 0.0
        self.last_thermal_wall: float = 0.0
        self.last_map_wall: float = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(String, '/sparkx/mission_status', self._status_cb, 10)
        self.create_subscription(String, '/sparkx/scene_decision', self._scene_cb, 10)
        self.create_subscription(String, '/sparkx/detections', self._det_cb, 10)
        self.create_subscription(String, '/sparkx/fused_survivors', self._fused_cb, 10)
        self.create_subscription(Image, '/camera/image_raw', self._img_cb, 5)
        self.create_subscription(Image, '/sparkx/thermal/image_raw', self._thermal_cb, 5)
        self.create_subscription(OccupancyGrid, '/map', self._map_cb, 5)
        self.return_pub = self.create_publisher(Bool, '/sparkx/return_to_base', 10)
        self.cmd_pub = self.create_publisher(String, '/sparkx/mission_command', 10)
        self.night_pub = self.create_publisher(Bool, '/sparkx/night_mode', 10)

        node_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _read_json_body(self) -> Dict[str, Any]:
                length = min(8192, max(0, int(self.headers.get('Content-Length', '0'))))
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode('utf-8'))
                    return data if isinstance(data, dict) else {}
                except Exception:
                    return {}

            def _is_local_origin(self) -> bool:
                origin = self.headers.get('Origin', '')
                if not origin:
                    return True
                return origin.startswith('http://localhost') or origin.startswith('http://127.0.0.1')

            def do_GET(self):
                path = self.path.split('?')[0]
                if path == '/':
                    body = LANDING_HTML.encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == '/monitor':
                    body = DASHBOARD_HTML.encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == '/api/state':
                    mem = node_ref._read_memory()
                    rpose = node_ref._get_robot_pose()
                    with node_ref.lock:
                        payload = {
                            'mission_status': node_ref.mission_status,
                            'scene_decision': node_ref.scene_decision,
                            'fused_survivors': node_ref.latest_fused,
                            'semantic_memory': mem,
                            'map_info': node_ref.map_info,
                            'robot_pose': rpose,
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
                elif path == '/map.png':
                    with node_ref.lock:
                        png = node_ref.latest_map_png
                    if png is None:
                        self.send_response(204)
                        self.end_headers()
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
                        self.send_response(204)
                        self.end_headers()
                    else:
                        self.send_response(200)
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Content-Length', str(len(tjpg)))
                        self.end_headers()
                        self.wfile.write(tjpg)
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
                            time.sleep(0.033)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                if not self._is_local_origin():
                    self.send_response(403)
                    self.end_headers()
                    return
                if self.path == '/api/return_to_base':
                    msg = Bool()
                    msg.data = True
                    node_ref.return_pub.publish(msg)
                    self.send_response(200)
                    self.end_headers()
                elif self.path == '/api/command':
                    data = self._read_json_body()
                    cmd = str(data.get('cmd', '')).strip().lower()
                    if cmd in ('start', 'pause', 'resume', 'return_to_base'):
                        m = String()
                        m.data = cmd
                        node_ref.cmd_pub.publish(m)
                    self.send_response(200)
                    self.end_headers()
                elif self.path == '/api/night_mode':
                    data = self._read_json_body()
                    m = Bool()
                    m.data = bool(data.get('enabled', False))
                    node_ref.night_pub.publish(m)
                    self.send_response(200)
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

        class ReusableServer(ThreadingHTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self.server = ReusableServer((self.host, self.port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.get_logger().info(f'WebDashboard live at http://{self.host}:{self.port}')

    def _get_robot_pose(self) -> Optional[Dict[str, float]]:
        for frame in ('base_footprint', 'base_link'):
            try:
                tf_msg = self.tf_buffer.lookup_transform('map', frame, Time())
                tr = tf_msg.transform.translation
                q = tf_msg.transform.rotation
                yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
                return {'x': round(float(tr.x), 3), 'y': round(float(tr.y), 3), 'yaw': round(yaw, 3)}
            except TransformException:
                continue
        return None

    def _map_cb(self, msg: OccupancyGrid) -> None:
        now = time.monotonic()
        if now - self.last_map_wall < 1.1:
            return
        self.last_map_wall = now
        w, h = int(msg.info.width), int(msg.info.height)
        if w < 2 or h < 2:
            return
        grid = np.array(msg.data, dtype=np.int8).reshape((h, w))
        # BGR colors: dark slate unknown (-1), slate-blue free (0), crisp light wall (>50)
        img = np.full((h, w, 3), (42, 23, 15), dtype=np.uint8)
        img[grid == 0] = (95, 72, 55)
        img[grid > 50] = (249, 245, 241)
        img = cv2.flip(img, 0)
        ok, buf = cv2.imencode('.png', img)
        if ok:
            with self.lock:
                self.latest_map_png = buf.tobytes()
                self.map_info = {
                    'width': w,
                    'height': h,
                    'resolution': float(msg.info.resolution),
                    'origin_x': float(msg.info.origin.position.x),
                    'origin_y': float(msg.info.origin.position.y),
                }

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

    def _fused_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            with self.lock:
                self.latest_fused = data
        except Exception:
            pass

    def _thermal_cb(self, msg: Image) -> None:
        now = time.monotonic()
        if now - self.last_thermal_wall < 0.8:
            return
        self.last_thermal_wall = now
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            ok, buf = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                with self.lock:
                    self.latest_thermal_jpg = buf.tobytes()
        except Exception:
            pass

    def _det_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            boxes = data.get('overlay_boxes') or data.get('detections') or []
            with self.lock:
                self.latest_dets = boxes
                self.latest_dets_wall = time.monotonic()
                self.low_light_active = bool(data.get('low_light_enhanced', False))
        except Exception:
            pass

    def _img_cb(self, msg: Image) -> None:
        now = time.monotonic()
        if now - self.last_encode_wall < 0.033:
            return
        self.last_encode_wall = now
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            with self.lock:
                dets = list(self.latest_dets) if (now - self.latest_dets_wall < 1.8) else []
                low_light = self.low_light_active
            if low_light:
                lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
                l_ch, a_ch, b_ch = cv2.split(lab)
                l_eq = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l_ch)
                bgr = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
                cv2.putText(bgr, 'NIGHT / CLAHE', (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            for det in dets:
                bbox = det.get('bbox')
                if not bbox or len(bbox) != 4:
                    continue
                x1, y1, x2, y2 = [int(v) for v in bbox]
                color = (0, 140, 255) if det.get('category') == 'survivor' else (255, 200, 0)
                cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
                conf_val = det.get('confidence', '')
                conf_str = f"{float(conf_val):.2f}" if conf_val != '' else ''
                dist_val = det.get('distance')
                dist_str = f" {float(dist_val):.2f}m" if dist_val is not None else ''
                sev = det.get('severity', '')
                sev_str = f"[{sev}] " if sev else ''
                tag = f"{sev_str}{det.get('label', '')} {conf_str} [{det.get('source', '')}]{dist_str}".strip()
                cv2.putText(bgr, tag, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 2)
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
