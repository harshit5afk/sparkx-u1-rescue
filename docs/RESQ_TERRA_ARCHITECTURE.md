# RESQ-AI & RESQ-TERRA — Architecture, Mobility, Multi-Sensor Fusion & Night Rescue Design

> **Strict Separation Notice:** This document separates **Implemented & Tested** capabilities (currently running on ROS 2 Humble + Gazebo Classic 11 with TurtleBot3 Waffle) from **Proposed RESQ-TERRA Enhancements** (physical multi-terrain robot design, extra physical/simulated sensors, and sensor fusion extensions). Do not claim proposed components as active during live simulation demonstrations unless implemented and verified.

---

## 1. Implementation Audit: Current System vs. Proposed RESQ-TERRA

### 1.1 Feature Matrix

| Domain | Feature | Status | Current Implementation / Notes |
| :--- | :--- | :--- | :--- |
| **Robot Platform** | Differential-drive UGV (`turtlebot3_waffle`) | **Implemented & Tested** | Gazebo Classic 11 simulation (`launch/disaster_sim.launch.py`) |
| **Robot Platform** | **RESQ-TERRA** hybrid tracked chassis + articulated front flippers + adjustable rear support + rotating sensor head + modular sensor bay | **Proposed Architecture** | Target physical / Phase-2 URDF platform |
| **Terrain & Scene Awareness** | LiDAR + Canny/brightness terrain/scene classifier (`open_corridor`, `room_junction`, `narrow_debris`, `blocked_passage`) | **Implemented & Tested** | `ml_navigator_node.py` (`RandomForestClassifier`, 12 features) |
| **Adaptive Speed Control** | Dynamic speed scaling via Nav2 `/speed_limit` (`100%`, `95%`, `80%`, `65%`) | **Implemented & Tested** | `ml_navigator_node.py` -> `/speed_limit` |
| **Obstacle / Blocked Route Handling** | Blocked-route detection, logging & Nav2 replanning | **Implemented & Tested** | `mission_controller.py` + `semantic_memory.py` |
| **Stability & Articulation** | IMU pitch/roll self-stability monitor, `Flipper Joint Controller`, obstacle-crossing evaluator, `Adaptive Mobility Controller` | **Proposed Architecture** | `/imu` topic exists on Waffle model; active tip-over & flipper nodes are proposed |
| **Vision Detection** | RGB Camera + YOLOv8n (`person`) + OpenCV HSV landmark/survivor detection + CLAHE low-light contrast enhancement | **Implemented & Tested** | `perception_node.py` |
| **Localization & Mapping** | 2D SLAM (`/map`), coherent `/scan` LiDAR ray range projection + `tf2_ros` `map`-frame localization, semantic memory persistence | **Implemented & Tested** | `slam_toolbox`, `perception_node.py`, `semantic_memory.py` |
| **Multi-Sensor Detection** | Thermal camera, Microphone array (acoustic), Seismic/ground-vibration sensor, supplementary CO2 sensor | **Proposed Architecture** | Architectural design & physical constraints defined below |
| **Sensor Fusion** | Multi-modal `Sensor Fusion Engine` separating candidate vs. verified survivors | **Proposed Architecture** | Currently uses RGB (YOLO + OpenCV) + multi-observation count + LiDAR spatial consistency |
| **Night Rescue Mode** | Coordinated low-light mode (thermal + IR illumination + stationary motor-off acoustic/vibration windows) | **Proposed Architecture** | Partial foundation exists (CLAHE enhancement + camera brightness metric in `ml_navigator_node.py`) |
| **Mission Autonomy & UI** | State machine (`READY -> EXPLORE -> RESCUE -> HINT -> REVISIT -> RETURN -> COMPLETE`), clue resolution, zero-teleop `web_dashboard` | **Implemented & Tested** | `mission_controller.py`, `rescue_interface.py`, `web_dashboard.py` (`http://localhost:8080`) |

---

## 2. Multi-Terrain Robot Design Analysis (RESQ-TERRA)

### 2.1 Trade-Off Comparison of Five Proposed Designs

| Design Option | Mobility Concept | Key Strengths | Key Limitations for Indoor Disaster Rescue | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **1. Hybrid Tracked Robot with Articulated Flippers** | Dual main tracks + movable front/rear flippers | Low center of gravity, high traction on rubble, step/stairs climbing, compact footprint | Mechanical complexity of flipper joints; power draw on loose debris | **Selected (`RESQ-TERRA`)** |
| **2. Six-Wheel AWD Monster Truck** | 6 wheels + rocker-bogie suspension + high ground clearance | Smooth over uneven outdoor gravel/soil, simpler drive kinematics | Higher center of gravity, wider turning radius in narrow indoor doorways | Not selected |
| **3. Wheel-Leg Hybrid Robot** | 4 articulated legs with powered wheels | High adaptability over large discrete gaps and steps | Heavy control/kinematic complexity, higher cost, stability risk during leg transitions | Not selected |
| **4. Snake-Inspired Modular Robot** | Interconnected flexible body segments | Enters tight voids and collapsed pipes | Low sensor payload capacity, slow area coverage, poor SLAM camera stability | Not selected |
| **5. Tracked Robot with Inspection Arm** | Tracked base + multi-DOF camera arm | Inspects elevated shelves, crevices, behind obstacles | High weight & tip-over shift when arm extends on slopes; slow exploration | Partial concept (folded into rotating sensor head) |

### 2.2 Preferred Physical Concept: **RESQ-TERRA**

- **Two Primary Tracks:** Wide contact patch distributes weight over loose concrete, broken tile, and debris while maintaining continuous odometry traction.
- **Two Articulated Front Flippers:** Independently pitched front flippers lift the chassis nose onto rubble steps, bridge small floor gaps, and retract flat for low-profile doorway navigation.
- **Adjustable Rear Support:** Stabilizes pitch angle during steep climbs and descends, preventing backward tip-over.
- **Rotating Sensor Head:** Houses forward RGB-D, Thermal, and IR-assisted vision so sensors can pan/tilt during stationary **Survivor Search Mode** without rotating the entire chassis.
- **Modular Sensor Compartment:** Swappable bay for acoustic array, surface-coupled seismic/vibration probe, and optional environmental (CO2) module.
- **Compact, Low-Profile Chassis:** Designed to traverse standard indoor corridors, cluttered junctions, and narrow disaster doorways while keeping center of gravity low.

---

## 3. Intelligent Mobility Features

1. **Adaptive Terrain Mode:** Uses classified terrain state (`open_corridor`, `room_junction`, `narrow_debris`, `blocked_passage` — currently active in `ml_navigator_node.py`) and proposed slope/roughness cues to scale speed (`/speed_limit`) and track/flipper profile.
2. **Self-Stability Monitoring *(Proposed)*:** Reads IMU pitch and roll angles continuously; triggers speed reduction, flipper stabilization, or abort/replan if tilt approaches unsafe thresholds.
3. **Terrain Mapping:** Identifies traversable space, difficult/cluttered rubble sectors (costmap inflation + reduced speed), and blocked passages logged into `semantic_memory.json`.
4. **Intelligent Obstacle Crossing *(Proposed)*:** Evaluates obstacle height, depth profile, and clearances before commanding flipper engagement; rejects walls or tall debris to avoid immobilization.
5. **Survivor Search Mode:** Stops safely when a candidate is detected, verifies coordinates across observations, records semantic evidence/hints, and supports stationary multi-sensor sampling in RESQ-TERRA.

---

## 4. Multi-Sensor Survivor Detection & Physical Limitations

To move beyond RGB-only detection in low visibility, dust, darkness, or partial occlusion, RESQ-TERRA pairs multiple modalities—explicitly accounting for each sensor's real-world failure modes:

1. **RGB-D Camera + YOLO *(RGB + LiDAR range currently implemented; RGB-D depth planned)***
   - Detects visible human survivors (`YOLOv8n` + color/silhouette cues), estimates range/depth, and projects positions into the SLAM `/map` frame.
2. **Thermal Imaging Camera *(Proposed)***
   - Detects human heat signatures in darkness, light smoke, or partial visual occlusion.
   - **Limitation:** Thermal cameras **cannot see through solid concrete walls, metal barriers, or thick rubble**.
3. **Acoustic / Microphone Array *(Proposed)***
   - Listens for shouting, knocking, or repeated distress calls; multi-mic arrays can optionally estimate bearing (DOA).
   - **Limitation:** Ambient disaster/mechanical noise causes false positives; requires quiet sampling windows.
4. **Seismic / Ground-Vibration Sensor *(Proposed)***
   - Detects knocks, tapping, or movement transmitted structurally through floors or rubble.
   - **Limitation:** Robot drive motor and track vibrations heavily corrupt measurements; readings should be taken **only when motors are stopped and the sensor probe is coupled to the ground surface**.
5. **CO2 Sensor *(Proposed — Strictly Supplementary)***
   - Measures localized CO2 elevation as weak supporting context only.
   - **Important Limitation:** **Never independently confirms a survivor.** Plants release CO2 via respiration (especially at night), and HVAC/ventilation or decomposing biological matter also alter CO2 levels.

---

## 5. Multi-Sensor Fusion Architecture (Proposed Extension)

```
+-------------------------------------------------------------------+
|                        Sensor Modalities                           |
|  [RGB-D + YOLO]  [Thermal]  [Mic Array]  [Seismic]  [Opt. CO2]     |
+---------+------------+-----------+-----------+------------+-------+
          |            |           |           |            |
          v            v           v           v            v
+-------------------------------------------------------------------+
|                      Sensor Fusion Engine                          |
|  - Time synchronization & freshness decay                          |
|  - Sensor reliability weights (stationary vs. moving flag)         |
|  - Spatial consistency check (e.g., thermal + RGB/DOA alignment)   |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                 Survivor Likelihood Estimation                     |
|  - Distinguishes: POSSIBLE_CANDIDATE  vs.  VERIFIED_SURVIVOR       |
|  - Non-confirmatory rule: CO2/noise alone NEVER promotes to verified|
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                 Survivor Location Estimation                       |
|  - Depth / LiDAR raycast / acoustic bearing -> map-frame (x, y)    |
+---------------------------------+---------------------------------+
                                  |
                                  v
+--------------------+     +----------------------------------------+
| ROS 2 Mission      |---->| Rescue Dashboard (http://localhost:8080)|
| Manager            |     | Candidate vs. Verified badges + Map    |
+--------------------+     +----------------------------------------+
```

### Fusion Principles
- Each observation carries `(timestamp, confidence, estimated_pose, modality, reliability_context)`.
- Independent modalities boost posterior likelihood **only** when spatially consistent within a tolerance radius and collected under valid operating conditions (e.g., seismic/acoustic taken while `velocity == 0`).
- System explicitly separates **Possible Candidates** (e.g., single acoustic tap or weak thermal blob) from **Verified Detections** (e.g., visual YOLO/human match or consistent thermal + acoustic confirmation), preventing false rescue dispatches.

---

## 6. Night Rescue Mode (Proposed Extension)

*(Current baseline already applies OpenCV CLAHE contrast enhancement in `perception_node.py` and brightness tracking in `ml_navigator_node.py`.)*

When ambient illumination drops below threshold:
1. Activate **Thermal Imaging** as a primary human-cue modality.
2. Enable **IR Illumination** for compatible night-vision cameras *(note: thermal LWIR and NIR/IR illumination operate on different wavelengths and purposes; **neither penetrates solid concrete or thick walls**)*.
3. Continue **2D LiDAR-based SLAM & Nav2 navigation** cleanly without relying on visible-light camera features.
4. Reduce Nav2 speed ceiling in uncertain/dark zones.
5. In suspicious zones (e.g., rubble piles, dead ends, thermal/IR cues):
   - **Stop drive motors** (zero-velocity quiet window).
   - Perform **acoustic monitoring** and **surface-coupled seismic/vibration sampling**.
   - Require multi-observation consistency in the Sensor Fusion Engine before promoting a candidate to verified survivor.

---

## 7. ROS 2 Architecture Mapping (Current vs. Proposed Target)

```
CURRENT WORKING ROS 2 HUMBLE STACK (Tested & Verified)
├── Gazebo Classic 11 (TurtleBot3 Waffle: /scan, /camera/image_raw, /odom, /imu)
├── slam_toolbox (online_async) ────────> /map + TF
├── nav2_bringup + explore_lite ────────> /navigate_to_pose + /cmd_vel
├── ml_navigator_node ──────────────────> /sparkx/scene_decision + /speed_limit
├── perception_node (YOLO + HSV + CLAHE)> /sparkx/detections (map frame)
├── mission_controller + semantic_memory> Autonomous state machine + JSON/map export
├── mock_organizer_node / rescue_interface> Structured hints & rescue confirmation
└── web_dashboard (port 8080) ──────────> Live map, timeline, camera overlays, JSON export

PROPOSED RESQ-TERRA EXTENSION NODES (Future Phase on Same ROS 2 Humble Stack)
├── terrain_classification_node   (expands ml_navigator_node with IMU slope/roughness)
├── adaptive_mobility_controller  (track speed & stability guard using /imu pitch/roll)
├── flipper_joint_controller      (front flippers + rear stabilizer actuation)
├── yolo_human_detection_node     (modularized from perception_node + RGB-D depth)
├── thermal_detection_node        (thermal ROI detection -> sensor fusion)
├── acoustic_detection_node       (distress sound / DOA during motor-off windows)
├── vibration_detection_node      (stationary surface-coupled seismic taps)
├── sensor_fusion_node            (likelihood estimation: candidate vs. verified)
├── survivor_localization_node    (multi-modal map-frame triangulation)
├── night_rescue_mode_controller  (coordinates IR/thermal, quiet stops, speed cap)
├── mission_manager               (extends mission_controller with candidate investigation)
└── dashboard_communication_node  (extends web_dashboard with multi-sensor confidence breakdown)
```

> **Control Split:** **Nav2** continues handling global/local path planning and costmap avoidance, while the **Adaptive Mobility Controller + Flipper Joint Controller** translate `/cmd_vel` and terrain states into safe track and flipper commands.
