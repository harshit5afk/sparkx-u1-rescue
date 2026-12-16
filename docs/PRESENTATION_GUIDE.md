# SparkX U1 / RESQ-AI — Competition Demonstration & Presentation Guide

> **Rule for Live Judges:** Only demonstrate and claim features that are **actually implemented and tested** in the live ROS 2 simulation (`TurtleBot3 Waffle` in Gazebo Classic 11). Present **RESQ-TERRA**, multi-sensor fusion (thermal/acoustic/seismic/CO2), and Night Rescue Mode clearly as the **Physical Deployment & Phase-2 Engineering Architecture**.

---

## 1. Live Simulation Demonstration Script (Implemented & Verified)

Follow this clean, truthful sequence using the tested `sparkx_rescue` stack (`worlds/disaster_world.world`):

1. **System Launch (Single Command, Zero Manual Control):**
   ```bash
   bash ~/ros2_ws/src/sparkx_rescue/scripts/start_rescue.sh
   ```
   Open **`http://localhost:8080`** and verify state reaches **`READY`** (`Manual Interventions: 0`).
2. **Start on Rescue Base & Autonomous SLAM:** Click **`▶ Start Mission`**. TurtleBot3 Waffle starts on the green Rescue Base pad `(-4.2, -4.2)` with no pre-supplied map and builds `/map` live via `slam_toolbox`.
3. **ML Terrain/Scene Adaptation:** Point out `ML Scene Decision` + Nav2 `/speed_limit` (`ml_navigator_node.py` RandomForest classifying `open_corridor`, `room_junction`, `narrow_debris`, `blocked_passage` from 12 LiDAR + Canny/brightness features).
4. **Autonomous Exploration & Narrow Doorway Navigation:** Robot navigates through corridors, debris clutter, and room junctions via `nav2_bringup` + `explore_lite` + safe unknown-gain `FRONTIER_FALLBACK`.
5. **Blocked Route Logging & Replanning:** Show blocked-passage events logged in `semantic_memory.json` and live timeline while Nav2 replans around obstacles.
6. **First Survivor Detection & Approach:** `perception_node.py` (YOLOv8n + OpenCV + CLAHE low-light support + coherent LiDAR beam projection) detects `survivor_1`, transforms pose into `map` frame, and navigates safely within rescue proximity (`APPROACH_SURVIVOR -> CONFIRM_RESCUE`).
7. **Structured Hint & Clue Resolution:** Upon confirming rescue, the organizer interface releases the structured clue (*"Another person is in the room beside the red tank"* -> `red_tank`, `beside`), triggering `NAVIGATE_CLUE` / clue search circle on the dashboard.
8. **Second Room & Survivor Rescue:** Robot maps `red_tank`, enters the target room, detects & rescues `survivor_2` (`2 / 2 rescued`, `0 pending clues`).
9. **Autonomous Return to Base:** Robot navigates autonomously back to the green Rescue Base pad (`RETURN_TO_BASE -> MISSION_COMPLETE`).
10. **Persistent Outputs:** Show saved `~/sparkx_outputs/semantic_memory.json` (plus `⬇ Memory JSON` download) and `~/sparkx_outputs/final_map.yaml` / `.pgm`.

---

## 2. Recommended Physical RESQ-TERRA Demonstration Sequence (Future Hardware Phase)

When showcasing the proposed **RESQ-TERRA** hardware/Phase-2 architecture in slides:
1. Start on flat staging ground and begin autonomous SLAM exploration.
2. Detect rubble/clutter sector and trigger **Adaptive Terrain Mode** (speed reduction + IMU pitch/roll monitoring).
3. Evaluate obstacle geometry before adjusting **articulated front flippers** to climb suitable debris (never blindly climbing walls).
4. Traverse narrow passage using compact low-profile tracked footprint.
5. Enter **Night Rescue Mode** in low ambient light: enable thermal + IR cameras, reduce speed, continue LiDAR navigation.
6. Detect candidate survivor cue -> stop drive motors -> capture **acoustic + surface-coupled seismic** readings.
7. Run **Sensor Fusion Engine** to promote consistent multi-sensor observations from candidate to verified survivor.
8. Localize survivor in `/map` frame and report full evidence breakdown to the dashboard.

---

## 3. Presentation Slide Content (Concise Deck Outline)

### Slide 1 — Title & Problem Statement
- **RESQ-AI / SparkX U1:** Autonomous Disaster-Response Robot in Unknown GPS-Denied Indoor Environments.
- Core requirement: Zero supplied map, zero manual teleoperation, multi-room exploration, survivor rescue, structured clue reasoning, and semantic mapping.

### Slide 2 — Working ROS 2 Humble Software Architecture (Implemented)
- **SLAM & Navigation:** `slam_toolbox` + `nav2_bringup` + `explore_lite` + custom `FRONTIER_FALLBACK` (`_find_safe_frontier`).
- **ML Scene & Speed Control:** 12-feature `RandomForestClassifier` adjusting Nav2 `/speed_limit`.
- **Hybrid Perception:** `YOLOv8n` + OpenCV HSV + CLAHE contrast enhancement + `/scan` LiDAR ray localization.
- **Autonomy & Memory:** `mission_controller.py`, `semantic_memory.py`, swappable `rescue_interface.py`, and zero-teleop `web_dashboard.py`.

### Slide 3 — Multi-Terrain Platform Selection: **RESQ-TERRA** (Target Hardware)
- Evaluated 5 concepts: Hybrid Tracked+Flippers, 6WD Monster Truck, Wheel-Leg Hybrid, Snake Modular, Tracked+Arm.
- Selected **RESQ-TERRA**: 2 main tracks + 2 articulated front flippers + adjustable rear support + rotating sensor head + modular sensor bay + low-CG chassis.

### Slide 4 — Multi-Sensor Survivor Detection & Sensor Fusion (Proposed)
- Beyond RGB-YOLO: **RGB-D**, **Thermal LWIR**, **Mic Array**, **Seismic Vibration**, **Supplementary CO2**.
- Explicit engineering honesty on limitations:
  - Thermal/IR **cannot penetrate solid concrete or thick rubble**.
  - Seismic/acoustic require **motor-off stationary windows** (with ground coupling for seismic).
  - CO2 is **never confirmatory** (plant respiration at night, biological/HVAC drift).
- Fusion Engine separates **Possible Candidate** vs. **Verified Survivor**.

### Slide 5 — Night Rescue Mode & Proposed ROS 2 Extension Nodes
- Low-light pipeline: CLAHE (implemented) -> Thermal + IR illumination + LiDAR nav + reduced speed + stationary quiet sampling (`night_rescue_mode_controller`, `sensor_fusion_node`, `adaptive_mobility_controller`, `flipper_joint_controller`).

### Slide 6 — Verified Simulation Outcomes & Demo
- Show live screenshot / video from Gazebo (`http://localhost:8080`) demonstrating `MISSION_COMPLETE`, `2 / 2` survivors rescued, `0` pending clues, `0` manual interventions, and saved `semantic_memory.json` + `final_map`.
