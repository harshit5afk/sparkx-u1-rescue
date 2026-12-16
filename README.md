# SparkX U1 / RESQ-AI — Autonomous Disaster Response and Rescue Robot

Autonomous search-and-rescue system built in **ROS 2 Humble** and **Gazebo Classic 11** (`turtlebot3_waffle`) for **Techfest IIT Bombay 2026-27 (SparkX — UG Theme U1)**, paired with the **RESQ-TERRA** multi-terrain hardware & multi-sensor fusion architecture.

> **Documentation Index**
> - **[RESQ-TERRA Architecture, Multi-Sensor Fusion & Night Rescue Design](docs/RESQ_TERRA_ARCHITECTURE.md)** — 5-design comparison, RESQ-TERRA specs, sensor limitations, fusion pipeline, Night Rescue Mode, and Current vs. Proposed ROS 2 nodes.
> - **[Competition Demo & Presentation Guide](docs/PRESENTATION_GUIDE.md)** — Live simulation demo script (strictly implemented features) + hardware roadmap slides.

---

## Implemented vs. Proposed Architecture

To keep live demonstrations strictly accurate, implemented simulation capabilities are separated from proposed physical-platform extensions:

- **Implemented & Tested (Live ROS 2 Humble + Gazebo Simulation):**
  - Differential-drive UGV (`turtlebot3_waffle`) in `worlds/disaster_world.world` (360° 2D LiDAR `/scan`, RGB camera `/camera/image_raw`, `/odom`, `/imu`).
  - Autonomous 2D SLAM (`slam_toolbox`), Nav2 path planning (`nav2_bringup`), autonomous exploration (`explore_lite` + unknown-gain `FRONTIER_FALLBACK`), and blocked-route replanning.
  - **ML Terrain/Scene Adaptation & IMU Self-Stability:** 12-feature `RandomForestClassifier` (`ml_navigator_node.py`) classifying `open_corridor`, `room_junction`, `narrow_debris`, `blocked_passage`, live `/imu` pitch/roll self-stability monitor (`STABLE` / `CAUTION` / `UNSTABLE_TILT`), Night Rescue speed cap, `/sparkx/battery_level` telemetry, and dynamic Nav2 `/speed_limit`.
  - **Hybrid Survivor & Landmark Perception:** `YOLOv8n` + OpenCV HSV + CLAHE low-light contrast enhancement (`NIGHT / CLAHE` toggle or automatic darkness trigger) + coherent `/scan` LiDAR beam localization into `/map`, hazard `severity` tags (`CRITICAL`/`INFO`), and multi-observation `candidate -> verified` tracking (`perception_node.py`, `semantic_memory.py`).
  - **Simulated Virtual Multi-Sensor & Fusion AI:** Physically-constrained virtual **Thermal LWIR** (`/sparkx/thermal/image_raw`, wall-occluded via `/scan`), **Acoustic Mic Array** (`/sparkx/acoustic_cues`, motor-noise aware), **Seismic Ground Probe** (`/sparkx/seismic_cues`, stationary-coupled only), supplementary **CO2** (`/sparkx/co2_ppm`, non-confirmatory), and `SensorFusionEngine` (`sensor_fusion_node.py` -> `/sparkx/fused_survivors` classifying `POSSIBLE_CANDIDATE` vs `VERIFIED_SURVIVOR`).
  - **Mission Autonomy & Semantic Memory:** Hint clue resolution, Pause/Resume state restoration, persistent `~/sparkx_outputs/semantic_memory.json` (with `load()` support) + `final_map.yaml/.pgm`, localhost-bound XSS-safe `web_dashboard.py` (`http://localhost:8080`) with non-overlapping map pills, 10 FPS overlays, thermal preview, IMU/Night/Battery HUD, timeline, and JSON export.
- **Proposed Future Extensions (Post-Competition Phase 2):**
  - Multi-robot namespaced coordination (`multirobot_map_merge`, aerial drone reconnaissance, autonomous task allocation) and custom Gazebo tracked/flipper URDF (`Flipper Joint Controller`).

---

## System Architecture (Implemented ROS 2 Stack)

```
Gazebo Disaster World (/scan, /camera/image_raw, /camera/camera_info, /odom, /imu)
   ├──> slam_toolbox (online_async) ──────────> /map + TF (map -> odom)
   ├──> nav2_bringup + explore_lite ──────────> /navigate_to_pose + /cmd_vel
   ├──> perception_node (YOLOv8n + OpenCV + CLAHE) ─> /sparkx/detections (map frame)
   ├──> virtual_sensors_node (Simulated) ─────> /sparkx/{thermal,acoustic_cues,seismic_cues,co2_ppm}
   ├──> sensor_fusion_node (SensorFusionEngine)> /sparkx/fused_survivors
   ├──> ml_navigator_node (RandomForest + IMU)> /sparkx/scene_decision + /speed_limit + /sparkx/stability
   ├──> mission_controller (State Machine + SemanticMemory + Safe Map Frontier Fallback)
   │       └── rescue_interface.py <──> Organizer / mock_organizer_node
   └──> web_dashboard (http://127.0.0.1:8080)
```

### Key Modules

| File | Purpose |
| :--- | :--- |
| `sparkx_rescue/perception_node.py` | Hybrid **YOLOv8n + OpenCV** detector with low-light CLAHE enhancement; projects detections into `map` frame using coherent `/scan` LiDAR beams + `tf2_ros`. |
| `sparkx_rescue/virtual_sensors_node.py` | Simulates wall-occluded virtual LWIR Thermal camera, motor-noise-aware Acoustic Mic, stationary Seismic Vibration probe, and supplementary CO2 readings. |
| `sparkx_rescue/sensor_fusion_engine.py` & `sensor_fusion_node.py` | Multi-modal weighted hypothesis fusion publishing `/sparkx/fused_survivors` (`POSSIBLE_CANDIDATE` vs `VERIFIED_SURVIVOR`). |
| `scripts/train_nav_model.py` & `sparkx_rescue/ml_navigator_node.py` | **Trained `RandomForestClassifier`** (120 trees, 12 LiDAR + Canny-edge/brightness features; 99.58% accuracy on 480-sample synthetic test split) + `/imu` tilt self-stability monitor & Night speed cap, adjusting `/speed_limit`. |
| `sparkx_rescue/semantic_memory.py` | Persistent memory for landmarks, deduplicated survivors (1.5m merge radius), explored waypoints, blocked routes, and pending clues; supports save & `load()` restore to `~/sparkx_outputs/semantic_memory.json`. |
| `sparkx_rescue/rescue_interface.py` & `mock_organizer_node.py` | Isolated, swappable ROS adapter for rescue confirmation and structured hint messages (`/organizer/rescue_request` & `/organizer/rescue_response`). |
| `sparkx_rescue/mission_controller.py` | Autonomous state machine (`INIT -> EXPLORE / FRONTIER_FALLBACK -> APPROACH_SURVIVOR -> CONFIRM_RESCUE -> NAVIGATE_CLUE -> SEARCH_CLUE_AREA -> RETURN_TO_BASE -> MISSION_COMPLETE`) with Pause/Resume state restoration and zero teleop. |
| `sparkx_rescue/web_dashboard.py` | Localhost (`127.0.0.1:8080`) monitoring UI with XSS escaping, non-overlapping map pills, camera overlays, virtual thermal & fusion panel, IMU/Night/Battery HUD, timeline, and JSON export. |
| `tests/test_core_logic.py` | Automated unit & compile tests covering `SemanticMemory`, `SensorFusionEngine` physical constraints, and module syntax (`python -m unittest discover`). |
| `worlds/disaster_world.world` | Offline 12m x 12m Gazebo test building with rooms, corridors, debris, rescue base pad, colored landmarks (`red_tank`, `blue_barrel`, `yellow_crate`), and 2 survivors. |

---

## Quick Start (Ubuntu 22.04 + ROS 2 Humble)

### 1. Prerequisites
```bash
sudo apt update && sudo apt install -y ros-humble-desktop ros-humble-gazebo-ros-pkgs \
  ros-humble-turtlebot3 ros-humble-turtlebot3-gazebo ros-humble-navigation2 \
  ros-humble-nav2-bringup ros-humble-slam-toolbox ros-humble-cv-bridge \
  python3-colcon-common-extensions python3-pip python3-opencv git

pip3 install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip3 install --no-cache-dir ultralytics scikit-learn joblib "numpy<2" "setuptools==69.5.1"
```

Clone `m-explore-ros2` alongside `sparkx_rescue` inside `~/ros2_ws/src`:
```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/robo-friends/m-explore-ros2.git
git clone https://github.com/harshit5afk/sparkx-u1-rescue.git sparkx_rescue
cd ~/ros2_ws
colcon build --symlink-install --packages-up-to explore_lite
```

### 2. Run Full Autonomous Mission (1 Command)
```bash
bash ~/ros2_ws/src/sparkx_rescue/scripts/start_rescue.sh
```
Open **`http://localhost:8080`** in a browser to monitor the live camera, detections, and semantic memory.

Saved outputs at mission completion:
- `~/sparkx_outputs/semantic_memory.json`
- `~/sparkx_outputs/final_map.yaml` and `~/sparkx_outputs/final_map.pgm`

---

## Swapping Organizer Interface (Finals)
- Disable mock organizer: `ros2 launch sparkx_rescue rescue_stack.launch.py mock_organizer:=false`
- Update only `sparkx_rescue/rescue_interface.py` to match the organizer's official ROS topic/service/message types.

## Known Limitations
- Pretrained COCO `yolov8n.pt` detects standard humanoid meshes (`person`); custom simulation objects rely on OpenCV HSV thresholds in `perception_node.py` (which may require tuning for unseen landmark colors or lighting).
- Synthetic ML training data models 2D LiDAR + edge clutter sectors and should be re-collected if robot sensor specifications change.
