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
  - **Mission Autonomy & Semantic Memory:** Hint clue resolution, persistent `~/sparkx_outputs/semantic_memory.json` + `final_map.yaml/.pgm`, zero-teleop `web_dashboard.py` (`http://localhost:8080`) with non-overlapping map pills, 10 FPS overlays, IMU/Night/Battery HUD, Night Mode toggle, timeline, and JSON export.
- **Proposed Extensions (`RESQ-TERRA` Physical Hardware Roadmap — Not Active in Current Gazebo World):**
  - **RESQ-TERRA** hybrid tracked chassis with 2 primary tracks, 2 articulated front flippers, adjustable rear support, rotating sensor head, and modular sensor bay (`Flipper Joint Controller`, active climb obstacle evaluator).
  - **Additional Physical Sensors:** Thermal LWIR camera, microphone array (acoustic + optional DOA), surface-coupled seismic/vibration sensor (motor-off quiet windows), strictly supplementary CO2 sensor, and multi-modal physical `Sensor Fusion Engine` (noting thermal/IR cannot penetrate solid concrete or thick walls).

---

## System Architecture (Implemented ROS 2 Stack)

```
Gazebo Disaster World (/scan, /camera/image_raw, /camera/camera_info, /odom, /imu)
   ├──> slam_toolbox (online_async) ──────────> /map + TF (map -> odom)
   ├──> nav2_bringup + explore_lite ──────────> /navigate_to_pose + /cmd_vel
   ├──> perception_node (YOLOv8n + OpenCV + CLAHE) ─> /sparkx/detections (map frame)
   ├──> ml_navigator_node (RandomForest) ─────> /sparkx/scene_decision + /speed_limit
   ├──> mission_controller (State Machine + SemanticMemory + Safe Map Frontier Fallback)
   │       └── rescue_interface.py <──> Organizer / mock_organizer_node
   └──> web_dashboard (http://localhost:8080)
```

### Key Modules

| File | Purpose |
| :--- | :--- |
| `sparkx_rescue/perception_node.py` | Hybrid **YOLOv8n + OpenCV** detector with low-light CLAHE enhancement; projects detections into `map` frame using coherent `/scan` LiDAR beams + `tf2_ros`. |
| `scripts/train_nav_model.py` & `sparkx_rescue/ml_navigator_node.py` | **Trained `RandomForestClassifier`** (120 trees, 12 LiDAR + Canny-edge/brightness features; 99.58% accuracy on 480-sample synthetic test split) classifying `open_corridor`, `narrow_debris`, `blocked_passage`, and `room_junction`, adjusting `/speed_limit`. |
| `sparkx_rescue/semantic_memory.py` | Persistent memory for landmarks, deduplicated survivors (1.5m merge radius), explored waypoints, blocked routes, and pending clues; exports `~/sparkx_outputs/semantic_memory.json` alongside `final_map.pgm/.yaml`. |
| `sparkx_rescue/rescue_interface.py` & `mock_organizer_node.py` | Isolated, swappable ROS adapter for rescue confirmation and structured hint messages (`/organizer/rescue_request` & `/organizer/rescue_response`). |
| `sparkx_rescue/mission_controller.py` | Autonomous state machine (`INIT -> EXPLORE / FRONTIER_FALLBACK -> APPROACH_SURVIVOR -> CONFIRM_RESCUE -> NAVIGATE_CLUE -> SEARCH_CLUE_AREA -> RETURN_TO_BASE -> MISSION_COMPLETE`) with no manual intervention. |
| `sparkx_rescue/web_dashboard.py` | Live monitoring UI at `http://localhost:8080` showing mission state, ML scene decisions, live camera with bounding boxes, survivors, landmarks, hints, and JSON export. |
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
