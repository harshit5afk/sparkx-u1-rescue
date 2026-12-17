#!/usr/bin/env bash
set -e

source /opt/ros/humble/setup.bash
export TURTLEBOT3_MODEL=waffle
export GAZEBO_MODEL_DATABASE_URI=""

echo "[1/5] Cleaning old Gazebo and SparkX processes..."
killall -9 gzserver gzclient 2>/dev/null || true
pkill -f "web_dashboard|mission_controller|perception_node|ml_navigator_node|virtual_sensors_node|sensor_fusion_node|mock_organizer_node|explore_node" 2>/dev/null || true
sleep 1

echo "[2/5] Preparing tuned Nav2 params for WSL2..."
cp /opt/ros/humble/share/nav2_bringup/params/nav2_params.yaml /tmp/sparkx_nav2_params.yaml
sed -i 's/transform_tolerance: 0\.[0-9]*/transform_tolerance: 3.0/g' /tmp/sparkx_nav2_params.yaml
sed -i 's/inflation_radius: 0\.[0-9]*/inflation_radius: 0.38/g' /tmp/sparkx_nav2_params.yaml
sed -i 's/max_vel_x: 0\.26/max_vel_x: 0.44/g' /tmp/sparkx_nav2_params.yaml
sed -i 's/max_speed_xy: 0\.26/max_speed_xy: 0.44/g' /tmp/sparkx_nav2_params.yaml
sed -i 's/max_vel_theta: 1\.0/max_vel_theta: 1.8/g' /tmp/sparkx_nav2_params.yaml
sed -i 's/yaw_goal_tolerance: 0\.25/yaw_goal_tolerance: 0.55/g' /tmp/sparkx_nav2_params.yaml
sed -i 's/xy_goal_tolerance: 0\.25/xy_goal_tolerance: 0.30/g' /tmp/sparkx_nav2_params.yaml

echo "[3/5] Building sparkx_rescue..."
cd ~/ros2_ws
colcon build --symlink-install --packages-select sparkx_rescue
source ~/ros2_ws/install/setup.bash

cleanup() {
  echo ""
  echo "Stopping Gazebo and Rescue Stack..."
  kill ${SIM_PID:-} 2>/dev/null || true
  killall -9 gzserver gzclient 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[4/5] Launching Gazebo disaster_world (logs in /tmp/sparkx_sim.log)..."
ros2 launch sparkx_rescue disaster_sim.launch.py > /tmp/sparkx_sim.log 2>&1 &
SIM_PID=$!

echo "Waiting 15s for Gazebo + TurtleBot3 Waffle to spawn..."
sleep 15

echo "[5/5] Launching full autonomous rescue stack..."
ros2 launch sparkx_rescue rescue_stack.launch.py \
  nav2_params_file:=/tmp/sparkx_nav2_params.yaml
