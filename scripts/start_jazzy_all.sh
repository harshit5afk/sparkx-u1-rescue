#!/usr/bin/env bash
source /opt/ros/jazzy/setup.bash

WS_DIR="$HOME/SparkXRelease/sparkx_ws"
if [ ! -d "$WS_DIR" ] && [ -d "/root/SparkXRelease/sparkx_ws" ]; then
  WS_DIR="/root/SparkXRelease/sparkx_ws"
fi

TEAM_SRC="/mnt/c/STAR WARS/sparkx_rescue/official_submission/sparkx_team"
TEAM_DST="$WS_DIR/src/sparkx_team"
NEED_BUILD=0
if [ -d "$TEAM_SRC" ] && [ -d "$TEAM_DST" ]; then
  mkdir -p "$TEAM_DST/models"
  for rel in "sparkx_team/perception.py" "sparkx_team/memory.py" "sparkx_team/mission.py" "config/team.yaml" "models/person_mlp.json"; do
    if [ -f "$TEAM_SRC/$rel" ]; then
      if [ ! -f "$TEAM_DST/$rel" ] || ! cmp -s "$TEAM_SRC/$rel" "$TEAM_DST/$rel"; then
        tr -d '\r' < "$TEAM_SRC/$rel" > "$TEAM_DST/$rel"
        NEED_BUILD=1
      fi
    fi
  done
  if [ "$NEED_BUILD" -eq 1 ]; then
    echo "Updated sparkx_team files detected -> building sparkx_team..."
    cd "$WS_DIR" && colcon build --packages-select sparkx_team
  fi
fi

source "$WS_DIR/install/setup.bash"

pkill -f "python3.*jazzy_team_monitor.py" 2>/dev/null || true
sleep 0.3

python3 "/mnt/c/STAR WARS/sparkx_rescue/scripts/jazzy_team_monitor.py" >/tmp/jazzy_monitor.log 2>&1 &
MONITOR_PID=$!

cleanup() {
  kill "$MONITOR_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "=================================================="
echo "Dark Monitor : http://127.0.0.1:8090"
echo "Referee UI   : http://127.0.0.1:8080"
echo "Monitor Log  : /tmp/jazzy_monitor.log"
echo "=================================================="

cd "$WS_DIR" || exit 1
ros2 launch sparkx_bringup practice.launch.py world:=practice_small_day gui:=false rviz:=true textures:=lite
