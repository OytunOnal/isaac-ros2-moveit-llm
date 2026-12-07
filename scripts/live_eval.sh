#!/bin/bash
# Run the language model's commands with the robot in Isaac Sim, each from its own fresh scene,
# judged on Isaac's truth; the verdicts go to results/agent_live.jsonl.
#
# From Git Bash on Windows, with Isaac Sim playing the Franka scene (python_server enabled, see
# the README) and the Zenoh router up in WSL:
#
#   scripts/live_eval.sh n2 n6 t3        (labels of eval/agent_commands.yaml)
#
# For each case: isaac/setup_scene.py builds the case's world, MoveIt restarts in WSL, and
# agent.launch.py runs the command, leaves the arm at ready, and judges it. MoveIt has to
# restart: setup_scene.py stops and plays the simulation, the sim clock goes back to zero, and a
# MoveIt kept running published no joint states after it. rviz runs on its own
# (rviz.launch.py), started once, so it stays open across the cases.
SEND=${ISAAC_SEND:-/c/isaacsim/skills/isaac-sim-remote/scripts/isaacsim_send.py}
DISTRO=${WSL_DISTRO:-Ubuntu-26.04}
REPO=$(cd "$(dirname "$0")/.." && pwd)
SCENE=$(cygpath -m "$REPO/isaac/setup_scene.py")
for case in "$@"; do
    world=$(grep -E "label: $case," "$REPO/eval/agent_commands.yaml" | sed -E 's/.*world: ([a-z]+).*/\1/')
    [ -z "$world" ] && { echo "$case: no such case"; continue; }
    echo "== $case ($world)"
    python "$SEND" --file "$SCENE" --arg layout="$world" | tail -1 | cut -c1-80
    # Sent on stdin: as an argument, Git Bash rewrote the WSL paths in it.
    wsl.exe -d "$DISTRO" -- bash -s <<WSL | tr -d '\0'
R=\$(readlink -f ~/isaac_ws/src/franka_isaac_moveit)/../../..
cd "\$R"
source /opt/ros/lyrical/setup.bash
source ~/isaac_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp QT_QPA_PLATFORM=xcb
if ! pgrep -f "rviz.launch.py" >/dev/null; then
    pkill -9 -f rviz2
    setsid nohup ros2 launch franka_isaac_moveit rviz.launch.py > ~/isaac_test/rviz.log 2>&1 < /dev/null &
fi
RVIZ=false bash scripts/start_moveit.sh | tail -1
sleep 5
bash scripts/agent.sh --case $case 2>&1 | grep -E '^\[agent_robot-[0-9]+\] ($case:|answer:|not back)'
WSL
done
