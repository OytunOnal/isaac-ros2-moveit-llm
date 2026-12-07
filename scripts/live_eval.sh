#!/bin/bash
# Run the language model's commands with the robot in Isaac Sim, each from its own fresh scene,
# judged on Isaac's truth; the verdicts go to results/agent_live.jsonl.
#
# From Git Bash on Windows, with Isaac Sim playing the Franka scene (python_server enabled, see
# the README) and the Zenoh router up in WSL:
#
#   scripts/live_eval.sh n2 n6 t3        (labels of eval/agent_commands.yaml)
#
# For each case: isaac/setup_scene.py builds the case's world, the cube tracker forgets the last
# scene's cubes (MoveIt is started only if it is not running: restarting it each time closed and
# reopened rviz), and agent.launch.py runs the command, leaves the arm at ready, and judges it.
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
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
if pgrep -f move_group >/dev/null; then
    timeout -k 2 20 ros2 topic pub --times 3 --rate 2 /reset_tracker std_msgs/msg/Empty '{}' >/dev/null 2>&1
    echo "tracker reset; MoveIt kept running"
else
    RVIZ=\${RVIZ:-true} bash scripts/start_moveit.sh | tail -1
fi
sleep 3
bash scripts/agent.sh --case $case 2>&1 | grep -E '^\[agent_robot-[0-9]+\] ($case:|answer:|not back)'
WSL
done
