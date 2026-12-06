#!/bin/bash
# Do what the user asks with the robot, in WSL, after isaac/setup_scene.py and
# scripts/start_moveit.sh. Ollama runs on Windows: from WSL it is reached at the Windows host.
#
#   scripts/agent.sh "stack the red cubes"
source /opt/ros/lyrical/setup.bash
source ~/isaac_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
export AGENT_OLLAMA_URL=${AGENT_OLLAMA_URL:-http://$(ip route | awk '/default/{print $3}'):11434}
ros2 launch franka_isaac_moveit agent.launch.py command:="$*"
