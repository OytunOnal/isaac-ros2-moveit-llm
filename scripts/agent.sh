#!/bin/bash
# Do what the user asks with the robot, in WSL, after isaac/setup_scene.py and
# scripts/start_moveit.sh. The model is Claude: credentials from `ant auth login` or
# ANTHROPIC_API_KEY, as the Anthropic SDK finds them.
#
#   scripts/agent.sh "stack the red cubes"
#   scripts/agent.sh --case n6
source /opt/ros/lyrical/setup.bash
source ~/isaac_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
if [ "$1" = "--case" ]; then          # a case of eval/agent_commands.yaml, judged on Isaac's truth
    ros2 launch franka_isaac_moveit agent.launch.py case:="$2"
else
    ros2 launch franka_isaac_moveit agent.launch.py command:="$*"
fi
