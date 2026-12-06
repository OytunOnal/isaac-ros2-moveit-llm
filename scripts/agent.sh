#!/bin/bash
# Do what the user asks with the robot, in WSL, after isaac/setup_scene.py and
# scripts/start_moveit.sh. The model is Claude: credentials from `ant auth login` or
# ANTHROPIC_API_KEY, as the Anthropic SDK finds them.
#
#   scripts/agent.sh "stack the red cubes"
source /opt/ros/lyrical/setup.bash
source ~/isaac_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
ros2 launch franka_isaac_moveit agent.launch.py command:="$*"
