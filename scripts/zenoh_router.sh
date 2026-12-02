#!/bin/bash
# Start the Zenoh router that Isaac Sim (Windows) and ROS 2 (WSL) both connect to. Run it in WSL.
# It listens on IPv4 because WSL forwards Windows localhost only to IPv4 listeners; the default
# dual-stack listener is unreachable from Windows.
source /opt/ros/lyrical/setup.bash
export ZENOH_CONFIG_OVERRIDE='listen/endpoints=["tcp/0.0.0.0:7447"]'
exec ros2 run rmw_zenoh_cpp rmw_zenohd
