"""
rviz on its own, for a MoveIt already running without it (RVIZ=false scripts/start_moveit.sh).

    ros2 launch franka_isaac_moveit rviz.launch.py
"""
from franka_isaac_moveit.moveit_setup import moveit_config, rviz_node
from launch import LaunchDescription
from launch_ros.actions import SetParameter


def generate_launch_description():
    return LaunchDescription([SetParameter(name='use_sim_time', value=True),
                              rviz_node(moveit_config())])
