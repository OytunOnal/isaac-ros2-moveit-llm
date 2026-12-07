"""
Talk to the robot from the chat panel in Isaac Sim (isaac/chat_panel.py).

agent_chat.py stays up until stopped, and keeps the conversation.

Needs Isaac Sim playing the scene, moveit.launch.py running, and credentials for the Anthropic
API (agent.py).

    ros2 launch franka_isaac_moveit chat.launch.py
"""
from franka_isaac_moveit.moveit_setup import EXECUTION, moveit_config
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    # Named pick_place: MoveItPy in the node looks up its settings under that name.
    return LaunchDescription([Node(
        package='franka_isaac_moveit', executable='agent_chat', name='pick_place',
        output='screen',
        parameters=[moveit_config().to_dict(), EXECUTION, {'use_sim_time': True}])])
