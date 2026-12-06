"""
Do what the user asks, in words: a local language model plans, the robot carries it out.

Needs Isaac Sim playing the scene from isaac/setup_scene.py (viewport off: isaac/viewport.py
mode=off), moveit.launch.py running, and Ollama serving the model (agent.py). From WSL, point
AGENT_OLLAMA_URL at the Windows host, as scripts/agent.sh does.

    ros2 launch franka_isaac_moveit agent.launch.py command:="stack the red cubes"
"""
from franka_isaac_moveit.moveit_setup import EXECUTION, moveit_config
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Named pick_place: MoveItPy in the node looks up its settings under that name.
    robot = Node(
        package='franka_isaac_moveit', executable='agent_robot', name='pick_place',
        output='screen',
        parameters=[moveit_config().to_dict(), EXECUTION, {'use_sim_time': True}],
        arguments=[LaunchConfiguration('command')])
    return LaunchDescription([DeclareLaunchArgument('command', default_value='none'), robot])
