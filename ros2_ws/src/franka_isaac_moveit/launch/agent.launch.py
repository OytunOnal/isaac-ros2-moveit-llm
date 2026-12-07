"""
Do what the user asks, in words: a local language model plans, the robot carries it out.

Needs Isaac Sim playing the scene from isaac/setup_scene.py, moveit.launch.py running, and
credentials for the Anthropic API in the environment (agent.py): an `ant auth login` sign-in or
ANTHROPIC_API_KEY.

    ros2 launch franka_isaac_moveit agent.launch.py command:="stack the red cubes"
    ros2 launch franka_isaac_moveit agent.launch.py case:=n6
        (a case of eval/agent_commands.yaml, judged on Isaac's truth)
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
        arguments=[LaunchConfiguration('command'), '--case', LaunchConfiguration('case')])
    declared = [DeclareLaunchArgument(name, default_value='none') for name in ('command', 'case')]
    return LaunchDescription(declared + [robot])
