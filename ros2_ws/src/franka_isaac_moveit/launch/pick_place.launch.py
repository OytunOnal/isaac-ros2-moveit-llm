"""
Pick one cube up and put it down elsewhere, judged against Isaac's ground truth.

Needs Isaac Sim playing the scene from isaac/setup_scene.py and moveit.launch.py running.

    ros2 launch franka_isaac_moveit pick_place.launch.py cube:=red_cube x:=0.35 y:=-0.05
"""
from franka_isaac_moveit.moveit_setup import EXECUTION, moveit_config
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = {'cube': 'red_cube', 'x': '0.35', 'y': '-0.05', 'out': 'results'}
    task = Node(
        package='franka_isaac_moveit', executable='pick_place', name='pick_place',
        output='screen',
        parameters=[moveit_config().to_dict(), EXECUTION, {'use_sim_time': True}],
        arguments=['--cube', LaunchConfiguration('cube'),
                   '--to', LaunchConfiguration('x'), LaunchConfiguration('y'),
                   '--out', LaunchConfiguration('out')])
    declared = [DeclareLaunchArgument(name, default_value=value) for name, value in args.items()]
    return LaunchDescription(declared + [task])
