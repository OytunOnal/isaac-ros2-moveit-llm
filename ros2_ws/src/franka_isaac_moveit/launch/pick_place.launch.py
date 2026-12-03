"""
Pick cubes up and put them down elsewhere, judged against Isaac's ground truth.

Needs Isaac Sim playing the scene from isaac/setup_scene.py and moveit.launch.py running.

    ros2 launch franka_isaac_moveit pick_place.launch.py tasks:=eval/pick_place.yaml
    ros2 launch franka_isaac_moveit pick_place.launch.py cube:=red_cube x:=0.35 y:=-0.05
    ros2 launch franka_isaac_moveit pick_place.launch.py cube:=red_cube onto:=blue_cube
    ros2 launch franka_isaac_moveit pick_place.launch.py ... source:=truth   (cubes from Isaac)
"""
from franka_isaac_moveit.moveit_setup import EXECUTION, moveit_config
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# 'none' for unset: launch drops empty strings from the command line, shifting the arguments.
ARGUMENTS = {'tasks': 'none', 'cube': 'red_cube', 'x': '0.35', 'y': '-0.05', 'onto': 'none',
             'until': 'none', 'out': 'results', 'source': 'camera'}


def generate_launch_description():
    value = LaunchConfiguration
    task = Node(
        package='franka_isaac_moveit', executable='pick_place', name='pick_place',
        output='screen',
        parameters=[moveit_config().to_dict(), EXECUTION, {'use_sim_time': True}],
        arguments=['--tasks', value('tasks'), '--cube', value('cube'),
                   '--to', value('x'), value('y'), '--onto', value('onto'),
                   '--until', value('until'), '--out', value('out'),
                   '--source', value('source')])
    declared = [DeclareLaunchArgument(name, default_value=v) for name, v in ARGUMENTS.items()]
    return LaunchDescription(declared + [task])
