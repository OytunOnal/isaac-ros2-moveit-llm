"""
MoveIt 2 for the Franka in Isaac Sim, on Isaac's clock.

Wraps the Panda MoveIt demo with the Isaac hardware interface (topic_based_ros2_control on
/isaac_joint_commands and /isaac_joint_states) and makes every node use simulation time from /clock.
Isaac Sim runs slower than real time on this laptop (0.3-0.8x); on the wall clock the trajectory
controller declares a move finished while the arm in Isaac is still up to 0.16 rad behind.

    ros2 launch launch/moveit_isaac.launch.py
"""
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import SetParameter
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    demo = PathJoinSubstitution(
        [FindPackageShare('moveit_resources_panda_moveit_config'), 'launch', 'demo.launch.py'])
    return LaunchDescription([
        SetParameter(name='use_sim_time', value=True),
        IncludeLaunchDescription(demo, launch_arguments={'ros2_control_hardware_type': 'isaac'}.items()),
    ])
