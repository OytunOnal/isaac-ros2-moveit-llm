"""
MoveIt 2 for the Franka in Isaac Sim.

The robot model and planning settings come from moveit_resources_panda_moveit_config. What differs
from its demo.launch.py:
  - the hardware is always Isaac Sim (topic_based_ros2_control on /isaac_joint_commands and
    /isaac_joint_states);
  - every node runs on Isaac's /clock: Isaac runs slower than real time on this laptop (0.3-0.8x),
    and on the wall clock a trajectory ends while the arm in Isaac is still on its way;
  - the arm controller waits until the arm has really arrived (config/ros2_controllers.yaml), and
    MoveIt's wall-clock execution watchdog is off (see moveit_setup.EXECUTION);
  - cube_finder publishes where the overhead camera sees the cubes, on /cube_poses.

    ros2 launch franka_isaac_moveit moveit.launch.py [rviz:=false]
"""
from franka_isaac_moveit.moveit_setup import EXECUTION, moveit_config
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter
from launch_ros.substitutions import FindPackageShare


def controller_nodes(controllers_yaml):
    control = Node(package='controller_manager', executable='ros2_control_node',
                   parameters=[controllers_yaml], output='screen',
                   remappings=[('/controller_manager/robot_description', '/robot_description')])
    spawners = [
        Node(package='controller_manager', executable='spawner',
             arguments=[name, '-c', '/controller_manager', '--param-file', controllers_yaml])
        for name in ('joint_state_broadcaster', 'panda_arm_controller', 'panda_hand_controller')
    ]
    return [control, *spawners]


def generate_launch_description():
    config = moveit_config()
    controllers_yaml = PathJoinSubstitution(
        [FindPackageShare('franka_isaac_moveit'), 'config', 'ros2_controllers.yaml'])
    rviz_config = PathJoinSubstitution(
        [FindPackageShare('moveit_resources_panda_moveit_config'), 'launch', 'moveit.rviz'])
    move_group = Node(
        package='moveit_ros_move_group', executable='move_group', output='screen',
        parameters=[config.to_dict(), EXECUTION])
    rviz = Node(
        package='rviz2', executable='rviz2', output='log', arguments=['-d', rviz_config],
        condition=IfCondition(LaunchConfiguration('rviz')),
        parameters=[config.robot_description, config.robot_description_semantic,
                    config.planning_pipelines, config.robot_description_kinematics,
                    config.joint_limits])
    return LaunchDescription([
        DeclareLaunchArgument('rviz', default_value='true'),
        SetParameter(name='use_sim_time', value=True),
        Node(package='tf2_ros', executable='static_transform_publisher', output='log',
             arguments=['--frame-id', 'world', '--child-frame-id', 'panda_link0']),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='both',
             parameters=[config.robot_description]),
        move_group,
        rviz,
        *controller_nodes(controllers_yaml),
        Node(package='franka_isaac_moveit', executable='cube_finder', output='log'),
    ])
