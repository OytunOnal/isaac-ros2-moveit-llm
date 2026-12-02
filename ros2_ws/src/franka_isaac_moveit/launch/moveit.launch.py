"""
MoveIt 2 for the Franka in Isaac Sim.

The robot model and planning settings come from moveit_resources_panda_moveit_config. What differs
from its demo.launch.py:
  - the hardware is always Isaac Sim (topic_based_ros2_control on /isaac_joint_commands and
    /isaac_joint_states);
  - every node runs on Isaac's /clock: Isaac runs slower than real time on this laptop (0.3-0.8x),
    and on the wall clock a trajectory ends while the arm in Isaac is still on its way;
  - the arm controller waits until the arm has really arrived (config/ros2_controllers.yaml), so
    MoveIt's execution monitor gets more time for that.

    ros2 launch franka_isaac_moveit moveit.launch.py [rviz:=false]
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter
from launch_ros.substitutions import FindPackageShare
from moveit_configs_utils import MoveItConfigsBuilder

ARM_SETTLE_S = 5.0   # the arm controller's goal_time: MoveIt must wait at least this long


def moveit_config():
    return (
        MoveItConfigsBuilder('moveit_resources_panda')
        .robot_description(file_path='config/panda.urdf.xacro',
                           mappings={'ros2_control_hardware_type': 'isaac'})
        .robot_description_semantic(file_path='config/panda.srdf')
        .planning_scene_monitor(publish_robot_description=True,
                                publish_robot_description_semantic=True)
        .trajectory_execution(file_path='config/gripper_moveit_controllers.yaml')
        .planning_pipelines(pipelines=['ompl', 'pilz_industrial_motion_planner'])
        .to_moveit_configs()
    )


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
        parameters=[config.to_dict(),
                    {'trajectory_execution.allowed_goal_duration_margin': ARM_SETTLE_S + 1.0}])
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
    ])
