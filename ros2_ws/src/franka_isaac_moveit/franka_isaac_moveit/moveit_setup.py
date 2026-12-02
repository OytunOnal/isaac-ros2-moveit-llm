"""MoveIt settings for the Franka in Isaac Sim, shared by the launch files."""
import os

from ament_index_python.packages import get_package_share_directory
from moveit_configs_utils import MoveItConfigsBuilder


# MoveIt stops a trajectory that runs longer than expected, timed on the wall clock. Isaac runs
# at 0.3-0.8x real time, so every move looked late and was cut short. The arm controller checks
# arrival itself (goal tolerance and goal_time in ros2_controllers.yaml): MoveIt's watchdog is off.
EXECUTION = {'trajectory_execution.execution_duration_monitoring': False}


def moveit_config():
    """Robot model and planners from moveit_resources_panda; the hardware is always Isaac Sim."""
    config_dir = os.path.join(get_package_share_directory('franka_isaac_moveit'), 'config')
    return (
        MoveItConfigsBuilder('moveit_resources_panda')
        .robot_description(file_path=os.path.join(config_dir, 'panda_isaac.urdf.xacro'))
        .robot_description_semantic(file_path='config/panda.srdf')
        .planning_scene_monitor(publish_robot_description=True,
                                publish_robot_description_semantic=True)
        .trajectory_execution(file_path='config/gripper_moveit_controllers.yaml')
        .planning_pipelines(pipelines=['ompl', 'pilz_industrial_motion_planner'])
        .moveit_cpp(file_path=os.path.join(config_dir, 'moveit_py.yaml'))
        .to_moveit_configs()
    )
