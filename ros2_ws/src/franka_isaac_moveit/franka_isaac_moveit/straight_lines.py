"""
Straight hand lines from move_group's Cartesian path service, checked against this node's scene.

The service runs inverse kinematics every LINE_STEP_M along the line, each step started from the
last, and refuses a line on which a joint jumps more than LINE_JUMP_RAD between two steps.
"""
from franka_isaac_moveit.futures import wait
from franka_isaac_moveit.panda import ARM_GROUP, BASE, FINGERS, HAND
from moveit.core.collision_detection import CollisionRequest, CollisionResult
from moveit.core.robot_state import robotStateToRobotStateMsg
from moveit.core.robot_trajectory import RobotTrajectory
from moveit_msgs.srv import GetCartesianPath

# Straight lines: a waypoint every 5 mm; a joint moving more than 0.1 rad between two of them means
# the IK solution jumped, and the line is refused.
LINE_STEP_M = 0.005
LINE_JUMP_RAD = 0.1     # rad: an IK jump between two waypoints, see above
# Velocity and acceleration scaling of straight lines: full speed. Swept from 0.1 to 1.0 with three
# tasks each, every task was placed within 0.2 mm, and the hand strayed sideways from the vertical
# at most 0.4 mm at 0.1 and 2.3 mm at 1.0 (the open fingers clear a cube by 15 mm a side). Beyond
# 0.7 a task gets no faster: the per-move overhead dominates.
LINE_SPEED = 1.0


class StraightLines:
    """Plans the hand's straight lines for an Arm, sharing its node, MoveItPy and scene monitor."""

    def __init__(self, node, moveit, scene):
        self.node = node
        self.moveit = moveit
        self.scene = scene
        self.cartesian = node.create_client(GetCartesianPath, '/compute_cartesian_path')

    def plan(self, start, goal, avoid_collisions=False):
        """
        Return a timed straight-line trajectory from `start` to `goal`, or None.

        With `avoid_collisions`, None if any point of it touches what is in MoveIt's scene. That
        is checked here, not by the service: the cubes and the bin's walls are in this node's
        scene (MoveItPy's), and move_group's own scene, which the service checks, has none of
        them.
        """
        request = GetCartesianPath.Request(
            group_name=ARM_GROUP, link_name=HAND, waypoints=[goal.pose], max_step=LINE_STEP_M,
            revolute_jump_threshold=LINE_JUMP_RAD, avoid_collisions=False,
            max_velocity_scaling_factor=LINE_SPEED, max_acceleration_scaling_factor=LINE_SPEED)
        request.header.frame_id = BASE
        request.start_state = robotStateToRobotStateMsg(start)
        if not self.cartesian.wait_for_service(timeout_sec=10.0):
            raise RuntimeError('move_group has no /compute_cartesian_path: is MoveIt running?')
        answer = wait(self.node, self.cartesian.call_async(request))
        if answer.fraction < 0.999:
            return None
        line = RobotTrajectory(self.moveit.get_robot_model())
        line.set_robot_trajectory_msg(start, answer.solution)
        line.joint_model_group_name = ARM_GROUP   # without it MoveIt finds no controller to run it
        # The service returns waypoints without times, which the controller aborts; time them here.
        line.apply_totg_time_parameterization(LINE_SPEED, LINE_SPEED)
        with self.scene.read_only() as scene:
            if avoid_collisions:        # every waypoint: is_path_valid takes no trajectory here
                if any(scene.is_state_colliding(state, ARM_GROUP, False)
                       for state, _duration in line):
                    return None
            # Else the fingers may touch cubes (they go down beside them), but nothing else of the
            # robot may touch the table or a cube: the hand's body, 20 cm long along the fingers,
            # reaches below the top of a tower two cubes high beside it.
            elif body_touches(scene, line):
                return None
        return line


def body_touches(scene, line):
    """
    Return whether a part of the robot other than the fingers touches the table or a cube.

    The fingers, and a cube they hold, may: going down beside cubes is what they are for. MoveIt's
    Python binding gives no contact pairs (collision_detection::Contact is not registered), so
    those are allowed in the collision matrix for the check, and taken back after it.
    """
    message = scene.planning_scene_message
    world = [o.id for o in message.world.collision_objects]
    allowed = FINGERS + [a.object.id for a in message.robot_state.attached_collision_objects]
    acm = scene.allowed_collision_matrix
    for part in allowed:
        for name in world:
            acm.set_entry(part, name, True)
    try:
        for state, _duration in line:
            state.update()
            result = CollisionResult()
            scene.check_collision(CollisionRequest(), result, state, acm)    # returns None
            if result.collision:
                return True
        return False
    finally:
        for part in allowed:
            for name in world:
                acm.set_entry(part, name, False)
