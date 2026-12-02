"""
The Franka as pick_place uses it.

Move the hand, open and close the fingers, and keep MoveIt's planning scene in step with the table
and the cubes. The hand always points straight down. Positions are for panda_hand, in panda_link0.
Free moves use OMPL; moves marked linear are the short vertical ones to a cube and away from it.

The arm has seven joints, so one hand pose has many arm postures. A free move aims at the posture
inverse kinematics finds nearest to "ready" (the arm upright, the elbow up), not wherever OMPL ends
up. A linear move aims at the posture nearest to where the arm is, and goes there in joint space
(Pilz PTP): over 0.1 m the hand strays from the straight line by millimetres. A true straight line
(Pilz LIN) solves inverse kinematics along the way, and from several postures the solutions jumped
so that a joint had to accelerate past its limit (4.6 rad/s^2 against 3.75); those moves could not
be planned at all.
"""
import math

from control_msgs.action import ParallelGripperCommand
from geometry_msgs.msg import Pose, PoseStamped
from moveit.core.robot_state import RobotState
from moveit.planning import MoveItPy, PlanRequestParameters
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive

BASE, HAND = 'panda_link0', 'panda_hand'
FINGERS = ['panda_leftfinger', 'panda_rightfinger']
FINGER_JOINT = 'panda_finger_joint1'
FINGER_OPEN = 0.04      # m per finger: the gripper opens to 0.08
GRIP_EFFORT = 20.0      # N; ample for a 0.1 kg cube at friction 1.0, below Franka's 70 N
# How far inside the object's faces the fingers aim. At the finger drives' 400 N/m that is 4 N a
# finger, 8 N of hold at friction 1 for a 1 N cube. Aiming fully closed instead, both drives sat
# at their 7.2 N limit and nothing kept the pair centred: it slid 5 mm sideways with the cube.
# Short of the limit, a sideways shift raises one finger's force, lowers the other's, and is
# pushed back.
GRIP_DEPTH = 0.01       # m
# A held cube is planned as this much smaller on every side. Picked off another cube, it rests on
# it, and MoveIt saw the two touching and refused every move from there ("green_cube - red_cube").
HELD_SHRINK = 0.002     # m
# The table as a box for planning. Its top is 0.015 m above panda_link0, where the cubes rest in
# Isaac (measured). It starts 0.15 m in front of the base, so MoveIt does not see the base in it.
TABLE_TOP = 0.015
TABLE_SIZE = (0.9, 1.4, 0.04)
TABLE_CENTER = (0.6, 0.0, TABLE_TOP - TABLE_SIZE[2] / 2)
ARM_GROUP = 'panda_arm'
READY = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]   # the SRDF's "ready" posture, rad
IK_TIMEOUT_S = 0.5


class Arm:

    def __init__(self, node: Node, moveit: MoveItPy):
        self.node = node
        self.moveit = moveit
        self.arm = moveit.get_planning_component(ARM_GROUP)
        self.scene = moveit.get_planning_scene_monitor()
        self.linear = PlanRequestParameters(moveit, 'linear')
        self.gripper = ActionClient(
            node, ParallelGripperCommand, '/panda_hand_controller/gripper_cmd')

    # ------------------------------------------------------------- motion
    def move_hand(self, x, y, z, yaw=0.0, linear=False):
        """
        Move the hand, pointing down and turned by `yaw`, to (x, y, z); raise if it cannot.

        Return what happened, for the task's step record (see execute).
        """
        goal = hand_down(x, y, z, yaw)
        posture = self.posture_for(goal, near_current=linear)
        self.arm.set_start_state_to_current_state()
        self.arm.set_goal_state(robot_state=posture)
        plan = self.arm.plan(single_plan_parameters=self.linear) if linear else self.arm.plan()
        if not plan:
            kind = 'vertical path' if linear else 'path'
            raise RuntimeError(f'no {kind} to ({x:.3f}, {y:.3f}, {z:.3f})')
        goal_joints = list(posture.get_joint_group_positions(ARM_GROUP))
        return self.execute(plan.trajectory, goal_joints, goal.pose)

    def move_ready(self):
        self.arm.set_start_state_to_current_state()
        self.arm.set_goal_state(configuration_name='ready')
        plan = self.arm.plan()
        if not plan:
            raise RuntimeError('no path to ready')
        return self.execute(plan.trajectory, READY)

    def posture_for(self, goal, near_current=False):
        """Return the arm posture nearest to READY (or to the current one) that reaches `goal`."""
        state = RobotState(self.moveit.get_robot_model())
        if near_current:
            with self.scene.read_only() as scene:
                seed = scene.current_state.get_joint_group_positions(ARM_GROUP)
        else:
            seed = READY
        state.set_joint_group_positions(ARM_GROUP, seed)
        state.update()
        if not state.set_from_ik(ARM_GROUP, goal.pose, HAND, IK_TIMEOUT_S):
            p = goal.pose.position
            raise RuntimeError(f'no arm posture reaches ({p.x:.3f}, {p.y:.3f}, {p.z:.3f})')
        state.update()
        return state

    def execute(self, trajectory, goal_joints, hand_goal=None):
        """
        Run a trajectory; raise unless the controller reports the arm there. Return what happened.

        The controller reports success once every joint is within 2 mrad of its goal. Either way,
        the step record gets the joint furthest off and, for a hand goal, how far the hand is from
        it, worked out from the measured joint angles (ROS and Isaac agree on that to 0.02 mm, see
        check_kinematics).
        """
        status = self.moveit.execute(trajectory, controllers=[])
        facts = {'controller': str(status.status), **self.joint_error(goal_joints)}
        if hand_goal is not None:
            distance, angle = self.hand_error(hand_goal)
            facts.update(hand_off_mm=round(distance * 1000, 2),
                         hand_off_deg=round(math.degrees(angle), 2))
        if not status:
            raise RuntimeError(', '.join(f'{k} {v}' for k, v in facts.items()))
        return facts

    def joint_error(self, goal_joints):
        """Return the joint furthest from `goal_joints` and by how much (mrad)."""
        with self.scene.read_only() as scene:
            now = scene.current_state.get_joint_group_positions(ARM_GROUP)
        errors = [abs(a - b) for a, b in zip(now, goal_joints)]
        worst = max(range(len(errors)), key=errors.__getitem__)
        return {'worst_joint': worst + 1, 'joint_off_mrad': round(errors[worst] * 1000, 1)}

    def hand_pose(self):
        """Return where the hand is, from the measured joint angles, in panda_link0."""
        with self.scene.read_only() as scene:      # kept current from /joint_states by the monitor
            return scene.current_state.get_pose(HAND)

    def hand_error(self, goal):
        """Return the hand's distance (m) and angle (rad) from `goal`."""
        hand = self.hand_pose()
        p, q = hand.position, hand.orientation
        g, r = goal.position, goal.orientation
        dot = abs(q.x * r.x + q.y * r.y + q.z * r.z + q.w * r.w)
        return math.dist((p.x, p.y, p.z), (g.x, g.y, g.z)), 2 * math.acos(min(1.0, dot))

    def open_fingers(self):
        return self.set_fingers(FINGER_OPEN)

    def close_fingers(self, width):
        """Squeeze an object `width` wide; the fingers stop at its faces (see GRIP_DEPTH)."""
        return self.set_fingers(max(0.0, width / 2 - GRIP_DEPTH))

    def set_fingers(self, position):
        goal = ParallelGripperCommand.Goal()
        goal.command.name = [FINGER_JOINT]
        goal.command.position = [position]
        goal.command.effort = [GRIP_EFFORT]
        if not self.gripper.wait_for_server(timeout_sec=10.0):
            raise RuntimeError('panda_hand_controller is not running')
        sent = wait(self.node, self.gripper.send_goal_async(goal))
        if not sent.accepted:
            raise RuntimeError(f'the gripper rejected the goal {position}')
        result = wait(self.node, sent.get_result_async()).result
        return {'fingers_mm': round(result.state.position[0] * 1000, 1),
                'stalled': result.stalled}

    # ------------------------------------------------------------- planning scene
    def add_table(self):
        self.apply(box('table', TABLE_CENTER, TABLE_SIZE))

    def add_cube(self, name, pose, size):
        self.apply(box(name, (pose.x, pose.y, pose.z), (size,) * 3, pose.yaw))

    def remove_object(self, name):
        obj = CollisionObject(id=name, operation=CollisionObject.REMOVE)
        obj.header.frame_id = BASE
        self.apply(obj)

    def attach(self, name, pose, size):
        """Make the cube move with the hand in MoveIt's scene; the fingers may touch it."""
        attached = AttachedCollisionObject(link_name=HAND, touch_links=[HAND, *FINGERS])
        held = size - 2 * HELD_SHRINK
        attached.object = box(name, (pose.x, pose.y, pose.z), (held,) * 3, pose.yaw)
        self.scene.process_attached_collision_object(attached)

    def detach(self, name):
        attached = AttachedCollisionObject(link_name=HAND)
        attached.object = CollisionObject(id=name, operation=CollisionObject.REMOVE)
        self.scene.process_attached_collision_object(attached)

    def apply(self, obj):
        with self.scene.read_write() as scene:
            scene.apply_collision_object(obj)
            scene.current_state.update()


def wait(node, future, timeout_s=30.0):
    """
    Spin `node` until `future` completes.

    Spun here, in the calling thread: an executor spinning in a second thread next to MoveItPy
    crashed the process (segfault) when the gripper's result came in.
    """
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout_s)
    if not future.done():
        raise RuntimeError('no answer from the controller')   # a failed task, not a crash
    return future.result()


def hand_down(x, y, z, yaw):
    """Return the panda_hand pose pointing straight down (180 degrees about x), turned by `yaw`."""
    goal = PoseStamped()
    goal.header.frame_id = BASE
    goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = x, y, z
    # q = yaw about z, then flip about x: (cos(y/2), 0, 0, sin(y/2)) * (0, 1, 0, 0)
    goal.pose.orientation.x = math.cos(yaw / 2)
    goal.pose.orientation.y = math.sin(yaw / 2)
    goal.pose.orientation.z = 0.0
    goal.pose.orientation.w = 0.0
    return goal


def box(name, center, size, yaw=0.0):
    obj = CollisionObject(id=name, operation=CollisionObject.ADD)
    obj.header.frame_id = BASE
    obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(size))]
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = center
    pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    obj.primitive_poses = [pose]
    return obj
