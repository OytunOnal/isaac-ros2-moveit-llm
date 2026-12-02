"""
The Franka as pick_place uses it.

Move the hand, open and close the fingers, and keep MoveIt's planning scene in step with the table
and the cubes. The hand always points straight down. Positions are for panda_hand, in panda_link0.
Free moves use OMPL; moves marked linear use Pilz LIN, a straight line, for the approach to a cube
and away from it.
"""
import math

from control_msgs.action import ParallelGripperCommand
from geometry_msgs.msg import Pose, PoseStamped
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
# The table as a box for planning. Its top is 0.015 m above panda_link0, where the cubes rest in
# Isaac (measured). It starts 0.15 m in front of the base, so MoveIt does not see the base in it.
TABLE_TOP = 0.015
TABLE_SIZE = (0.9, 1.4, 0.04)
TABLE_CENTER = (0.6, 0.0, TABLE_TOP - TABLE_SIZE[2] / 2)


class Arm:

    def __init__(self, node: Node, moveit: MoveItPy):
        self.node = node
        self.moveit = moveit
        self.arm = moveit.get_planning_component('panda_arm')
        self.scene = moveit.get_planning_scene_monitor()
        self.linear = PlanRequestParameters(moveit, 'linear')
        self.gripper = ActionClient(
            node, ParallelGripperCommand, '/panda_hand_controller/gripper_cmd')

    # ------------------------------------------------------------- motion
    def move_hand(self, x, y, z, yaw=0.0, linear=False):
        """Move the hand, pointing down and turned by `yaw`, to (x, y, z); raise if it cannot."""
        self.arm.set_start_state_to_current_state()
        self.arm.set_goal_state(pose_stamped_msg=hand_down(x, y, z, yaw), pose_link=HAND)
        plan = self.arm.plan(single_plan_parameters=self.linear) if linear else self.arm.plan()
        if not plan:
            kind = 'straight path' if linear else 'path'
            raise RuntimeError(f'no {kind} to ({x:.3f}, {y:.3f}, {z:.3f})')
        self.moveit.execute(plan.trajectory, controllers=[])

    def open_fingers(self):
        self.set_fingers(FINGER_OPEN)

    def close_fingers(self):
        """Squeeze; the fingers stop where the cube stops them."""
        self.set_fingers(0.0)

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
        wait(self.node, sent.get_result_async())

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
        attached.object = box(name, (pose.x, pose.y, pose.z), (size,) * 3, pose.yaw)
        # Through the monitor, not inside read_write(): that crashed the process (segfault).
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
        raise TimeoutError('no answer from the controller')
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
