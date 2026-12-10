"""
The Franka as pick_place uses it.

Move the hand, open and close the fingers, and keep MoveIt's planning scene in step with the table
and the cubes. The hand points straight down, but to grip a tilted cube, when it comes in square to
the cube (tilted.py). Positions are for panda_hand, in panda_link0. Free moves use OMPL; moves
marked linear are the short straight ones to a cube and away from it.

The arm has seven joints, so one hand pose has many arm postures. A free move aims at the posture
inverse kinematics finds nearest to "ready" (the arm upright, the elbow up), not wherever OMPL ends
up. A linear move goes in a straight line, from move_group's Cartesian path service: inverse
kinematics every 5 mm, each step started from the last, so the joints cannot jump (Pilz LIN's IK
along the line jumps, asking a joint for 5.1 rad/s^2 against 3.75). If there is no straight line,
the move goes to the posture nearest to where the arm is, in joint space (Pilz PTP). PTP is no
straight line: near the robot's base the hand strays 19 mm sideways on a 0.1 m descent, enough to
knock the cube. So a PTP path straying more than MAX_STRAY_MM is refused, and every linear move
reports its planner and how far its path strays.

Reads the arm's joint states through MoveItPy's planning scene monitor, and answers from
move_group's Cartesian path service and the gripper action. A Cartesian path short of the full
line is refused, as is a gripper goal the controller rejects or leaves unanswered.
"""
import copy
import math
import time
from types import SimpleNamespace

from franka_isaac_moveit.gripper import Gripper
from franka_isaac_moveit.panda import ARM_GROUP, BASE, FINGER_JOINT, FINGERS, HAND, READY
from franka_isaac_moveit.postures import Postures
from franka_isaac_moveit.straight_lines import StraightLines
from franka_isaac_moveit.tilted import quaternion
from geometry_msgs.msg import Pose, PoseStamped
from moveit.planning import MoveItPy, PlanRequestParameters
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
from rclpy.node import Node
from shape_msgs.msg import SolidPrimitive

FINGER_OPEN = 0.04      # m per finger: the gripper opens to 0.08
# How far inside the object's faces the fingers aim. At the finger drives' 400 N/m that is 4 N a
# finger, 8 N of hold at friction 1 for a 1 N cube. It stays short of the drives' 7.2 N limit so a
# sideways shift raises one finger's force, lowers the other's, and is pushed back; at the limit
# nothing keeps the pair centred and it slides sideways with the cube.
GRIP_DEPTH = 0.01       # m
# A held cube is planned as this much smaller on every side: picked off another cube, it rests on
# it, and MoveIt refuses every move that starts with the two touching.
HELD_SHRINK = 0.002     # m
# The whole table as a box for planning, in panda_link0: the sample scene's table spans x -0.17 to
# 1.45 and y -1.59 to 1.59 there (measured from its bounds). Its top is where the cubes rest in
# Isaac, 1.4 mm below panda_link0 (measured, with the table's triangle mesh as its collider; see
# isaac/setup_scene.py). The robot's base stands in it, which MoveIt is told to allow.
TABLE_TOP = -0.0014     # m
TABLE_SIZE = (1.62, 3.18, 0.04)     # m: x, y, thickness
TABLE_CENTER = (0.64, 0.0, TABLE_TOP - TABLE_SIZE[2] / 2)   # m, the box's centre
# The bin of isaac/setup_scene.py (BINS): inner length (x) and width (y), wall height and
# thickness, m. Where it stands comes on /isaac_truth_tf as frame 'bin', as a fixture's would be
# known from calibration, like the camera's.
BIN_SIZE = (0.24, 0.20, 0.05, 0.01)
BASE_LINK = 'panda_link0'   # the robot link the table may touch
# A vertical move whose planned path strays further than this from the line is not made: a PTP
# path strays 19 mm near the base, enough to knock the cube it reaches for.
MAX_STRAY_MM = 5.0
READY_TRIES = 5         # plans to ready, a second apart, while the first joint states arrive
UNSTICK_RISE = 0.08    # m straight up before planning to ready again, when no plan could start


class NoPlan(RuntimeError):
    """No posture or path was found: the arm has not moved, so another goal may be tried."""


class Arm:

    def __init__(self, node: Node, moveit: MoveItPy):
        self.node = node
        self.moveit = moveit
        self.arm = moveit.get_planning_component(ARM_GROUP)
        self.scene = moveit.get_planning_scene_monitor()
        self.joint_space = PlanRequestParameters(moveit, 'joint_space')
        self.lines = StraightLines(node, moveit, self.scene)
        self.gripper = Gripper(node)
        self.postures = Postures(moveit, self.scene, self.finger_position)

    # ------------------------------------------------------------- motion
    def move_hand(self, x, y, z, yaw=0.0, linear=False, then_down_to=None):
        """
        Move the hand, pointing down and turned by `yaw`, to (x, y, z); raise if it cannot.

        With `then_down_to`, a free move picks an arm posture from which a straight line down to
        that height can be planned: near the robot's base, the posture nearest "ready" has none.
        Return what happened, for the task's step record (see execute).
        """
        below = hand_down(x, y, then_down_to, yaw) if then_down_to is not None else None
        facts = self.move_pose(hand_down(x, y, z, yaw), linear=linear, then_line_to=below)
        return {**facts, 'yaw_deg': round(math.degrees(yaw), 1)}

    def move_pose(self, goal, linear=False, then_line_to=None, line=(0.0, 0.0, 1.0),
                  avoid_collisions=False):
        """
        Move the hand to `goal` (a PoseStamped), turned any way; raise if it cannot.

        A linear move goes along `line` (a unit vector: straight up or down for a hand pointing
        down, along a tilted cube's axis to grip it). With `then_line_to`, a free move picks a
        posture from which a straight line to that pose can be planned. With `avoid_collisions`,
        a straight line that would touch anything in MoveIt's scene is not planned.
        """
        p = goal.pose.position
        tried = 0
        started = time.monotonic()      # wall time planning and running, for the step record
        if linear:
            plan, planner = self.plan_line(goal, avoid_collisions)
        elif then_line_to is not None:
            posture, tried = self.posture_above(goal, then_line_to, avoid_collisions)
            plan, planner = self.plan_to(posture), ''
        else:
            plan, planner = self.plan_to(self.posture_for(goal)), ''
        if not plan:
            kind = 'straight path' if linear else 'path'
            raise NoPlan(f'no {kind} to ({p.x:.3f}, {p.y:.3f}, {p.z:.3f})')
        facts = {'planner': planner,
                 'path_off_mm': stray(plan.trajectory, (p.x, p.y, p.z), line)} if linear else {}
        facts['planned_s'] = round(plan.trajectory.duration, 1)
        facts['swing_rad'] = round(self.postures.swing(end_joints(plan.trajectory)), 2)
        if tried:
            facts['postures_tried'] = tried
        if linear and facts['path_off_mm'] > MAX_STRAY_MM:
            raise NoPlan(f'planned {planner} path strays {facts["path_off_mm"]} mm from the '
                         f'straight line, more than {MAX_STRAY_MM}')
        goal_joints = end_joints(plan.trajectory)
        facts['limit_margin_rad'] = round(self.postures.limit_margin(goal_joints), 2)
        facts['plan_s'] = round(time.monotonic() - started, 1)
        return self.execute(plan.trajectory, goal_joints, goal.pose, facts)

    def plan_to(self, posture, parameters=None):
        self.arm.set_start_state_to_current_state()
        self.arm.set_goal_state(robot_state=posture)
        return self.arm.plan(single_plan_parameters=parameters) if parameters else self.arm.plan()

    def plan_line(self, goal, avoid_collisions=False):
        """Plan a straight line to `goal`, or else a joint-space move to the nearest posture."""
        with self.scene.read_only() as scene:
            start = copy.copy(scene.current_state)
        line = self.lines.plan(start, goal, avoid_collisions)
        if line is not None:
            return SimpleNamespace(trajectory=line), 'cartesian'
        if avoid_collisions:            # a joint-space move would not keep to the checked line
            return None, ''
        return self.plan_to(self.posture_for(goal, near_current=True), self.joint_space), 'PTP'

    def rise(self, dz):
        """Move the hand straight up by `dz`, turned as it is."""
        goal = PoseStamped()
        goal.header.frame_id = BASE
        goal.pose = copy.deepcopy(self.hand_pose())
        goal.pose.position.z += dz
        return self.move_pose(goal, linear=True)

    def move_ready(self):
        # Right after the process starts, the start state can still be every joint at zero
        # (MoveItPy does not wait for joint states, see moveit_py.yaml), in collision with itself:
        # plan_ready tries again until they come.
        plan = self.plan_ready()
        if not plan:
            # With a finger against a cube, every plan starts in collision and is refused. A
            # straight line up is not checked for that: rise, then plan.
            self.rise(UNSTICK_RISE)
            plan = self.plan_ready(tries=1)
        if not plan:
            raise RuntimeError('no path to ready')
        return self.execute(plan.trajectory, READY)

    def plan_ready(self, tries=READY_TRIES):
        """Plan from where the arm is to ready, trying again a second apart; None if no plan."""
        for attempt in range(tries):
            self.arm.set_start_state_to_current_state()
            self.arm.set_goal_state(configuration_name='ready')
            plan = self.arm.plan()
            if plan:
                return plan
            if attempt < tries - 1:
                time.sleep(1.0)
        return None

    def posture_for(self, goal, near_current=False):
        """Return the posture nearest to READY (or to the current one) that reaches `goal`."""
        if near_current:
            with self.scene.read_only() as scene:
                seed = list(scene.current_state.get_joint_group_positions(ARM_GROUP))
        else:
            seed = READY
        postures = self.postures.reaching(goal, seed)
        if not postures:
            p = goal.pose.position
            raise NoPlan(f'no arm posture clear of the joint limits reaches '
                         f'({p.x:.3f}, {p.y:.3f}, {p.z:.3f})')
        return postures[0]

    def posture_above(self, goal, below, avoid_collisions=False):
        """
        Return a posture at `goal` with a plannable straight line down to `below`, and tries.

        Candidates come from seeds around READY, then the one needing the least joint motion from
        where the arm is goes first: ranked by distance from READY, a 0.1 m carry can swing joints
        1 and 3 by 0.7-1.2 rad, and Isaac's drives fall 0.15 rad behind such a swing.
        """
        swing = self.postures.swing
        postures = sorted(self.postures.reaching(goal, READY),
                          key=lambda state: swing(state.get_joint_group_positions(ARM_GROUP)))
        for tried, posture in enumerate(postures, start=1):
            if self.lines.plan(posture, below, avoid_collisions) is not None:
                return posture, tried
        p = goal.pose.position
        clear = ' clear of the scene' if avoid_collisions else ''
        raise NoPlan(f'none of {len(postures)} arm postures at ({p.x:.3f}, {p.y:.3f}, '
                     f'{p.z:.3f}) has a straight line{clear} to the grip')

    def reachable(self, cube, above_centre):
        """
        Whether the hand, pointing down `above_centre` over a cube's centre, has an arm posture.

        Either way round (the cube's yaw or a quarter turn); a tilted cube by the hand pointing
        down too, as a first check of where it is, not of its tilted grips.
        """
        for yaw in (cube.yaw, cube.yaw + math.pi / 2):
            hand = hand_down(cube.x, cube.y, cube.z + above_centre, yaw)
            if self.postures.reaching(hand, READY):
                return True
        return False

    def execute(self, trajectory, goal_joints, hand_goal=None, planned=None):
        """
        Run a trajectory; raise unless the controller reports the arm there. Return what happened.

        The controller reports success once every joint is within 2 mrad of its goal. Either way,
        the step record gets what was planned (`planned`), the joint furthest off and, for a hand
        goal, how far the hand is from it, worked out from the measured joint angles (ROS and Isaac
        agree on that to 0.02 mm, see check_kinematics).
        """
        started = time.monotonic()
        status = self.moveit.execute(trajectory, controllers=[])
        facts = {**(planned or {}), 'run_s': round(time.monotonic() - started, 1),
                 'controller': str(status.status),
                 **self.joint_error(goal_joints)}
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

    def open_fingers(self, per_finger=FINGER_OPEN):
        return self.gripper.move_to(per_finger)

    def close_fingers(self, width):
        """Squeeze an object `width` wide; the fingers stop at its faces (see GRIP_DEPTH)."""
        return self.gripper.move_to(max(0.0, width / 2 - GRIP_DEPTH))

    def finger_position(self):
        """Return where the fingers are now (m per finger), from the joint states."""
        with self.scene.read_only() as scene:
            return scene.current_state.joint_positions[FINGER_JOINT]

    # ------------------------------------------------------------- planning scene
    def add_table(self):
        self.apply(box('table', TABLE_CENTER, TABLE_SIZE))
        with self.scene.read_write() as scene:
            scene.allowed_collision_matrix.set_entry('table', BASE_LINK, True)

    def add_cube(self, name, pose, size):
        self.apply(box(name, (pose.x, pose.y, pose.z), (size,) * 3, pose.yaw, pose.turn))

    def add_bin(self, pose):
        """Put the bin's four walls in MoveIt's scene, the bin's floor centre at `pose`."""
        length, width, height, wall = BIN_SIZE
        walls = {'near': (-(length + wall) / 2, 0, wall, width + 2 * wall),
                 'far': ((length + wall) / 2, 0, wall, width + 2 * wall),
                 'left': (0, (width + wall) / 2, length, wall),
                 'right': (0, -(width + wall) / 2, length, wall)}
        cos, sin = math.cos(pose.yaw), math.sin(pose.yaw)
        for name, (x, y, size_x, size_y) in walls.items():
            centre = (pose.x + cos * x - sin * y, pose.y + sin * x + cos * y, pose.z + height / 2)
            self.apply(box(f'bin_{name}', centre, (size_x, size_y, height), pose.yaw))

    def remove_object(self, name):
        obj = CollisionObject(id=name, operation=CollisionObject.REMOVE)
        obj.header.frame_id = BASE
        self.apply(obj)

    def attach(self, name, pose, size):
        """Make the cube move with the hand in MoveIt's scene; the fingers may touch it."""
        attached = AttachedCollisionObject(link_name=HAND, touch_links=[HAND, *FINGERS])
        held = size - 2 * HELD_SHRINK
        attached.object = box(name, (pose.x, pose.y, pose.z), (held,) * 3, pose.yaw, pose.turn)
        self.scene.process_attached_collision_object(attached)

    def detach(self, name):
        attached = AttachedCollisionObject(link_name=HAND)
        attached.object = CollisionObject(id=name, operation=CollisionObject.REMOVE)
        self.scene.process_attached_collision_object(attached)

    def apply(self, obj):
        with self.scene.read_write() as scene:
            scene.apply_collision_object(obj)
            scene.current_state.update()


def end_joints(trajectory):
    """Return the arm's joint angles at the end of a planned trajectory."""
    last = trajectory[len(trajectory) - 1]
    state = last[0] if isinstance(last, tuple) else last
    return list(state.get_joint_group_positions(ARM_GROUP))


def stray(trajectory, point, line):
    """Return how far (mm) the planned hand path strays from the line along `line` at `point`."""
    off = 0.0
    for state, _duration in trajectory:
        hand = state.get_pose(HAND).position
        d = [hand.x - point[0], hand.y - point[1], hand.z - point[2]]
        along = sum(a * b for a, b in zip(d, line))
        off = max(off, math.sqrt(max(0.0, sum(v * v for v in d) - along * along)))
    return round(off * 1000, 1)


def hand_at(position, frame):
    """Return the panda_hand pose at `position` turned by `frame` (3x3, columns its x, y, z)."""
    goal = PoseStamped()
    goal.header.frame_id = BASE
    goal.pose.position.x, goal.pose.position.y, goal.pose.position.z = (float(v) for v in position)
    o = goal.pose.orientation
    o.x, o.y, o.z, o.w = quaternion(frame)
    return goal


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


def box(name, center, size, yaw=0.0, turn=None):
    """Return a box for MoveIt's scene, turned by `yaw` about z or by quaternion `turn`."""
    obj = CollisionObject(id=name, operation=CollisionObject.ADD)
    obj.header.frame_id = BASE
    obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(size))]
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = center
    if turn:
        o = pose.orientation
        o.x, o.y, o.z, o.w = turn
    else:
        pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    obj.primitive_poses = [pose]
    return obj
