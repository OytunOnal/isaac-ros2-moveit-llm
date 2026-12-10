"""
Pick cubes up and put them down elsewhere, then check in Isaac where they really ended up.

A task moves a cube to a spot on the table (to: [x, y]) or onto another cube (onto: name). The
cubes' positions come from Isaac's ground truth for now (the camera comes later). Every task is
judged against that truth and written to results/pick_place-<time>.jsonl the moment it ends, with
a summary in the matching .md. Run it through the launch file, which hands MoveIt's settings to
this node:

    ros2 launch franka_isaac_moveit pick_place.launch.py tasks:=eval/pick_place.yaml
    ros2 launch franka_isaac_moveit pick_place.launch.py cube:=red_1 x:=0.35 y:=-0.05
    ros2 launch franka_isaac_moveit pick_place.launch.py shape:=tower cubes:=red_1,blue_1

A shape (shapes.py) is planned from what the robot sees once the arm is out of the way, built
task by task, stopped at the first task that fails, and judged as a whole: is there a cube of the
right colour at every spot of the shape, by Isaac's truth.
"""
import argparse
from dataclasses import asdict, dataclass
import datetime
import json
import math
import os
import pathlib
import time

from franka_isaac_moveit.arm import Arm, hand_at, NoPlan, TABLE_TOP
from franka_isaac_moveit.drawing import beside, NUDGE, NUDGE_TRIES, nudged
from franka_isaac_moveit.grasp import deepest_cut, fold, free_spot, GRIP_OPENING, ranked_yaws
from franka_isaac_moveit.shapes import (by_side, drawing_cubes, expected, free_place, KINDS, plan,
                                        ShapeError, waits_for)
from franka_isaac_moveit.steps import Step, Steps, Stop
from franka_isaac_moveit.task_tree import picture, run as run_tree, task_tree
from franka_isaac_moveit.tilted import (FLAT_DEG, grips, lying_yaw, rotation, tilt_deg,
                                        up_axis)
from franka_isaac_moveit.truth import Pose, Truth
from geometry_msgs.msg import TransformStamped
from moveit.planning import MoveItPy
from py_trees.common import Status
import rclpy
from rclpy.node import Node
from std_msgs.msg import Empty
from tf2_msgs.msg import TFMessage
import yaml

CUBE_SIZE = 0.05        # m, as in isaac/setup_scene.py
# m from panda_hand to the fingertips: the fingers' collision shapes in Isaac end 112.4 mm below
# the hand, as the URDF's do (finger joint 58.4 mm + finger 53.8 mm). Taken as 128 mm, every grip
# held a cube by its top 19 mm, not from 15 mm over its bottom: the middle cube of a tower by the
# robot's base tipped over its bottom edge as the fingers closed, 4 of 5 times.
FINGERTIP = 0.1124
TIP_CLEARANCE = 0.015   # m between the fingertips and the cube's bottom when gripping
# m from panda_hand down to a gripped cube's centre, gripped flat or tilted (tilted.grips)
HAND_OVER_CENTRE = FINGERTIP + TIP_CLEARANCE - CUBE_SIZE / 2
APPROACH = 0.10         # m above the grip height: where straight-down moves start and end
RELEASE = 0.0           # m above where the cube would rest when the fingers open: set it down
# m: a picture's cube seen further than this from its cell is put down again (build_shape);
# placing is good to 1.5 mm and the camera to 1.6 mm.
PLACED_OFF = 0.005
PUSHED = 0.002          # m: a cube seen further than this from where it was put has moved
CARRY_CLEAR = 0.02      # m between a held cube's bottom and the tallest other cube's top
SETTLE_S = 1.0          # wall-clock wait for a released cube to come to rest
PLACED_XY = 0.01        # m: a cube this close to its target counts as placed
PLACED_Z = CUBE_SIZE / 4  # m: further off in height, it is tilted or not resting where it should
BASE_MOVED = 0.005      # m: stacking fails if the cube underneath was pushed further than this
LIFTED_Z = 0.05         # m: the cube must rise at least this far with the hand to count as held
# m per finger: holding a cube, each finger rests on a face, 25.5 to 26.1 mm out (measured); with
# nothing between them they close on to their target, 15 mm (see Arm.close_fingers). Open for a
# grip they are 31 mm out, 29 mm on the way there: up to 30 mm, an empty hand at 28.7 mm was taken
# for one holding a cube, and the robot set nothing down on a free spot.
HOLDING = (CUBE_SIZE / 2 - 0.005, CUBE_SIZE / 2 + 0.0025)
# m: a squeezed grip may cut this far into a cube beside it (a brush, within placing error); a
# deeper one lands a finger on the cube. Tried at 5 mm: a finger 4.1 mm onto a cube's edge did
# not push it aside, and the descent was aborted 24 mm short.
MAX_CUT = 0.002
CLEAR_Z = 0.30          # m: panda_hand this high is clear of cubes three high
HAND_FRAME = 'panda_hand'
FINGER_FRAMES = ('panda_leftfinger', 'panda_rightfinger')
CAMERA_FRAME = 'overhead_camera'
NONE = 'none'           # an unset argument: launch drops empty strings from the command line


@dataclass
class Task:
    label: str
    cube: str
    to: list = None     # [x, y] on the table, in panda_link0
    onto: object = None     # or the cube to put it on, or two cubes to bridge (a list)

    def bases(self):
        if not self.onto:
            return []
        return [self.onto] if isinstance(self.onto, str) else list(self.onto)

    def goal(self):
        if self.onto:
            return 'on ' + ' and '.join(self.bases())
        return f'to ({self.to[0]:.2f}, {self.to[1]:.2f})'


@dataclass
class Result:
    label: str
    cube: str
    goal: str
    held: bool
    placed: bool
    error_xy_mm: float
    error_z_mm: float
    base_moved_mm: float
    final: list
    seconds: float
    error: str = ''
    failed_at: str = ''     # the step that failed, if one did
    steps: list = None      # every step: outcome, time, why, and where the hand and cube were
    tree: str = ''          # the behaviour tree, every node marked with how it ended


class PickPlace:

    def __init__(self, arm: Arm, truth: Truth, until='', seen: Truth = None):
        """
        Run tasks with `arm`, planning from `seen` and recording and judging by `truth`.

        `truth` is Isaac's ground truth. `seen` is where the robot believes the cubes are: the
        camera's /cube_poses, or the truth itself if None.
        """
        self.arm = arm
        self.truth = truth
        self.seen = seen or truth
        self.camera = seen is not None
        if self.camera:     # see cube_finder: look when asked; told where moved cubes went
            self.look_request = arm.node.create_publisher(Empty, 'look_request', 10)
            self.cube_moved = arm.node.create_publisher(TFMessage, 'cube_moved', 10)
        self.until = until
        self.keep = set()   # cubes never to move out of the way: a shape's, once in place
        self.reserved = []  # (x, y) spots of the shape being built: no cube is set aside there
        self.steps = None

    def sync_scene(self):
        """
        Give MoveIt the table and every cube where the robot believes they are; count them.

        It once took only names ending in _cube, and after the cubes were renamed red_1... MoveIt
        planned without any of them as obstacles, unnoticed: the count goes into the record.
        """
        self.arm.add_table()
        fixture = self.truth.poses().get('bin')
        if fixture is not None:
            self.arm.add_bin(fixture)
        cubes = {f: p for f, p in self.seen.poses().items()
                 if f not in (CAMERA_FRAME, 'bin') and not f.startswith('panda')}
        for frame, pose in cubes.items():
            self.arm.add_cube(frame, pose, CUBE_SIZE)
        return len(cubes)

    def report_moved(self, name, pose):
        """Tell cube_finder where the robot put cube `name`, so it keeps the name there."""
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = 'panda_link0', name
        t.transform.translation.x, t.transform.translation.y = pose.x, pose.y
        t.transform.translation.z = pose.z
        t.transform.rotation.z = math.sin(pose.yaw / 2)
        t.transform.rotation.w = math.cos(pose.yaw / 2)
        self.cube_moved.publish(TFMessage(transforms=[t]))

    def holding(self):
        """Tell from the fingers whether they hold a cube, and where they are (mm)."""
        finger = self.arm.finger_position()
        return HOLDING[0] <= finger <= HOLDING[1], round(finger * 1000, 1)

    def snapshot(self, name):
        """
        Where the cube and the hand truly are (Isaac), in mm, for every step record.

        One wait for Isaac's messages, for the hand; the rest came in the same messages. A wait
        per frame (0.3 s each) spent 0.6 s of every step on its record.
        """
        hand = self.truth.pose(HAND_FRAME)
        facts = {'hand_mm': [round(v * 1000, 1) for v in (hand.x, hand.y, hand.z)]}
        # Each finger's way out from the hand's middle: a cube pushed 15 mm aside while gripped,
        # the gripper never answering, left no trace of which finger met it first.
        if hand.turn is not None and all(self.truth.has(f) for f in FINGER_FRAMES):
            out = rotation(hand.turn)[:, 1]
            facts['finger_out_mm'] = [
                round(float(out @ [f.x - hand.x, f.y - hand.y, f.z - hand.z]) * 1000, 1)
                for f in map(self.truth.latest, FINGER_FRAMES)]
        if name:
            cube = self.truth.latest(name)
            # How it lies, too: a cube turned in the fingers (tilted, or not square to the hand)
            # showed only as a shift of its centre, after it was let go.
            facts = {'cube_mm': [round(v * 1000, 1) for v in (cube.x, cube.y, cube.z)],
                     'cube_tilt_deg': round(tilt_deg(cube.turn), 1),
                     'cube_to_hand_deg': round(math.degrees(fold(
                         lying_yaw(cube.turn, cube.yaw) - lying_yaw(hand.turn, hand.yaw))), 1),
                     **facts}
        return facts

    def cube_poses(self, leave_out=()):
        """Where the robot believes every cube is, but those in `leave_out`."""
        return [pose for name, pose in self.cubes().items() if name not in leave_out]

    def cubes(self):
        """Every cube the robot believes in, by name."""
        return {name: pose for name, pose in self.seen.poses().items()
                if name != CAMERA_FRAME and not name.startswith('panda')}

    def truth_name(self, name):
        """
        Return Isaac's name for the cube the robot calls `name`: the true cube nearest its pose.

        The camera's names (cube_tracker) need not be Isaac's: three red cubes are told apart only
        by where they are. From the truth, the names are the same.
        """
        if not self.camera:
            return name
        seen = self.seen.pose(name)
        cubes = {f: p for f, p in self.truth.poses().items()
                 if f != CAMERA_FRAME and not f.startswith('panda')}
        return min(cubes, key=lambda f: math.dist((seen.x, seen.y, seen.z),
                                                  (cubes[f].x, cubes[f].y, cubes[f].z)))

    def run(self, task: Task):
        """Run one task through its behaviour tree (task_tree.py), then judge it in Isaac."""
        start = time.monotonic()
        moves = Moves(self, task)
        self.steps = Steps(task.label, lambda: self.snapshot(moves.truth_cube), self.until)
        tree = task_tree(moves, self.steps)
        failure = ''
        try:
            run_tree(tree)
        except Stop as stop:                    # asked to halt here: leave the robot as it is
            failure = f'stopped after {stop}'
        # Only the task failing fails it: a step that failed on the way and was got round (no
        # room made: squeezed in) does not. Its reason stays in the step record.
        if not failure and tree.children[0].status != Status.SUCCESS:
            failure = self.steps.why() or 'pick and place failed'
        drawing = picture(tree)
        print(drawing, flush=True)
        # Judged by the truth, on the cubes Isaac has where the robot saw its cubes at the start.
        bases = moves.bases_before
        if bases:
            target = (sum(b.x for b in bases) / len(bases), sum(b.y for b in bases) / len(bases))
            bottom_z = max(b.z for b in bases) + CUBE_SIZE / 2
            base_moved = max(moved(b, self.truth.pose(name))
                             for b, name in zip(bases, moves.truth_bases))
        else:
            target, bottom_z, base_moved = tuple(task.to or (0.0, 0.0)), TABLE_TOP, 0.0
        final = self.truth.pose(moves.truth_cube) if moves.truth_cube else Pose(0, 0, 0, 0)
        result = judge(task, target, bottom_z, moves.rise, final, base_moved,
                       time.monotonic() - start, failure)
        result.failed_at = self.steps.failed_at()
        result.steps = self.steps.as_list()
        result.tree = drawing
        return result


class Moves:
    """
    The steps and checks of one task, for its behaviour tree: one method per tree node.

    A step returns its facts or raises RuntimeError (no path, or a controller refused); a check
    returns (answer, facts). Where to go comes from what the robot sees (PickPlace.seen), worked
    out when the step starts; Isaac's truth only goes into the records.
    """

    def __init__(self, task: PickPlace, job: Task, aside=True):
        """`aside`: whether cubes beside the one to pick may be moved out of the way."""
        self.task, self.arm, self.truth, self.seen = task, task.arm, task.truth, task.seen
        self.aside = aside
        self.job = job
        self.name = job.cube
        self.x = self.y = self.place_z = None   # where to put the cube, from `look`
        self.bottom_z = None
        self.cube = None        # where the cube was when the pick started
        self.grip_z = None
        self.rise = 0.0         # how far the cube rose with the hand, by the truth, for the record
        self.bases = job.bases()
        self.truth_cube = job.cube if not task.camera else None     # Isaac's names, from `look`
        self.truth_bases = list(self.bases) if not task.camera else []
        self.bases_before = []      # where the cubes to stack on truly were at the start
        self.pick_yaw = self.place_yaw = None   # the hand's, chosen to miss the cubes nearby
        self.held_yaw = 0.0         # the cube's yaw in the hand
        self.tilted = None          # a tilted cube's grip: (hand frame, grip, start, up axis)
        self.moved = None           # the cube last lifted off the one to pick
        self.looked = 0.0           # when the last look began, monotonic
        self.stopped = False        # a lift-off failed: uncovering gives up

    def look(self):
        """With the camera: clear the view, take fresh poses, set MoveIt's scene and the goal."""
        return self._look([self.name] + self.bases)

    def look_again(self):
        """
        Look after lifting a cube off the one to pick, and follow that one if it got a new name.

        An unknown cube that shows gets a name of its colour (cube_tracker), so the one to pick,
        say unknown_1, may now be red_2: it is the cube seen where it was.
        """
        was, before = self.name, self.seen.pose(self.name)
        facts = self._look([self.moved])
        if self.task.camera and was not in self.seen.frames():
            here = [f for f in self.seen.fresh_since(self.looked)
                    if self.seen.pose(f).distance_xy(before.x, before.y) < CUBE_SIZE / 2
                    and abs(self.seen.pose(f).z - before.z) < CUBE_SIZE / 2]
            if len(here) != 1:
                raise RuntimeError(f'{was} is no longer seen where it was, nor one cube there')
            self.name = here[0]
            self.truth_cube = self.task.truth_name(self.name)
            facts['now_called'] = self.name
        return facts

    def _look(self, needed):
        facts = {}
        if self.task.camera:
            start = time.monotonic()
            facts = self.arm.move_ready()               # the arm out of the camera's view
            cleared = self.looked = time.monotonic()
            self.task.look_request.publish(Empty())
            hidden = self.seen.wait_since(needed, cleared)
            facts.update(clearing_s=round(cleared - start, 1),
                         seeing_s=round(time.monotonic() - cleared, 1))
            self.seen.refresh()                 # the remembered cubes come just after
            self.seen.forget_unheard_since(cleared)     # placeholders for cubes that showed
            # A cube to stack on may be half covered (the middle of a pyramid's base, under the
            # first cube across it): the camera does not report it, and its last pose stands, as
            # the robot has not touched it since. The cube to move must be seen.
            unseen = [n for n in hidden if n not in self.bases or n not in self.seen.frames()]
            if unseen:
                raise RuntimeError(f'the camera does not see {", ".join(unseen)}')
            if hidden:
                facts['remembered'] = hidden
            needed = [n for n in needed if n in self.seen.frames()]
            if self.name in self.seen.frames():         # else look_again finds its new name
                self.truth_cube = self.task.truth_name(self.name)
            self.truth_bases = [self.task.truth_name(b) for b in self.bases]
            facts['seen_off_mm'] = {n: round(self.seen.pose(n).distance_xy(
                self.truth.pose(self.task.truth_name(n)).x,
                self.truth.pose(self.task.truth_name(n)).y) * 1000, 1) for n in needed}
            facts['seen_vs_truth'] = self.seen_vs_truth()
        self.bases_before = [self.truth.pose(t) for t in self.truth_bases]
        facts['scene_cubes'] = self.task.sync_scene()
        if self.bases:                          # centred on them, on the highest
            bases = [self.seen.pose(b) for b in self.bases]
            self.x = sum(b.x for b in bases) / len(bases)
            self.y = sum(b.y for b in bases) / len(bases)
            self.bottom_z = max(b.z for b in bases) + CUBE_SIZE / 2
        else:
            (self.x, self.y), self.bottom_z = self.job.to, TABLE_TOP
        # The hand's height when letting go.
        self.place_z = self.bottom_z + RELEASE + TIP_CLEARANCE + FINGERTIP
        return facts

    def seen_vs_truth(self):
        """
        Return every cube the robot knows: where it believes it is and where Isaac has it.

        Each as [x, y, z in mm, yaw in degrees within 45, tilt in degrees], seen then true, with
        Isaac's name. A grip is squared to the yaw the camera saw: one seen a few degrees off is
        gripped across. A cube seen tilted 4 degrees, flat in Isaac, was gripped the tilted way.
        """
        def row(pose):
            return [*(round(v * 1000, 1) for v in (pose.x, pose.y, pose.z)),
                    round(math.degrees(lying_yaw(pose.turn, pose.yaw)), 1),
                    round(tilt_deg(pose.turn), 1)]
        rows = {}
        for name, pose in self.task.cubes().items():
            try:
                true_name = self.task.truth_name(name)
                rows[name] = {'seen': row(pose), 'true': row(self.truth.pose(true_name)),
                              'is': true_name}
            except (KeyError, ValueError):
                rows[name] = {'seen': row(pose)}
        return rows

    def on_it(self):
        """Return the cubes the robot believes lie on the one to pick, the top one last."""
        cube = self.seen.pose(self.name)
        above = {n: p for n, p in self.task.cubes().items()
                 if n != self.name and p.distance_xy(cube.x, cube.y) < CUBE_SIZE * 0.6
                 and p.z > cube.z + CUBE_SIZE / 2}
        return sorted(above, key=lambda n: above[n].z), above

    def clear(self):
        names, _ = self.on_it()
        return not names, {'on_it': names} if names else {}

    def move_top_away(self):
        """Lift the top cube off the one to pick and set it on a free spot: a task of its own."""
        names, _ = self.on_it()
        return self.move_away(names[-1], 'lift')

    def room(self):
        """Whether the open fingers miss every cube beside the one to pick, one way round."""
        cube = self.seen.pose(self.name)
        if tilt_deg(cube.turn) >= FLAT_DEG:     # its grips are checked against MoveIt's scene
            return True, {}
        ranked = self.ranked_grips(cube)
        if not ranked[0][1]:
            return True, {}
        return False, {'in_the_way': {round(math.degrees(y)): names for y, names in ranked}}

    def move_aside(self):
        """
        Move a cube that leaves the fingers no room to a free spot: a task of its own.

        Of the way round with fewest cubes in it, the nearest that may be moved: not a cube to
        stack on, nor one of a shape already in place (PickPlace.keep).
        """
        cube = self.seen.pose(self.name)
        _, names = self.ranked_grips(cube)[0]
        if not self.aside:
            self.stopped = True
            raise RuntimeError(f'{self.name} is itself being moved out of the way: '
                               'it makes no room, it squeezes in')
        movable = [n for n in names if n not in self.bases and n not in self.task.keep]
        if not movable:
            self.stopped = True
            raise RuntimeError(f'{", ".join(names)} may not be moved, and leave no room')
        nearest = min(movable, key=lambda n: self.seen.pose(n).distance_xy(cube.x, cube.y))
        return self.move_away(nearest, 'move aside')

    def squeeze_in(self):
        """
        No room was made: grip it brushing the cubes beside it, not landing on one.

        Twice a finger came down on top of a cube beside the one squeezed for, and the descent
        was aborted with the hand low among the cubes; a grip that would cut into a cube is not
        tried.
        """
        cube = self.seen.pose(self.name)
        yaw, names = self.ranked_grips(cube)[0]
        others = {n: p for n, p in self.task.cubes().items() if n != self.name}
        cut = deepest_cut(cube.x, cube.y, yaw, cube.z - CUBE_SIZE / 2 + TIP_CLEARANCE, others)
        if cut > MAX_CUT:
            raise RuntimeError(f'boxed in: a finger would land {cut * 1000:.0f} mm onto '
                               f'{", ".join(names)} either way round')
        return {'touching': names, 'cut_mm': round(cut * 1000, 1)}

    def ranked_grips(self, cube):
        """Both hand yaws to grip `cube` with, and the cubes in each one's way, fewest first."""
        grip_z = cube.z - CUBE_SIZE / 2 + TIP_CLEARANCE + FINGERTIP
        others = {n: p for n, p in self.task.cubes().items() if n != self.name}
        return ranked_yaws(cube.x, cube.y, cube.yaw, grip_z - FINGERTIP, others)

    def move_away(self, top, why):
        """Set cube `top` down on a free spot near the one to pick, as a task of its own."""
        cube = self.seen.pose(self.name)
        goals = [tuple(self.job.to)] if self.job.to else []
        goals += [(self.seen.pose(b).x, self.seen.pose(b).y) for b in self.bases]
        spot = free_spot((cube.x, cube.y), self.task.cube_poses(leave_out=[top]),
                         keep_off=[(cube.x, cube.y)] + goals + self.task.reserved
                         + [(self.seen.pose(k).x, self.seen.pose(k).y) for k in self.task.keep
                            if k in self.seen.frames()])
        if spot is None:
            self.stopped = True
            raise RuntimeError(f'no free spot on the table to set {top} down')
        job = Task(f'{self.job.label}>{top}', top, to=[round(v, 3) for v in spot])
        steps = Steps(job.label, lambda: self.task.snapshot(moves.truth_cube))
        # The cube moved away makes no room for itself: making room for blue_3 moved green_3
        # aside, whose own room needed blue_3 moved aside, and so on, looking and never moving.
        moves = Moves(self.task, job, aside=False)
        tree = task_tree(moves, steps)
        run_tree(tree)
        self.task.steps.done.extend(steps.done)
        if tree.children[0].status != Status.SUCCESS:
            self.stopped = True
            raise RuntimeError(f'could not {why} {top}: {steps.why()}')
        self.moved = top
        return {'moved': top, 'to': job.to}

    def gave_up(self):
        return self.stopped

    def open_fingers(self):
        return self.arm.open_fingers(GRIP_OPENING / 2)

    def approach(self):
        self.cube = self.seen.pose(self.name)
        if tilt_deg(self.cube.turn) >= FLAT_DEG:
            return self.approach_tilted()
        self.grip_z = self.cube.z - CUBE_SIZE / 2 + TIP_CLEARANCE + FINGERTIP
        # Both ways round, the way with fewest cubes in it first: touching one is allowed
        # (squeeze in), a way with none is taken if there is one.
        ranked = self.ranked_grips(self.cube)
        self.pick_yaw, facts = self.first_that_plans([y for y, _ in ranked], self.cube.x,
                                                     self.cube.y, self.grip_z)
        self.held_yaw = fold(self.cube.yaw - self.pick_yaw)
        touching = dict(ranked)[self.pick_yaw]
        return {'grip_yaw_deg': round(math.degrees(self.pick_yaw)),
                **({'touching': touching} if touching else {}), **facts}

    def approach_tilted(self):
        """
        Go to the start of the first grip of a tilted cube with a clear straight line in.

        The hand comes in square to the cube, down its upmost axis (tilted.py). The cube leaves
        MoveIt's scene first, as the fingers will surround it; the line in must miss everything
        else there: the bin's walls and the cubes around it. Held so, the cube sits square in
        the hand, and the hand pointing down again sets it flat.
        """
        a = up_axis(self.cube.turn)
        centre = (self.cube.x, self.cube.y, self.cube.z)
        self.arm.remove_object(self.name)
        why = []
        for number, (frame, grip, start) in enumerate(
                grips(centre, self.cube.turn, FINGERTIP, TIP_CLEARANCE, APPROACH), start=1):
            try:
                facts = self.arm.move_pose(hand_at(start, frame), avoid_collisions=True,
                                           then_line_to=hand_at(grip, frame))
            except NoPlan as error:
                why.append(f'grip {number}: {error}')
                continue
            self.tilted, self.held_yaw = (frame, grip, start, a), 0.0
            facts = {'tilt_deg': round(tilt_deg(self.cube.turn), 1), 'grip': number, **facts}
            if why:
                facts['passed_over'] = why
            return facts
        self.arm.add_cube(self.name, self.cube, CUBE_SIZE)
        raise NoPlan('; '.join(why))

    def first_that_plans(self, yaws, x, y, down_to, above=None):
        """
        Go above (x, y), to `above` or APPROACH over `down_to`, with the first of `yaws` it can.

        At (0.49, -0.23) a hand turned 90 degrees found no posture at all, square it did: a yaw
        that cannot be planned is passed over, as nothing has moved yet. Return it and the facts.
        """
        why = []
        for yaw in yaws:
            try:
                facts = self.arm.move_hand(x, y, above or down_to + APPROACH, yaw,
                                           then_down_to=down_to)
            except NoPlan as error:
                why.append(f'{round(math.degrees(yaw))} degrees: {error}')
                continue
            if why:
                facts['passed_over'] = why
            return yaw, facts
        raise NoPlan('; '.join(why))

    def descend(self):
        self.arm.remove_object(self.name)       # the fingers are about to surround it
        if self.tilted:
            frame, grip, _, a = self.tilted
            return self.arm.move_pose(hand_at(grip, frame), linear=True, line=a)
        return self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z, self.pick_yaw,
                                  linear=True)

    def grip(self):
        facts = self.arm.close_fingers(CUBE_SIZE)
        self.arm.attach(self.name, self.cube, CUBE_SIZE)
        return facts

    def lift(self):
        if self.tilted:                         # back out the way it came in
            frame, _, start, a = self.tilted
            return self.arm.move_pose(hand_at(start, frame), linear=True, line=a)
        return self.arm.move_hand(self.cube.x, self.cube.y, self.carry_height(self.grip_z),
                                  self.pick_yaw, linear=True)

    def carry_height(self, base_z):
        """
        Return the hand's height to carry the cube at: APPROACH above `base_z`, or higher.

        High enough that the held cube's bottom clears the top of every other cube by CARRY_CLEAR.
        At APPROACH alone, a cube picked from between two stacks two cubes high hung 2 mm below
        their tops, and the carry, the planner's checks missing so small a touch, knocked the
        top cube off one of them.
        """
        tops = [p.z + CUBE_SIZE / 2 for n, p in self.task.cubes().items() if n != self.name]
        clear = max(tops, default=TABLE_TOP) + CARRY_CLEAR + CUBE_SIZE / 2 + HAND_OVER_CENTRE
        return max(base_z + APPROACH, clear)

    def holding(self):
        held, finger_mm = self.task.holding()
        self.rise = self.truth.pose(self.truth_cube).z - self.cube.z
        facts = {'finger_mm': finger_mm, 'rise_mm': round(self.rise * 1000)}
        if not held:
            facts['why'] = 'the fingers hold no cube: it slipped or was never gripped'
        return held, facts

    def carry(self):
        # Set the cube down square to panda_link0, the hand turned to miss the cubes there.
        others = {n: p for n, p in self.task.cubes().items()
                  if n != self.name and n not in self.bases}
        ranked = ranked_yaws(self.x, self.y, -self.held_yaw, self.place_z - FINGERTIP, others)
        self.place_yaw, facts = self.first_that_plans([y for y, _ in ranked], self.x, self.y,
                                                      self.place_z,
                                                      above=self.carry_height(self.place_z))
        touching = dict(ranked)[self.place_yaw]
        return {'place_yaw_deg': round(math.degrees(self.place_yaw)),
                **({'touching': touching} if touching else {}), **facts}

    def lower(self):
        return self.arm.move_hand(self.x, self.y, self.place_z, self.place_yaw, linear=True)

    def release(self):
        return self.let_go()

    def withdraw(self):
        facts = self.arm.move_hand(self.x, self.y, self.place_z + APPROACH, self.place_yaw,
                                   linear=True)
        time.sleep(SETTLE_S)
        # Where it was put down; the camera may not see it under the hand. The next look updates.
        put = Pose(self.x, self.y, self.bottom_z + CUBE_SIZE / 2,
                   fold(self.place_yaw + self.held_yaw))
        self.arm.add_cube(self.name, put, CUBE_SIZE)
        if self.task.camera:
            self.task.report_moved(self.name, put)
        return facts

    def not_held(self):
        held, finger_mm = self.task.holding()
        return not held, {'finger_mm': finger_mm}

    def put_down(self):
        """
        Put the held cube back where it was picked from: free a moment ago, and within reach.

        It used to go straight down to the table from wherever the hand was; right after a lift
        that was onto the tower the cube had come off, which the controller aborted after
        pushing the cube off the tower.
        """
        if self.cube is None:
            return self.set_down_free()
        if self.tilted:
            frame, grip, start, a = self.tilted
            self.arm.move_pose(hand_at(start, frame), then_line_to=hand_at(grip, frame))
            return self.arm.move_pose(hand_at(grip, frame), linear=True, line=a)
        self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z + APPROACH, self.pick_yaw,
                           then_down_to=self.grip_z)
        return self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z, self.pick_yaw,
                                  linear=True)

    def set_down_free(self):
        """
        Set a cube held from before this task down on a free spot of the table.

        Where it came from is unknown: this task picked nothing. Opened where the hand is, at
        ready, it would fall half a metre onto the table.
        """
        goals = [tuple(self.job.to)] if self.job.to else []
        spot = free_spot((0.50, 0.0), self.task.cube_poses(),
                         keep_off=goals + self.task.reserved)
        if spot is None:
            raise RuntimeError('no free spot on the table to set the held cube down')
        grip_z = TABLE_TOP + TIP_CLEARANCE + FINGERTIP
        self.arm.move_hand(*spot, grip_z + APPROACH, 0.0, then_down_to=grip_z)
        facts = self.arm.move_hand(*spot, grip_z, 0.0, linear=True)
        return {'set_down_at': [round(v, 3) for v in spot], **(facts or {})}

    def leave_it(self):
        """Put down failed: open the fingers where the hand is, rather than stay stuck there."""
        return {'why': 'could not put it back: left where the hand is'}

    def let_go(self):
        facts = self.arm.open_fingers(GRIP_OPENING / 2)
        self.arm.detach(self.name)
        self.arm.remove_object(self.name)       # still between the fingers until the hand is away
        return facts

    def to_ready(self):
        """
        Go to ready, first straight out from among the cubes.

        Left low with a finger on a cube, the arm was in collision in MoveIt's scene, and no
        path to ready was planned from there: the robot stayed stuck.
        """
        stuck = {}
        try:
            if self.tilted:     # back out the way it came in
                frame, _, start, a = self.tilted
                self.arm.move_pose(hand_at(start, frame), linear=True, line=a)
            elif self.arm.hand_pose().position.z < CLEAR_Z:
                self.arm.rise(CLEAR_Z - self.arm.hand_pose().position.z)
        except RuntimeError as error:       # ready is still tried, from where the hand is
            stuck = {'unstick_failed': str(error)}
        return {**stuck, **self.arm.move_ready()}


def moved(before: Pose, after: Pose):
    if before is None:
        return 0.0
    return ((before.x - after.x) ** 2 + (before.y - after.y) ** 2
            + (before.z - after.z) ** 2) ** 0.5


def judge(task, target, bottom_z, rise, final: Pose, base_moved, seconds, failure):
    error_xy = final.distance_xy(*target)
    error_z = final.z - (bottom_z + CUBE_SIZE / 2)
    placed = (not failure and error_xy <= PLACED_XY and abs(error_z) <= PLACED_Z
              and base_moved <= BASE_MOVED)
    return Result(
        label=task.label, cube=task.cube, goal=task.goal(), held=rise >= LIFTED_Z, placed=placed,
        error_xy_mm=round(error_xy * 1000, 1), error_z_mm=round(error_z * 1000, 1),
        base_moved_mm=round(base_moved * 1000, 1),
        final=[round(final.x, 4), round(final.y, 4), round(final.z, 4)],
        seconds=round(seconds, 1), error=failure,
    )


def plan_shape(task: PickPlace, args):
    """Plan the shape from where the robot sees the cubes now; raise ShapeError if it cannot."""
    if task.camera:
        task.arm.move_ready()                   # the arm out of the camera's view
        cleared = time.monotonic()
        task.look_request.publish(Empty())
        if args.shape == 'drawing':             # its cubes are chosen from what is seen
            end = cleared + 10.0
            while time.monotonic() < end and not task.seen.fresh_since(cleared):
                task.seen.refresh(0.2)
            task.seen.refresh()
        else:
            hidden = task.seen.wait_since(args.cubes.split(','), cleared)
            if hidden:  # a plan of tasks needs no poses but the bases': it went on seeing nothing
                raise ShapeError(f'the camera does not see {", ".join(hidden)}')
    now = now_of(task)
    if args.shape == 'stacks':                  # each colour's tower on its cubes' side
        args.cubes = ','.join(by_side(args.cubes.split(','), now, args.along))
    grid = getattr(args, 'grid', None)
    # A cube the arm cannot reach is found now, not at its task with the shape half built: one
    # dropped 0.27 m from the base had no posture where the line down to it starts.
    start = FINGERTIP + TIP_CLEARANCE - CUBE_SIZE / 2 + APPROACH
    unreachable = set()
    for _ in range(4):
        if args.shape == 'drawing':     # the cubes are the robot's to choose: those it reaches
            usable = {n: xy for n, xy in now.items() if n not in unreachable}
            args.cubes = ','.join(drawing_cubes(grid, usable))
        out_of_reach = [name for name in args.cubes.split(',') if name in now
                        and not task.arm.reachable(task.seen.pose(name), start)]
        if not out_of_reach:
            break
        if args.shape != 'drawing':
            raise ShapeError(f'the arm cannot reach {", ".join(out_of_reach)}')
        unreachable.update(out_of_reach)
    else:
        raise ShapeError(f'the arm cannot reach {", ".join(sorted(unreachable))}')
    if args.where == 'free':                    # the robot picks where the shape stands
        at = free_place(args.shape, args.cubes.split(','), args.along, now, height=args.height,
                        grid=grid)
        if at is None:
            raise ShapeError('no free place on the table for it')
        args.to = [round(at[0], 3), round(at[1], 3)]
        print(f'the {args.shape} goes at ({args.to[0]}, {args.to[1]}), the free place nearest '
              'the middle', flush=True)
    try:
        return plan(args.shape, args.cubes.split(','), args.to, args.along, now,
                    height=args.height, grid=grid)
    except KeyError as error:
        raise ShapeError(f'no cube called {error}') from None


def build_shape(task: PickPlace, truth: Truth, args, record=lambda result: None,
                stop=lambda: False, planned=lambda: None):
    """
    Plan the shape, build it cube by cube, and judge it; return (built, results, spots, why).

    The cubes go down in any order their waits allow, the one free to grip first, and building
    stops at the first task that fails (`why`: its reason, as the robot knows it), or when `stop`
    turns true between two cubes (the user stopped the robot). `built` and
    `spots` are by Isaac's truth, for the record; each task's result goes to `record` as it ends.
    `planned` is called once the plan has passed, before the first cube moves.
    """
    try:
        tasks = plan_shape(task, args)
    except ShapeError as error:
        return False, [], [], f'cannot build the {args.shape}: {error}'
    planned()
    jobs = [Task(**entry) for entry in tasks]
    grid = getattr(args, 'grid', None)
    final = expected(args.shape, args.cubes.split(','), args.to, args.along, args.height, grid)
    task.reserved = [spot[:2] for spot in final.values()]
    print('plan: ' + '; '.join(f'{j.cube} {j.goal()}' for j in jobs), flush=True)
    waits = waits_for(args.shape, args.cubes.split(','), args.to, args.along, now_of(task),
                      args.height, grid)
    results, done, why = [], set(), ''
    laid = {}       # where each picture's cube was put down and checked: the robot's own record
    while jobs:
        if stop():
            why = f'stopped by the user, {len(done)} of {len(done) + len(jobs)} cubes laid'
            break
        job = next_job(task, jobs, waits, done)
        jobs.remove(job)
        if grid:        # beside its neighbours where they are now, not where the grid has them
            job.to = [round(v, 4) for v in beside(final[job.cube],
                                                  placed_now(task, final, done, laid))]
        results.append(task.run(job))
        record(results[-1])
        # A picture's cubes are 1 mm apart, less than the camera's and the placing's errors
        # together: a cube lowered beside another caught its edge, turned between the fingers
        # and fell 33 mm off when let go, and the tree, its moves all done, counted it placed.
        # So the camera checks each one; one that is off, or would not go down, goes again a
        # millimetre further from its neighbours each time.
        extra, misplaced = 0, ''
        while grid and (not results[-1].error or results[-1].failed_at == 'lower'):
            off = None if results[-1].error else seen_off(task, job.cube, job.to)
            if off is not None and off <= PLACED_OFF:
                misplaced = ''
                laid[job.cube] = tuple(job.to)
                break
            misplaced = (f'{job.cube} would not go down into its cell' if off is None else
                         f'{job.cube} came to rest {off * 1000:.0f} mm from its cell')
            record({'cube': job.cube, 'checked': misplaced})
            extra += 1
            if extra > NUDGE_TRIES or stop():
                break
            first = beside(final[job.cube], placed_now(task, final, done, laid))
            spot = nudged(first, [now for _, now in placed_now(task, final, done, laid)],
                          extra * NUDGE)
            job = Task(f'{job.label}+{extra}mm', job.cube, to=[round(v, 4) for v in spot])
            print(f'{misplaced}: again, {extra} mm further from its neighbours', flush=True)
            results.append(task.run(job))
            record(results[-1])
        done.add(job.cube)
        if misplaced and not results[-1].error:
            why = f'{misplaced}, {NUDGE_TRIES} mm further from its neighbours too'
            break
        if results[-1].error:       # the robot's own verdict: its tree failed
            why = f'{job.cube} {job.goal()} failed at {results[-1].failed_at}: {results[-1].error}'
            print(f'stopped: {job.label} failed, and the rest of the shape would stand on it',
                  flush=True)
            break
        task.keep.add(job.cube)     # in place: not to be moved out of the way later
    task.keep.clear()
    task.reserved = []
    spots = judge_shape(truth, args)
    return all(s['there'] for s in spots), results, spots, why


def placed_now(task, final, done, laid):
    """
    Return (grid spot, where it is now) of every cube of the shape put down.

    Where it is now: where the robot put it (`laid`; placing is good to 0.2 mm), unless the camera
    sees it more than PUSHED from there, moved since. The camera alone was 1.1 to 1.3 mm off for a
    cube 1 mm from another, and the next cube, set by it, came down on that one.
    """
    poses = task.cubes()
    now = []
    for c in done:
        seen = (poses[c].x, poses[c].y) if c in poses else None
        own = laid.get(c)
        if own is None or (seen is not None and math.dist(seen, own) > PUSHED):
            own = seen
        if own is not None:
            now.append((final[c], own))
    return now


def seen_off(task, name, spot):
    """
    Return how far (m) the camera sees cube `name` from `spot` (x, y); infinity if not seen.

    The arm goes out of the camera's view first. The robot tells the camera where it put each
    cube (cube_moved); a cube that fell a few cm from there and is seen alone nearby keeps its
    name (cube_tracker), so it is found here.
    """
    if not task.camera:
        pose = task.seen.pose(name)
        return math.dist((pose.x, pose.y), spot[:2])
    task.arm.move_ready()
    cleared = time.monotonic()
    task.look_request.publish(Empty())
    if task.seen.wait_since([name], cleared):
        return math.inf
    task.seen.refresh()
    pose = task.seen.pose(name)
    return math.dist((pose.x, pose.y), spot[:2])


def now_of(task):
    """Where the robot believes each cube is: (x, y, level), level 0 on the table."""
    return {name: (p.x, p.y, max(0, round((p.z - TABLE_TOP - CUBE_SIZE / 2) / CUBE_SIZE)))
            for name, p in task.cubes().items()}


def next_job(task, jobs, waits, done):
    """
    Return the next task of a shape: the first ready one whose cube has room to be gripped.

    Ready: its cube waits for no cube still to be moved. With none to grip freely, the first.

    In a fixed order, a cube boxed in by cubes of the shape still to come was tried first, and
    making room for it failed where taking those cubes first would have made it.
    """
    ready = [j for j in jobs if waits.get(j.cube, set()) <= done] or jobs
    for job in ready:
        cube = task.seen.pose(job.cube)
        grip_z = cube.z - CUBE_SIZE / 2 + TIP_CLEARANCE
        others = {n: p for n, p in task.cubes().items() if n != job.cube}
        if tilt_deg(cube.turn) >= FLAT_DEG or not ranked_yaws(cube.x, cube.y, cube.yaw, grip_z,
                                                              others)[0][1]:
            return job
    return ready[0]


def judge_shape(truth: Truth, args):
    """Return, per spot of the shape, whether a true cube of the right colour stands there."""
    colours = ('red', 'green', 'blue', 'yellow')
    cubes = {f: p for f, p in truth.poses().items() if f.split('_')[0] in colours}
    spots = []
    for name, (x, y, level) in expected(args.shape, args.cubes.split(','), args.to, args.along,
                                        args.height, getattr(args, 'grid', None)).items():
        z = TABLE_TOP + CUBE_SIZE / 2 + level * CUBE_SIZE
        same = [p for f, p in cubes.items() if f.split('_')[0] == name.split('_')[0]]
        nearest = min(same, key=lambda p: math.dist((p.x, p.y, p.z), (x, y, z)))
        off_xy, off_z = nearest.distance_xy(x, y), nearest.z - z
        spots.append({'cube': name, 'spot': [round(x, 3), round(y, 3), level],
                      'off_xy_mm': round(off_xy * 1000, 1), 'off_z_mm': round(off_z * 1000, 1),
                      'there': off_xy <= PLACED_XY and abs(off_z) <= PLACED_Z})
    return spots


def load_tasks(args):
    if args.tasks != NONE:
        return [Task(**entry) for entry in yaml.safe_load(pathlib.Path(args.tasks).read_text())]
    if args.onto != NONE:       # one cube, or two to bridge: onto:=red_1,blue_1
        bases = args.onto.split(',')
        return [Task('t1', args.cube, onto=bases[0] if len(bases) == 1 else bases)]
    return [Task('t1', args.cube, to=list(args.to))]


def summary(results, source):
    held = sum(r.held for r in results)
    placed = sum(r.placed for r in results)
    lines = [f'# Pick and place: {source}', '',
             f'{placed} / {len(results)} placed, {held} / {len(results)} held', '',
             '| task | cube | goal | held | placed | off target (mm) | height (mm) '
             '| cube below moved (mm) | time (s) | failed at |',
             '|---|---|---|---|---|---|---|---|---|---|']
    lines += [f'| {r.label} | {r.cube} | {r.goal} | {"yes" if r.held else "no"} '
              f'| {"yes" if r.placed else "no"} | {r.error_xy_mm} | {r.error_z_mm} '
              f'| {r.base_moved_mm if r.goal.startswith("on") else ""} | {r.seconds} '
              f'| {r.failed_at} |' for r in results]
    failed = [r for r in results if not r.placed]
    if failed:
        lines += ['', '## Steps of the tasks that failed', '']
        for r in failed:
            lines += ['```'] + [Step(**step).line(r.label) for step in r.steps] + ['']
            lines += r.tree.splitlines() + ['```', '']
    return '\n'.join(lines) + '\n'


def shape_table(spots, built):
    lines = ['', f'## Shape: {"built" if built else "not built"}', '',
             '| cube | spot (x, y, level) | off (mm) | height off (mm) | there |',
             '|---|---|---|---|---|']
    lines += [f'| {s["cube"]} | {s["spot"]} | {s["off_xy_mm"]} | {s["off_z_mm"]} '
              f'| {"yes" if s["there"] else "no"} |' for s in spots]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument('--tasks', default=NONE, help='YAML list of tasks; overrides the rest')
    parser.add_argument('--cube', default='red_1')
    parser.add_argument('--to', nargs=2, type=float, default=[0.35, -0.05], metavar=('X', 'Y'))
    parser.add_argument('--onto', default=NONE, help='put the cube on this one instead')
    parser.add_argument('--shape', default=NONE, help=f'build a shape: {", ".join(KINDS)}; '
                        'with --cubes, centred at --to')
    parser.add_argument('--cubes', default=NONE, help='its cubes in building order')
    parser.add_argument('--along', default='y', choices=['x', 'y'], help='the axis its rows run')
    parser.add_argument('--height', type=int, default=0,
                        help='cubes a tower of stacks holds; 0: one tower per colour')
    parser.add_argument('--grid', default=None,
                        help='drawing: its rows, comma separated, e.g. R.G,.B. (see drawing.py)')
    parser.add_argument('--where', default='given', choices=['given', 'free'],
                        help='the shape at --to, or at a free place the robot finds')
    parser.add_argument('--until', default=NONE, help='halt after this step, e.g. lift')
    parser.add_argument('--out', default='results')
    parser.add_argument('--source', default='camera', choices=['camera', 'truth'],
                        help="where the cubes are taken from: the camera's /cube_poses or Isaac")
    args, _ = parser.parse_known_args()
    args.grid = args.grid.split(',') if args.grid and args.grid != NONE else None
    rclpy.init()
    io = Node('pick_place_io')
    truth = Truth(io)
    seen = None
    if args.source == 'camera':
        seen = Truth(io, 'cube_poses', also='cube_poses_remembered')
    until = args.until if args.until != NONE else ''
    task = PickPlace(Arm(io, MoveItPy(node_name='pick_place')), truth, until, seen)
    jobs = load_tasks(args) if args.shape == NONE else []      # a shape's: once it is seen
    # A fixed 2 s wait at times ended before the first truth message came (KeyError: 'red_cube').
    # With the camera, the cubes are waited for in `look`, once the arm is out of the way: the
    # last task leaves the hand over the cube it put down, hiding it and those around it.
    cubes = {job.cube for job in jobs} | {base for job in jobs for base in job.bases()}
    if args.shape != NONE:
        cubes = set(args.cubes.split(','))
    missing = truth.wait_for({HAND_FRAME} | (cubes if seen is None else set()))
    if missing:
        print(f'no true pose of {", ".join(missing)} on /isaac_truth_tf: is Isaac playing, and '
              f'has isaac/setup_scene.py run?', flush=True)
        os._exit(1)        # not SystemExit: the MoveItPy crash on teardown swallowed its message
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'pick_place-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}'

    def record(result):
        # A task's Result, or a note of build_shape's (a cube checked with the camera).
        entry = asdict(result) if hasattr(result, '__dataclass_fields__') else result
        with path.with_suffix('.jsonl').open('a') as f:    # saved as it goes, see the end
            f.write(json.dumps(entry) + '\n')
        print(json.dumps(entry), flush=True)

    if args.shape != NONE:
        built, results, spots, why = build_shape(task, truth, args, record)
        if why:
            print(why, flush=True)
        source = f'{args.shape} of {args.cubes} at ({args.to[0]}, {args.to[1]})'
        text = summary(results, source) + shape_table(spots, built)
        print(json.dumps({'shape': args.shape, 'built': built, 'spots': spots}), flush=True)
    else:
        results = []
        for job in jobs:
            results.append(task.run(job))
            record(results[-1])
        text = summary(results, args.tasks if args.tasks != NONE else 'single task')
    path.with_suffix('.md').write_text(text)
    print(f'Wrote {path}.jsonl and .md', flush=True)
    # MoveItPy crashes the process while it is torn down (segfault, after the work is done and
    # saved), whichever order it and rclpy are shut down in. End the process directly instead.
    os._exit(0)


if __name__ == '__main__':
    main()
