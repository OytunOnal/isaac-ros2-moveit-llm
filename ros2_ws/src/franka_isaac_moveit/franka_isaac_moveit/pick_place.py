"""
Pick cubes up and put them down elsewhere, then check in Isaac where they really ended up.

A task moves a cube to a spot on the table (to: [x, y]) or onto another cube (onto: name). The
cubes' positions come from Isaac's ground truth for now (the camera comes later). Every task is
judged against that truth and written to results/pick_place-<time>.jsonl the moment it ends, with
a summary in the matching .md. Run it through the launch file, which hands MoveIt's settings to
this node:

    ros2 launch franka_isaac_moveit pick_place.launch.py tasks:=eval/pick_place.yaml
    ros2 launch franka_isaac_moveit pick_place.launch.py cube:=red_1 x:=0.35 y:=-0.05
"""
import argparse
from dataclasses import asdict, dataclass
import datetime
import json
import math
import os
import pathlib
import time

from franka_isaac_moveit.arm import Arm, TABLE_TOP
from franka_isaac_moveit.grasp import fold, free_yaws
from franka_isaac_moveit.steps import Step, Steps, Stop
from franka_isaac_moveit.task_tree import picture, task_tree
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
FINGERTIP = 0.128       # m from panda_hand to the end of the fingers (measured in Isaac)
TIP_CLEARANCE = 0.015   # m between the fingertips and the cube's bottom when gripping
APPROACH = 0.10         # m above the grip height: where straight-down moves start and end
RELEASE = 0.0           # m above where the cube would rest when the fingers open: set it down
SETTLE_S = 1.0          # wall-clock wait for a released cube to come to rest
PLACED_XY = 0.01        # m: a cube this close to its target counts as placed
PLACED_Z = CUBE_SIZE / 4  # m: further off in height, it is tilted or not resting where it should
BASE_MOVED = 0.005      # m: stacking fails if the cube underneath was pushed further than this
LIFTED_Z = 0.05         # m: the cube must rise at least this far with the hand to count as held
# m per finger: holding a cube, each finger rests on a face, 25 mm out; with nothing between them
# they close on to their target, 15 mm (see Arm.close_fingers).
HOLDING = (CUBE_SIZE / 2 - 0.005, CUBE_SIZE / 2 + 0.005)
HAND_FRAME = 'panda_hand'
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
        self.steps = None

    def sync_scene(self):
        """
        Give MoveIt the table and every cube where the robot believes they are; count them.

        It once took only names ending in _cube, and after the cubes were renamed red_1... MoveIt
        planned without any of them as obstacles, unnoticed: the count goes into the record.
        """
        self.arm.add_table()
        cubes = {f: p for f, p in self.seen.poses().items()
                 if f != CAMERA_FRAME and not f.startswith('panda')}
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
        """Where the cube and the hand truly are (Isaac), in mm, for every step record."""
        hand = self.truth.pose(HAND_FRAME)
        facts = {'hand_mm': [round(v * 1000) for v in (hand.x, hand.y, hand.z)]}
        if name:
            cube = self.truth.pose(name)
            facts = {'cube_mm': [round(v * 1000) for v in (cube.x, cube.y, cube.z)], **facts}
        return facts

    def cube_poses(self, leave_out=()):
        """Where the robot believes every cube is, but those in `leave_out`."""
        return [pose for name, pose in self.seen.poses().items()
                if name not in leave_out and name != CAMERA_FRAME and not name.startswith('panda')]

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
            tree.tick_once()
        except Stop as stop:                    # asked to halt here: leave the robot as it is
            failure = f'stopped after {stop}'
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
                       time.monotonic() - start, failure or self.steps.why())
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

    def __init__(self, task: PickPlace, job: Task):
        self.task, self.arm, self.truth, self.seen = task, task.arm, task.truth, task.seen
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

    def look(self):
        """With the camera: clear the view, take fresh poses, set MoveIt's scene and the goal."""
        facts = {}
        needed = [self.name] + self.bases
        if self.task.camera:
            start = time.monotonic()
            facts = self.arm.move_ready()               # the arm out of the camera's view
            cleared = time.monotonic()
            self.task.look_request.publish(Empty())
            hidden = self.seen.wait_since(needed, cleared)
            facts.update(clearing_s=round(cleared - start, 1),
                         seeing_s=round(time.monotonic() - cleared, 1))
            if hidden:
                raise RuntimeError(f'the camera does not see {", ".join(hidden)}')
            self.truth_cube = self.task.truth_name(self.name)
            self.truth_bases = [self.task.truth_name(b) for b in self.bases]
            facts['seen_off_mm'] = {n: round(self.seen.pose(n).distance_xy(
                self.truth.pose(t).x, self.truth.pose(t).y) * 1000, 1)
                for n, t in zip(needed, [self.truth_cube] + self.truth_bases)}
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

    def open_fingers(self):
        return self.arm.open_fingers()

    def approach(self):
        self.cube = self.seen.pose(self.name)
        self.grip_z = self.cube.z - CUBE_SIZE / 2 + TIP_CLEARANCE + FINGERTIP
        others = self.task.cube_poses(leave_out=[self.name])
        yaws = free_yaws(self.cube.x, self.cube.y, self.cube.yaw,
                         self.grip_z - FINGERTIP, others)
        if not yaws:
            raise RuntimeError(f'{self.name} has cubes beside it on both axes: the fingers would '
                               'hit one whichever way they grip it')
        self.pick_yaw = yaws[0]
        self.held_yaw = fold(self.cube.yaw - self.pick_yaw)
        facts = self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z + APPROACH,
                                   self.pick_yaw, then_down_to=self.grip_z)
        return {'grip_yaw_deg': round(math.degrees(self.pick_yaw)), **facts}

    def descend(self):
        self.arm.remove_object(self.name)       # the fingers are about to surround it
        return self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z, self.pick_yaw,
                                  linear=True)

    def grip(self):
        facts = self.arm.close_fingers(CUBE_SIZE)
        self.arm.attach(self.name, self.cube, CUBE_SIZE)
        return facts

    def lift(self):
        return self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z + APPROACH, self.pick_yaw,
                                  linear=True)

    def holding(self):
        held, finger_mm = self.task.holding()
        self.rise = self.truth.pose(self.truth_cube).z - self.cube.z
        facts = {'finger_mm': finger_mm, 'rise_mm': round(self.rise * 1000)}
        if not held:
            facts['why'] = 'the fingers hold no cube: it slipped or was never gripped'
        return held, facts

    def carry(self):
        # Set the cube down square to panda_link0, the hand turned to miss the cubes there.
        others = self.task.cube_poses(leave_out=[self.name] + self.bases)
        yaws = free_yaws(self.x, self.y, -self.held_yaw, self.place_z - FINGERTIP, others)
        if not yaws:
            raise RuntimeError(f'({self.x:.3f}, {self.y:.3f}) has cubes beside it on both axes: '
                               'the fingers would hit one whichever way they set it down')
        self.place_yaw = yaws[0]
        facts = self.arm.move_hand(self.x, self.y, self.place_z + APPROACH, self.place_yaw,
                                   then_down_to=self.place_z)
        return {'place_yaw_deg': round(math.degrees(self.place_yaw)), **facts}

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
        self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z + APPROACH, self.pick_yaw,
                           then_down_to=self.grip_z)
        return self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z, self.pick_yaw,
                                  linear=True)

    def let_go(self):
        facts = self.arm.open_fingers()
        self.arm.detach(self.name)
        self.arm.remove_object(self.name)       # still between the fingers until the hand is away
        return facts

    def to_ready(self):
        return self.arm.move_ready()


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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument('--tasks', default=NONE, help='YAML list of tasks; overrides the rest')
    parser.add_argument('--cube', default='red_1')
    parser.add_argument('--to', nargs=2, type=float, default=[0.35, -0.05], metavar=('X', 'Y'))
    parser.add_argument('--onto', default=NONE, help='put the cube on this one instead')
    parser.add_argument('--until', default=NONE, help='halt after this step, e.g. lift')
    parser.add_argument('--out', default='results')
    parser.add_argument('--source', default='camera', choices=['camera', 'truth'],
                        help="where the cubes are taken from: the camera's /cube_poses or Isaac")
    args, _ = parser.parse_known_args()
    rclpy.init()
    io = Node('pick_place_io')
    truth = Truth(io)
    seen = None
    if args.source == 'camera':
        seen = Truth(io, 'cube_poses', also='cube_poses_remembered')
    until = args.until if args.until != NONE else ''
    task = PickPlace(Arm(io, MoveItPy(node_name='pick_place')), truth, until, seen)
    jobs = load_tasks(args)
    # A fixed 2 s wait at times ended before the first truth message came (KeyError: 'red_cube').
    # With the camera, the cubes are waited for in `look`, once the arm is out of the way: the
    # last task leaves the hand over the cube it put down, hiding it and those around it.
    cubes = {job.cube for job in jobs} | {base for job in jobs for base in job.bases()}
    missing = truth.wait_for({HAND_FRAME} | (cubes if seen is None else set()))
    if missing:
        print(f'no true pose of {", ".join(missing)} on /isaac_truth_tf: is Isaac playing, and '
              f'has isaac/setup_scene.py run?', flush=True)
        os._exit(1)        # not SystemExit: the MoveItPy crash on teardown swallowed its message
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'pick_place-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}'
    results = []
    for job in jobs:
        results.append(task.run(job))
        with path.with_suffix('.jsonl').open('a') as f:    # saved as it goes, see the end
            f.write(json.dumps(asdict(results[-1])) + '\n')
        print(json.dumps(asdict(results[-1])), flush=True)
    source = args.tasks if args.tasks != NONE else 'single task'
    path.with_suffix('.md').write_text(summary(results, source))
    print(f'Wrote {path}.jsonl and .md', flush=True)
    # MoveItPy crashes the process while it is torn down (segfault, after the work is done and
    # saved), whichever order it and rclpy are shut down in. End the process directly instead.
    os._exit(0)


if __name__ == '__main__':
    main()
