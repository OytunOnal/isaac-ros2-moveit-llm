"""
Pick cubes up and put them down elsewhere, then check in Isaac where they really ended up.

A task moves a cube to a spot on the table (to: [x, y]) or onto another cube (onto: name). The
cubes' positions come from Isaac's ground truth for now (the camera comes later). Every task is
judged against that truth and written to results/pick_place-<time>.jsonl the moment it ends, with
a summary in the matching .md. Run it through the launch file, which hands MoveIt's settings to
this node:

    ros2 launch franka_isaac_moveit pick_place.launch.py tasks:=eval/pick_place.yaml
    ros2 launch franka_isaac_moveit pick_place.launch.py cube:=red_cube x:=0.35 y:=-0.05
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
from franka_isaac_moveit.steps import Step, Steps, Stop
from franka_isaac_moveit.task_tree import picture, task_tree
from franka_isaac_moveit.truth import Pose, Truth
from moveit.planning import MoveItPy
from py_trees.common import Status
import rclpy
from rclpy.node import Node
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
HELD_GAP = 0.02         # m: a cube this close to where the fingers hold one is in the fingers
HAND_FRAME = 'panda_hand'
NONE = 'none'           # an unset argument: launch drops empty strings from the command line


@dataclass
class Task:
    label: str
    cube: str
    to: list = None     # [x, y] on the table, in panda_link0
    onto: str = None    # or the cube to put it on

    def goal(self):
        return f'on {self.onto}' if self.onto else f'to ({self.to[0]:.2f}, {self.to[1]:.2f})'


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

    def __init__(self, arm: Arm, truth: Truth, until=''):
        self.arm = arm
        self.truth = truth
        self.until = until
        self.steps = None

    def sync_scene(self):
        """Give MoveIt the table and every cube where Isaac has them now."""
        self.arm.add_table()
        for frame in self.truth.frames():
            if frame.endswith('_cube'):
                self.arm.add_cube(frame, self.truth.pose(frame), CUBE_SIZE)

    def is_held(self, name):
        """Tell whether the cube sits between the fingers, where a gripped cube would be."""
        cube, hand = self.truth.pose(name), self.truth.pose(HAND_FRAME)
        gripped_z = hand.z - FINGERTIP - TIP_CLEARANCE + CUBE_SIZE / 2
        return cube.distance_xy(hand.x, hand.y) < HELD_GAP and abs(cube.z - gripped_z) < HELD_GAP

    def lower_held_cube(self, name):
        hand = self.arm.hand_pose().position
        yaw = self.truth.pose(name).yaw
        return self.arm.move_hand(hand.x, hand.y, TABLE_TOP + RELEASE + TIP_CLEARANCE + FINGERTIP,
                                  yaw, linear=True)

    def snapshot(self, name):
        """Where the cube and the hand truly are (Isaac), in mm, for every step record."""
        cube, hand = self.truth.pose(name), self.truth.pose(HAND_FRAME)
        return {'cube_mm': [round(v * 1000) for v in (cube.x, cube.y, cube.z)],
                'hand_mm': [round(v * 1000) for v in (hand.x, hand.y, hand.z)]}

    def run(self, task: Task):
        """Run one task through its behaviour tree (task_tree.py), then judge it in Isaac."""
        start = time.monotonic()
        self.steps = Steps(task.label, lambda: self.snapshot(task.cube), self.until)
        base = self.truth.pose(task.onto) if task.onto else None
        target = (base.x, base.y) if base else tuple(task.to)
        bottom_z = base.z + CUBE_SIZE / 2 if base else TABLE_TOP
        moves = Moves(self, task.cube, target, bottom_z)
        tree = task_tree(moves, self.steps)
        failure = ''
        try:
            self.sync_scene()
            tree.tick_once()
        except Stop as stop:                    # asked to halt here: leave the robot as it is
            failure = f'stopped after {stop}'
        except RuntimeError as error:           # MoveIt's scene could not be set up
            failure = str(error)
        if not failure and tree.children[0].status != Status.SUCCESS:
            failure = self.steps.why() or 'pick and place failed'
        drawing = picture(tree)
        print(drawing, flush=True)
        base_after = self.truth.pose(task.onto) if task.onto else None
        result = judge(task, target, bottom_z, moves.rise, self.truth.pose(task.cube),
                       moved(base, base_after), time.monotonic() - start, failure)
        result.failed_at = self.steps.failed_at()
        result.steps = self.steps.as_list()
        result.tree = drawing
        return result


class Moves:
    """
    The steps and checks of one task, for its behaviour tree: one method per tree node.

    A step returns its facts or raises RuntimeError (no path, or a controller refused); a check
    returns (answer, facts). Heights and the hand's yaw are worked out when their step starts, from
    where Isaac has the cube then.
    """

    def __init__(self, task: PickPlace, name, target, bottom_z):
        self.task, self.arm, self.truth = task, task.arm, task.truth
        self.name = name
        self.x, self.y = target
        self.place_z = bottom_z + RELEASE + TIP_CLEARANCE + FINGERTIP   # hand height to let go
        self.cube = None        # where the cube was when the pick started
        self.grip_z = None
        self.yaw = None         # hand yaw while placing
        self.rise = 0.0         # how far the cube rose with the hand

    def open_fingers(self):
        return self.arm.open_fingers()

    def approach(self):
        self.cube = self.truth.pose(self.name)
        self.cube.yaw = square_yaw(self.cube.yaw)
        self.grip_z = self.cube.z - CUBE_SIZE / 2 + TIP_CLEARANCE + FINGERTIP
        return self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z + APPROACH,
                                  self.cube.yaw, then_down_to=self.grip_z)

    def descend(self):
        self.arm.remove_object(self.name)       # the fingers are about to surround it
        return self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z, self.cube.yaw,
                                  linear=True)

    def grip(self):
        facts = self.arm.close_fingers(CUBE_SIZE)
        self.arm.attach(self.name, self.cube, CUBE_SIZE)
        return facts

    def lift(self):
        return self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z + APPROACH, self.cube.yaw,
                                  linear=True)

    def rose_with_hand(self):
        self.rise = self.truth.pose(self.name).z - self.cube.z
        facts = {'rise_mm': round(self.rise * 1000)}
        if self.rise < LIFTED_Z:
            facts['why'] = 'the cube did not rise with the hand: it slipped or was never gripped'
        return self.rise >= LIFTED_Z, facts

    def carry(self):
        self.yaw = square_yaw(self.truth.pose(self.name).yaw)
        return self.arm.move_hand(self.x, self.y, self.place_z + APPROACH, self.yaw,
                                  then_down_to=self.place_z)

    def lower(self):
        return self.arm.move_hand(self.x, self.y, self.place_z, self.yaw, linear=True)

    def release(self):
        return self.let_go()

    def withdraw(self):
        facts = self.arm.move_hand(self.x, self.y, self.place_z + APPROACH, self.yaw, linear=True)
        time.sleep(SETTLE_S)
        self.arm.add_cube(self.name, self.truth.pose(self.name), CUBE_SIZE)
        return facts

    def not_held(self):
        return not self.task.is_held(self.name), {}

    def put_down(self):
        return self.task.lower_held_cube(self.name)

    def let_go(self):
        facts = self.arm.open_fingers()
        self.arm.detach(self.name)
        self.arm.remove_object(self.name)       # still between the fingers until the hand is away
        return facts

    def to_ready(self):
        return self.arm.move_ready()


def square_yaw(yaw):
    """
    Return the hand yaw to grip a cube turned by `yaw`: within 45 degrees of zero.

    A cube looks the same every 90 degrees, so the hand need not follow its reported yaw round; a
    cube that tipped or spun would otherwise turn the wrist towards its limit for nothing.
    """
    quarter = math.pi / 2
    return yaw - quarter * round(yaw / quarter)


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
    if args.onto != NONE:
        return [Task('t1', args.cube, onto=args.onto)]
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
    parser.add_argument('--cube', default='red_cube')
    parser.add_argument('--to', nargs=2, type=float, default=[0.35, -0.05], metavar=('X', 'Y'))
    parser.add_argument('--onto', default=NONE, help='put the cube on this one instead')
    parser.add_argument('--until', default=NONE, help='halt after this step, e.g. lift')
    parser.add_argument('--out', default='results')
    args, _ = parser.parse_known_args()
    rclpy.init()
    io = Node('pick_place_io')
    truth = Truth(io)
    until = args.until if args.until != NONE else ''
    task = PickPlace(Arm(io, MoveItPy(node_name='pick_place')), truth, until)
    jobs = load_tasks(args)
    # A fixed 2 s wait at times ended before the first truth message came (KeyError: 'red_cube').
    needed = {HAND_FRAME} | {job.cube for job in jobs} | {job.onto for job in jobs if job.onto}
    missing = truth.wait_for(needed)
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
