"""
Pick cubes up and put them down elsewhere, then check in Isaac where they really ended up.

A task moves a cube to a spot on the table (to: [x, y]) or onto another cube (onto: name). The
robot plans from the camera's cube poses (--source camera) or from Isaac's ground truth (--source
truth). Every task is judged against Isaac's truth and written to results/pick_place-<time>.jsonl
the moment it ends, with a summary in the matching .md. Run it through the launch file, which
hands MoveIt's settings to this node:

    ros2 launch franka_isaac_moveit pick_place.launch.py tasks:=eval/pick_place.yaml
    ros2 launch franka_isaac_moveit pick_place.launch.py cube:=red_1 x:=0.35 y:=-0.05
    ros2 launch franka_isaac_moveit pick_place.launch.py shape:=tower cubes:=red_1,blue_1

A shape (shapes.py) is planned from what the robot sees with the arm out of the way, built task
by task, stopped at the first task that fails, and judged as a whole: is there a cube of the
right colour at every spot of the shape, by Isaac's truth.

Boundary: reads the command line, a YAML task list (--tasks), Isaac's truth on /isaac_truth_tf,
and the camera's cube_poses and cube_poses_remembered. A task entry with a key Task lacks is
refused. With no true pose of the hand, or of a named cube when planning from the truth, the node
exits. A cube to move that the camera does not see fails its task; a shape with a cube unseen or
out of the arm's reach is not built.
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
from franka_isaac_moveit.grasp import fold
from franka_isaac_moveit.measures import CUBE_SIZE, PLACED_XY, PLACED_Z
from franka_isaac_moveit.moves import Moves
from franka_isaac_moveit.shape_build import build_shape
from franka_isaac_moveit.shapes import KINDS
from franka_isaac_moveit.steps import Step, Steps, Stop
from franka_isaac_moveit.task import Task
from franka_isaac_moveit.task_tree import picture, run as run_tree, task_tree
from franka_isaac_moveit.tilted import lying_yaw, rotation, tilt_deg
from franka_isaac_moveit.truth import Pose, Truth
from geometry_msgs.msg import TransformStamped
from moveit.planning import MoveItPy
from py_trees.common import Status
import rclpy
from rclpy.node import Node
from std_msgs.msg import Empty
from tf2_msgs.msg import TFMessage
import yaml

BASE_MOVED = 0.005      # m: stacking fails if the cube underneath was pushed further than this
LIFTED_Z = 0.05         # m: the cube must rise at least this far with the hand to count as held
# m per finger: holding a cube, each finger rests on a face, 25.5 to 26.1 mm out (measured); with
# nothing between them they close on to their target, 15 mm (see Arm.close_fingers). Opening for
# a grip they pass 28.7 mm on the way to 31 mm, so the upper bound stays below that.
HOLDING = (CUBE_SIZE / 2 - 0.005, CUBE_SIZE / 2 + 0.0025)
HAND_FRAME = 'panda_hand'   # the frame the hand's heights and yaws are given in
# their true poses show each finger's way out from the hand (snapshot)
FINGER_FRAMES = ('panda_leftfinger', 'panda_rightfinger')
CAMERA_FRAME = 'overhead_camera'    # published among the cube poses, never a cube
NONE = 'none'           # an unset argument: launch drops empty strings from the command line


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

        Every frame but the camera's, the bin's and the robot's own is a cube, whatever its name.
        The count goes into the record, so a scene planned without its cubes shows there.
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

        Only the hand is waited for: the other frames come in the same messages, and a wait per
        frame would cost 0.3 s each on every step's record.
        """
        hand = self.truth.pose(HAND_FRAME)
        facts = {'hand_mm': [round(v * 1000, 1) for v in (hand.x, hand.y, hand.z)]}
        # Each finger's way out from the hand's middle: shows which finger met a cube first when a
        # grip pushes it aside.
        if hand.turn is not None and all(self.truth.has(f) for f in FINGER_FRAMES):
            out = rotation(hand.turn)[:, 1]
            facts['finger_out_mm'] = [
                round(float(out @ [f.x - hand.x, f.y - hand.y, f.z - hand.z]) * 1000, 1)
                for f in map(self.truth.latest, FINGER_FRAMES)]
        if name:
            cube = self.truth.latest(name)
            # How it lies, too: a cube turned in the fingers (tilted, or not square to the hand)
            # otherwise shows only as a shift of its centre once let go.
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


def shape_table(spots, built):
    lines = ['', f'## Shape: {"built" if built else "not built"}', '',
             '| cube | spot (x, y, level) | off (mm) | height off (mm) | there |',
             '|---|---|---|---|---|']
    lines += [f'| {s["cube"]} | {s["spot"]} | {s["off_xy_mm"]} | {s["off_z_mm"]} '
              f'| {"yes" if s["there"] else "no"} |' for s in spots]
    return '\n'.join(lines) + '\n'


def parse_args():
    """Read the command line; ROS's own arguments, which launch adds, are left aside."""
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
    return args


def wait_for_truth(task, args, jobs):
    """Wait for Isaac's truth of the hand, and of the cubes when planning from it; else exit."""
    # Wait for the truth's first message, not a fixed time, which can end before it comes.
    # With the camera, the cubes are waited for in `look`, once the arm is out of the way: the
    # last task leaves the hand over the cube it put down, hiding it and those around it.
    cubes = {job.cube for job in jobs} | {base for job in jobs for base in job.bases()}
    if args.shape != NONE:
        cubes = set(args.cubes.split(','))
    missing = task.truth.wait_for({HAND_FRAME} | (cubes if not task.camera else set()))
    if missing:
        print(f'no true pose of {", ".join(missing)} on /isaac_truth_tf: is Isaac playing, and '
              f'has isaac/setup_scene.py run?', flush=True)
        os._exit(1)        # not SystemExit: the MoveItPy crash on teardown swallows its message


def results_path(out):
    """Return this run's records' path under folder `out`, without suffix; make the folder."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    return out / f'pick_place-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}'


def recorder(path):
    """Return a function that adds a record to the run's .jsonl as it comes, and prints it."""
    def record(result):
        # A task's Result, or a note of build_shape's (a cube checked with the camera).
        entry = asdict(result) if hasattr(result, '__dataclass_fields__') else result
        with path.with_suffix('.jsonl').open('a') as f:    # saved as it goes, see the end
            f.write(json.dumps(entry) + '\n')
        print(json.dumps(entry), flush=True)
    return record


def run_shape(task, args, record):
    """Build the shape of `args`; return the summary of its tasks and spots."""
    built, results, spots, why = build_shape(task, task.truth, args, record)
    if why:
        print(why, flush=True)
    source = f'{args.shape} of {args.cubes} at ({args.to[0]}, {args.to[1]})'
    text = summary(results, source) + shape_table(spots, built)
    print(json.dumps({'shape': args.shape, 'built': built, 'spots': spots}), flush=True)
    return text


def run_tasks(task, jobs, record):
    """Run the tasks one after another; return their results."""
    results = []
    for job in jobs:
        results.append(task.run(job))
        record(results[-1])
    return results


def main():
    args = parse_args()
    rclpy.init()
    io = Node('pick_place_io')
    truth = Truth(io)
    seen = None
    if args.source == 'camera':
        seen = Truth(io, 'cube_poses', also='cube_poses_remembered')
    until = args.until if args.until != NONE else ''
    task = PickPlace(Arm(io, MoveItPy(node_name='pick_place')), truth, until, seen)
    jobs = load_tasks(args) if args.shape == NONE else []      # a shape's: once it is seen
    wait_for_truth(task, args, jobs)
    path = results_path(args.out)
    record = recorder(path)
    if args.shape != NONE:
        text = run_shape(task, args, record)
    else:
        results = run_tasks(task, jobs, record)
        text = summary(results, args.tasks if args.tasks != NONE else 'single task')
    path.with_suffix('.md').write_text(text)
    print(f'Wrote {path}.jsonl and .md', flush=True)
    # MoveItPy crashes the process while it is torn down (segfault, after the work is done and
    # saved), whichever order it and rclpy are shut down in. End the process directly instead.
    os._exit(0)


if __name__ == '__main__':
    main()
