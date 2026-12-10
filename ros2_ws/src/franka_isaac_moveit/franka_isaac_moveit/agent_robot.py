"""
The language model's tools carried out by the robot: what the user asks, done in Isaac Sim.

RobotTable answers see, move and build (agent.py) with the camera and the behaviour tree: see
looks with the arm out of the way and lists the robot's world model; move runs one pick-and-place
task; build plans and builds a shape (shape_build.build_shape). What goes back to the model is
the robot's own knowledge: done, or why its tree failed. Isaac's truth only goes into the record,
results/agent_robot-<time>.jsonl, every task's steps with it.

The boundary: this module reads the command (or a case of eval/agent_commands.yaml), the
camera's colour image and the cube poses the robot believes. move refuses a cube see does not
list; look refuses an image taken before the arm has been still FRESH_S.

Run it through the launch file, which hands MoveIt's settings to this node:

    ros2 launch franka_isaac_moveit agent.launch.py command:="stack the red cubes"
"""
import argparse
from dataclasses import asdict
import datetime
import functools
import json
import math
import os
import pathlib
import time
from types import SimpleNamespace

import cv2
from cv_bridge import CvBridge
from franka_isaac_moveit import agent
from franka_isaac_moveit.agent_eval import check
from franka_isaac_moveit.arm import Arm, TABLE_TOP
from franka_isaac_moveit.measures import CUBE_SIZE
from franka_isaac_moveit.pick_place import CAMERA_FRAME, PickPlace
from franka_isaac_moveit.shape_build import build_shape, now_of
from franka_isaac_moveit.task import Task
from franka_isaac_moveit.tilted import FLAT_DEG, tilt_deg
from franka_isaac_moveit.truth import Truth
from moveit.planning import MoveItPy
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Empty
import yaml

LOOK_S = 10.0       # s to wait for the camera's answer to a look
FRESH_S = 1.0       # s after the arm stops before an image counts, so the arm is out of it
COLOURS = ('red', 'green', 'blue', 'yellow')   # the cubes' colours: other names are not cubes


class RobotTable:
    """agent.py's table, carried out by the robot."""

    def __init__(self, task: PickPlace, truth: Truth, record):
        self.task, self.truth, self.record = task, truth, record
        self.count = 0
        self.stop = lambda: False   # true: the user stopped the robot, between two cubes
        self.started = lambda: None  # told when a shape's or a picture's plan has passed
        self.frame = None           # the latest colour image and when it came (monotonic)
        task.arm.node.create_subscription(
            Image, 'camera/rgb', lambda msg: setattr(self, 'frame', (msg, time.monotonic())), 2)

    def look(self):
        """
        Return the overhead camera's image as a PNG, the arm out of view, turned as the user sees.

        The camera's image runs x (away from the robot) left to right and y (the robot's left)
        bottom to top; turned a quarter clockwise, the far side from the user is at the top and
        the user's left at the left, as in a picture given to draw.
        """
        self.task.arm.move_ready()
        cleared = time.monotonic() + FRESH_S
        end = cleared + LOOK_S
        while time.monotonic() < end and (self.frame is None or self.frame[1] < cleared):
            self.task.seen.refresh(0.1)
        if self.frame is None or self.frame[1] < cleared:
            return 'no image from the camera'
        rgb = CvBridge().imgmsg_to_cv2(self.frame[0], 'rgb8')
        turned = np.ascontiguousarray(np.rot90(rgb, -1))
        return cv2.imencode('.png', cv2.cvtColor(turned, cv2.COLOR_RGB2BGR))[1].tobytes()

    def see(self):
        """Look with the arm out of the way, and list every cube the robot believes in."""
        self.task.arm.move_ready()
        cleared = time.monotonic()
        self.task.look_request.publish(Empty())
        end = cleared + LOOK_S
        while time.monotonic() < end and not self.task.seen.fresh_since(cleared):
            self.task.seen.refresh(0.2)
        self.task.seen.refresh()                    # the remembered cubes come just after
        self.task.seen.forget_unheard_since(cleared)
        now = now_of(self.task)
        lines = []
        for name, (x, y, level) in sorted(now.items()):
            if name == CAMERA_FRAME:
                continue
            pose = self.task.seen.pose(name)
            kind = 'colour unknown, under another cube' if name.startswith('unknown') else \
                name.split('_')[0]
            tilted = tilt_deg(pose.turn)
            lean = f', tilted {tilted:.0f} degrees' if tilted >= FLAT_DEG else ''
            lines.append(f'{name}: {kind}, x {x:.2f}, y {y:.2f}, level {level}{lean}')
        return '\n'.join(lines) or 'no cubes seen'

    def move(self, cube, onto, to):
        self.count += 1
        if cube not in self.task.cubes():
            return f'no cube called {cube}: call see for the names'
        job = Task(f'move{self.count}', cube, to=to,
                   onto=(onto[0] if len(onto) == 1 else onto) if onto else None)
        result = self.task.run(job)
        self.record(result)
        if result.error:
            return f'could not: {result.error} (failed at {result.failed_at})'
        return f'done: {cube} moved {job.goal()}'

    def draw(self, picture, at):
        self.count += 1
        args = SimpleNamespace(shape='drawing', cubes='', grid=picture, to=at or [0.0, 0.0],
                               along='y', height=0, where='given' if at else 'free')
        before = dict(now_of(self.task))
        built, results, spots, why = build_shape(self.task, self.truth, args, self.record,
                                                 self.stop, self.started)
        # Where each cube laid came from, level too, in the order laid: clear() puts them back
        # in reverse, one taken off a stack back onto it.
        self.last_picture = [(r.cube, before[r.cube]) for r in results
                             if not r.error and r.cube in before]
        self.record({'drawing': picture, 'cubes': args.cubes, 'built_by_truth': built,
                     'spots': spots})
        if why:
            return why.replace('cannot build the drawing', 'cannot draw it')
        count = len(args.cubes.split(','))
        return f'done: a picture of {count} cubes at ({args.to[0]}, {args.to[1]})'

    def clear(self):
        """
        Put the last picture's cubes back where they came from, the last laid first.

        Taken off in reverse, each cube has its remaining neighbours on one axis, as when it was
        laid, so the fingers fit.
        """
        picture = getattr(self, 'last_picture', None)
        if not picture:
            return 'there is no picture to clear'
        for done, (name, spot) in enumerate(reversed(picture)):
            if self.stop():
                self.last_picture = picture[:len(picture) - done]
                return f'stopped by the user, {done} of {len(picture)} cubes put back'
            self.count += 1
            # Taken from the top of a stack: back onto the cube now under that spot, since a
            # move to the table spot would set it down on that cube.
            below = [n for n, (x, y, level) in now_of(self.task).items()
                     if spot[2] and level == spot[2] - 1 and n != name
                     and math.dist((x, y), spot[:2]) < CUBE_SIZE / 2]
            job = (Task(f'clear{self.count}', name, onto=below[0]) if below else
                   Task(f'clear{self.count}', name, to=list(spot[:2])))
            result = self.task.run(job)
            self.record(result)
            if result.error:
                return f'could not put {name} back: {result.error}'
        self.last_picture = None
        return f'done: the {len(picture)} cubes of the picture are back where they came from'

    def build(self, shape, cubes, height, at, along):
        self.count += 1
        args = SimpleNamespace(shape=shape, cubes=','.join(cubes), to=at or [0.0, 0.0],
                               along=along, height=height or 0,
                               where='given' if at else 'free')
        built, results, spots, why = build_shape(self.task, self.truth, args, self.record,
                                                 self.stop, self.started)
        self.record({'shape': shape, 'cubes': cubes, 'built_by_truth': built, 'spots': spots})
        if why:
            return why
        return f'done: {shape} of {", ".join(cubes)} at ({args.to[0]}, {args.to[1]})'


def truth_cubes(truth):
    """Where Isaac's cubes truly are: name -> [x, y, level], level 0 on the table."""
    return {name: [p.x, p.y, max(0, round((p.z - TABLE_TOP - CUBE_SIZE / 2) / CUBE_SIZE))]
            for name, p in truth.poses().items() if name.split('_')[0] in COLOURS}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument('command', nargs='?', default='none')
    parser.add_argument('--case', default='none',
                        help='a case of eval/agent_commands.yaml: its command, judged by its '
                             "checks on Isaac's truth")
    parser.add_argument('--cases', default='eval/agent_commands.yaml')
    args, _ = parser.parse_known_args()
    return args


def load_case(args):
    """Return the case the arguments name, or None when they name none."""
    if args.case == 'none':
        return None
    spec = yaml.safe_load(pathlib.Path(args.cases).read_text(encoding='utf-8'))
    return next(c for c in spec['cases'] if c['label'] == args.case)


def start_robot():
    """Start ROS and the robot; return its pick-and-place task and Isaac's truth."""
    rclpy.init()
    io = Node('agent_io')
    truth = Truth(io)
    seen = Truth(io, 'cube_poses', also='cube_poses_remembered')
    task = PickPlace(Arm(io, MoveItPy(node_name='pick_place')), truth, '', seen)
    return task, truth


def append_record(path, entry):
    entry = asdict(entry) if hasattr(entry, '__dataclass_fields__') else entry
    with path.open('a') as f:
        f.write(json.dumps(entry) + '\n')


def judge_case(case, truth, run):
    """Judge the case on where the cubes truly are, as on the fake table, and write the verdict."""
    time.sleep(1.0)
    truth.refresh(1.0)
    after = truth_cubes(truth)
    failed = [c for c in case['checks'] if not check(c, after, run.before)]
    if run.answer.startswith('stopped'):
        failed.append('finished by itself')
    verdict = {'case': run.label, 'command': run.command, 'passed': not failed,
               'failed_checks': failed, 'answer': run.answer, 'tool_calls': len(run.calls),
               'seconds': run.seconds, 'usage': agent.USAGE, 'record': str(run.path),
               'judge': getattr(check, 'last_guess', None)}
    with (run.path.parent / 'agent_live.jsonl').open('a') as f:
        f.write(json.dumps(verdict) + '\n')
    print(f'{run.label}: {"PASS" if not failed else "FAIL " + str(failed)} in {run.seconds} s'
          + (f'; a blind judge sees: {verdict["judge"]}' if verdict['judge'] else ''),
          flush=True)


def main():
    args = parse_args()
    case = load_case(args)
    command = case['command'] if case else (
        args.command if args.command != 'none' else 'stack the red cubes')
    task, truth = start_robot()
    out = pathlib.Path('results')
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'agent_robot-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}.jsonl'
    record = functools.partial(append_record, path)
    truth.wait_for({'panda_hand'})
    truth.refresh(1.0)
    before = truth_cubes(truth)
    record({'command': command, 'case': args.case, 'model': agent.MODEL})
    start = time.monotonic()
    answer, calls = agent.run(command, RobotTable(task, truth, record))
    seconds = round(time.monotonic() - start, 1)
    # Ready at the end: out of the camera's view, and where the controller holds the arm when
    # setup_scene.py next puts it at ready without MoveIt restarting.
    try:
        task.arm.move_ready()
    except RuntimeError as error:
        print(f'not back at ready: {error}', flush=True)
    record({'answer': answer, 'calls': calls, 'seconds': seconds, 'usage': agent.USAGE})
    print(f'answer: {answer}\n{len(calls)} tool calls in {seconds:.0f} s; record in {path}',
          flush=True)
    if case:
        judge_case(case, truth, SimpleNamespace(
            label=args.case, command=command, before=before, answer=answer, calls=calls,
            seconds=seconds, path=path))
    os._exit(0)         # MoveItPy crashes the process while it is torn down; see pick_place


if __name__ == '__main__':
    main()
