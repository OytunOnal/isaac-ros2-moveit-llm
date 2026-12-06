"""
The language model's tools carried out by the robot: what the user asks, done in Isaac Sim.

RobotTable answers see, move and build (agent.py) with the camera and the behaviour tree: see
looks with the arm out of the way and lists the robot's world model; move runs one pick-and-place
task; build plans and builds a shape (pick_place.build_shape). What goes back to the model is
the robot's own knowledge: done, or why its tree failed. Isaac's truth only goes into the record,
results/agent_robot-<time>.jsonl, every task's steps with it.

Run it through the launch file, which hands MoveIt's settings to this node, with Isaac's
viewport off (with it on, the model on the same GPU produced no token in two minutes):

    ros2 launch franka_isaac_moveit agent.launch.py command:="stack the red cubes"
"""
from dataclasses import asdict
import datetime
import json
import os
import pathlib
import sys
import time
from types import SimpleNamespace

from franka_isaac_moveit import agent
from franka_isaac_moveit.arm import Arm
from franka_isaac_moveit.pick_place import build_shape, CAMERA_FRAME, now_of, PickPlace, Task
from franka_isaac_moveit.tilted import FLAT_DEG, tilt_deg
from franka_isaac_moveit.truth import Truth
from moveit.planning import MoveItPy
import rclpy
from rclpy.node import Node
from std_msgs.msg import Empty

LOOK_S = 10.0       # s to wait for the camera's answer to a look


class RobotTable:
    """agent.py's table, carried out by the robot."""

    def __init__(self, task: PickPlace, truth: Truth, record):
        self.task, self.truth, self.record = task, truth, record
        self.count = 0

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

    def build(self, shape, cubes, height, at, along):
        self.count += 1
        args = SimpleNamespace(shape=shape, cubes=','.join(cubes), to=at or [0.0, 0.0],
                               along=along, height=height or 0,
                               where='given' if at else 'free')
        built, results, spots, why = build_shape(self.task, self.truth, args, self.record)
        self.record({'shape': shape, 'cubes': cubes, 'built_by_truth': built, 'spots': spots})
        if why:
            return why
        return f'done: {shape} of {", ".join(cubes)} at ({args.to[0]}, {args.to[1]})'


def main():
    command = ' '.join(a for a in sys.argv[1:] if not a.startswith('--ros-args')
                       and not a.startswith('-') and a != 'none') or 'stack the red cubes'
    rclpy.init()
    io = Node('agent_io')
    truth = Truth(io)
    seen = Truth(io, 'cube_poses', also='cube_poses_remembered')
    task = PickPlace(Arm(io, MoveItPy(node_name='pick_place')), truth, '', seen)
    out = pathlib.Path('results')
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'agent_robot-{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}.jsonl'

    def record(entry):
        entry = asdict(entry) if hasattr(entry, '__dataclass_fields__') else entry
        with path.open('a') as f:
            f.write(json.dumps(entry) + '\n')

    truth.wait_for({'panda_hand'})
    record({'command': command, 'model': agent.MODEL})
    start = time.monotonic()
    answer, calls = agent.run(command, RobotTable(task, truth, record))
    record({'answer': answer, 'calls': calls, 'seconds': round(time.monotonic() - start, 1)})
    print(f'answer: {answer}\n{len(calls)} tool calls in {time.monotonic() - start:.0f} s; '
          f'record in {path}', flush=True)
    os._exit(0)         # MoveItPy crashes the process while it is torn down; see pick_place


if __name__ == '__main__':
    main()
