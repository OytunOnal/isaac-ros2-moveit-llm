"""
Pick a cube up and put it down somewhere else, then check in Isaac where it really ended up.

The cube's position comes from Isaac's ground truth for now (the camera comes later). Each run is
one line in results/pick_place-<time>.jsonl. Run it through the launch file, which hands MoveIt's
settings to this node:

    ros2 launch franka_isaac_moveit pick_place.launch.py cube:=red_cube x:=0.35 y:=-0.05
"""
import argparse
from dataclasses import asdict, dataclass
import datetime
import json
import os
import pathlib
import time

from franka_isaac_moveit.arm import Arm, TABLE_TOP
from franka_isaac_moveit.truth import Pose, Truth
from moveit.planning import MoveItPy
import rclpy
from rclpy.node import Node

CUBE_SIZE = 0.05        # m, as in isaac/setup_scene.py
FINGERTIP = 0.128       # m from panda_hand to the end of the fingers (measured in Isaac)
TIP_CLEARANCE = 0.015   # m between the fingertips and the table when gripping
APPROACH = 0.10         # m above the grip height: where straight-down moves start and end
RELEASE = 0.005         # m above where the cube would rest, when the fingers open
SETTLE_S = 1.0          # wall-clock wait for a released cube to come to rest
PLACED_XY = 0.01        # m: a cube this close to the target counts as placed
LIFTED_Z = 0.05         # m: the cube must rise at least this far with the hand to count as held


@dataclass
class Result:
    cube: str
    target: list
    held: bool
    placed: bool
    error_xy_mm: float
    error_z_mm: float
    final: list
    seconds: float


class PickPlace:

    def __init__(self, arm: Arm, truth: Truth):
        self.arm = arm
        self.truth = truth

    def sync_scene(self):
        """Give MoveIt the table and every cube where Isaac has them now."""
        self.arm.add_table()
        for frame in self.truth.frames():
            if frame.endswith('_cube'):
                self.arm.add_cube(frame, self.truth.pose(frame), CUBE_SIZE)

    def pick(self, name):
        """Grip `name` from above and lift it; return how far it rose with the hand."""
        cube = self.truth.pose(name)
        grip_z = TABLE_TOP + TIP_CLEARANCE + FINGERTIP
        self.arm.open_fingers()
        self.arm.move_hand(cube.x, cube.y, grip_z + APPROACH, cube.yaw)
        self.arm.remove_object(name)            # the fingers are about to surround it
        self.arm.move_hand(cube.x, cube.y, grip_z, cube.yaw, linear=True)
        self.arm.close_fingers()
        self.arm.attach(name, cube, CUBE_SIZE)
        self.arm.move_hand(cube.x, cube.y, grip_z + APPROACH, cube.yaw, linear=True)
        return self.truth.pose(name).z - cube.z

    def place(self, name, x, y, bottom_z=TABLE_TOP):
        """Lower the held cube onto (x, y) so its bottom is at `bottom_z`, and let go."""
        grip_z = bottom_z + RELEASE + TIP_CLEARANCE + FINGERTIP
        yaw = self.truth.pose(name).yaw
        self.arm.move_hand(x, y, grip_z + APPROACH, yaw)
        self.arm.move_hand(x, y, grip_z, yaw, linear=True)
        self.arm.open_fingers()
        self.arm.detach(name)
        self.arm.remove_object(name)            # still between the fingers until the hand is away
        self.arm.move_hand(x, y, grip_z + APPROACH, yaw, linear=True)
        time.sleep(SETTLE_S)
        self.arm.add_cube(name, self.truth.pose(name), CUBE_SIZE)

    def run(self, name, x, y):
        start = time.monotonic()
        self.sync_scene()
        rise = self.pick(name)
        self.place(name, x, y)
        return judge(name, (x, y), rise, self.truth.pose(name), time.monotonic() - start)


def judge(name, target, rise, final: Pose, seconds):
    error_xy = final.distance_xy(*target)
    error_z = final.z - (TABLE_TOP + CUBE_SIZE / 2)
    return Result(
        cube=name, target=list(target), held=rise >= LIFTED_Z,
        placed=error_xy <= PLACED_XY and abs(error_z) <= CUBE_SIZE / 4,
        error_xy_mm=round(error_xy * 1000, 1), error_z_mm=round(error_z * 1000, 1),
        final=[round(final.x, 4), round(final.y, 4), round(final.z, 4)],
        seconds=round(seconds, 1),
    )


def save(result, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    path = out_dir / f'pick_place-{stamp}.jsonl'
    path.write_text(json.dumps(asdict(result)) + '\n')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument('--cube', default='red_cube')
    parser.add_argument('--to', nargs=2, type=float, default=[0.35, -0.05], metavar=('X', 'Y'))
    parser.add_argument('--out', default='results')
    args, _ = parser.parse_known_args()
    rclpy.init()
    io = Node('pick_place_io')
    truth = Truth(io)
    task = PickPlace(Arm(io, MoveItPy(node_name='pick_place')), truth)
    truth.refresh(2.0)                     # take in the first truth messages
    result = task.run(args.cube, *args.to)
    print(json.dumps(asdict(result)))
    print(f'Wrote {save(result, pathlib.Path(args.out))}', flush=True)
    # MoveItPy crashes the process while it is torn down (segfault, after the work is done and
    # saved), whichever order it and rclpy are shut down in. End the process directly instead.
    os._exit(0)


if __name__ == '__main__':
    main()
