"""Carrying and putting down: clear of the other cubes, whatever the hand holds and since when."""
from types import SimpleNamespace

from franka_isaac_moveit.arm import TABLE_TOP
from franka_isaac_moveit.measures import APPROACH, CUBE_SIZE, FINGERTIP, TIP_CLEARANCE
from franka_isaac_moveit.moves import Moves
from franka_isaac_moveit.truth import Pose
import pytest

ON_TABLE = 0.0236       # metres: a cube's centre on the table


def moves(grip_z, others):
    cubes = {'red_2': Pose(0.33, 0.11, ON_TABLE + CUBE_SIZE, 0.0), **others}
    return SimpleNamespace(name='red_2', cube=cubes['red_2'], grip_z=grip_z,
                           task=SimpleNamespace(cubes=lambda: cubes))


def test_a_cube_gripped_tilted_is_carried_as_high_as_one_gripped_flat():
    # A tilted grip sets no grip_z. An error after the lift would leave the cube in the hand.
    tower = {'blue_1': Pose(0.33, -0.18, ON_TABLE + 2 * CUBE_SIZE, 0.0)}
    grip_z = ON_TABLE + CUBE_SIZE - CUBE_SIZE / 2 + TIP_CLEARANCE + FINGERTIP
    flat = Moves.carry_height(moves(grip_z, tower), ON_TABLE)
    assert Moves.carry_height(moves(None, tower), ON_TABLE) == pytest.approx(flat)
    assert flat > ON_TABLE + APPROACH


class Arm:

    def __init__(self):
        self.moves = []

    def move_hand(self, x, y, z, yaw, then_down_to=None, linear=False):
        self.moves.append((round(x, 3), round(y, 3), round(z, 4), linear))
        return {}


def test_a_cube_held_from_before_the_task_is_set_down_on_a_free_spot():
    # A cube can be in the hand before the task starts, left by an earlier crash. This task
    # never saw where it was picked from, so it goes down on a free spot.
    arm = Arm()
    held = SimpleNamespace(cube=None, tilted=None, arm=arm, job=SimpleNamespace(to=None),
                           task=SimpleNamespace(cube_poses=lambda: [], reserved=[]))
    held.set_down_free = lambda: Moves.set_down_free(held)
    facts = Moves.put_down(held)
    x, y, z, linear = arm.moves[-1]
    assert linear and z == round(TIP_CLEARANCE + FINGERTIP + TABLE_TOP, 4)
    assert facts['set_down_at'] == [x, y]
