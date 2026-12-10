"""Grips of a tilted cube: square to the cube, fingers on two opposite faces."""
import math

from franka_isaac_moveit.pick_place import APPROACH, FINGERTIP, TIP_CLEARANCE
from franka_isaac_moveit.tilted import grips, lying_yaw, quaternion, rotation, tilt_deg, up_axis
import numpy as np
import pytest


def turned(about, degrees):
    half = math.radians(degrees) / 2
    axis = np.asarray(about, float) / np.linalg.norm(about)
    return (*(axis * math.sin(half)), math.cos(half))


def test_quaternion_and_rotation_agree():
    turn = turned([0.3, -0.5, 0.8], 70)
    assert np.allclose(quaternion(rotation(turn)), turn)


def test_a_flat_cube_is_gripped_as_from_straight_above():
    hand, grip, start = grips((0.5, 0.0, 0.0236), (0, 0, 0, 1), FINGERTIP, TIP_CLEARANCE,
                              APPROACH)[0]
    assert np.allclose(hand[:, 2], [0, 0, -1])                  # pointing down
    assert np.allclose(hand[:, 0], [1, 0, 0])                   # as hand_down at yaw 0
    assert math.isclose(grip[2], 0.0236 - 0.025 + TIP_CLEARANCE + FINGERTIP)
    assert np.allclose(start - grip, [0, 0, APPROACH])


def test_a_tilted_cube_is_gripped_down_its_upmost_axis_on_two_opposite_faces():
    turn = turned([1, 0.4, 0], 30)
    assert math.isclose(tilt_deg(turn), 30, abs_tol=0.01)
    a = up_axis(turn)
    for hand, grip, start in grips((0.48, -0.05, 0.08), turn, FINGERTIP, TIP_CLEARANCE, APPROACH):
        assert np.allclose(hand.T @ hand, np.eye(3)) and np.isclose(np.linalg.det(hand), 1)
        assert np.allclose(hand[:, 2], -a)
        assert min(abs(rotation(turn)[:, j] @ hand[:, 1]) for j in range(3)) < 1e-9
        assert max(abs(rotation(turn)[:, j] @ hand[:, 1]) for j in range(3)) > 1 - 1e-9
        assert np.allclose(start - grip, a * APPROACH)


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def about(axis, degrees):
    half = math.radians(degrees) / 2
    return (*(math.sin(half) * a for a in axis), math.cos(half))


def test_a_cubes_yaw_whichever_face_it_lies_on():
    flat = about((0, 0, 1), 10)
    rolled = quat_mul(flat, about((1, 0, 0), 90))       # rolled onto a side, then turned
    on_end = quat_mul(about((0, 0, 1), -30), about((0, 1, 0), 90))
    assert math.degrees(lying_yaw(flat)) == pytest.approx(10, abs=1e-6)
    assert math.degrees(lying_yaw(rolled)) == pytest.approx(10, abs=1e-6)
    assert math.degrees(lying_yaw(on_end)) == pytest.approx(-30, abs=1e-6)
    assert lying_yaw(None, math.radians(50)) == pytest.approx(math.radians(-40))
