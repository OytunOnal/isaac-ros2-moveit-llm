"""
Ways to grip a tilted cube: the hand comes in square to the cube, not straight down.

A cube leaning in a heap has one axis that points most nearly up, `a`. The hand points down that
axis (its z along -a) and its fingers close along one of the other two axes, either way round:
four grips. Held so, the cube sits square in the hand; turning the hand back to straight down
sets the cube flat. The fingertips stop as far along -a as they stop below a flat cube's top
(TIP_CLEARANCE above its far face), and the hand starts APPROACH back along a.

A hand frame here is a 3x3 rotation whose columns are panda_hand's x, y and z in panda_link0;
panda_hand's fingers open and close along its y, and its z points out between the fingers.
"""
import math

import numpy as np

CUBE_SIZE = 0.05        # m, the edge of every cube in isaac/setup_scene.py
FLAT_DEG = 3            # degrees: tilted less than this, a cube is gripped from straight above


def rotation(turn):
    """Return the 3x3 rotation of quaternion `turn` (x, y, z, w)."""
    x, y, z, w = turn
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quaternion(r):
    """Return rotation `r` (3x3) as a unit quaternion's x, y, z and w."""
    w = math.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    return (x / norm, y / norm, z / norm, w / norm)


def tilt_deg(turn):
    """Return how far a cube turned by `turn` is from lying flat, in degrees."""
    if turn is None:
        return 0.0
    return math.degrees(math.acos(min(1.0, float(np.max(np.abs(rotation(turn)[2, :]))))))


def lying_yaw(turn, yaw=0.0):
    """
    Return a cube's turn about z in radians, within 45 degrees, whichever face it lies on.

    The yaw of the quaternion itself means nothing for a cube that has rolled onto another
    face; this is the angle of one of its axes that lies (nearly) level. `yaw` is used if
    `turn` is None.
    """
    if turn is None:
        level = yaw
    else:
        r = rotation(turn)
        k = int(np.argmax(np.abs(r[2, :])))
        across = r[:, (k + 1) % 3]
        level = math.atan2(across[1], across[0])
    quarter = math.pi / 2
    return level - quarter * round(level / quarter)


def up_axis(turn):
    """Return the cube's axis that points most nearly up, as a unit vector with z > 0."""
    r = rotation(turn)
    k = int(np.argmax(np.abs(r[2, :])))
    return r[:, k] * np.sign(r[2, k])


def grips(centre, turn, fingertip, tip_clearance, approach):
    """
    Return the four grips of a cube at `centre` turned by `turn`, as (hand frame, grip, start).

    `grip` and `start` are panda_hand positions: at the grip, and `approach` back along the up
    axis. `fingertip` is panda_hand's distance to the fingertips. The grips whose hand x points
    furthest away from the robot's base come first, as a hand pointing down at yaw 0 does.
    """
    r = rotation(turn)
    a = up_axis(turn)
    k = int(np.argmax(np.abs(r[2, :])))
    centre = np.asarray(centre, float)
    grip = centre + a * (fingertip + tip_clearance - CUBE_SIZE / 2)
    found = []
    for j in range(3):
        if j == k:
            continue
        for sign in (1, -1):
            fingers = r[:, j] * sign
            hand = np.column_stack([np.cross(fingers, -a), fingers, -a])
            found.append((hand, grip, grip + a * approach))
    outward = centre[:2] / max(np.linalg.norm(centre[:2]), 1e-9)
    return sorted(found, key=lambda g: -float(g[0][:2, 0] @ outward))
