"""
Which way to turn the hand so its open fingers miss the cubes around the one it grips or sets down.

The fingers open and close along the hand's y axis: at yaw 0 that is panda_link0's y. Measured in
Isaac, in the hand's frame, fingers open: each finger reaches 68.5 mm out along that axis and is
21 mm wide across it. So a cube right beside the one gripped, 2 mm apart, is in the way along the
finger axis and clear across it. A cube looks the same every 90 degrees, so the hand can grip it
either way round: free_yaws() returns the ways that miss every cube nearby.
"""
import math

CUBE_SIZE = 0.05
FINGER_OUTER = 0.0685       # m from the hand's centre to a finger's outer side, fingers open
FINGER_HALF_WIDTH = 0.0105  # m, across the finger axis
MARGIN = 0.005              # m kept clear besides; placing is good to about 1.5 mm


def free_yaws(x, y, yaw, fingertip_z, others):
    """
    Return the hand yaws, `yaw` and `yaw` + 90 degrees, whose fingers miss every cube in `others`.

    The fingers come down to `fingertip_z` around a cube at (x, y); `others` have x, y, z (a
    cube's centre) and yaw. A cube whose top is below the fingertips is never in the way. The
    preferred yaw, `yaw`, comes first; an empty list means the cube is boxed in on both axes.
    """
    first = fold(yaw)
    turned = first + (math.pi / 2 if first <= 0 else -math.pi / 2)  # the other way, near zero
    free = []
    for hand_yaw in (first, turned):
        along = (-math.sin(hand_yaw), math.cos(hand_yaw))       # the finger axis
        across = (math.cos(hand_yaw), math.sin(hand_yaw))
        if all(not in_the_way(o, x, y, along, across, fingertip_z) for o in others):
            free.append(hand_yaw)
    return free


def in_the_way(cube, x, y, along, across, fingertip_z):
    if cube.z + CUBE_SIZE / 2 <= fingertip_z:
        return False
    dx, dy = cube.x - x, cube.y - y
    return (abs(dx * across[0] + dy * across[1]) - reach(cube.yaw, across)
            < FINGER_HALF_WIDTH + MARGIN
            and abs(dx * along[0] + dy * along[1]) - reach(cube.yaw, along)
            < FINGER_OUTER + MARGIN)


def reach(yaw, direction):
    """How far a cube turned by `yaw` reaches from its centre along `direction`: 25-35 mm."""
    angle = yaw - math.atan2(direction[1], direction[0])
    return CUBE_SIZE / 2 * (abs(math.cos(angle)) + abs(math.sin(angle)))


def fold(yaw):
    """Within 45 degrees of zero: the same grip on a cube, which looks alike every 90 degrees."""
    quarter = math.pi / 2
    return yaw - quarter * round(yaw / quarter)


# Where a cube can be set down out of the way: in easy reach and in the camera's view. Nearer the
# base than 0.33 m, a hand straight above the table found no posture with a straight line down.
FREE_AREA = ((0.33, 0.68), (-0.25, 0.25))   # m, x and y in panda_link0
SPOT_STEP = 0.01                            # m between spots tried
APART = 2 * CUBE_SIZE / 2 * math.sqrt(2) + MARGIN   # m: two cubes turned any way cannot touch
TABLE_TIPS = 0.014                          # m: fingertips' height setting a cube on the table


def free_spot(near, cubes, keep_off=(), keep_off_by=0.12):
    """
    Return the table spot (x, y) nearest `near` where a cube can be set down, or None.

    The spot is in FREE_AREA, at least APART from every cube in `cubes` (x, y, z, yaw), at least
    `keep_off_by` from every point in `keep_off` (a tower being taken apart, a task's own goal),
    and the open fingers can set a cube down there square to panda_link0: a hand turned 90 degrees
    found no posture at some spots, so a spot that needs one is passed over.
    """
    (x_low, x_high), (y_low, y_high) = FREE_AREA
    spots = [(x_low + i * SPOT_STEP, y_low + j * SPOT_STEP)
             for i in range(round((x_high - x_low) / SPOT_STEP) + 1)
             for j in range(round((y_high - y_low) / SPOT_STEP) + 1)]
    spots.sort(key=lambda s: math.dist(s, near))
    for x, y in spots:
        if any(math.dist((x, y), point) < keep_off_by for point in keep_off):
            continue
        if any(math.dist((x, y), (c.x, c.y)) < APART for c in cubes):
            continue
        if 0.0 in free_yaws(x, y, 0.0, TABLE_TIPS, cubes):
            return x, y
    return None
