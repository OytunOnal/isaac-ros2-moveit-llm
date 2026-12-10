"""
Which way to turn the hand so its open fingers miss the cubes around the one it grips or sets down.

The fingers open and close along the hand's y axis: at yaw 0 that is panda_link0's y. Measured in
Isaac, in the hand's frame, fingers fully open (80 mm): each finger reaches 68.5 mm out along that
axis and is 21 mm wide across it. To grip a cube they open only to GRIP_OPENING, 6 mm clear of it
a side, and reach 59.5 mm. A cube right beside the one gripped is in the way along the finger axis
and clear across it. A cube looks the same every 90 degrees, so the hand can grip it either way
round: ranked_yaws() gives both, the cubes in each one's way, the way with fewest first.
"""
import math

CUBE_SIZE = 0.05                          # m: the edge of every cube in the scene
GRIP_OPENING = CUBE_SIZE + 2 * 0.006      # m between the fingers coming down on a cube
FINGER_THICKNESS = 0.0685 - 0.04            # m: fully open (0.04 a finger) they reach 68.5 mm
FINGER_OUTER = GRIP_OPENING / 2 + FINGER_THICKNESS  # m from the hand's centre, at GRIP_OPENING
FINGER_HALF_WIDTH = 0.0105  # m, across the finger axis: each finger is 21 mm wide
MARGIN = 0.005              # m kept clear besides; placing is good to about 1.5 mm
# The hand's body, from its collision mesh (moveit_resources_panda_description hand.stl): 104 mm
# out along the finger axis, 31.6 mm across it, its bottom 46 mm above the fingertips. Setting a
# cube on the table, that is 60 mm up: a cube passes under it, a tower two high does not.
BODY_HALF_LENGTH = 0.104    # m, along the finger axis
BODY_HALF_WIDTH = 0.0316    # m, across it
BODY_ABOVE_TIPS = 0.046     # m, from the fingertips up to the body's bottom


def free_yaws(x, y, yaw, fingertip_z, others):
    """
    Return the hand yaws, `yaw` and `yaw` + 90 degrees, whose fingers miss every cube in `others`.

    The fingers come down to `fingertip_z` around a cube at (x, y); `others` have x, y, z (a
    cube's centre) and yaw. A cube whose top is below the fingertips is never in the way. The
    preferred yaw, `yaw`, comes first; an empty list means the cube is boxed in on both axes.
    """
    return [hand_yaw for hand_yaw, blocking in ranked_yaws(x, y, yaw, fingertip_z, others)
            if not blocking]


def ranked_yaws(x, y, yaw, fingertip_z, others):
    """
    Return both hand yaws with the cubes in each one's way, the way with fewest first.

    `others` is a list of cubes or a dict of them by name; the cubes in the way come as the list's
    cubes or the dict's names. The ways are ranked by how deep the fingers would cut into cubes
    (overlap), then by how many they come within MARGIN of: a finger brushing a cube's side
    still comes down, one over a cube lands on it and stops the descent short. With
    both alike, `yaw` comes first.
    """
    items = others.items() if isinstance(others, dict) else [(o, o) for o in others]
    first = fold(yaw)
    turned = first + (math.pi / 2 if first <= 0 else -math.pi / 2)  # the other way, near zero
    ranked = []
    for hand_yaw in (first, turned):
        along = (-math.sin(hand_yaw), math.cos(hand_yaw))       # the finger axis
        across = (math.cos(hand_yaw), math.sin(hand_yaw))
        blocking = [(key, overlap(o, x, y, along, across, fingertip_z)) for key, o in items
                    if in_the_way(o, x, y, along, across, fingertip_z)]
        cut = sum(max(0.0, depth) for _, depth in blocking)
        ranked.append((cut, len(blocking), hand_yaw, [key for key, _ in blocking]))
    ranked.sort(key=lambda r: (round(r[0], 4), r[1]))
    return [(hand_yaw, keys) for _, _, hand_yaw, keys in ranked]


def in_the_way(cube, x, y, along, across, fingertip_z):
    """Whether the fingers, or the hand's body above them, come within MARGIN of `cube`."""
    return overlap(cube, x, y, along, across, fingertip_z) > -MARGIN


def deepest_cut(x, y, hand_yaw, fingertip_z, others):
    """Return how deep (m) the fingers at `hand_yaw` would cut into the cubes, 0 if into none."""
    along = (-math.sin(hand_yaw), math.cos(hand_yaw))
    across = (math.cos(hand_yaw), math.sin(hand_yaw))
    others = others.values() if isinstance(others, dict) else others
    return max([0.0] + [overlap(o, x, y, along, across, fingertip_z) for o in others])


def overlap(cube, x, y, along, across, fingertip_z):
    """
    Return how deep (m) the fingers or the hand's body would cut into `cube`; 0 or less if not.

    Each is a box seen from above: the fingers from the fingertips up, the body from
    BODY_ABOVE_TIPS above them. A cube whose top is below a box's bottom is never in its way.
    """
    top = cube.z + CUBE_SIZE / 2
    dx, dy = cube.x - x, cube.y - y
    gap_across = abs(dx * across[0] + dy * across[1]) - reach(cube.yaw, across)
    gap_along = abs(dx * along[0] + dy * along[1]) - reach(cube.yaw, along)
    cuts = [-math.inf]
    if top > fingertip_z:
        cuts.append(min(FINGER_HALF_WIDTH - gap_across, FINGER_OUTER - gap_along))
    if top > fingertip_z + BODY_ABOVE_TIPS:
        cuts.append(min(BODY_HALF_WIDTH - gap_across, BODY_HALF_LENGTH - gap_along))
    return max(cuts)


def body_cut(x, y, hand_yaw, fingertip_z, others):
    """Return how deep (m) the hand's body at `hand_yaw` cuts into `others`; 0 if into none."""
    along = (-math.sin(hand_yaw), math.cos(hand_yaw))
    across = (math.cos(hand_yaw), math.sin(hand_yaw))
    cuts = [0.0]
    for cube in others:
        if cube.z + CUBE_SIZE / 2 > fingertip_z + BODY_ABOVE_TIPS:
            dx, dy = cube.x - x, cube.y - y
            gap_across = abs(dx * across[0] + dy * across[1]) - reach(cube.yaw, across)
            gap_along = abs(dx * along[0] + dy * along[1]) - reach(cube.yaw, along)
            cuts.append(min(BODY_HALF_WIDTH - gap_across, BODY_HALF_LENGTH - gap_along))
    return max(cuts)


def reach(yaw, direction):
    """How far a cube turned by `yaw` reaches from its centre along `direction`: 25-35 mm."""
    angle = yaw - math.atan2(direction[1], direction[0])
    return CUBE_SIZE / 2 * (abs(math.cos(angle)) + abs(math.sin(angle)))


def fold(yaw):
    """Within 45 degrees of zero: the same grip on a cube, which looks alike every 90 degrees."""
    quarter = math.pi / 2
    return yaw - quarter * round(yaw / quarter)


# Where a cube can be set down out of the way: in easy reach and in the camera's view. Nearer the
# base than 0.33 m, a hand straight above the table has no posture with a straight line down.
FREE_AREA = ((0.33, 0.68), (-0.25, 0.25))   # m, x and y in panda_link0
SPOT_STEP = 0.01                            # m between spots tried: about 1,800 over FREE_AREA
APART = 2 * CUBE_SIZE / 2 * math.sqrt(2) + MARGIN   # m: two cubes turned any way cannot touch
TABLE_TIPS = 0.014                          # m: fingertips' height setting a cube on the table


def free_spot(near, cubes, keep_off=(), keep_off_by=0.12):
    """
    Return the table spot (x, y) nearest `near` where a cube can be set down, or None.

    The spot is in FREE_AREA, at least APART from every cube in `cubes` (x, y, z, yaw), at least
    `keep_off_by` from every point in `keep_off` (a tower being taken apart, a task's own goal),
    and the open fingers can set a cube down there square to panda_link0: a hand turned 90 degrees
    has no posture at some spots, so a spot that needs one is passed over.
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
