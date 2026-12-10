"""What the robot sees of the cubes: where they lie, what lies on what, and how far off it is."""
import math

from franka_isaac_moveit.arm import TABLE_TOP
from franka_isaac_moveit.measures import CUBE_SIZE
from franka_isaac_moveit.tilted import lying_yaw, tilt_deg


def goal_of(seen, bases, to):
    """
    Return where to put the cube, (x, y, bottom_z): on the cubes `bases`, else at `to`.

    On cubes, it is centred on them, on the highest.
    """
    if bases:
        poses = [seen.pose(b) for b in bases]
        return (sum(b.x for b in poses) / len(poses), sum(b.y for b in poses) / len(poses),
                max(b.z for b in poses) + CUBE_SIZE / 2)
    x, y = to
    return x, y, TABLE_TOP


def cubes_seen_at(seen, pose, since):
    """Return the cubes seen since `since` (monotonic) where `pose` is, within half a cube."""
    return [f for f in seen.fresh_since(since)
            if seen.pose(f).distance_xy(pose.x, pose.y) < CUBE_SIZE / 2
            and abs(seen.pose(f).z - pose.z) < CUBE_SIZE / 2]


def cubes_on(task, name):
    """Return the cubes the robot believes lie on cube `name`, the top one last, and poses."""
    cube = task.seen.pose(name)
    above = {n: p for n, p in task.cubes().items() if n != name and lies_on(p, cube)}
    return sorted(above, key=lambda n: above[n].z), above


def lies_on(pose, cube):
    """Whether `pose` is over `cube` and above its top: resting on it, or higher up."""
    over_it = pose.distance_xy(cube.x, cube.y) < CUBE_SIZE * 0.6
    return over_it and pose.z > cube.z + CUBE_SIZE / 2


def seen_off_mm(task, names):
    """Return how far (mm) the robot sees each cube of `names` from where Isaac has it."""
    return {n: round(task.seen.pose(n).distance_xy(
        task.truth.pose(task.truth_name(n)).x,
        task.truth.pose(task.truth_name(n)).y) * 1000, 1) for n in names}


def seen_vs_truth(task):
    """
    Return every cube the robot knows: where it believes it is and where Isaac has it.

    Each as [x, y, z in mm, yaw in degrees within 45, tilt in degrees], seen then true, with
    Isaac's name. A grip squares to what the camera saw: a yaw seen a few degrees off grips
    across, and a tilt seen where Isaac has none grips the tilted way.
    """
    def row(pose):
        return [*(round(v * 1000, 1) for v in (pose.x, pose.y, pose.z)),
                round(math.degrees(lying_yaw(pose.turn, pose.yaw)), 1),
                round(tilt_deg(pose.turn), 1)]
    rows = {}
    for name, pose in task.cubes().items():
        try:
            true_name = task.truth_name(name)
            rows[name] = {'seen': row(pose), 'true': row(task.truth.pose(true_name)),
                          'is': true_name}
        except (KeyError, ValueError):
            rows[name] = {'seen': row(pose)}
    return rows
