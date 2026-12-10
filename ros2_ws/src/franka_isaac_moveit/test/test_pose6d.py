"""Full 3D cube poses from saved frames, tilted ones in a bin too, checked by Isaac's truth."""
import json
import math
import pathlib

import cv2
from franka_isaac_moveit.pose6d import find_cubes_3d, quaternion
import numpy as np
import pytest

DATA = pathlib.Path(__file__).parent / 'data'      # saved frames and Isaac's true poses
# The overhead camera's pinhole matrix at 640 x 480, in pixels.
INTRINSICS = np.array([[549.74946514, 0, 320], [0, 549.74946514, 240], [0, 0, 1]])
CAMERA_ROTATION = np.diag([1.0, -1.0, -1.0])        # looking straight down, optical frame
CAMERA_POSITION = np.array([0.5, 0.05, 1.0])        # metres, world frame: the overhead camera
# How many cubes each layout shows: in the bin two lie under the heap, in towers two under
# the cubes on top (the middle one of the tall tower shows a side). bin2 is the same drop settled
# another way: one cube's top touches a neighbour's side, and that neighbour's top, tilted like
# the first's, must not be taken for the same cube's; it would pull the centre 27 mm off.
# bin3 is the bin 24 x 20 cm inside: every cube shows.
SHOWN = {'bin': 7, 'bin2': 7, 'bin3': 9, 'turned': 9, 'towers': 7, 'rows': 9, 'grid9': 9}


def truth(frame):
    poses = json.loads((DATA / f'{frame}_truth.json').read_text())
    return {name: (np.array(p[:3]), rotation(*p[3:])) for name, p in poses.items()
            if name.split('_')[0] in ('red', 'green', 'blue')}


def rotation(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def axis_gap_deg(a, b):
    """Angle between two cube rotations, a cube looking the same turned onto any face."""
    return max(math.degrees(math.acos(min(1.0, float(np.max(np.abs(a.T @ b[:, k]))))))
               for k in range(3))


@pytest.mark.parametrize('frame', SHOWN)
def test_every_cube_seen_within_two_millimetres_and_a_degree_and_a_half(frame):
    rgb = cv2.cvtColor(cv2.imread(str(DATA / f'{frame}_rgb.png')), cv2.COLOR_BGR2RGB)
    depth = np.load(DATA / f'{frame}_depth.npz')['depth']
    found = find_cubes_3d(rgb, depth, INTRINSICS, CAMERA_ROTATION, CAMERA_POSITION)
    cubes = truth(frame)
    assert len(found) == SHOWN[frame]
    for cube in found:
        name = min((n for n in cubes if n.startswith(cube.colour)),
                   key=lambda n: np.linalg.norm(cubes[n][0] - cube.centre))
        position, turn = cubes[name]
        assert np.linalg.norm(position - cube.centre) < 0.002, name
        assert axis_gap_deg(cube.rotation, turn) < 1.5, name
        # A rotation, not a mirror image: the angle test above takes either, but a mirror's
        # quaternion is another turn. bin3 holds a cube tilted 46.7 degrees whose three faces
        # fit a mirror too.
        assert np.isclose(np.linalg.det(cube.rotation), 1.0), name
        assert axis_gap_deg(rotation(*quaternion(cube.rotation)), turn) < 1.5, name


def test_the_tilted_cubes_in_the_bin_are_seen_tilted():
    rgb = cv2.cvtColor(cv2.imread(str(DATA / 'bin_rgb.png')), cv2.COLOR_BGR2RGB)
    depth = np.load(DATA / 'bin_depth.npz')['depth']
    tilts = sorted(round(c.tilt_deg) for c in find_cubes_3d(
        rgb, depth, INTRINSICS, CAMERA_ROTATION, CAMERA_POSITION) if c.tilt_deg > 5)
    assert tilts == [28, 44]        # red cubes leaning in the heap, by Isaac 28.0 and 43.5
