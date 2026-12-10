"""The cube finder sees every visible cube in saved overhead frames, checked by Isaac's truth."""
import json
import math
import pathlib

import cv2
from franka_isaac_moveit.cube_finder import find_cubes, once_each, scaled_intrinsics
from franka_isaac_moveit.pose6d import Seen3d
import numpy as np
import pytest

DATA = pathlib.Path(__file__).parent / 'data'      # saved frames and Isaac's true poses
# The overhead camera's pinhole matrix at 640 x 480, in pixels.
INTRINSICS = np.array([[549.74946514, 0, 320], [0, 549.74946514, 240], [0, 0, 1]])
CAMERA_ROTATION = np.diag([1.0, -1.0, -1.0])        # looking straight down, optical frame
CAMERA_POSITION = np.array([0.5, 0.05, 1.0])        # metres, world frame: the overhead camera
RESTING_Z = 0.0236                                  # metres: a cube's centre resting on the table
CUBE_SIZE = 0.05                                    # metres: a cube's edge
# Frames saved without a truth file, their cubes written here by hand: three cubes on the table,
# the arm at ready.
OLD_FRAMES = {
    'overhead': {'red': (0.45, -0.15), 'blue': (0.55, 0.05), 'green': (0.45, 0.25)},
    # The blue cube's top shows almost white under the lamp.
    'glare': {'red': (0.549, 0.100), 'blue': (0.299, -0.200), 'green': (0.650, 0.200)},
}
# isaac/setup_scene.py layouts, saved with Isaac's true poses: nine cubes spread out, in rows of
# one colour touching, in towers (only the top of each shows), and turned by up to 45 degrees.
# redtower and neartowers: towers of one colour each, as the robot sorted them, at the far side
# and at the robot's side. A tower's two side faces can look like one face 87 to 90 mm tall; its
# top cube must still be seen.
# hirow: three yellow and two red cubes along the sides, at 1280 x 960; the far yellow's top
# edge shows as a face 66 mm long seen edge-on, and the cube must still be found.
# tower3 and edgetower: towers by colour in a row at x 0.38, as the robot sorted them, red three
# and two high. The red tower's side, seen near edge-on, must split where its cubes meet, not
# where its points bunch; faces of two levels grouped would show a red cube between two others.
LAYOUTS = ['grid9', 'rows', 'towers', 'turned', 'redtower', 'neartowers', 'hirow', 'tower3',
           'edgetower']
# Cubes under others that show enough of a side to be found: the middle of the tall tower, and
# the bottoms of towers away from the camera's axis. A side seen near edge-on loses its pixels by
# the edges; known to span a whole cube's height, the bottoms of the far red tower and the green
# ones are found too.
SIDE_SHOWN = {'towers': ['blue_1'], 'neartowers': ['red_1', 'blue_2', 'green_2'],
              'redtower': ['red_1', 'green_2'],
              'tower3': ['red_1', 'red_2', 'green_1', 'blue_1'],
              'edgetower': ['red_1', 'green_2', 'blue_2']}
SIDE_Z = {}     # metres: a frame's own height tolerance for side-seen cubes; others use 2 mm


def visible(frame):
    """Return [(colour, x, y, z, level, yaw)] of the cubes the camera should see in `frame`."""
    if frame in OLD_FRAMES:
        return [(c, x, y, RESTING_Z, 0, 0.0) for c, (x, y) in OLD_FRAMES[frame].items()]
    truth = json.loads((DATA / f'{frame}_truth.json').read_text())
    cubes = [(name.split('_')[0], *pose[:3], yaw(*pose[3:]), name) for name, pose in truth.items()
             if '_' in name and name.split('_')[0] in ('red', 'green', 'blue', 'yellow')]
    tops = [c[:5] for c in cubes if c[5] in SIDE_SHOWN.get(frame, []) or not any(
        math.hypot(o[1] - c[1], o[2] - c[2]) < CUBE_SIZE / 2 and o[3] > c[3] + CUBE_SIZE / 2
        for o in cubes)]
    return [(c, x, y, z, round((z - RESTING_Z) / CUBE_SIZE), w) for c, x, y, z, w in tops]


def level_seen_from_side(frame, x, y):
    if frame not in SIDE_SHOWN:
        return False
    truth = json.loads((DATA / f'{frame}_truth.json').read_text())
    return any(math.hypot(truth[n][0] - x, truth[n][1] - y) < 0.001 for n in SIDE_SHOWN[frame])


def yaw(qx, qy, qz, qw):
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def yaw_gap(a, b):
    """Angle between two cube yaws, a cube looking the same every 90 degrees."""
    gap = (a - b) % (math.pi / 2)
    return min(gap, math.pi / 2 - gap)


@pytest.mark.parametrize('frame', list(OLD_FRAMES) + LAYOUTS)
def test_every_visible_cube_within_a_millimetre_and_a_half(frame):
    rgb = cv2.cvtColor(cv2.imread(str(DATA / f'{frame}_rgb.png')), cv2.COLOR_BGR2RGB)
    depth = np.load(DATA / f'{frame}_depth.npz')['depth']
    k = scaled_intrinsics(INTRINSICS, (640, 480), (depth.shape[1], depth.shape[0]))
    found = find_cubes(rgb, depth, k, CAMERA_ROTATION, CAMERA_POSITION)
    expected = visible(frame)
    assert len(found) == len(expected), [(c.colour, round(c.x, 3), round(c.y, 3)) for c in found]
    for colour, x, y, z, level, true_yaw in expected:
        cube = min((c for c in found if c.colour == colour),    # in a tower, x and y alike
                   key=lambda c: math.dist((c.x, c.y, c.z), (x, y, z)))
        assert math.hypot(cube.x - x, cube.y - y) < 0.0015, (colour, x, y)
        # Seen by a strip of its side alone, a cube's height is less sure.
        assert abs(cube.z - z) < (SIDE_Z.get(frame, 0.002) if level_seen_from_side(frame, x, y)
                                  else 0.001)
        assert cube.level == level, (colour, x, y)
        assert yaw_gap(cube.yaw, true_yaw) < math.radians(2), (colour, x, y)


def test_a_cube_found_twice_counts_once_keeping_the_fuller_find():
    def cube(colour, x, pixels):
        return Seen3d(colour, np.array([x, 0.2, 0.0236]), np.eye(3), 1, pixels)
    kept = once_each([cube('red', 0.56, 300), cube('red', 0.565, 800), cube('blue', 0.56, 500),
                      cube('red', 0.62, 700)])
    assert sorted((c.colour, c.centre[0], c.pixels) for c in kept) == [
        ('blue', 0.56, 500), ('red', 0.565, 800), ('red', 0.62, 700)]


def test_intrinsics_for_images_of_another_resolution():
    k = scaled_intrinsics(INTRINSICS, (640, 480), (1280, 960))
    assert k[0, 0] == pytest.approx(2 * INTRINSICS[0, 0])
    assert k[1, 1] == pytest.approx(2 * INTRINSICS[1, 1])
    assert (k[0, 2], k[1, 2], k[2, 2]) == (640, 480, 1)
    assert np.array_equal(scaled_intrinsics(INTRINSICS, (640, 480), (640, 480)), INTRINSICS)


@pytest.mark.parametrize('frame', ['grid9'])
def test_the_same_scene_at_twice_the_resolution(frame):
    rgb = cv2.cvtColor(cv2.imread(str(DATA / f'{frame}_rgb.png')), cv2.COLOR_BGR2RGB)
    depth = np.load(DATA / f'{frame}_depth.npz')['depth']
    big_rgb = cv2.resize(rgb, (1280, 960), interpolation=cv2.INTER_NEAREST)
    big_depth = cv2.resize(depth, (1280, 960), interpolation=cv2.INTER_NEAREST)
    k = scaled_intrinsics(INTRINSICS, (640, 480), (1280, 960))
    small = find_cubes(rgb, depth, INTRINSICS, CAMERA_ROTATION, CAMERA_POSITION)
    big = find_cubes(big_rgb, big_depth, k, CAMERA_ROTATION, CAMERA_POSITION)
    assert len(big) == len(small)
