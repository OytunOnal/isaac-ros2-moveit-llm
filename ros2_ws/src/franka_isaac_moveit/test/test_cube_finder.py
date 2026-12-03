"""The cube finder locates the cubes in saved overhead frames, checked against Isaac's truth."""
import math
import pathlib

import cv2
from franka_isaac_moveit.cube_finder import find_cubes
import numpy as np
import pytest

DATA = pathlib.Path(__file__).parent / 'data'
INTRINSICS = np.array([[549.74946514, 0, 320], [0, 549.74946514, 240], [0, 0, 1]])
CAMERA_ROTATION = np.diag([1.0, -1.0, -1.0])        # looking straight down, optical frame
CAMERA_POSITION = np.array([0.5, 0.05, 1.0])
RESTING_Z = 0.0236                                  # a cube's centre resting on the table
FRAMES = {
    # The scene as isaac/setup_scene.py leaves it, the arm at ready.
    'overhead': {'red_cube': (0.45, -0.15), 'blue_cube': (0.55, 0.05),
                 'green_cube': (0.45, 0.25)},
    # Later in a run: the blue cube's top shows almost white under the lamp.
    'glare': {'red_cube': (0.549, 0.100), 'blue_cube': (0.299, -0.200),
              'green_cube': (0.650, 0.200)},
}


@pytest.mark.parametrize('frame', FRAMES)
def test_every_cube_within_a_millimetre_and_a_half_of_the_truth(frame):
    rgb = cv2.cvtColor(cv2.imread(str(DATA / f'{frame}_rgb.png')), cv2.COLOR_BGR2RGB)
    depth = np.load(DATA / f'{frame}_depth.npz')['depth']
    found = find_cubes(rgb, depth, INTRINSICS, CAMERA_ROTATION, CAMERA_POSITION)
    assert set(found) == set(FRAMES[frame])
    for name, (x, y) in FRAMES[frame].items():
        cube = found[name]
        assert math.hypot(cube.x - x, cube.y - y) < 0.0015, name
        assert abs(cube.z - RESTING_Z) < 0.001, name
        assert abs(cube.yaw) < math.radians(2), name
