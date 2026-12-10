"""Sizes and tolerances that the task, its moves and the shapes built from them share."""

CUBE_SIZE = 0.05        # m, as in isaac/setup_scene.py
# m from panda_hand to the fingertips: the fingers' collision shapes in Isaac end 112.4 mm below
# the hand, as the URDF's do (finger joint 58.4 mm + finger 53.8 mm). A longer value grips a cube
# higher up, and a tower's middle cube tips over its bottom edge as the fingers close.
FINGERTIP = 0.1124
TIP_CLEARANCE = 0.015   # m between the fingertips and the cube's bottom when gripping
APPROACH = 0.10         # m above the grip height: where straight-down moves start and end
PLACED_XY = 0.01        # m: a cube this close to its target counts as placed
PLACED_Z = CUBE_SIZE / 4  # m: further off in height, it is tilted or not resting where it should
