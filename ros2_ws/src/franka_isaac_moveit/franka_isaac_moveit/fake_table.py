"""Cubes on a table that move as told, without the robot: to measure the language model."""
import math
from types import SimpleNamespace

from franka_isaac_moveit import grasp, shapes

CUBE_SIZE = 0.05     # m, a cube's edge
AREA = ((0.33, 0.68), (-0.25, 0.25))     # m, where a cube can be set down (grasp.FREE_AREA)


class FakeTable:
    """
    Cubes on a table that move as told, for measuring the model without the robot.

    It refuses what the robot would: unknown cubes, a cube with another on it, a spot taken, a
    shape that does not plan. It does not grip, so nothing fails for want of room.
    """

    def __init__(self, cubes):
        """`cubes`: name -> [x, y, level], level 0 on the table."""
        self.cubes = {name: list(xyl) for name, xyl in cubes.items()}

    def see(self):
        lines = [f'{n}: {n.split("_")[0]}, x {x:.2f}, y {y:.2f}, level {level}'
                 for n, (x, y, level) in sorted(self.cubes.items())]
        return '\n'.join(lines) or 'no cubes'

    def on(self, name):
        x, y, level = self.cubes[name]
        return [n for n, (ox, oy, ol) in self.cubes.items()
                if n != name and ol == level + 1 and math.dist((x, y), (ox, oy)) < CUBE_SIZE]

    def move(self, cube, onto, to):
        for name in [cube] + onto:
            if name not in self.cubes:
                return f'no cube called {name}: call see for the names'
        if self.on(cube):
            top = self.on(cube)[0]
            return f'{cube} has {top} on it: {self.aside_hint(top, [cube] + onto)}'
        if onto:
            if cube in onto:
                return f'{cube} cannot go onto itself'
            covered = [b for b in onto if self.on(b)]
            if covered:
                top = self.on(covered[0])[0]
                return (f'{covered[0]} already has {top} on it: '
                        f'{self.aside_hint(top, [cube] + onto)}')
            x = sum(self.cubes[b][0] for b in onto) / len(onto)
            y = sum(self.cubes[b][1] for b in onto) / len(onto)
            level = max(self.cubes[b][2] for b in onto) + 1
        else:
            (x_low, x_high), (y_low, y_high) = AREA
            x, y = to
            if not (x_low <= x <= x_high and y_low <= y <= y_high):
                return (f'({x:.2f}, {y:.2f}) is out of reach: '
                        f'x {x_low}..{x_high}, y {y_low}..{y_high}')
            taken = [n for n, (ox, oy, _) in self.cubes.items()
                     if n != cube and math.dist((x, y), (ox, oy)) < CUBE_SIZE]
            if taken:
                return f'({x:.2f}, {y:.2f}) is taken by {", ".join(taken)}'
            level = 0
        self.cubes[cube] = [x, y, level]
        where = f'onto {" and ".join(onto)}' if onto else f'to ({x:.2f}, {y:.2f})'
        return f'done: {cube} moved {where}'

    def draw(self, picture, at):
        now = {n: tuple(v) for n, v in self.cubes.items()}
        try:
            cubes = shapes.drawing_cubes(picture, now)
            if at is None:
                at = shapes.free_place('drawing', cubes, 'y', now, grid=picture)
                if at is None:
                    return 'no free place on the table for the picture'
            shapes.plan('drawing', cubes, at, 'y', now, grid=picture)
            final = shapes.expected('drawing', cubes, at, 'y', grid=picture)
        except shapes.ShapeError as error:
            return f'cannot draw it: {error}'
        self.last_picture = {name: list(self.cubes[name]) for name in final}
        for name, spot in final.items():
            self.cubes[name] = list(spot)
        return f'done: a picture of {len(cubes)} cubes at ({at[0]:.2f}, {at[1]:.2f})'

    def clear(self):
        if not getattr(self, 'last_picture', None):
            return 'there is no picture to clear'
        self.cubes.update(self.last_picture)
        count, self.last_picture = len(self.last_picture), None
        return f'done: the {count} cubes of the picture are back where they came from'

    def look(self):
        """Draw the table from above as a PNG, turned as the user sees it."""
        import cv2
        import numpy as np
        size, (x_low, x_high), (y_low, y_high) = 480, (0.28, 0.82), (-0.32, 0.32)
        image = np.full((size, size, 3), 200, np.uint8)          # a grey table
        bgr = {'red': (40, 40, 210), 'green': (60, 170, 60), 'blue': (200, 80, 40),
               'yellow': (30, 200, 230)}
        half = CUBE_SIZE / 2
        for name, (x, y, level) in sorted(self.cubes.items(), key=lambda item: item[1][2]):
            # the user's view: the far side (small x) at the top, their left (-y) at the left
            top = int((x - half - x_low) / (x_high - x_low) * size)
            left = int((y - half - y_low) / (y_high - y_low) * size)
            side = int(CUBE_SIZE / (x_high - x_low) * size)
            colour = bgr.get(name.split('_')[0], (90, 90, 90))
            cv2.rectangle(image, (left, top), (left + side - 2, top + side - 2), colour, -1)
        return cv2.imencode('.png', image)[1].tobytes()

    def aside_hint(self, cube, keep_off):
        """
        Say where `cube` could be set aside: a free spot, away from the cubes in `keep_off`.

        A spot is named because a model told only to move a cube first may set it on the very cube
        it is to stack on.
        """
        others = [SimpleNamespace(x=x, y=y, z=CUBE_SIZE / 2 + level * CUBE_SIZE, yaw=0.0)
                  for n, (x, y, level) in self.cubes.items() if n != cube]
        x, y, _ = self.cubes[cube]
        spot = grasp.free_spot((x, y), others,
                               keep_off=[tuple(self.cubes[k][:2]) for k in keep_off])
        if spot is None:
            return f'move {cube} off first'
        return f'move {cube} to a free spot first, e.g. x {spot[0]:.2f}, y {spot[1]:.2f}'

    def build(self, shape, cubes, height, at, along):
        missing = [c for c in cubes if c not in self.cubes]
        if missing:
            return f'no cube called {", ".join(missing)}: call see for the names'
        now = {n: tuple(v) for n, v in self.cubes.items()}
        if shape == 'stacks':       # as the robot does (shape_build.plan_shape)
            cubes = shapes.by_side(cubes, now, along)
        try:
            if at is None:
                at = shapes.free_place(shape, cubes, along, now, height=height)
                if at is None:
                    return f'no free place on the table for the {shape}'
            shapes.plan(shape, cubes, at, along, now, height=height)
            final = shapes.expected(shape, cubes, at, along, height)
        except shapes.ShapeError as error:
            return f'cannot build the {shape}: {error}'
        for name, spot in final.items():
            self.cubes[name] = list(spot)
        return f'done: {shape} of {", ".join(cubes)} at ({at[0]:.2f}, {at[1]:.2f})'
