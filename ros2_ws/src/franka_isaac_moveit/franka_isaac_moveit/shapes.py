"""
Shapes built from cubes, as lists of pick-and-place tasks.

A shape is given by its kind, the cubes to use (by name, in the order they go down), where it
stands (`at`, its centre on the table) and the axis its rows run along:

    row       a b c             side by side
    tower     c / b / a         each on the one before
    pyramid   3 + 2 + 1 or 2 + 1: a row, then each cube across two below it
    sort      a row per colour (the colour is the name's start: red_2 is red), rows apart

plan() turns a shape into tasks in pick_place's form ({label, cube, to} or {label, cube, onto}),
checking that every spot is free when its cube goes down: the robot's cubes are moved in order in
a copy of where it believes they are. expected() says where each cube ends up, to judge the shape
by Isaac's truth once it is built.
"""
import math

CUBE_SIZE = 0.05
GAP = 0.005             # m between neighbours: placing is good to ~1.5 mm, so none is pushed
STEP = CUBE_SIZE + GAP
# m between the rows of `sort`. A cube set down in a row has the fingers across the row, reaching
# 68.5 mm from its centre (grasp.py); the next row's cubes must stay clear of them.
ROW_APART = 0.10
KINDS = ('row', 'tower', 'pyramid', 'sort')


class ShapeError(ValueError):
    """The shape cannot be built as asked: wrong number of cubes, or a spot taken."""


def plan(kind, cubes, at, along='y', cubes_now=None, label='shape'):
    """
    Return the tasks that build the shape, in order, as dicts for pick_place.Task.

    `cubes_now` maps every cube the robot knows to where it is now: (x, y) on the table or
    (x, y, level), level 0 on the table. A spot is taken by a cube there at its level or above
    (not one beneath, which a cube may go onto) that is not moved away first: ShapeError.
    """
    goals = layout(kind, cubes, at, along)
    where = {name: (*xy[:2], xy[2] if len(xy) > 2 else 0)
             for name, xy in (cubes_now or {}).items()}
    tasks = []
    for number, (cube, goal) in enumerate(goals.items(), start=1):
        task = {'label': f'{label}{number}', 'cube': cube}
        if isinstance(goal, list):
            task['onto'] = goal[0] if len(goal) == 1 else goal
            spot = centre(where[name] for name in goal)
            level = max(where[name][2] for name in goal) + 1
        else:
            task['to'] = [round(goal[0], 4), round(goal[1], 4)]
            spot, level = goal, 0
        in_the_way = [name for name, (x, y, at_level) in where.items()
                      if name != cube and at_level >= level
                      and math.dist((x, y), spot) < CUBE_SIZE]
        if in_the_way:
            raise ShapeError(f'{cube} cannot go to ({spot[0]:.3f}, {spot[1]:.3f}): '
                             f'{", ".join(sorted(in_the_way))} is there')
        where[cube] = (*spot, level)
        tasks.append(task)
    return tasks


def layout(kind, cubes, at, along='y'):
    """
    Return {cube: goal} in building order; a goal is a table spot (x, y) or the cubes beneath.

    Cubes beneath are named, so the cube goes onto where they really ended up.
    """
    cubes = list(cubes)
    if len(set(cubes)) != len(cubes):
        raise ShapeError('a cube is named twice')
    if kind == 'row':
        return dict(zip(cubes, spots(len(cubes), at, along)))
    if kind == 'tower':
        if not cubes:
            raise ShapeError('a tower needs a cube')
        return {cubes[0]: tuple(at), **{c: [below_c] for below_c, c in zip(cubes, cubes[1:])}}
    if kind == 'pyramid':
        if len(cubes) not in (3, 6):
            raise ShapeError(f'a pyramid takes 3 or 6 cubes, not {len(cubes)}')
        width = 2 if len(cubes) == 3 else 3
        layer = cubes[:width]
        goals = dict(zip(layer, spots(width, at, along)))
        rest = cubes[width:]
        while rest:
            upper, rest = rest[:len(layer) - 1], rest[len(layer) - 1:]
            goals.update({c: [a, b] for c, a, b in zip(upper, layer, layer[1:])})
            layer = upper
        return goals
    if kind == 'sort':
        colours = []
        for cube in cubes:
            if colour(cube) not in colours:
                colours.append(colour(cube))
        across = 'x' if along == 'y' else 'y'
        rows = spots(len(colours), at, across, step=ROW_APART)
        goals = {}
        for row_at, name in zip(rows, colours):
            members = [c for c in cubes if colour(c) == name]
            goals.update(zip(members, spots(len(members), row_at, along)))
        return goals
    raise ShapeError(f'no shape called {kind}: {", ".join(KINDS)}')


def expected(kind, cubes, at, along='y'):
    """Return {cube: (x, y, level)}: where each cube stands once the shape is built."""
    goals = layout(kind, cubes, at, along)
    final = {}
    for cube, goal in goals.items():
        if isinstance(goal, list):
            x, y = centre(final[name][:2] for name in goal)
            final[cube] = (x, y, max(final[name][2] for name in goal) + 1)
        else:
            final[cube] = (goal[0], goal[1], 0)
    return final


def spots(count, at, along, step=STEP):
    """Return `count` table spots `step` apart along x or y, centred on `at`."""
    if count < 1:
        raise ShapeError('no cubes')
    dx, dy = (step, 0.0) if along == 'x' else (0.0, step)
    return [(at[0] + (i - (count - 1) / 2) * dx, at[1] + (i - (count - 1) / 2) * dy)
            for i in range(count)]


def centre(points):
    points = list(points)
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))


def colour(cube):
    return cube.split('_')[0]
