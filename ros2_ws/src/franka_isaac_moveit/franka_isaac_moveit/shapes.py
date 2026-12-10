"""
Shapes built from cubes, as lists of pick-and-place tasks.

A shape is given by its kind, the cubes to use (by name, in the order they go down), where it
stands (`at`, its centre on the table) and the axis its rows run along:

    row       a b c             side by side
    tower     c / b / a         each on the one before
    pyramid   3 + 2 + 1 or 2 + 1: a row, then each cube across two below it
    sort      a row per colour (the colour is the name's start: red_2 is red), rows apart
    stacks    towers per colour, at most `height` cubes each (no height: one per colour), side
              by side in one row; a cell left empty between colours
    drawing   a picture on the table, a grid of cells (drawing.py); the cubes in drawing.order()

plan() turns a shape into tasks in pick_place's form ({label, cube, to} or {label, cube, onto}),
checking that every spot is free when its cube goes down: the robot's cubes are moved in order in
a copy of where it believes they are. expected() says where each cube ends up, to judge the shape
by Isaac's truth once it is built.

The shape comes from the command as given. layout() refuses, with ShapeError, an unknown kind, a
cube named twice, a pyramid of other than 3 or 6 cubes, a picture its cubes do not match and a
picture drawing.py rejects; plan() refuses a spot already taken.
"""
from collections import namedtuple
import math
from types import SimpleNamespace

from franka_isaac_moveit import drawing
from franka_isaac_moveit.grasp import body_cut, ranked_yaws, TABLE_TIPS

CUBE_SIZE = 0.05        # m: the edge of every cube in the scene
TABLE_CENTRE_Z = 0.0236  # m: a cube's centre lying on the table, in panda_link0
GAP = 0.001             # m between neighbours: placing lands within about 1 mm
STEP = CUBE_SIZE + GAP  # m between neighbours' centres
# m between the rows of `sort`. A cube set down in a row has the fingers across the row, reaching
# 68.5 mm from its centre (grasp.py); the next row's cubes must stay clear of them.
ROW_APART = 0.10
APART = CUBE_SIZE * math.sqrt(2) + 0.005    # m: two cubes turned any way this far apart miss
# Empty cells between towers of two colours in `stacks`. The hand is about 20 cm wide along the
# fingers: one cell (towers 102 mm apart) lets a cube lowered beside a tower three high hit the
# tower and knock it over. Two leave 153 mm.
STACKS_GAP = 2
# Where a shape goes when the robot picks the place: the free place nearest this. Towers by
# colour go to the robot's side of the table, where the arm reaches easily, and leave the middle
# free; at the far side (x 0.65) the hand reaches beside them only in cramped postures.
NEAR = {'stacks': (0.38, 0.0)}
KINDS = ('row', 'tower', 'pyramid', 'sort', 'stacks', 'drawing')    # the kinds layout() builds
# Where a shape stands: its centre on the table (`at`) and the axis its rows run along.
Place = namedtuple('Place', 'at along')


class ShapeError(ValueError):
    """The shape cannot be built as asked: wrong number of cubes, or a spot taken."""


def plan(kind, cubes, at, along='y', cubes_now=None, label='shape', height=None, grid=None):
    """
    Return the tasks that build the shape, in order, as dicts for task.Task.

    `cubes_now` maps every cube the robot knows to where it is now: (x, y) on the table or
    (x, y, level), level 0 on the table. A spot is taken by a cube there at its level or above
    (not one beneath, which a cube may go onto) that is not moved away first: ShapeError.

    A cube where the robot found it may be turned any way, and reaches up to 35 mm from its
    centre: it takes a spot closer than APART. A cube the plan has put down is square to the
    shape, and takes one closer than a cube. A turned cube blocks a spot 52 mm away that a
    square one leaves free.
    """
    goals = layout(kind, cubes, at, along, height, grid)
    where = {name: (*xy[:2], xy[2] if len(xy) > 2 else 0, False)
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
        in_the_way = [name for name, (x, y, at_level, square) in where.items()
                      if name != cube and at_level >= level
                      and math.dist((x, y), spot) < (CUBE_SIZE if square else APART)]
        if in_the_way:
            raise ShapeError(f'{cube} cannot go to ({spot[0]:.3f}, {spot[1]:.3f}): '
                             f'{", ".join(sorted(in_the_way))} is there')
        where[cube] = (*spot, level, True)
        tasks.append(task)
    return tasks


def drawing_cubes(grid, cubes_now, at=(0.50, 0.0)):
    """
    Return the cubes to draw `grid` with, in the order they go down.

    Of each cell's colour, the nearest to it of the cubes in `cubes_now` (name -> (x, y[, level]));
    ShapeError if it cannot.
    """
    try:
        cells = drawing.parse(grid)
        cell_order = drawing.order(cells)
        free = {n: xy[:2] for n, xy in cubes_now.items() if colour(n) in drawing.COLOURS.values()}
        return drawing.assign(cells, cell_order, drawing.spots(cells, at), free)
    except drawing.DrawingError as error:
        raise ShapeError(str(error)) from None


def waits_for(kind, cubes, at, along='y', cubes_now=None, height=None, grid=None):
    """
    Return, for every cube of the shape, the cubes of the shape that must be moved before it.

    The cubes it goes onto, and the cubes of the shape standing where it goes (found there, so
    turned any way: closer than APART). With these kept, the cubes may go down in any order,
    not only plan()'s: the one free to grip now first.
    """
    goals = layout(kind, cubes, at, along, height, grid)
    final = expected(kind, cubes, at, along, height, grid)
    now = {name: xy[:2] for name, xy in (cubes_now or {}).items() if name in goals}
    waits = {cube: (set(goal) if isinstance(goal, list) else set())
             | {other for other, xy in now.items()
                if other != cube and math.dist(xy, final[cube][:2]) < APART}
             for cube, goal in goals.items()}
    if kind == 'drawing':
        # A picture's cubes come in drawing.order, each with a free axis for the fingers when
        # its turn comes; out of that order a cube can come last between three neighbours with
        # no axis free. Each waits for the cubes of the cells beside it that come before it.
        cells = drawing.order(drawing.parse(grid))
        for i, (cube, cell) in enumerate(zip(cubes, cells)):
            waits[cube] |= {cubes[j] for j, other in enumerate(cells[:i])
                            if abs(other[0] - cell[0]) + abs(other[1] - cell[1]) == 1}
    return waits


def by_side(cubes, cubes_now, along='y'):
    """
    Return the cubes of towers by colour, colour by colour along the row as they now stand.

    Each colour's tower goes on the side of the row where its cubes are, whatever order the
    colours were named in, so no tower's cell is where a cube of another colour still stands.
    Within a colour the order is kept (bottom first).
    """
    axis = 1 if along == 'y' else 0
    side = {}
    for name in dict.fromkeys(map(colour, cubes)):
        mine = [cubes_now[c][axis] for c in cubes if colour(c) == name and c in cubes_now]
        side[name] = sum(mine) / len(mine) if mine else 0.0
    return sorted(cubes, key=lambda c: side[colour(c)])


def free_place(kind, cubes, along, cubes_now, near=None, area=((0.33, 0.68), (-0.25, 0.25)),
               clear=0.10, step=0.01, height=None, grid=None):
    """
    Return where the shape can stand, the free place nearest `near` (NEAR, or the middle), or None.

    Every spot of the shape must lie in `area` (where a cube can be set down, as grasp.FREE_AREA),
    the shape must plan (no spot taken), and the cubes must stand `clear` of every spot, leaving
    the fingers room: first every cube, then, with no such place, only those not in the shape.
    Every cube comes first because a shape among its own cubes still to be moved can box one of
    them in with the next it sets down. The hand's body must miss the stacked cubes as each
    cube goes down (body_clear).
    """
    (x_low, x_high), (y_low, y_high) = area
    near = near or NEAR.get(kind, (0.50, 0.0))
    centres = [(x_low + i * step, y_low + j * step)
               for i in range(round((x_high - x_low) / step) + 1)
               for j in range(round((y_high - y_low) / step) + 1)]
    centres.sort(key=lambda c: math.dist(c, near))
    everyone = [xy[:2] for xy in cubes_now.values()]
    not_in_it = [xy[:2] for name, xy in cubes_now.items() if name not in cubes]
    for others in (everyone, not_in_it):
        for at in centres:
            spots = [xyl[:2] for xyl in expected(kind, cubes, at, along, height,
                                                 grid).values()]
            if not all(x_low <= x <= x_high and y_low <= y <= y_high for x, y in spots):
                continue
            if any(math.dist(spot, other) < clear for spot in spots for other in others):
                continue
            if not body_clear(kind, cubes, at, along, cubes_now, height, grid):
                continue
            try:
                plan(kind, cubes, at, along, cubes_now, height=height, grid=grid)
            except ShapeError:
                continue
            return at
    return None


def body_clear(kind, cubes, at, along, cubes_now, height=None, grid=None):
    """
    Return whether the hand's body misses every stacked cube as each cube of the shape goes down.

    Cube by cube in the shape's order, the hand turns as pick_place turns it (the first of
    grasp.ranked_yaws, with the cubes already down and every other cube in the way). A fixed
    distance from stacked cubes is wrong both ways: a hand turned across a row fits closer, and
    a cube whose neighbour forces the fingers across the row turns the body towards a tower
    further off.
    """
    def cube(x, y, level):
        return SimpleNamespace(x=x, y=y, z=TABLE_CENTRE_Z + level * CUBE_SIZE, yaw=0.0)

    others = {name: cube(*xyl[:2], xyl[2] if len(xyl) > 2 else 0)
              for name, xyl in cubes_now.items() if name not in cubes}
    stacked = [c for c in others.values() if c.z > TABLE_CENTRE_Z + CUBE_SIZE / 2]
    down = {}
    for name, goal in layout(kind, cubes, at, along, height, grid).items():
        if isinstance(goal, list):
            under = [down.get(n) or others[n] for n in goal]
            x, y = centre((c.x, c.y) for c in under)
            level = round((max(c.z for c in under) - TABLE_CENTRE_Z) / CUBE_SIZE) + 1
        else:
            (x, y), level = goal[:2], 0
        tips = TABLE_TIPS + level * CUBE_SIZE
        yaw = ranked_yaws(x, y, 0.0, tips, list(others.values()) + list(down.values()))[0][0]
        if body_cut(x, y, yaw, tips, stacked) > 0:
            return False
        down[name] = cube(x, y, level)
    return True


def layout(kind, cubes, at, along='y', height=None, grid=None):
    """
    Return {cube: goal} in building order; a goal is a table spot (x, y) or the cubes beneath.

    Cubes beneath are named, so the cube goes onto where they really ended up.
    """
    cubes = list(cubes)
    if len(set(cubes)) != len(cubes):
        raise ShapeError('a cube is named twice')
    place = Place(at, along)
    goals_of = {
        'row': lambda: row_goals(cubes, place),
        'tower': lambda: tower_goals(cubes, at),
        'pyramid': lambda: pyramid_goals(cubes, place),
        'sort': lambda: sort_goals(cubes, place),
        'stacks': lambda: stacks_goals(cubes, place, height),
        'drawing': lambda: drawing_goals(cubes, at, grid),
    }
    if kind not in goals_of:
        raise ShapeError(f'no shape called {kind}: {", ".join(KINDS)}')
    return goals_of[kind]()


def row_goals(cubes, place):
    """Return the goals of the cubes side by side."""
    return dict(zip(cubes, spots(len(cubes), place.at, place.along)))


def tower_goals(cubes, at):
    """Return the goals of the cubes each on the one before, the first at `at`."""
    if not cubes:
        raise ShapeError('a tower needs a cube')
    return {cubes[0]: tuple(at), **{c: [below_c] for below_c, c in zip(cubes, cubes[1:])}}


def pyramid_goals(cubes, place):
    """Return the goals of a row of 3 or 2, then each cube across two below it."""
    if len(cubes) not in (3, 6):
        raise ShapeError(f'a pyramid takes 3 or 6 cubes, not {len(cubes)}')
    width = 2 if len(cubes) == 3 else 3
    layer = cubes[:width]
    goals = dict(zip(layer, spots(width, place.at, place.along)))
    rest = cubes[width:]
    while rest:
        upper, rest = rest[:len(layer) - 1], rest[len(layer) - 1:]
        goals.update({c: [a, b] for c, a, b in zip(upper, layer, layer[1:])})
        layer = upper
    return goals


def sort_goals(cubes, place):
    """Return the goals of a row per colour, rows ROW_APART apart."""
    colours = []
    for cube in cubes:
        if colour(cube) not in colours:
            colours.append(colour(cube))
    across = 'x' if place.along == 'y' else 'y'
    rows = spots(len(colours), place.at, across, step=ROW_APART)
    goals = {}
    for row_at, name in zip(rows, colours):
        members = [c for c in cubes if colour(c) == name]
        goals.update(zip(members, spots(len(members), row_at, place.along)))
    return goals


def stacks_goals(cubes, place, height):
    """Return the goals of towers per colour, at most `height` cubes each, side by side."""
    if not height:              # none given (the command line's 0): one tower per colour
        height = max(sum(colour(c) == name for c in cubes) for name in map(colour, cubes))
    if height < 1:
        raise ShapeError('stacks need a height of 1 or more: how many cubes a tower holds')
    towers = colour_towers(cubes, height)
    cells = tower_cells(towers)
    row = spots(len(cells), place.at, place.along)
    bottoms = iter(spot for spot, cell in zip(row, cells) if cell)
    goals = {}
    for (_, members), bottom in zip(towers, bottoms):
        goals[members[0]] = bottom
        goals.update({c: [below_c] for below_c, c in zip(members, members[1:])})
    return goals


def colour_towers(cubes, height):
    """Return (colour, cubes bottom up) per tower, colour by colour in first-named order."""
    towers = []
    for name in dict.fromkeys(colour(c) for c in cubes):
        members = [c for c in cubes if colour(c) == name]
        towers += [(name, members[i:i + height]) for i in range(0, len(members), height)]
    return towers


def tower_cells(towers):
    """Return a cell per tower (its colour), with STACKS_GAP empty ones (None) between colours."""
    cells, last = [], None
    for name, _ in towers:
        if last is not None and name != last:
            cells += [None] * STACKS_GAP
        cells.append(name)
        last = name
    return cells


def drawing_goals(cubes, at, grid):
    """Return the goals of a picture on the table, the cubes in drawing.order()."""
    try:
        cells = drawing.parse(grid or [])
        cell_order = drawing.order(cells)
    except drawing.DrawingError as error:
        raise ShapeError(str(error)) from None
    if len(cubes) != len(cell_order) or any(
            colour(cube) != cells[cell] for cube, cell in zip(cubes, cell_order)):
        raise ShapeError('the cubes do not match the picture: drawing.assign gives them')
    where = drawing.spots(cells, at)
    return {cube: where[cell] for cube, cell in zip(cubes, cell_order)}


def expected(kind, cubes, at, along='y', height=None, grid=None):
    """Return {cube: (x, y, level)}: where each cube stands once the shape is built."""
    goals = layout(kind, cubes, at, along, height, grid)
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
