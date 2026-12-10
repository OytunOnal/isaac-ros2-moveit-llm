"""Shapes become pick-and-place tasks in order, onto free spots only."""
import math

from franka_isaac_moveit import drawing, shapes
from franka_isaac_moveit.shapes import (expected, free_place, plan, ROW_APART, ShapeError,
                                        STEP, waits_for)
import pytest

AT = (0.45, 0.10)       # metres (x, y): the spot the shapes are built around


def test_a_row_is_centred_on_its_spot_one_step_apart():
    tasks = plan('row', ['red_1', 'blue_1', 'green_1'], AT, along='y')
    assert [t['to'] for t in tasks] == [[0.45, round(0.10 - STEP, 4)], [0.45, 0.10],
                                        [0.45, round(0.10 + STEP, 4)]]


def test_a_tower_puts_each_cube_on_the_one_before():
    tasks = plan('tower', ['red_1', 'blue_1', 'green_1'], AT)
    assert tasks == [{'label': 'shape1', 'cube': 'red_1', 'to': [0.45, 0.10]},
                     {'label': 'shape2', 'cube': 'blue_1', 'onto': 'red_1'},
                     {'label': 'shape3', 'cube': 'green_1', 'onto': 'blue_1'}]
    assert expected('tower', ['red_1', 'blue_1', 'green_1'], AT)['green_1'] == (0.45, 0.10, 2)


def test_a_pyramid_of_six_bridges_each_layer_across_the_one_below():
    cubes = ['red_1', 'red_2', 'red_3', 'blue_1', 'blue_2', 'green_1']
    tasks = plan('pyramid', cubes, AT)
    onto = [t.get('onto') for t in tasks]
    assert onto == [None, None, None, ['red_1', 'red_2'], ['red_2', 'red_3'], ['blue_1', 'blue_2']]
    top = expected('pyramid', cubes, AT)['green_1']
    assert math.isclose(top[0], 0.45) and math.isclose(top[1], 0.10) and top[2] == 2


def test_sort_makes_a_row_per_colour_rows_apart():
    cubes = ['red_1', 'blue_1', 'red_2', 'blue_2']
    final = expected('sort', cubes, AT, along='y')
    assert math.isclose(final['red_1'][0], final['red_2'][0])
    assert math.isclose(final['blue_1'][0] - final['red_1'][0], ROW_APART)
    assert math.isclose(final['red_2'][1] - final['red_1'][1], STEP)


def test_a_spot_taken_by_another_cube_is_refused():
    with pytest.raises(ShapeError, match='green_3 is there'):
        now = {'red_1': (0.3, -0.2), 'blue_1': (0.6, -0.2), 'green_3': (0.45, 0.13)}
        plan('row', ['red_1', 'blue_1'], AT, cubes_now=now)


def test_a_cube_of_the_shape_moved_out_first_frees_its_spot():
    # blue_1 sits where red_1 goes; it is not moved first, so that is refused...
    now = {'red_1': (0.3, -0.2), 'blue_1': (0.45, 0.10)}
    with pytest.raises(ShapeError, match='blue_1 is there'):
        plan('tower', ['red_1', 'blue_1'], AT, cubes_now=now)
    # ...but a cube already standing where the tower starts can be its base.
    assert plan('tower', ['blue_1', 'red_1'], AT, cubes_now=now)[1]['onto'] == 'blue_1'


def test_wrong_counts_are_refused():
    with pytest.raises(ShapeError):
        plan('pyramid', ['red_1', 'red_2'], AT)
    with pytest.raises(ShapeError):
        plan('row', ['red_1', 'red_1'], AT)


def test_a_free_place_keeps_clear_of_the_other_cubes():
    now = {'red_1': (0.36, -0.22), 'green_1': (0.66, 0.22), 'blue_1': (0.50, 0.0)}
    at = free_place('tower', ['red_1', 'green_1'], 'y', now)
    assert at is not None and math.dist(at, (0.50, 0.0)) >= 0.10
    assert free_place('row', ['red_1', 'green_1'], 'y', now, near=(0.36, -0.22)) is not None


def test_no_free_place_on_a_full_table():
    now = {f'blue_{i}': (0.33 + 0.07 * (i % 6), -0.25 + 0.07 * (i // 6)) for i in range(48)}
    assert free_place('tower', ['red_1'], 'y', {**now, 'red_1': (0.9, 0.0)}) is None


def test_stacks_make_towers_per_colour_side_by_side_two_cells_apart_between_colours():
    cubes = ['red_1', 'blue_1', 'red_2', 'red_3', 'blue_2', 'green_1']
    final = expected('stacks', cubes, AT, along='y', height=2)
    assert final['red_2'][2] == 1 and final['red_3'][2] == 0 and final['blue_2'][2] == 1
    ys = sorted({round(v[1], 4) for v in final.values()})
    assert len(ys) == 4                     # red, red, blue, green towers
    steps = [round(b - a, 4) for a, b in zip(ys, ys[1:])]
    assert steps == [round(STEP, 4), round(3 * STEP, 4), round(3 * STEP, 4)]
    tasks = plan('stacks', cubes, AT, height=2)
    assert {t['cube']: t.get('onto') for t in tasks}['red_2'] == 'red_1'


def test_towers_by_colour_go_to_the_robots_side_when_it_is_free():
    # The spread layout of eval/agent_commands.yaml: the middle taken, the robot's side free.
    now = {'red_1': (0.40, -0.15), 'red_2': (0.55, 0.10), 'red_3': (0.62, -0.18),
           'blue_1': (0.50, 0.00), 'blue_2': (0.38, 0.15), 'green_1': (0.60, -0.05),
           'green_2': (0.45, 0.20)}
    at = free_place('stacks', list(now), 'y', now, height=3)
    assert at is not None and at[0] < 0.45      # the robot's side, not the far side
    assert free_place('tower', ['red_1'], 'y', now) != at     # other shapes: near the middle


def test_stacks_without_a_height_make_one_tower_per_colour():
    # A model that leaves the height out gets towers, not a refusal: asked again, it would
    # announce the build twice.
    cubes = ['red_1', 'red_2', 'red_3', 'green_1', 'green_2']
    towers = expected('stacks', cubes, AT, 'y')
    assert {towers[c][2] for c in cubes} == {0, 1, 2}
    assert len({towers[c][:2] for c in cubes}) == 2
    with pytest.raises(ShapeError, match='height'):
        plan('stacks', ['red_1'], AT, height=-1)


def test_a_cube_where_the_robot_found_it_takes_more_room_than_one_the_plan_put_down():
    # 52 mm from a spot: a found cube may be turned and reach over it; one the shape put down
    # is square and does not (a row's neighbours stand 51 mm apart).
    now = {'red_1': (0.3, -0.2), 'blue_1': (0.6, -0.2), 'green_9': (0.45, 0.10 + 0.052)}
    with pytest.raises(ShapeError, match='green_9 is there'):
        plan('tower', ['red_1', 'blue_1'], AT, cubes_now=now)
    assert len(plan('row', ['red_1', 'blue_1'], AT, cubes_now={'red_1': (0.3, -0.2),
                                                               'blue_1': (0.6, -0.2)})) == 2


def test_a_cube_waits_for_the_cubes_it_goes_onto_and_for_shape_cubes_on_its_spot():
    cubes = ['red_1', 'red_2', 'blue_1']
    now = {'red_1': (0.30, -0.2), 'red_2': (0.60, -0.2), 'blue_1': (0.45, -0.07)}
    waits = waits_for('stacks', cubes, AT, 'y', now, height=2)
    # Found far from every spot, a cube waits only for those it goes onto; standing on another's
    # spot, that one waits for it.
    assert waits['red_1'] == set() and waits['red_2'] == {'red_1'}
    spot = expected('stacks', cubes, AT, 'y', 2)['red_1'][:2]
    waits = waits_for('stacks', cubes, AT, 'y', {**now, 'blue_1': spot}, height=2)
    assert waits['red_1'] == {'blue_1'}


def test_a_free_place_keeps_clear_of_the_shape_s_own_cubes_too_when_it_can():
    now = {'red_1': (0.50, 0.0), 'green_1': (0.50, 0.06)}
    at = free_place('row', ['red_1', 'green_1'], 'y', now)
    assert all(math.dist(spot[:2], xy) >= 0.10 for spot in
               expected('row', ['red_1', 'green_1'], at, 'y').values() for xy in now.values())


def test_a_pictures_cubes_wait_for_the_cells_beside_them_that_come_first():
    # A tree with a full bottom row: a cell first in the order must still wait for its
    # neighbours, or it is laid last, squeezed between three of them.
    grid = ['...Y...', '..G.G..', '.R.Y.B.', 'GBRGRBG', '...R...']
    cells = drawing.parse(grid)
    order = drawing.order(cells)
    cubes = [f'{cells[c]}_{i}' for i, c in enumerate(order)]
    waits = waits_for('drawing', cubes, AT, 'y', {}, grid=grid)
    for i, cell in enumerate(order):
        for j, other in enumerate(order):
            beside = abs(other[0] - cell[0]) + abs(other[1] - cell[1]) == 1
            assert (cubes[j] in waits[cubes[i]]) == (beside and j < i), (cell, other)


def test_a_free_place_keeps_the_hand_s_body_clear_of_towers():
    # A pyramid set 120 mm from a tower two cubes high would put the hand's body into it.
    now = {'blue_1': (0.38, 0.0, 0), 'blue_2': (0.38, 0.0, 1),
           'red_1': (0.62, -0.18, 0), 'red_2': (0.55, 0.15, 0), 'red_3': (0.62, 0.18, 0)}
    reds = ['red_1', 'red_2', 'red_3']
    at = free_place('pyramid', reds, 'y', now, near=(0.50, 0.0))
    assert at != (0.50, 0.0) and shapes.body_clear('pyramid', reds, at, 'y', now)


def test_towers_by_colour_stand_where_they_do_whatever_order_the_colours_come_in():
    # Listed blue first, the blue tower's cell is where a red cube still stands, and the towers
    # would move to the table's edge by the robot's base, where grips slip.
    now = {'blue_1': (0.38, 0.15, 0), 'blue_2': (0.50, 0.0, 0), 'green_1': (0.45, 0.20, 0),
           'green_2': (0.60, -0.05, 0), 'red_1': (0.40, -0.15, 0), 'red_2': (0.55, 0.10, 0),
           'red_3': (0.62, -0.18, 0)}
    reds_first = ['red_1', 'red_2', 'red_3', 'green_1', 'green_2', 'blue_1', 'blue_2']
    blues_first = ['blue_1', 'blue_2', 'green_1', 'green_2', 'red_1', 'red_2', 'red_3']
    places = {free_place('stacks', shapes.by_side(cubes, now), 'y', now)
              for cubes in (reds_first, blues_first)}
    assert places == {(0.38, 0.0)}
    assert shapes.by_side(blues_first, now)[:3] == ['red_1', 'red_2', 'red_3']


def palette():
    """isaac/setup_scene.py's palette: rows of cubes along both sides, every other one stacked."""
    spots = ([(0.34 + i * 0.0567, side * 0.25, 0) for side in (-1, 1) for i in range(7)]
             + [(0.34 + i * 0.0567, side * 0.25, 1) for side in (-1, 1) for i in (1, 3, 5)])
    names = [f'{c}_{n}' for n in range(1, 6) for c in ('red', 'blue', 'green', 'yellow')]
    return dict(zip(names, spots))


def test_a_drawing_fits_between_the_palette_rows_with_the_hand_turned_clear_of_them():
    # The palette's rows are 0.5 m apart. A tree seven cells wide fits between them only with
    # the hand turned across the rows, its body missing them; a fixed 144 mm from every
    # stacked cube leaves it no place.
    now = palette()
    tree = ['...Y...', '..G.G..', '.G.R.G.', 'RYBBBYR', '...R...']
    cubes = shapes.drawing_cubes(tree, now)
    assert free_place('drawing', cubes, 'y', now, grid=tree) is not None


def test_the_hand_body_clear_is_judged_on_the_yaw_each_cube_will_be_set_down_at():
    # The pyramid's second base cube, set beside the first, must be put down with the fingers
    # across the row; that turns the body towards a tower 120 mm off, into its upper cube.
    now = {'blue_1': (0.38, 0.0, 0), 'blue_2': (0.38, 0.0, 1),
           'red_1': (0.62, -0.18, 0), 'red_2': (0.55, 0.15, 0), 'red_3': (0.62, 0.18, 0)}
    reds = ['red_1', 'red_2', 'red_3']
    assert not shapes.body_clear('pyramid', reds, (0.50, 0.0), 'y', now)
    assert shapes.body_clear('pyramid', reds, (0.56, 0.0), 'y', now)
