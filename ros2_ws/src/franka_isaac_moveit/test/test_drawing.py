"""A picture of cubes is laid only in an order the fingers fit, or refused with the reason."""
import math

from franka_isaac_moveit.drawing import (assign, beside, DrawingError, fits, nudged, order, parse,
                                         spots, STEP)
from franka_isaac_moveit.shapes import expected, plan
import pytest


def laid_in_order(cells, cell_order):
    """Whether every cube in `cell_order` has room for the fingers when it goes down."""
    placed = set()
    for cell in cell_order:
        if not fits(cell, placed):
            return False
        placed.add(cell)
    return sorted(cell_order) == sorted(cells)


@pytest.mark.parametrize('grid', [
    ['RRRR'],                                   # a line
    ['R..', 'R..', 'RRR'],                      # a corner
    ['.R.', 'RRR', '.R.'],                      # a crossing
    ['GGG', 'G.G', 'GGG'],                      # a ring
    ['.R.R.', 'R.R.R', 'R...R', '.R.R.', '..R..'],   # a heart outline
    ['B.B', '.B.', 'B.B'],                      # diagonals only
])
def test_lines_corners_crossings_and_outlines_can_be_laid(grid):
    cells = parse(grid)
    assert laid_in_order(cells, order(cells))


def test_a_filled_block_is_refused_with_where_it_is():
    with pytest.raises(DrawingError, match='2x2 block.*rows 2-3 and columns 1-2'):
        order(parse(['R..', 'RR.', 'RR.']))


def test_a_cube_cannot_go_down_between_neighbours_on_two_axes():
    assert fits((1, 1), {(1, 0)}) and fits((1, 1), {(1, 0), (1, 2)})
    assert not fits((1, 1), {(1, 0), (0, 1)})


def test_rows_run_from_the_far_side_columns_from_the_user_s_left():
    where = spots(parse(['R.', '.G']), (0.50, 0.0))
    assert where[(0, 0)][0] < where[(1, 1)][0]          # first row nearer the robot
    assert where[(0, 0)][1] < where[(1, 1)][1]          # first column at the user's left: -y
    assert abs(where[(1, 1)][0] - where[(0, 0)][0] - STEP) < 1e-9


def test_bad_letters_too_big_and_too_few_cubes_say_why():
    with pytest.raises(DrawingError, match="'X'"):
        parse(['RX'])
    with pytest.raises(DrawingError, match='at most'):
        parse(['R' * 9])
    cells = parse(['RRR'])
    with pytest.raises(DrawingError, match='needs 3 red .there are 2.'):
        assign(cells, order(cells), spots(cells, (0.5, 0.0)),
               {'red_1': (0.4, 0.2), 'red_2': (0.6, 0.2), 'blue_1': (0.5, -0.2)})


def test_a_drawing_plans_as_a_shape_each_cube_to_its_cell():
    grid = ['R.G', '.B.']
    cells = parse(grid)
    cell_order = order(cells)
    now = {'red_1': (0.40, 0.22), 'green_1': (0.60, 0.22), 'blue_1': (0.40, -0.22)}
    cubes = assign(cells, cell_order, spots(cells, (0.5, 0.0)), now)
    tasks = plan('drawing', cubes, (0.5, 0.0), cubes_now=now, grid=grid)
    assert sorted(t['cube'] for t in tasks) == ['blue_1', 'green_1', 'red_1']
    final = expected('drawing', cubes, (0.5, 0.0), grid=grid)
    assert final['green_1'][1] > final['red_1'][1]       # green is right of red, from the user


def test_a_cube_that_will_not_go_down_moves_away_from_its_neighbours():
    left, below = (0.50, 0.0), (0.50 + STEP, 0.05)
    x, y = nudged((0.50, 0.05), [left, below, (0.90, 0.90)], 0.002)
    assert math.dist((x, y), (0.50, 0.05)) == pytest.approx(0.002)
    assert y > 0.05 and x < 0.50                        # away from both, the far cube ignored
    assert nudged((0.50, 0.05), [], 0.002) == (0.50, 0.05)


def test_a_cube_goes_beside_its_neighbours_where_they_are_now():
    cell = (0.50, STEP)
    left, below, corner = (0.50, 0.0), (0.50 + STEP, STEP), (0.50 + STEP, 0.0)
    pushed = (0.4987, -0.0012)                  # the left one 1.3 mm off its grid spot
    assert beside(cell, [(left, pushed)]) == pytest.approx((0.4987, STEP - 0.0012))
    # Two next to it: the middle of what they say; a corner neighbour has no say.
    shifted = (0.50 + STEP + 0.002, STEP)
    said = beside(cell, [(left, pushed), (below, shifted), (corner, (0.6, 0.1))])
    assert said == pytest.approx(((0.4987 + 0.502) / 2, (STEP - 0.0012 + STEP) / 2))
    assert beside(cell, []) == cell
