"""The hand turns so its open fingers miss the cubes beside the one it grips."""
from dataclasses import dataclass
import math

from franka_isaac_moveit.grasp import deepest_cut, free_yaws, ranked_yaws

Z = 0.0236              # metres: a cube's centre on the table
TIPS = 0.014            # metres: fingertips 15 mm above the table, gripping a cube on it
STEP = 0.052            # metres: cubes side by side, 2 mm apart


@dataclass
class Cube:
    x: float
    y: float
    z: float = Z
    yaw: float = 0.0


def test_nothing_near_keeps_the_cube_s_own_yaw():
    assert free_yaws(0.5, 0.0, 0.0, TIPS, [Cube(0.7, 0.2)]) == [0.0, math.pi / 2]


def test_neighbours_along_x_leave_the_fingers_along_y():
    row = [Cube(0.5 - STEP, 0.0), Cube(0.5 + STEP, 0.0)]
    assert free_yaws(0.5, 0.0, 0.0, TIPS, row) == [0.0]


def test_neighbours_along_y_turn_the_hand_90_degrees():
    column = [Cube(0.5, -STEP), Cube(0.5, STEP)]
    assert free_yaws(0.5, 0.0, 0.0, TIPS, column) == [math.pi / 2]


def test_boxed_in_on_both_axes_has_no_way_to_grip():
    around = [Cube(0.5 - STEP, 0.0), Cube(0.5, STEP)]
    assert free_yaws(0.5, 0.0, 0.0, TIPS, around) == []


def test_cubes_below_the_fingertips_are_not_in_the_way():
    # Gripping the top of a tower of two: the fingertips stay above cubes on the table.
    table = [Cube(0.5, STEP), Cube(0.5, -STEP)]
    assert free_yaws(0.5, 0.0, 0.0, TIPS + 0.05, table) == [0.0, math.pi / 2]


def test_a_turned_cube_offers_its_own_yaw_and_a_quarter_turn_back_towards_zero():
    yaws = free_yaws(0.5, 0.0, math.radians(30), TIPS, [])
    assert [round(math.degrees(y)) for y in yaws] == [30, -60]


def test_a_turned_neighbour_reaches_further_than_a_square_one():
    # 92 mm away along the finger axis: a square neighbour reaches 25 mm and leaves 67, clear of
    # the fingers' 59.5 and the 5 mm margin; one turned 45 degrees reaches 35.4 and is in the way.
    assert free_yaws(0.5, 0.0, 0.0, TIPS, [Cube(0.5, 0.092)]) == [0.0, math.pi / 2]
    assert free_yaws(0.5, 0.0, 0.0, TIPS, [Cube(0.5, 0.092, yaw=math.pi / 4)]) == [math.pi / 2]


def test_boxed_in_the_way_with_fewest_cubes_in_it_comes_first_with_their_names():
    around = {'red_2': Cube(0.5 - STEP, 0.0), 'blue_1': Cube(0.5, STEP),
              'blue_2': Cube(0.5, -STEP)}
    assert ranked_yaws(0.5, 0.0, 0.0, TIPS, around) == [
        (math.pi / 2, ['red_2']), (0.0, ['blue_1', 'blue_2'])]


def test_the_narrower_opening_fits_where_the_full_one_did_not():
    # 95 mm away along the finger axis, its near side 70 mm out: fully open, the fingers reach
    # 68.5 mm and with the 5 mm margin it is in the way; at the grip opening they reach 59.5.
    assert free_yaws(0.5, 0.0, 0.0, TIPS, [Cube(0.5, 0.095)]) == [0.0, math.pi / 2]


def test_a_free_spot_is_the_nearest_clear_one_and_keeps_off_what_it_is_told():
    from franka_isaac_moveit.grasp import APART, free_spot
    tower = (0.45, 0.0)
    cubes = [Cube(*tower), Cube(0.45, 0.12), Cube(0.57, 0.0, yaw=math.pi / 4)]
    x, y = free_spot(tower, cubes, keep_off=[tower])
    assert math.dist((x, y), tower) >= 0.12
    assert all(math.dist((x, y), (c.x, c.y)) >= APART for c in cubes)
    assert free_yaws(x, y, 0.0, TIPS, cubes)
    assert free_spot(tower, [Cube(x0 / 100, y0 / 100) for x0 in range(30, 72, 6)
                             for y0 in range(-27, 28, 6)]) is None     # no room left


def test_a_way_brushing_two_cubes_beats_one_landing_on_a_cube():
    # Fingers along y reach 59.5 mm: a cube 3 mm clear of each finger along y is within the
    # margin (brushed); across, fingers along x land 15 mm deep on a cube.
    brush = 0.0595 + 0.025 + 0.003
    around = {'a': Cube(0.5, brush), 'b': Cube(0.5, -brush), 'c': Cube(0.5 + 0.0595 + 0.010, 0.0)}
    assert ranked_yaws(0.5, 0.0, 0.0, TIPS, around) == [(0.0, ['a', 'b']), (math.pi / 2, ['c'])]


def test_how_deep_the_fingers_cut_brushing_is_no_cut():
    brushed = [Cube(0.5, 0.0595 + 0.025 + 0.003)]           # 3 mm clear of a finger
    landed = [Cube(0.5, 0.0595 + 0.025 - 0.010)]            # 10 mm under a finger
    assert deepest_cut(0.5, 0.0, 0.0, TIPS, brushed) == 0.0
    assert math.isclose(deepest_cut(0.5, 0.0, 0.0, TIPS, landed), 0.010)


def test_a_tower_two_high_beside_the_hand_s_body_rules_that_way_out():
    # The hand's body, 204 mm long along the fingers, comes down 46 mm above the fingertips:
    # setting a cube on the table 120 mm from a tower two cubes high, it hits the upper cube.
    tower = [Cube(0.38, 0.0), Cube(0.38, 0.0, Z + 0.05)]
    assert free_yaws(0.50, 0.0, 0.0, TIPS, tower) == [0.0]
    assert free_yaws(0.50, 0.0, 0.0, TIPS, tower[:1]) == [0.0, math.pi / 2]   # one cube: under it
    assert free_yaws(0.50, 0.0, 0.0, TIPS, [Cube(0.33, 0.0), Cube(0.33, 0.0, Z + 0.05)]) == [
        0.0, math.pi / 2]                                                       # past its end
