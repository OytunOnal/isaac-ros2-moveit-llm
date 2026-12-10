"""The tracker keeps cube names through moves, occlusion, stacking and unstacking."""
from franka_isaac_moveit.cube_finder import Seen
from franka_isaac_moveit.cube_tracker import Tracker

Z = 0.0236      # metres: a cube's centre on the table
UP = 0.05       # metres: one cube higher


def seen(colour, x, y, level=0):
    return Seen(colour, x, y, Z + level * UP, 0.0, 841, level)


def names(shown):
    return {c.name: (c.colour, round(c.x, 2), round(c.y, 2), round(c.z, 4)) for c in shown}


def test_names_follow_position_and_stay_when_nothing_moves():
    tracker = Tracker()
    first = names(tracker.update([seen('red', 0.5, 0.0), seen('red', 0.35, 0.0)]))
    assert first == {'red_1': ('red', 0.35, 0.0, Z), 'red_2': ('red', 0.5, 0.0, Z)}
    again = names(tracker.update([seen('red', 0.351, 0.0), seen('red', 0.5, 0.001)]))
    assert set(again) == {'red_1', 'red_2'} and again['red_1'][1] == 0.35


def test_a_moved_cube_keeps_its_name():
    tracker = Tracker()
    tracker.update([seen('red', 0.35, 0.0), seen('red', 0.5, 0.0), seen('blue', 0.5, 0.2)])
    moved = names(tracker.update([seen('red', 0.35, 0.0), seen('red', 0.6, -0.2),
                                  seen('blue', 0.5, 0.2)]))
    assert moved['red_2'][1:3] == (0.6, -0.2)
    assert moved['red_1'][1:3] == (0.35, 0.0) and 'red_3' not in moved


# The arm often hides a cube of the colour it puts down: the reported move tells them apart.
def test_a_reported_move_keeps_names_while_another_cube_of_its_colour_is_hidden():
    tracker = Tracker()
    tracker.update([seen('red', 0.35, -0.2), seen('red', 0.5, 0.0)])
    tracker.moved('red_2', 0.425, -0.1, Z, 0.0)
    shown = names(tracker.update([seen('red', 0.425, -0.1)]))      # red_1 hidden by the arm
    assert set(shown) == {'red_2'}
    shown = names(tracker.update([seen('red', 0.35, -0.2), seen('red', 0.425, -0.1)]))
    assert shown['red_1'][1:3] == (0.35, -0.2) and shown['red_2'][1:3] == (0.42, -0.1)


def test_without_a_report_an_unclear_move_gets_a_new_name_not_a_guess():
    tracker = Tracker()
    tracker.update([seen('red', 0.35, -0.2), seen('red', 0.5, 0.0)])
    shown = names(tracker.update([seen('red', 0.425, -0.1)]))      # two reds gone: which moved?
    assert set(shown) == {'red_3'}


def test_a_covered_cube_keeps_its_last_pose_unseen():
    tracker = Tracker()
    tracker.update([seen('red', 0.35, 0.0), seen('blue', 0.5, 0.0)])
    shown = names(tracker.update([seen('blue', 0.35, 0.0, level=1)]))   # blue now on red
    assert shown == {'blue_1': ('blue', 0.35, 0.0, Z + UP)}
    assert not tracker.cubes['red_1'].seen and tracker.cubes['red_1'].x == 0.35


def test_a_tower_seen_first_has_placeholders_that_uncovering_replaces():
    tracker = Tracker()
    shown = names(tracker.update([seen('green', 0.4, -0.15, level=2)]))
    assert shown == {'green_1': ('green', 0.4, -0.15, Z + 2 * UP),
                     'unknown_1': ('unknown', 0.4, -0.15, Z),
                     'unknown_2': ('unknown', 0.4, -0.15, Z + UP)}
    # green moved away: a blue shows where the upper placeholder was, the lower one remains.
    shown = names(tracker.update([seen('green', 0.6, 0.2), seen('blue', 0.4, -0.15, level=1)]))
    assert shown == {'green_1': ('green', 0.6, 0.2, Z), 'blue_1': ('blue', 0.4, -0.15, Z + UP),
                     'unknown_1': ('unknown', 0.4, -0.15, Z)}
    assert 'unknown_2' not in tracker.cubes


def test_an_uncovered_cube_does_not_take_the_name_of_one_out_of_sight():
    tracker = Tracker()
    tracker.update([seen('red', 0.6, 0.2), seen('green', 0.4, -0.15, level=1)])
    # red_1 is out of sight (say under the hand); the cube under green turns out red too.
    shown = names(tracker.update([seen('green', 0.5, 0.0), seen('red', 0.4, -0.15)]))
    assert 'red_2' in shown and shown['red_2'][1:3] == (0.4, -0.15)
    assert tracker.cubes['red_1'].x == 0.6 and not tracker.cubes['red_1'].seen


def test_a_cube_across_two_known_cubes_has_no_placeholder_under_it():
    tracker = Tracker()
    tracker.update([seen('red', 0.45, 0.2), seen('blue', 0.502, 0.2)])
    # green set across both: their tops are half hidden and no longer seen.
    shown = names(tracker.update([seen('green', 0.476, 0.2, level=1)]))
    assert shown == {'green_1': ('green', 0.48, 0.2, Z + UP)}
    assert set(tracker.cubes) == {'red_1', 'blue_1', 'green_1'}


def test_a_copy_remembered_where_a_cube_is_seen_is_forgotten():
    tracker = Tracker()
    tracker.update([seen('red', 0.56, 0.22), seen('red', 0.56, 0.2201)])     # found twice
    assert set(tracker.cubes) == {'red_1', 'red_2'}
    shown = names(tracker.update([seen('red', 0.56, 0.22)]))
    assert set(shown) == {'red_1'} and set(tracker.cubes) == {'red_1'}


def test_a_reset_forgets_every_cube_and_names_start_again():
    tracker = Tracker()
    tracker.update([seen('red', 0.35, 0.0), seen('red', 0.5, 0.0)])
    tracker.reset()
    assert tracker.cubes == {}
    assert set(names(tracker.update([seen('red', 0.6, 0.2)]))) == {'red_1'}


def test_a_cube_remembered_inside_cubes_seen_is_forgotten():
    # A red tower's side split where its points bunch gives a red cube 47 mm up between the two
    # seen. Kept, a cube never seen again would box in the robot's next cube.
    tracker = Tracker()
    ghost = Seen('red', 0.38, -0.153, 0.0473, 0.0, 345, 0)
    tracker.update([seen('red', 0.38, -0.153), seen('red', 0.38, -0.153, 1), ghost])
    assert len(tracker.cubes) == 3
    tracker.update([seen('red', 0.38, -0.153), seen('red', 0.38, -0.153, 1)])
    assert sorted((round(c.z, 4)) for c in tracker.cubes.values()) == [Z, Z + UP]
