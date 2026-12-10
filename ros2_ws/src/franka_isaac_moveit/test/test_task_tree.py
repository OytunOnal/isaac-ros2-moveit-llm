"""The pick-and-place tree runs the right steps in order, with a robot that is not there."""
from franka_isaac_moveit.steps import Steps, Stop
from franka_isaac_moveit.task_tree import MAX_ASIDE, MAX_UNCOVER, run as run_tree, task_tree
from py_trees.common import Status
import pytest

# Every step of a pick with nothing in the way, in the order the tree runs them.
DONE = ['look', 'clear?', 'room?', 'open', 'approach', 'descend', 'grip', 'lift', 'holding?',
        'carry', 'lower', 'release', 'withdraw']


class FakeWork:
    """
    Every step succeeds unless named in `fails`; the checks answer as told.

    `covered` is how many cubes lie on the one to pick: each 'move top away' takes one off.
    `boxed` is how many cubes beside it leave the fingers no room: each 'move aside' moves one.
    """

    def __init__(self, fails=(), gripping=True, held=False, covered=0, boxed=0):
        self.fails, self.gripping, self.held, self.covered = fails, gripping, held, covered
        self.boxed = boxed
        self.stopped = False

    def __getattr__(self, name):
        def step():
            if name in self.fails:
                raise RuntimeError(f'{name} refused')
            return {}
        return step

    def holding(self):
        return self.gripping, {} if self.gripping else {'why': 'slipped'}

    def not_held(self):
        return not self.held, {}

    def clear(self):
        return self.covered == 0, {}

    def move_top_away(self):
        if 'move top away' in self.fails:
            self.stopped = True
            raise RuntimeError('move top away refused')
        self.covered -= 1
        return {}

    def room(self):
        return self.boxed == 0, {}

    def move_aside(self):
        if 'move aside' in self.fails:
            self.stopped = True
            raise RuntimeError('move aside refused')
        self.boxed -= 1
        return {}

    def gave_up(self):
        return self.stopped


def run(work, until=''):
    steps = Steps('t', lambda: {}, until)
    tree = task_tree(work, steps)
    run_tree(tree)
    return tree, [(s.name, s.outcome) for s in steps.done], steps


def test_every_step_in_order_and_no_recovery():
    tree, done, _ = run(FakeWork())
    assert [name for name, _ in done] == DONE
    assert tree.children[0].status == Status.SUCCESS
    assert tree.children[1].status == Status.INVALID          # recovery never ran


def test_failed_carry_with_the_cube_held_puts_it_down_first():
    tree, done, steps = run(FakeWork(fails={'carry'}, held=True))
    assert done[9:] == [('carry', 'failed'), ('not held?', 'no'), ('put down', 'ok'),
                        ('let go', 'ok'), ('to ready', 'ok')]
    assert tree.children[0].status == Status.FAILURE
    assert steps.failed_at() == 'carry' and steps.why() == 'carry refused'


def test_empty_fingers_end_the_task_without_a_put_down():
    _, done, steps = run(FakeWork(gripping=False, held=False))
    assert done[8:] == [('holding?', 'failed'), ('not held?', 'yes'),
                        ('let go', 'ok'), ('to ready', 'ok')]
    assert steps.why() == 'slipped'


def test_until_halts_after_the_named_step():
    with pytest.raises(Stop):
        run(FakeWork(), until='lift')


def test_two_cubes_on_top_are_lifted_off_one_by_one_before_the_pick():
    tree, done, _ = run(FakeWork(covered=2))
    assert done[:8] == [('look', 'ok'), ('clear?', 'no'), ('move top away', 'ok'),
                        ('look again', 'ok'), ('clear?', 'no'), ('move top away', 'ok'),
                        ('look again', 'ok'), ('clear?', 'yes')]
    assert [name for name, _ in done[8:]] == DONE[2:]
    assert tree.children[0].status == Status.SUCCESS


def test_a_lift_off_that_fails_ends_the_task_instead_of_trying_again():
    tree, done, steps = run(FakeWork(covered=1, fails={'move top away'}))
    assert done[:3] == [('look', 'ok'), ('clear?', 'no'), ('move top away', 'failed')]
    assert ('open', 'ok') not in done
    assert steps.failed_at() == 'move top away'
    assert tree.children[0].status == Status.FAILURE


def test_a_pile_that_never_clears_stops_after_the_limit():
    _, done, _ = run(FakeWork(covered=MAX_UNCOVER + 3))
    assert sum(1 for name, _ in done if name == 'move top away') == MAX_UNCOVER


def test_a_cube_boxed_in_has_its_neighbours_moved_aside_one_by_one():
    tree, done, _ = run(FakeWork(boxed=2))
    assert done[:9] == [('look', 'ok'), ('clear?', 'yes'), ('room?', 'no'), ('move aside', 'ok'),
                        ('look again', 'ok'), ('room?', 'no'), ('move aside', 'ok'),
                        ('look again', 'ok'), ('room?', 'yes')]
    assert ('squeeze in', 'ok') not in done
    assert tree.children[0].status == Status.SUCCESS


def test_no_room_made_squeezes_in_and_picks_anyway():
    tree, done, _ = run(FakeWork(boxed=MAX_ASIDE + 2))
    assert sum(1 for name, _ in done if name == 'move aside') == MAX_ASIDE
    assert ('squeeze in', 'ok') in done and ('approach', 'ok') in done
    assert tree.children[0].status == Status.SUCCESS


def test_a_neighbour_that_cannot_be_moved_aside_is_squeezed_past():
    tree, done, _ = run(FakeWork(boxed=1, fails={'move aside'}))
    assert [n for n, _ in done[:5]] == ['look', 'clear?', 'room?', 'move aside', 'squeeze in']
    assert tree.children[0].status == Status.SUCCESS


def test_a_cube_that_cannot_be_put_back_is_left_and_the_arm_still_goes_to_ready():
    _, done, _ = run(FakeWork(fails={'lower', 'put_down'}, held=True))
    assert [n for n, _ in done[-5:]] == ['not held?', 'put down', 'leave it', 'let go', 'to ready']
    assert done[-1] == ('to ready', 'ok')
