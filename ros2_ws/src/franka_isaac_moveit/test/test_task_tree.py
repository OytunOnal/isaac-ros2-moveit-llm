"""The pick-and-place tree runs the right steps in order, with a robot that is not there."""
from franka_isaac_moveit.steps import Steps, Stop
from franka_isaac_moveit.task_tree import MAX_UNCOVER, run as run_tree, task_tree
from py_trees.common import Status
import pytest

DONE = ['look', 'clear?', 'open', 'approach', 'descend', 'grip', 'lift', 'holding?',
        'carry', 'lower', 'release', 'withdraw']


class FakeWork:
    """
    Every step succeeds unless named in `fails`; the checks answer as told.

    `covered` is how many cubes lie on the one to pick: each 'move top away' takes one off.
    """

    def __init__(self, fails=(), gripping=True, held=False, covered=0):
        self.fails, self.gripping, self.held, self.covered = fails, gripping, held, covered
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
    assert done[8:] == [('carry', 'failed'), ('not held?', 'no'), ('put down', 'ok'),
                        ('let go', 'ok'), ('to ready', 'ok')]
    assert tree.children[0].status == Status.FAILURE
    assert steps.failed_at() == 'carry' and steps.why() == 'carry refused'


def test_empty_fingers_end_the_task_without_a_put_down():
    _, done, steps = run(FakeWork(gripping=False, held=False))
    assert done[7:] == [('holding?', 'failed'), ('not held?', 'yes'),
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
