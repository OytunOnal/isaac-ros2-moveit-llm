"""The pick-and-place tree runs the right steps in order, with a robot that is not there."""
from franka_isaac_moveit.steps import Steps, Stop
from franka_isaac_moveit.task_tree import task_tree
from py_trees.common import Status
import pytest

DONE = ['look', 'open', 'approach', 'descend', 'grip', 'lift', 'holding?',
        'carry', 'lower', 'release', 'withdraw']


class FakeWork:
    """Every step succeeds unless named in `fails`; the checks answer as told."""

    def __init__(self, fails=(), gripping=True, held=False):
        self.fails, self.gripping, self.held = fails, gripping, held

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


def run(work, until=''):
    steps = Steps('t', lambda: {}, until)
    tree = task_tree(work, steps)
    tree.tick_once()
    return tree, [(s.name, s.outcome) for s in steps.done], steps


def test_every_step_in_order_and_no_recovery():
    tree, done, _ = run(FakeWork())
    assert [name for name, _ in done] == DONE
    assert tree.children[0].status == Status.SUCCESS
    assert tree.children[1].status == Status.INVALID          # recovery never ran


def test_failed_carry_with_the_cube_held_puts_it_down_first():
    tree, done, steps = run(FakeWork(fails={'carry'}, held=True))
    assert done[7:] == [('carry', 'failed'), ('not held?', 'no'), ('put down', 'ok'),
                        ('let go', 'ok'), ('to ready', 'ok')]
    assert tree.children[0].status == Status.FAILURE
    assert steps.failed_at() == 'carry' and steps.why() == 'carry refused'


def test_empty_fingers_end_the_task_without_a_put_down():
    _, done, steps = run(FakeWork(gripping=False, held=False))
    assert done[6:] == [('holding?', 'failed'), ('not held?', 'yes'),
                        ('let go', 'ok'), ('to ready', 'ok')]
    assert steps.why() == 'slipped'


def test_until_halts_after_the_named_step():
    with pytest.raises(Stop):
        run(FakeWork(), until='lift')
