"""
One pick-and-place task as a behaviour tree (py_trees).

    ? task
    ├── → pick and place
    │   ├── look                with the camera: the arm out of view, fresh cube poses
    │   ├── open, approach, descend, grip, lift
    │   ├── holding?            the fingers rest on a cube's faces, not closed on nothing
    │   └── carry, lower, release, withdraw
    └── → recover               only if a step above failed
        ├── ? put down if held
        │   ├── not held?
        │   └── put down        where it was picked from
        ├── let go
        └── to ready

A sequence (→) runs its children in order and stops at the first that fails; a selector (?) tries
its children in order and stops at the first that succeeds. The checks use what the robot can
sense (its fingers), not Isaac's truth. Every node is a step of the task's
record (steps.py), so each prints one line as it ends, and the tree with every node's outcome is
kept with the result.

The robot's moves block until they end, so one tick runs the whole tree. `work` provides them: one
method per step, returning the step's facts or raising RuntimeError, and one per check, returning
(answer, facts).
"""
import time

import py_trees
from py_trees.common import Status

PICK = ['approach', 'descend', 'grip', 'lift']        # after look and open (work.open_fingers)
PLACE = ['carry', 'lower', 'release', 'withdraw']


class Act(py_trees.behaviour.Behaviour):
    """A robot step: succeeds when the move does, fails when it raises RuntimeError."""

    def __init__(self, name, action, steps):
        super().__init__(name)
        self.action = action
        self.steps = steps

    def update(self):
        try:
            self.steps.run(self.name, self.action)
        except RuntimeError:
            return Status.FAILURE       # recorded with its reason by steps.run
        return Status.SUCCESS


class Check(py_trees.behaviour.Behaviour):
    """
    A question about the world, answered from Isaac's truth and recorded like a step.

    A `must` check is part of the task, so a no is the task failing there; otherwise it only picks
    a branch, and a no is an answer, not a failure.
    """

    def __init__(self, name, question, steps, must=False):
        super().__init__(name)
        self.question = question
        self.steps = steps
        self.must = must

    def update(self):
        start = time.monotonic()
        answer, facts = self.question()
        outcome = 'yes' if answer else ('failed' if self.must else 'no')
        self.steps.record(self.name, outcome, start, facts)
        self.steps.halt_if_asked(self.name)
        return Status.SUCCESS if answer else Status.FAILURE


def task_tree(work, steps):
    """Build the tree of one task; `work` provides the moves and checks, `steps` the record."""
    def act(name):
        return Act(name, getattr(work, name.replace(' ', '_')), steps)

    pick_place = py_trees.composites.Sequence('pick and place', memory=True, children=[
        act('look'),
        Act('open', work.open_fingers, steps),
        *[act(name) for name in PICK],
        Check('holding?', work.holding, steps, must=True),
        *[act(name) for name in PLACE],
    ])
    put_down_if_held = py_trees.composites.Selector('put down if held', memory=True, children=[
        Check('not held?', work.not_held, steps),
        act('put down'),
    ])
    recover = py_trees.composites.Sequence('recover', memory=True, children=[
        put_down_if_held, act('let go'), act('to ready'),
    ])
    return py_trees.composites.Selector('task', memory=True, children=[pick_place, recover])


def picture(tree):
    """Return the tree as text, every node marked with how it ended."""
    return py_trees.display.unicode_tree(tree, show_status=True)
