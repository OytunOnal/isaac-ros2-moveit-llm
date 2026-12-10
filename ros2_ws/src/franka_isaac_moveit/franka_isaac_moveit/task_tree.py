"""
One pick-and-place task as a behaviour tree (py_trees).

    ? task
    ├── → pick and place
    │   ├── look                with the camera: the arm out of view, fresh cube poses
    │   ├── ⟳ uncover           until nothing is on the cube, giving up after MAX_UNCOVER lifts
    │   │   └── ? clear or lift one off
    │   │       ├── clear?      no cube on it, by what the robot believes
    │   │       └── → lift one off
    │   │           ├── move top away   the top cube on it to a free spot: a task of its own
    │   │           ├── look again      and see what is under it (an unknown cube gets a name)
    │   │           └── again
    │   ├── ? room or squeeze in
    │   │   ├── ⟳ make room     until the fingers fit beside it, after MAX_ASIDE cubes moved aside
    │   │   │   └── ? room or move one aside
    │   │   │       ├── room?   one way round, the open fingers miss every cube beside it
    │   │   │       └── → move one aside
    │   │   │           ├── move aside  the nearest cube in the way with fewest in it: a task
    │   │   │           ├── look again
    │   │   │           └── again
    │   │   └── squeeze in      no room made: grip it anyway, the way that touches fewest
    │   ├── open, approach, descend, grip, lift
    │   ├── holding?            the fingers rest on a cube's faces, not closed on nothing
    │   └── carry, lower, release, withdraw
    └── → recover               only if a step above failed
        ├── ? put down if held
        │   ├── not held?
        │   ├── put down        where it was picked from
        │   └── leave it        no way back there: the fingers open where the hand is
        ├── let go
        └── to ready

A sequence (→) runs its children in order and stops at the first that fails; a selector (?) tries
its children in order and stops at the first that succeeds. The checks use what the robot can
sense (its fingers), not Isaac's truth. Every node is a step of the task's
record (steps.py), so each prints one line as it ends, and the tree with every node's outcome is
kept with the result.

The robot's moves block until they end, so a tick runs as far as the tree can go; only uncover
asks for another tick, to check again. `work` provides the moves: one method per step, returning
the step's facts or raising RuntimeError, and one per check, returning (answer, facts).
"""
import time

import py_trees
from py_trees.common import Status

PICK = ['approach', 'descend', 'grip', 'lift']        # pick steps, after look and open, in order
MAX_UNCOVER = 5         # cubes lifted off the one to pick: after that many it gives up
MAX_ASIDE = 3           # cubes moved aside from the one to pick: then it squeezes in
PLACE = ['carry', 'lower', 'release', 'withdraw']     # place steps, after holding?, in order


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
    A question about the world, answered by `work` and recorded like a step.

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


class Until(py_trees.decorators.Decorator):
    """
    Tick the child again while it fails, up to `limit` times, unless `gave_up` says to stop.

    py_trees' Retry also retries a step that failed for good, such as a cube no posture can reach;
    such a failure ends the task through `gave_up`.
    """

    def __init__(self, name, child, limit, gave_up):
        super().__init__(name=name, child=child)
        self.limit, self.gave_up, self.tries = limit, gave_up, 0

    def initialise(self):
        self.tries = 0

    def update(self):
        if self.decorated.status != Status.FAILURE:
            return self.decorated.status
        self.tries += 1
        if self.tries >= self.limit or self.gave_up():
            return Status.FAILURE
        return Status.RUNNING


def task_tree(work, steps):
    """Build the tree of one task; `work` provides the moves and checks, `steps` the record."""
    def act(name):
        return Act(name, getattr(work, name.replace(' ', '_')), steps)

    lift_one_off = py_trees.composites.Sequence('lift one off', memory=True, children=[
        act('move top away'), act('look again'), py_trees.behaviours.Failure('again'),
    ])
    uncover = Until('uncover', py_trees.composites.Selector(
        'clear or lift one off', memory=True,
        children=[Check('clear?', work.clear, steps), lift_one_off]),
        MAX_UNCOVER, work.gave_up)
    move_one_aside = py_trees.composites.Sequence('move one aside', memory=True, children=[
        act('move aside'), act('look again'), py_trees.behaviours.Failure('again'),
    ])
    make_room = Until('make room', py_trees.composites.Selector(
        'room or move one aside', memory=True,
        children=[Check('room?', work.room, steps), move_one_aside]),
        MAX_ASIDE, work.gave_up)
    room_or_squeeze = py_trees.composites.Selector('room or squeeze in', memory=True,
                                                   children=[make_room, act('squeeze in')])
    pick_place = py_trees.composites.Sequence('pick and place', memory=True, children=[
        act('look'),
        uncover,
        room_or_squeeze,
        Act('open', work.open_fingers, steps),
        *[act(name) for name in PICK],
        Check('holding?', work.holding, steps, must=True),
        *[act(name) for name in PLACE],
    ])
    put_down_if_held = py_trees.composites.Selector('put down if held', memory=True, children=[
        Check('not held?', work.not_held, steps),
        act('put down'),
        act('leave it'),        # a cube held where it cannot be put back: open there, not stay
    ])
    recover = py_trees.composites.Sequence('recover', memory=True, children=[
        put_down_if_held, act('let go'), act('to ready'),
    ])
    return py_trees.composites.Selector('task', memory=True, children=[pick_place, recover])


def run(tree):
    """Tick the tree until it has an answer."""
    tree.tick_once()
    while tree.status == Status.RUNNING:
        tree.tick_once()
    return tree.status


def picture(tree):
    """Return the tree as text, every node marked with how it ended."""
    return py_trees.display.unicode_tree(tree, show_status=True)
