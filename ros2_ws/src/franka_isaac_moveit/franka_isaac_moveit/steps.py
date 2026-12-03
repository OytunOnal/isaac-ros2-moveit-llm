"""
A task's steps as they happen: what the robot did, how long it took, how it ended and why.

Each step prints one line the moment it ends and is kept for the task's result, so a failure says
where it happened and what the arm, the hand and the cube were doing at that point.
"""
from dataclasses import asdict, dataclass, field
import time


class Stop(Exception):
    """Raised after the step named in `until`: the task halts there and the robot stays as is."""


@dataclass
class Step:
    name: str
    outcome: str                # ok or failed; a check's: yes, no, or failed
    seconds: float
    details: dict = field(default_factory=dict)

    def line(self, label):
        facts = ', '.join(f'{key} {value}' for key, value in self.details.items())
        return f'[{label}] {self.name:15s} {self.outcome:6s} {self.seconds:6.1f} s  {facts}'


class Steps:

    def __init__(self, label, snapshot, until=''):
        """
        `snapshot` returns where things truly are (from Isaac), added to every step.

        `until` names a step to halt after, to look at the robot in that state.
        """
        self.label = label
        self.snapshot = snapshot
        self.until = until
        self.done = []

    def run(self, name, action):
        """Run `action`, record the step, and pass on its error if it fails."""
        start = time.monotonic()
        try:
            details = action() or {}
        except RuntimeError as error:
            self.record(name, 'failed', start, {'why': str(error)})
            raise
        self.record(name, 'ok', start, details)
        self.halt_if_asked(name)

    def halt_if_asked(self, name):
        """Raise Stop if `name` is the step to halt after."""
        if name == self.until:
            raise Stop(name)

    def record(self, name, outcome, start, details):
        took = round(time.monotonic() - start, 1)
        step = Step(name, outcome, took, {**details, **self.snapshot()})
        self.done.append(step)
        print(step.line(self.label), flush=True)

    def failed_at(self):
        failed = [s.name for s in self.done if s.outcome == 'failed']
        return failed[0] if failed else ''

    def why(self):
        """Return the reason the first failed step gave, if one failed."""
        failed = [s for s in self.done if s.outcome == 'failed']
        return failed[0].details.get('why', '') if failed else ''

    def as_list(self):
        return [asdict(s) for s in self.done]
