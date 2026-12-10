"""A pick-and-place task: which cube goes where."""
from dataclasses import dataclass


@dataclass
class Task:
    label: str
    cube: str
    to: list = None     # [x, y] on the table, in panda_link0
    onto: object = None     # or the cube to put it on, or two cubes to bridge (a list)

    def bases(self):
        if not self.onto:
            return []
        return [self.onto] if isinstance(self.onto, str) else list(self.onto)

    def goal(self):
        if self.onto:
            return 'on ' + ' and '.join(self.bases())
        return f'to ({self.to[0]:.2f}, {self.to[1]:.2f})'
