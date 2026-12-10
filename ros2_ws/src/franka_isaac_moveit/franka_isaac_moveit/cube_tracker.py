"""
Names for the cubes the camera sees, kept from frame to frame.

The camera tells cubes of a colour apart only by where they are (cube_finder.find_cubes). The
tracker gives each a name, red_1, red_2..., and keeps it:

  - a cube seen close to where a cube of its colour was keeps that cube's name; the robot reports
    where it put each cube it moved (moved()), so a moved cube is found where it was put;
  - a cube seen somewhere new takes the name of a cube of its colour that is no longer where it
    was, but only if there is exactly one such cube and nothing now stands on its spot; otherwise
    it gets a new name, since a cube hidden from view and a cube that moved look the same here;
  - a cube no longer seen (under the hand, or covered by another) keeps its last pose, unseen;
  - a cube on top of others tells there are cubes below it the camera cannot see; until one
    shows, each is a placeholder named unknown_1, unknown_2..., colour unknown.

Only the cubes seen in a frame, and the placeholders under them, come out of update(): readers
keep the last pose of the rest, and can tell a fresh pose from an old one.

It reads the cubes cube_finder.find_cubes sees in one frame, and the robot's word on where it put
a cube. It trusts a frame as whole: update only from frames with the arm out of the camera's view
(cube_finder does it on request, see pick_place's look). A moved report for a name it does not
know is ignored.
"""
from dataclasses import dataclass, replace
import math

CUBE_SIZE = 0.05        # m, as in isaac/setup_scene.py
SAME_PLACE = 0.02       # m: seen this close to a cube's last pose, it is that cube
INSIDE = 0.04           # m: centres this close, two 50 mm cubes would be inside each other
UNKNOWN = 'unknown'     # colour and name stem of a placeholder: a cube below one seen, unseen


@dataclass
class Cube:
    name: str
    colour: str
    x: float
    y: float
    z: float
    yaw: float
    seen: bool = True       # in the latest frame
    turn: tuple = None      # (x, y, z, w) if tilted, as cube_finder.Seen


class Tracker:

    def __init__(self):
        self.cubes = {}     # name -> Cube
        self._frame = []    # every cube in the frame being taken in

    def reset(self):
        """Forget every cube: the scene was set up anew, and the names start again."""
        self.cubes.clear()
        self._frame = []

    def update(self, seen):
        """Take one frame's cubes (cube_finder.Seen); return the named cubes it shows."""
        for cube in self.cubes.values():
            cube.seen = False
        seen = sorted(seen, key=lambda s: (s.colour, round(s.x, 2), round(s.y, 2), s.z))
        self._frame = seen
        shown = []
        for colour in sorted({s.colour for s in seen}):
            shown += self._match(colour, [s for s in seen if s.colour == colour])
        shown += self._placeholders(seen)
        self._forget_copies(shown)
        return shown

    def _forget_copies(self, shown):
        """
        Forget cubes not seen now that stand where a cube is seen.

        One where a cube of its colour is seen is that cube; one that would be inside a cube
        seen, of any colour, is no cube at all.

        A copy left remembered where its cube stands is a second cube to MoveIt and the grip
        planning, and can box in the cube the robot reaches for next.
        """
        for cube in shown:
            for name in [n for n, c in self.cubes.items() if not c.seen and n != cube.name and (
                    c.colour == cube.colour and distance(c, cube) <= SAME_PLACE
                    or distance(c, cube) < INSIDE)]:
                del self.cubes[name]

    def _match(self, colour, seen):
        known = [c for c in self.cubes.values() if c.colour == colour]
        pairs = sorted((distance(s, c), i, c.name) for i, s in enumerate(seen) for c in known)
        taken, matched = set(), {}
        for gap, i, name in pairs:                      # nearest first, within SAME_PLACE
            if gap <= SAME_PLACE and i not in matched and name not in taken:
                matched[i] = name
                taken.add(name)
        covered = [c for c in known if c.name not in taken and any(
            math.hypot(o.x - c.x, o.y - c.y) < SAME_PLACE and o.z > c.z for o in self._frame)]
        moved_from = [c for c in known if c.name not in taken and c not in covered]
        new = [i for i in range(len(seen)) if i not in matched]
        for i in new:                                   # seen somewhere new
            s = seen[i]
            if len(new) == 1 and len(moved_from) == 1 and not self._placeholder_at(s):
                matched[i] = moved_from[0].name         # the one cube that left its spot
            else:                                       # uncovered, or not clear which: new name
                matched[i] = self._new_name(colour, set(matched.values()))
        shown = []
        for i, s in enumerate(seen):
            cube = Cube(matched[i], colour, s.x, s.y, s.z, s.yaw, turn=s.turn)
            self.cubes[cube.name] = cube
            self._drop_placeholder_at(cube)
            shown.append(cube)
        return shown

    def _placeholders(self, seen):
        """Cubes that must be under the ones seen on top of others, colour unknown."""
        shown = []
        for s in seen:
            for level in range(s.level):
                below = self._find_or_add_placeholder(s, level)
                if below is not None:
                    shown.append(below)
        return shown

    def _find_or_add_placeholder(self, s, level):
        """Return the cube `level` cubes up under `s`, named anew if unknown, or None if hidden."""
        z = (level + 0.5) * CUBE_SIZE + s.z - (s.level + 0.5) * CUBE_SIZE
        below = Cube('', UNKNOWN, s.x, s.y, z, s.yaw)
        known = [c for c in self.cubes.values() if distance(below, c) <= SAME_PLACE]
        if known:                                       # a cube already named sits there
            if known[0].colour == UNKNOWN:
                known[0].seen = True
                return known[0]
            return None
        if any(abs(c.z - z) < CUBE_SIZE / 2 and math.hypot(c.x - s.x, c.y - s.y)
               < CUBE_SIZE for c in self.cubes.values()):
            return None                                 # it rests on known cubes, across two say
        below.name = self._new_name(UNKNOWN)
        self.cubes[below.name] = below
        return below

    def moved(self, name, x, y, z, yaw):
        """Take the robot's word that it put cube `name` at (x, y, z): look for it there."""
        if name in self.cubes:
            self.cubes[name] = replace(self.cubes[name], x=x, y=y, z=z, yaw=yaw, seen=False,
                                       turn=None)

    def _placeholder_at(self, cube):
        return any(c.colour == UNKNOWN and distance(cube, c) <= SAME_PLACE
                   for c in self.cubes.values())

    def _drop_placeholder_at(self, cube):
        for name in [n for n, c in self.cubes.items()
                     if c.colour == UNKNOWN and distance(cube, c) <= SAME_PLACE]:
            del self.cubes[name]

    def _new_name(self, colour, also_taken=()):
        n = 1
        while f'{colour}_{n}' in self.cubes or f'{colour}_{n}' in also_taken:
            n += 1
        return f'{colour}_{n}'

    def snapshot(self):
        return {name: replace(cube) for name, cube in self.cubes.items()}


def distance(a, b):
    return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
