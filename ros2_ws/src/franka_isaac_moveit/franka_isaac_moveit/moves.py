"""The steps and checks of one pick-and-place task, as its behaviour tree runs them."""
import math
import time

from franka_isaac_moveit.arm import hand_at, NoPlan, TABLE_TOP
from franka_isaac_moveit.grasp import deepest_cut, fold, free_spot, GRIP_OPENING, ranked_yaws
from franka_isaac_moveit.measures import APPROACH, CUBE_SIZE, FINGERTIP, TIP_CLEARANCE
from franka_isaac_moveit.seen_cubes import (cubes_on, cubes_seen_at, goal_of, seen_off_mm,
                                            seen_vs_truth)
from franka_isaac_moveit.steps import Steps
from franka_isaac_moveit.task import Task
from franka_isaac_moveit.task_tree import run as run_tree, task_tree
from franka_isaac_moveit.tilted import FLAT_DEG, tilt_deg
from franka_isaac_moveit.tilted_grip import tilted_grip
from franka_isaac_moveit.truth import Pose
from py_trees.common import Status
from std_msgs.msg import Empty

# m from panda_hand down to a gripped cube's centre, gripped flat or tilted (tilted.grips)
HAND_OVER_CENTRE = FINGERTIP + TIP_CLEARANCE - CUBE_SIZE / 2
RELEASE = 0.0           # m above where the cube would rest when the fingers open: set it down
# m between a held cube's bottom and the tallest other cube's top: the planner misses a touch of
# a few mm
CARRY_CLEAR = 0.02
SETTLE_S = 1.0          # s of wall-clock time for a released cube to come to rest
# m: a squeezed grip may cut this far into a cube beside it (a brush, within placing error); a
# finger cutting 4 mm lands on the cube's edge without pushing it aside, and the descent stops.
MAX_CUT = 0.002
CLEAR_Z = 0.30          # m: panda_hand this high is clear of cubes three high


class Moves:
    """
    The steps and checks of one task, for its behaviour tree: one method per tree node.

    A step returns its facts or raises RuntimeError (no path, or a controller refused); a check
    returns (answer, facts). Where to go comes from what the robot sees (PickPlace.seen), worked
    out when the step starts; Isaac's truth only goes into the records.
    """

    def __init__(self, task, job: Task, aside=True):
        """`aside`: whether cubes beside the one to pick may be moved out of the way."""
        self.task, self.arm, self.truth, self.seen = task, task.arm, task.truth, task.seen
        self.aside = aside
        self.job = job
        self.name = job.cube
        self.x = self.y = self.place_z = None   # where to put the cube, from `look`
        self.bottom_z = None
        self.cube = None        # where the cube was when the pick started
        self.grip_z = None
        self.rise = 0.0         # how far the cube rose with the hand, by the truth, for the record
        self.bases = job.bases()
        self.truth_cube = job.cube if not task.camera else None     # Isaac's names, from `look`
        self.truth_bases = list(self.bases) if not task.camera else []
        self.bases_before = []      # where the cubes to stack on truly were at the start
        self.pick_yaw = self.place_yaw = None   # the hand's, chosen to miss the cubes nearby
        self.held_yaw = 0.0         # the cube's yaw in the hand
        self.tilted = None          # a tilted cube's grip: (hand frame, grip, start, up axis)
        self.moved = None           # the cube last lifted off the one to pick
        self.looked = 0.0           # when the last look began, monotonic
        self.stopped = False        # a lift-off failed: uncovering gives up

    def look(self):
        """With the camera: clear the view, take fresh poses, set MoveIt's scene and the goal."""
        return self._look([self.name] + self.bases)

    def look_again(self):
        """
        Look after lifting a cube off the one to pick, and follow that one if it got a new name.

        An unknown cube that shows gets a name of its colour (cube_tracker), so the one to pick,
        say unknown_1, may now be red_2: it is the cube seen where it was.
        """
        was, before = self.name, self.seen.pose(self.name)
        facts = self._look([self.moved])
        if self.task.camera and was not in self.seen.frames():
            here = cubes_seen_at(self.seen, before, self.looked)
            if len(here) != 1:
                raise RuntimeError(f'{was} is no longer seen where it was, nor one cube there')
            self.name = here[0]
            self.truth_cube = self.task.truth_name(self.name)
            facts['now_called'] = self.name
        return facts

    def _look(self, needed):
        facts = self._look_with_camera(needed) if self.task.camera else {}
        self.bases_before = [self.truth.pose(t) for t in self.truth_bases]
        facts['scene_cubes'] = self.task.sync_scene()
        self.x, self.y, self.bottom_z = goal_of(self.seen, self.bases, self.job.to)
        # The hand's height when letting go.
        self.place_z = self.bottom_z + RELEASE + TIP_CLEARANCE + FINGERTIP
        return facts

    def _look_with_camera(self, needed):
        """Clear the camera's view, take fresh poses of `needed`, and learn Isaac's names."""
        start = time.monotonic()
        facts = self.arm.move_ready()               # the arm out of the camera's view
        cleared = self.looked = time.monotonic()
        self.task.look_request.publish(Empty())
        hidden = self.seen.wait_since(needed, cleared)
        facts.update(clearing_s=round(cleared - start, 1),
                     seeing_s=round(time.monotonic() - cleared, 1))
        self.seen.refresh()                 # the remembered cubes come just after
        self.seen.forget_unheard_since(cleared)     # placeholders for cubes that showed
        # A cube to stack on may be half covered (the middle of a pyramid's base, under the
        # first cube across it): the camera does not report it, and its last pose stands, as
        # the robot has not touched it since. The cube to move must be seen.
        unseen = [n for n in hidden if n not in self.bases or n not in self.seen.frames()]
        if unseen:
            raise RuntimeError(f'the camera does not see {", ".join(unseen)}')
        if hidden:
            facts['remembered'] = hidden
        needed = [n for n in needed if n in self.seen.frames()]
        if self.name in self.seen.frames():         # else look_again finds its new name
            self.truth_cube = self.task.truth_name(self.name)
        self.truth_bases = [self.task.truth_name(b) for b in self.bases]
        facts['seen_off_mm'] = seen_off_mm(self.task, needed)
        facts['seen_vs_truth'] = seen_vs_truth(self.task)
        return facts

    def clear(self):
        names, _ = cubes_on(self.task, self.name)
        return not names, {'on_it': names} if names else {}

    def move_top_away(self):
        """Lift the top cube off the one to pick and set it on a free spot: a task of its own."""
        names, _ = cubes_on(self.task, self.name)
        return self.move_away(names[-1], 'lift')

    def room(self):
        """Whether the open fingers miss every cube beside the one to pick, one way round."""
        cube = self.seen.pose(self.name)
        if tilt_deg(cube.turn) >= FLAT_DEG:     # its grips are checked against MoveIt's scene
            return True, {}
        ranked = self.ranked_grips(cube)
        if not ranked[0][1]:
            return True, {}
        return False, {'in_the_way': {round(math.degrees(y)): names for y, names in ranked}}

    def move_aside(self):
        """
        Move a cube that leaves the fingers no room to a free spot: a task of its own.

        Of the way round with fewest cubes in it, the nearest that may be moved: not a cube to
        stack on, nor one of a shape already in place (PickPlace.keep).
        """
        cube = self.seen.pose(self.name)
        _, names = self.ranked_grips(cube)[0]
        if not self.aside:
            self.stopped = True
            raise RuntimeError(f'{self.name} is itself being moved out of the way: '
                               'it makes no room, it squeezes in')
        movable = [n for n in names if n not in self.bases and n not in self.task.keep]
        if not movable:
            self.stopped = True
            raise RuntimeError(f'{", ".join(names)} may not be moved, and leave no room')
        nearest = min(movable, key=lambda n: self.seen.pose(n).distance_xy(cube.x, cube.y))
        return self.move_away(nearest, 'move aside')

    def squeeze_in(self):
        """
        No room was made: grip it brushing the cubes beside it, not landing on one.

        A finger landing on a neighbour aborts the descent with the hand low among the cubes, so
        a grip cutting deeper than MAX_CUT into one is not tried.
        """
        cube = self.seen.pose(self.name)
        yaw, names = self.ranked_grips(cube)[0]
        others = {n: p for n, p in self.task.cubes().items() if n != self.name}
        cut = deepest_cut(cube.x, cube.y, yaw, cube.z - CUBE_SIZE / 2 + TIP_CLEARANCE, others)
        if cut > MAX_CUT:
            raise RuntimeError(f'boxed in: a finger would land {cut * 1000:.0f} mm onto '
                               f'{", ".join(names)} either way round')
        return {'touching': names, 'cut_mm': round(cut * 1000, 1)}

    def ranked_grips(self, cube):
        """Both hand yaws to grip `cube` with, and the cubes in each one's way, fewest first."""
        grip_z = cube.z - CUBE_SIZE / 2 + TIP_CLEARANCE + FINGERTIP
        others = {n: p for n, p in self.task.cubes().items() if n != self.name}
        return ranked_yaws(cube.x, cube.y, cube.yaw, grip_z - FINGERTIP, others)

    def move_away(self, top, why):
        """Set cube `top` down on a free spot near the one to pick, as a task of its own."""
        cube = self.seen.pose(self.name)
        goals = [tuple(self.job.to)] if self.job.to else []
        goals += [(self.seen.pose(b).x, self.seen.pose(b).y) for b in self.bases]
        spot = free_spot((cube.x, cube.y), self.task.cube_poses(leave_out=[top]),
                         keep_off=[(cube.x, cube.y)] + goals + self.task.reserved
                         + [(self.seen.pose(k).x, self.seen.pose(k).y) for k in self.task.keep
                            if k in self.seen.frames()])
        if spot is None:
            self.stopped = True
            raise RuntimeError(f'no free spot on the table to set {top} down')
        job = Task(f'{self.job.label}>{top}', top, to=[round(v, 3) for v in spot])
        steps = Steps(job.label, lambda: self.task.snapshot(moves.truth_cube))
        # The cube moved away makes no room for itself: two cubes boxing each other in would each
        # move the other aside, looking and never moving.
        moves = Moves(self.task, job, aside=False)
        tree = task_tree(moves, steps)
        run_tree(tree)
        self.task.steps.done.extend(steps.done)
        if tree.children[0].status != Status.SUCCESS:
            self.stopped = True
            raise RuntimeError(f'could not {why} {top}: {steps.why()}')
        self.moved = top
        return {'moved': top, 'to': job.to}

    def gave_up(self):
        return self.stopped

    def open_fingers(self):
        return self.arm.open_fingers(GRIP_OPENING / 2)

    def approach(self):
        self.cube = self.seen.pose(self.name)
        if tilt_deg(self.cube.turn) >= FLAT_DEG:
            return self.approach_tilted()
        self.grip_z = self.cube.z - CUBE_SIZE / 2 + TIP_CLEARANCE + FINGERTIP
        # Both ways round, the way with fewest cubes in it first: touching one is allowed
        # (squeeze in), a way with none is taken if there is one.
        ranked = self.ranked_grips(self.cube)
        self.pick_yaw, facts = self.first_that_plans([y for y, _ in ranked], self.cube.x,
                                                     self.cube.y, self.grip_z)
        self.held_yaw = fold(self.cube.yaw - self.pick_yaw)
        touching = dict(ranked)[self.pick_yaw]
        return {'grip_yaw_deg': round(math.degrees(self.pick_yaw)),
                **({'touching': touching} if touching else {}), **facts}

    def approach_tilted(self):
        """
        Go to the start of the first grip of a tilted cube with a clear straight line in.

        The hand comes in square to the cube, down its upmost axis (tilted.py). The cube leaves
        MoveIt's scene first, as the fingers will surround it; the line in must miss everything
        else there: the bin's walls and the cubes around it. Held so, the cube sits square in
        the hand, and the hand pointing down again sets it flat.
        """
        self.tilted, facts = tilted_grip(self.arm, self.cube, self.name)
        self.held_yaw = 0.0
        return facts

    def first_that_plans(self, yaws, x, y, down_to, above=None):
        """
        Go above (x, y), to `above` or APPROACH over `down_to`, with the first of `yaws` it can.

        One yaw may have no posture where another has: a yaw that cannot be planned is passed
        over, as nothing has moved yet. Return it and the facts.
        """
        why = []
        for yaw in yaws:
            try:
                facts = self.arm.move_hand(x, y, above or down_to + APPROACH, yaw,
                                           then_down_to=down_to)
            except NoPlan as error:
                why.append(f'{round(math.degrees(yaw))} degrees: {error}')
                continue
            if why:
                facts['passed_over'] = why
            return yaw, facts
        raise NoPlan('; '.join(why))

    def descend(self):
        self.arm.remove_object(self.name)       # the fingers are about to surround it
        if self.tilted:
            frame, grip, _, a = self.tilted
            return self.arm.move_pose(hand_at(grip, frame), linear=True, line=a)
        return self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z, self.pick_yaw,
                                  linear=True)

    def grip(self):
        facts = self.arm.close_fingers(CUBE_SIZE)
        self.arm.attach(self.name, self.cube, CUBE_SIZE)
        return facts

    def lift(self):
        if self.tilted:                         # back out the way it came in
            frame, _, start, a = self.tilted
            return self.arm.move_pose(hand_at(start, frame), linear=True, line=a)
        return self.arm.move_hand(self.cube.x, self.cube.y, self.carry_height(self.grip_z),
                                  self.pick_yaw, linear=True)

    def carry_height(self, base_z):
        """
        Return the hand's height to carry the cube at: APPROACH above `base_z`, or higher.

        High enough that the held cube's bottom clears the top of every other cube by CARRY_CLEAR.
        The planner's checks miss a touch of a few mm, so a cube carried just at its neighbours'
        tops knocks the top one off.
        """
        tops = [p.z + CUBE_SIZE / 2 for n, p in self.task.cubes().items() if n != self.name]
        clear = max(tops, default=TABLE_TOP) + CARRY_CLEAR + CUBE_SIZE / 2 + HAND_OVER_CENTRE
        return max(base_z + APPROACH, clear)

    def holding(self):
        held, finger_mm = self.task.holding()
        self.rise = self.truth.pose(self.truth_cube).z - self.cube.z
        facts = {'finger_mm': finger_mm, 'rise_mm': round(self.rise * 1000)}
        if not held:
            facts['why'] = 'the fingers hold no cube: it slipped or was never gripped'
        return held, facts

    def carry(self):
        # Set the cube down square to panda_link0, the hand turned to miss the cubes there.
        others = {n: p for n, p in self.task.cubes().items()
                  if n != self.name and n not in self.bases}
        ranked = ranked_yaws(self.x, self.y, -self.held_yaw, self.place_z - FINGERTIP, others)
        self.place_yaw, facts = self.first_that_plans([y for y, _ in ranked], self.x, self.y,
                                                      self.place_z,
                                                      above=self.carry_height(self.place_z))
        touching = dict(ranked)[self.place_yaw]
        return {'place_yaw_deg': round(math.degrees(self.place_yaw)),
                **({'touching': touching} if touching else {}), **facts}

    def lower(self):
        return self.arm.move_hand(self.x, self.y, self.place_z, self.place_yaw, linear=True)

    def release(self):
        return self.let_go()

    def withdraw(self):
        facts = self.arm.move_hand(self.x, self.y, self.place_z + APPROACH, self.place_yaw,
                                   linear=True)
        time.sleep(SETTLE_S)
        # Where it was put down; the camera may not see it under the hand. The next look updates.
        put = Pose(self.x, self.y, self.bottom_z + CUBE_SIZE / 2,
                   fold(self.place_yaw + self.held_yaw))
        self.arm.add_cube(self.name, put, CUBE_SIZE)
        if self.task.camera:
            self.task.report_moved(self.name, put)
        return facts

    def not_held(self):
        held, finger_mm = self.task.holding()
        return not held, {'finger_mm': finger_mm}

    def put_down(self):
        """
        Put the held cube back where it was picked from: free a moment ago, and within reach.

        Straight down from where the hand is would, right after a lift, land on the tower the
        cube came off and push it off.
        """
        if self.cube is None:
            return self.set_down_free()
        if self.tilted:
            frame, grip, start, a = self.tilted
            self.arm.move_pose(hand_at(start, frame), then_line_to=hand_at(grip, frame))
            return self.arm.move_pose(hand_at(grip, frame), linear=True, line=a)
        self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z + APPROACH, self.pick_yaw,
                           then_down_to=self.grip_z)
        return self.arm.move_hand(self.cube.x, self.cube.y, self.grip_z, self.pick_yaw,
                                  linear=True)

    def set_down_free(self):
        """
        Set a cube held from before this task down on a free spot of the table.

        Where it came from is unknown: this task picked nothing. Opened where the hand is, at
        ready, it would fall half a metre onto the table.
        """
        goals = [tuple(self.job.to)] if self.job.to else []
        spot = free_spot((0.50, 0.0), self.task.cube_poses(),
                         keep_off=goals + self.task.reserved)
        if spot is None:
            raise RuntimeError('no free spot on the table to set the held cube down')
        grip_z = TABLE_TOP + TIP_CLEARANCE + FINGERTIP
        self.arm.move_hand(*spot, grip_z + APPROACH, 0.0, then_down_to=grip_z)
        facts = self.arm.move_hand(*spot, grip_z, 0.0, linear=True)
        return {'set_down_at': [round(v, 3) for v in spot], **(facts or {})}

    def leave_it(self):
        """Put down failed: open the fingers where the hand is, rather than stay stuck there."""
        return {'why': 'could not put it back: left where the hand is'}

    def let_go(self):
        facts = self.arm.open_fingers(GRIP_OPENING / 2)
        self.arm.detach(self.name)
        self.arm.remove_object(self.name)       # still between the fingers until the hand is away
        return facts

    def to_ready(self):
        """
        Go to ready, first straight out from among the cubes.

        A hand left low with a finger on a cube is in collision in MoveIt's scene, and no path
        to ready plans from there.
        """
        stuck = {}
        try:
            if self.tilted:     # back out the way it came in
                frame, _, start, a = self.tilted
                self.arm.move_pose(hand_at(start, frame), linear=True, line=a)
            elif self.arm.hand_pose().position.z < CLEAR_Z:
                self.arm.rise(CLEAR_Z - self.arm.hand_pose().position.z)
        except RuntimeError as error:       # ready is still tried, from where the hand is
            stuck = {'unstick_failed': str(error)}
        return {**stuck, **self.arm.move_ready()}
