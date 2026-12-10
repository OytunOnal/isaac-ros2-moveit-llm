"""
Plan a shape (shapes.py) from what the robot sees, build it task by task, and judge it.

A shape is planned with the arm out of the way, built cube by cube, stopped at the first task
that fails, and judged as a whole: is there a cube of the right colour at every spot of the
shape, by Isaac's truth.
"""
import math
import time

from franka_isaac_moveit.arm import TABLE_TOP
from franka_isaac_moveit.drawing import beside, NUDGE, NUDGE_TRIES, nudged
from franka_isaac_moveit.grasp import ranked_yaws
from franka_isaac_moveit.measures import (APPROACH, CUBE_SIZE, FINGERTIP, PLACED_XY, PLACED_Z,
                                          TIP_CLEARANCE)
from franka_isaac_moveit.shapes import (by_side, drawing_cubes, expected, free_place, plan,
                                        ShapeError, waits_for)
from franka_isaac_moveit.task import Task
from franka_isaac_moveit.tilted import FLAT_DEG, tilt_deg
from franka_isaac_moveit.truth import Truth
from std_msgs.msg import Empty

# m: a picture's cube seen further than this from its cell is put down again (build_shape);
# placing is good to 1.5 mm and the camera to 1.6 mm.
PLACED_OFF = 0.005
# m: a cube seen further than this from where it was put has moved; above the camera's error
PUSHED = 0.002


def plan_shape(task, args):
    """Plan the shape from where the robot sees the cubes now; raise ShapeError if it cannot."""
    if task.camera:
        look_at_cubes(task, args)
    now = now_of(task)
    if args.shape == 'stacks':                  # each colour's tower on its cubes' side
        args.cubes = ','.join(by_side(args.cubes.split(','), now, args.along))
    grid = getattr(args, 'grid', None)
    check_reach(task, args, now)
    if args.where == 'free':                    # the robot picks where the shape stands
        place_freely(args, now, grid)
    try:
        return plan(args.shape, args.cubes.split(','), args.to, args.along, now,
                    height=args.height, grid=grid)
    except KeyError as error:
        raise ShapeError(f'no cube called {error}') from None


def look_at_cubes(task, args):
    """Have the camera look with the arm out of its view; raise ShapeError if a cube is unseen."""
    task.arm.move_ready()                   # the arm out of the camera's view
    cleared = time.monotonic()
    task.look_request.publish(Empty())
    if args.shape == 'drawing':             # its cubes are chosen from what is seen
        end = cleared + 10.0
        while time.monotonic() < end and not task.seen.fresh_since(cleared):
            task.seen.refresh(0.2)
        task.seen.refresh()
    else:
        hidden = task.seen.wait_since(args.cubes.split(','), cleared)
        if hidden:  # the plan reads only the bases' poses and would go on with none seen
            raise ShapeError(f'the camera does not see {", ".join(hidden)}')


def check_reach(task, args, now):
    """
    Raise ShapeError if the arm cannot reach a cube of the shape.

    A drawing's cubes are the robot's to choose, so it chooses again among those it reaches.
    """
    grid = getattr(args, 'grid', None)
    # A cube the arm cannot reach is found now, not at its task with the shape half built. Reach
    # is checked where the line down to the cube starts.
    start = FINGERTIP + TIP_CLEARANCE - CUBE_SIZE / 2 + APPROACH
    unreachable = set()
    for _ in range(4):
        if args.shape == 'drawing':     # the cubes are the robot's to choose: those it reaches
            usable = {n: xy for n, xy in now.items() if n not in unreachable}
            args.cubes = ','.join(drawing_cubes(grid, usable))
        out_of_reach = [name for name in args.cubes.split(',') if name in now
                        and not task.arm.reachable(task.seen.pose(name), start)]
        if not out_of_reach:
            return
        if args.shape != 'drawing':
            raise ShapeError(f'the arm cannot reach {", ".join(out_of_reach)}')
        unreachable.update(out_of_reach)
    raise ShapeError(f'the arm cannot reach {", ".join(sorted(unreachable))}')


def place_freely(args, now, grid):
    """Set the shape's place, args.to, to the free place nearest the middle of the table."""
    at = free_place(args.shape, args.cubes.split(','), args.along, now, height=args.height,
                    grid=grid)
    if at is None:
        raise ShapeError('no free place on the table for it')
    args.to = [round(at[0], 3), round(at[1], 3)]
    print(f'the {args.shape} goes at ({args.to[0]}, {args.to[1]}), the free place nearest '
          'the middle', flush=True)


def build_shape(task, truth: Truth, args, record=lambda result: None,
                stop=lambda: False, planned=lambda: None):
    """
    Plan the shape, build it cube by cube, and judge it; return (built, results, spots, why).

    The cubes go down in any order their waits allow, the one free to grip first, and building
    stops at the first task that fails (`why`: its reason, as the robot knows it), or when `stop`
    turns true between two cubes (the user stopped the robot). `built` and
    `spots` are by Isaac's truth, for the record; each task's result goes to `record` as it ends.
    `planned` is called once the plan has passed, before the first cube moves.
    """
    try:
        tasks = plan_shape(task, args)
    except ShapeError as error:
        return False, [], [], f'cannot build the {args.shape}: {error}'
    planned()
    jobs = [Task(**entry) for entry in tasks]
    layer = ShapeLayer(task, args, record)
    task.reserved = [spot[:2] for spot in layer.final.values()]
    print('plan: ' + '; '.join(f'{j.cube} {j.goal()}' for j in jobs), flush=True)
    waits = waits_for(args.shape, args.cubes.split(','), args.to, args.along, now_of(task),
                      args.height, layer.grid)
    why = layer.lay(jobs, waits, stop)
    task.keep.clear()
    task.reserved = []
    spots = judge_shape(truth, args)
    return all(s['there'] for s in spots), layer.results, spots, why


class ShapeLayer:
    """Lays a shape's cubes task by task, each result recorded as it ends."""

    def __init__(self, task, args, record):
        self.task, self.record = task, record
        self.grid = getattr(args, 'grid', None)
        self.final = expected(args.shape, args.cubes.split(','), args.to, args.along,
                              args.height, self.grid)
        self.results, self.done = [], set()
        # where each picture's cube was put down and checked: the robot's own record
        self.laid = {}

    def lay(self, jobs, waits, stop):
        """Lay the cubes of `jobs` in an order `waits` allows; return why it stopped, if it did."""
        while jobs:
            if stop():
                return (f'stopped by the user, {len(self.done)} of '
                        f'{len(self.done) + len(jobs)} cubes laid')
            job = next_job(self.task, jobs, waits, self.done)
            jobs.remove(job)
            why = self.lay_one(job, stop)
            if why:
                return why
        return ''

    def lay_one(self, job, stop):
        """Lay one cube, checked and put down again as need be; return why it failed, if it did."""
        if self.grid:   # beside its neighbours where they are now, not where the grid has them
            job.to = [round(v, 4) for v in beside(self.final[job.cube], self.placed_now())]
        self.run(job)
        job, misplaced = self.check_laid(job, stop)
        self.done.add(job.cube)
        if misplaced and not self.results[-1].error:
            return f'{misplaced}, {NUDGE_TRIES} mm further from its neighbours too'
        if self.results[-1].error:       # the robot's own verdict: its tree failed
            why = (f'{job.cube} {job.goal()} failed at {self.results[-1].failed_at}: '
                   f'{self.results[-1].error}')
            print(f'stopped: {job.label} failed, and the rest of the shape would stand on it',
                  flush=True)
            return why
        self.task.keep.add(job.cube)     # in place: not to be moved out of the way later
        return ''

    def check_laid(self, job, stop):
        """
        Check a picture's cube with the camera, and put it down again while it is off.

        Return the last task run for it and what was wrong with where its cube ended, if anything.
        """
        # A picture's cubes are 1 mm apart, less than the camera's and the placing's errors
        # together: a cube lowered beside another can catch its edge and fall off when let go,
        # with every move of its tree done. So the camera checks each one; one that is off, or
        # would not go down, goes again a millimetre further from its neighbours each time.
        extra, misplaced = 0, ''
        while self.is_to_check():
            off = None if self.results[-1].error else seen_off(self.task, job.cube, job.to)
            if off is not None and off <= PLACED_OFF:
                self.laid[job.cube] = tuple(job.to)
                return job, ''
            misplaced = (f'{job.cube} would not go down into its cell' if off is None else
                         f'{job.cube} came to rest {off * 1000:.0f} mm from its cell')
            self.record({'cube': job.cube, 'checked': misplaced})
            extra += 1
            if extra > NUDGE_TRIES or stop():
                break
            job = self.nudged_job(job, extra)
            print(f'{misplaced}: again, {extra} mm further from its neighbours', flush=True)
            self.run(job)
        return job, misplaced

    def is_to_check(self):
        """Whether the last task's cube is a picture's that went down, or would not go down."""
        last = self.results[-1]
        went_down = not last.error or last.failed_at == 'lower'
        return bool(self.grid) and went_down

    def nudged_job(self, job, extra):
        """Return the task again, its spot `extra` mm further from the cubes laid beside it."""
        first = beside(self.final[job.cube], self.placed_now())
        spot = nudged(first, [now for _, now in self.placed_now()], extra * NUDGE)
        return Task(f'{job.label}+{extra}mm', job.cube, to=[round(v, 4) for v in spot])

    def run(self, job):
        """Run one task and record its result."""
        self.results.append(self.task.run(job))
        self.record(self.results[-1])

    def placed_now(self):
        """
        Return (grid spot, where it is now) of every cube of the shape put down.

        Where it is now: where the robot put it (`laid`; placing is good to 0.2 mm), unless the
        camera sees it more than PUSHED from there, moved since. The camera alone is 1.1 to 1.3 mm
        off, more than the 1 mm gap, and a cube set by it comes down on its neighbour.
        """
        poses = self.task.cubes()
        now = []
        for c in self.done:
            seen = (poses[c].x, poses[c].y) if c in poses else None
            own = self.laid.get(c)
            if own is None or is_pushed(seen, own):
                own = seen
            if own is not None:
                now.append((self.final[c], own))
        return now


def is_pushed(seen, own):
    """Whether a cube seen at `seen` (x, y), if seen, is more than PUSHED from `own`."""
    return seen is not None and math.dist(seen, own) > PUSHED


def seen_off(task, name, spot):
    """
    Return how far (m) the camera sees cube `name` from `spot` (x, y); infinity if not seen.

    The arm goes out of the camera's view first. The robot tells the camera where it put each
    cube (cube_moved); a cube that fell a few cm from there and is seen alone nearby keeps its
    name (cube_tracker), so it is found here.
    """
    if not task.camera:
        pose = task.seen.pose(name)
        return math.dist((pose.x, pose.y), spot[:2])
    task.arm.move_ready()
    cleared = time.monotonic()
    task.look_request.publish(Empty())
    if task.seen.wait_since([name], cleared):
        return math.inf
    task.seen.refresh()
    pose = task.seen.pose(name)
    return math.dist((pose.x, pose.y), spot[:2])


def now_of(task):
    """Where the robot believes each cube is: (x, y, level), level 0 on the table."""
    return {name: (p.x, p.y, max(0, round((p.z - TABLE_TOP - CUBE_SIZE / 2) / CUBE_SIZE)))
            for name, p in task.cubes().items()}


def next_job(task, jobs, waits, done):
    """
    Return the next task of a shape: the first ready one whose cube has room to be gripped.

    Ready: its cube waits for no cube still to be moved. With none to grip freely, the first.
    A cube boxed in by cubes of the shape still to come waits: taking those first leaves it room.
    """
    ready = [j for j in jobs if waits.get(j.cube, set()) <= done] or jobs
    for job in ready:
        cube = task.seen.pose(job.cube)
        grip_z = cube.z - CUBE_SIZE / 2 + TIP_CLEARANCE
        others = {n: p for n, p in task.cubes().items() if n != job.cube}
        if tilt_deg(cube.turn) >= FLAT_DEG or not ranked_yaws(cube.x, cube.y, cube.yaw, grip_z,
                                                              others)[0][1]:
            return job
    return ready[0]


def judge_shape(truth: Truth, args):
    """Return, per spot of the shape, whether a true cube of the right colour stands there."""
    colours = ('red', 'green', 'blue', 'yellow')
    cubes = {f: p for f, p in truth.poses().items() if f.split('_')[0] in colours}
    spots = []
    for name, (x, y, level) in expected(args.shape, args.cubes.split(','), args.to, args.along,
                                        args.height, getattr(args, 'grid', None)).items():
        z = TABLE_TOP + CUBE_SIZE / 2 + level * CUBE_SIZE
        same = [p for f, p in cubes.items() if f.split('_')[0] == name.split('_')[0]]
        nearest = min(same, key=lambda p: math.dist((p.x, p.y, p.z), (x, y, z)))
        off_xy, off_z = nearest.distance_xy(x, y), nearest.z - z
        spots.append({'cube': name, 'spot': [round(x, 3), round(y, 3), level],
                      'off_xy_mm': round(off_xy * 1000, 1), 'off_z_mm': round(off_z * 1000, 1),
                      'there': off_xy <= PLACED_XY and abs(off_z) <= PLACED_Z})
    return spots
