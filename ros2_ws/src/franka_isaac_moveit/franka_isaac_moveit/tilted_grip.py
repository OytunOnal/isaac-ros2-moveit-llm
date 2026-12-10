"""The hand's way in to a tilted cube: the first of its grips with a clear straight line in."""
from franka_isaac_moveit.arm import hand_at, NoPlan
from franka_isaac_moveit.measures import APPROACH, CUBE_SIZE, FINGERTIP, TIP_CLEARANCE
from franka_isaac_moveit.tilted import grips, tilt_deg, up_axis


def tilted_grip(arm, cube, name):
    """
    Go to the start of the first grip of tilted cube `name` at `cube` that plans; return it.

    The grip comes back as (hand frame, grip, start, up axis), with the move's facts. The cube
    leaves MoveIt's scene first and comes back if no grip plans.
    """
    a = up_axis(cube.turn)
    centre = (cube.x, cube.y, cube.z)
    arm.remove_object(name)
    why = []
    for number, (frame, grip, start) in enumerate(
            grips(centre, cube.turn, FINGERTIP, TIP_CLEARANCE, APPROACH), start=1):
        try:
            facts = arm.move_pose(hand_at(start, frame), avoid_collisions=True,
                                  then_line_to=hand_at(grip, frame))
        except NoPlan as error:
            why.append(f'grip {number}: {error}')
            continue
        facts = {'tilt_deg': round(tilt_deg(cube.turn), 1), 'grip': number, **facts}
        if why:
            facts['passed_over'] = why
        return (frame, grip, start, a), facts
    arm.add_cube(name, cube, CUBE_SIZE)
    raise NoPlan('; '.join(why))
