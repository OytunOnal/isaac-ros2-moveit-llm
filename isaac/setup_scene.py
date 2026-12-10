"""
Prepare the Isaac Sim scene for MoveIt and for measuring it.

Run through the python_server after loading the Franka MoveIt sample
(ROS2 > MoveIt > Franka MoveIt), which creates /Franka on a low table and /ActionGraph. Safe to
run again; it puts the cubes back:

    python isaacsim_send.py --file isaac/setup_scene.py
    python isaacsim_send.py --file isaac/setup_scene.py --arg fit_table=no   (table as loaded)
    python isaacsim_send.py --file isaac/setup_scene.py --arg layout=grid9   (see LAYOUTS)
    python isaacsim_send.py --file isaac/setup_scene.py --arg layout=drop --arg seed=3
        (see dropped)
    python isaacsim_send.py --file isaac/setup_scene.py --arg cubes_json=C:/path/cubes.json
        (cubes where a JSON file puts them: name -> [colour, x, y, level]; e.g. a picture to see
         before the robot lays it)

Boundary: it reads the --arg values fit_table, layout, seed and cubes_json. fit_table=no is the
only value that changes anything; cubes_json wins over layout; a layout name not in LAYOUTS (or
"drop"), or a colour not in COLOURS, stops the run with a KeyError. The JSON's values are taken
as given, unchecked for reach or overlap.

It does nine things:
  1. Gravity compensation. The real Franka's controller cancels the arm's own weight; Isaac's
     joint drives do not, and without this the shoulder and elbow sag 1-5 mrad, leaving the hand
     1-4 mm from the goal. Gravity stays on for everything else in the scene.
  2. Cubes on the table in front of the robot, with real physics: the gripper holds them by
     friction.
  3. Ground truth. The true poses of the hand, the fingers and the cubes relative to panda_link0
     (the frame MoveIt plans in) go on /isaac_truth_tf, a topic of their own, so what ROS believes
     can be compared with what is.
  4. Finger commands from /isaac_gripper_commands, a topic of their own (see the URDF xacro).
  5. Fingers driven one by one. The asset's PhysX mimic joint, a hard constraint between the
     fingers, bends the wrist when they squeeze a cube (joint 5 off by 18 mrad at 7.2 N), enough
     to abort every move with a cube in hand; a compliant mimic lets the left finger push the cube
     off centre. So the right finger gets a drive like the left one, and every physics step sets
     its target from the left finger's (see mirror_finger_targets). ROS commands
     panda_finger_joint1 only.
  6. The arm at "ready" with the fingers open (see put_arm_at_ready). Start MoveIt after this.
  7. The table's true shape for collisions (see fit_table_collider).
  8. Link inertias PhysX works out from each link's mass and shape (see fit_link_inertia).
  9. A camera above the table looking straight down, its colour and depth images on /camera/rgb
     and /camera/depth with /camera/camera_info. Its pose goes on /isaac_truth_tf as
     overhead_camera, as a calibrated camera's would be known; the cubes' poses are for judging
     only.
"""
import builtins
import random

import omni.graph.core as og
import omni.kit.app
from omni.physx import get_physx_interface
import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
import usdrt

ROBOT = '/Franka'                           # the robot prim the MoveIt sample creates
GRAPH = '/ActionGraph'                      # the sample's graph, which holds the ROS nodes
CUBES = '/World/Cubes'                      # one parent, so a rerun removes every cube at once
TABLE = '/background/table_low_327'         # the sample's table under the robot
TRUTH_TOPIC = 'isaac_truth_tf'              # apart from /tf, so ROS never takes truth as belief
GRIPPER_TOPIC = 'isaac_gripper_commands'    # the topic config/panda_isaac.urdf.xacro sends on
# The links whose true poses judge a grasp: the wrist, the hand and both fingers.
ARM_LINKS = ['panda_link7', 'panda_hand', 'panda_leftfinger', 'panda_rightfinger']
CUBE_SIZE = 0.05     # m; the Franka gripper opens to 0.08
CUBE_MASS = 0.1      # kg, a small wooden block
# m from a cube within which PhysX makes contacts with it (a pair: the two offsets added).
# Contacts within the offset are solved ahead, as if the gap would close in the step; PhysX's
# default lets a cube lowered 1 mm beside another catch the other's top edge and turn between the
# fingers. Two cubes' 0.3 mm make 0.6 mm, less than the 1 mm a picture leaves between them.
CUBE_CONTACT_OFFSET = 0.0003
FRICTION = 1.0       # rubber-like fingertips on wood; "max" combine, so the cube's value wins
# RGB 0-1; far apart in hue, so the overhead camera tells them apart.
COLOURS = {'red': (0.85, 0.15, 0.12), 'blue': (0.15, 0.3, 0.85), 'green': (0.15, 0.7, 0.25),
           'yellow': (0.9, 0.78, 0.1)}
GAP = 0.002          # m between cubes set side by side: they touch with placing errors of ~1.5 mm


def _row(colour, x, y, count, step=CUBE_SIZE + GAP):
    """`count` cubes of one colour side by side along x, starting at (x, y)."""
    return {f'{colour}_{i + 1}': (colour, x + i * step, y, 0) for i in range(count)}


# Starting layouts: name -> (colour, x, y, level[, yaw[, tilt about x, tilt about y]]), x and y
# in panda_link0, level 0 on the table and n on n cubes, angles in degrees. A level that is not a
# whole number drops the cube from that height: it lands where physics puts it. All lie 0.3-0.7 m
# in front of the base, in reach and in the camera's view.
LAYOUTS = {
    # The three cubes of eval/pick_place.yaml.
    'classic': {'red_1': ('red', 0.45, -0.15, 0), 'blue_1': ('blue', 0.55, 0.05, 0),
                'green_1': ('green', 0.45, 0.25, 0)},
    # Nine, three of each colour, 0.15 m apart, no colour next to itself.
    'grid9': {f'{colour}_{n}': (colour, x, y, 0) for (colour, n), (x, y) in zip(
        [('red', 1), ('blue', 1), ('green', 1), ('green', 2), ('red', 2), ('blue', 2),
         ('blue', 3), ('green', 3), ('red', 3)],
        [(x, y) for x in (0.35, 0.50, 0.65) for y in (-0.20, 0.0, 0.20)])},
    # Same colours touching, in rows of three.
    'rows': {**_row('red', 0.40, -0.18, 3), **_row('blue', 0.40, 0.0, 3),
             **_row('green', 0.40, 0.18, 3)},
    # The rows turned: same colours touching along y, so a gripping hand must turn 90 degrees.
    'columns': {f'{colour}_{i + 1}': (colour, x, -0.06 + i * (CUBE_SIZE + GAP), 0)
                for colour, x in (('red', 0.38), ('blue', 0.52), ('green', 0.66)) for i in range(3)},
    # grid9 with every cube turned, by fixed angles up to 45 degrees, and blue_2 80 mm beside red_2
    # (along y): turned neighbours reach further than square ones.
    'turned': {name: (colour, x, 0.08 if name == 'blue_2' else y, 0, yaw)
               for (name, (colour, x, y, _)), yaw in zip(
                   {f'{c}_{n}': (c, x, y, 0) for (c, n), (x, y) in zip(
                       [('red', 1), ('blue', 1), ('green', 1), ('green', 2), ('red', 2),
                        ('blue', 2), ('blue', 3), ('green', 3), ('red', 3)],
                       [(x, y) for x in (0.35, 0.50, 0.65) for y in (-0.20, 0.0, 0.20)])}.items(),
                   (12, 37, 5, 44, 23, 30, 18, 41, 8))},
    # Seven cubes dropped into the bin (BINS) from staggered heights and tilted (fixed angles:
    # the same drop each time); two on the table. The bin keeps the pile from sliding apart and
    # lying flat: three cubes rest tilted. 24 x 20 cm inside leaves the open fingers (137 mm
    # across) room to reach a cube by a wall.
    'bin': {'red_1': ('red', 0.455, -0.045, 0.3, 20, 30, 10),
            'blue_1': ('blue', 0.50, -0.04, 1.4, 60, 25, 40),
            'green_1': ('green', 0.545, -0.005, 2.5, 5, 40, 35),
            'red_2': ('red', 0.46, 0.005, 3.6, 75, 30, 20),
            'blue_2': ('blue', 0.505, 0.01, 4.7, 40, 15, 50),
            'green_2': ('green', 0.54, -0.05, 5.8, 15, 55, 5),
            'red_3': ('red', 0.49, -0.02, 6.9, 30, 20, 60),
            'blue_3': ('blue', 0.35, 0.20, 0, 30), 'green_3': ('green', 0.65, -0.22, 0, 45)},
    # The worlds of eval/agent_commands.yaml, for the language model's commands in Isaac:
    # spread, seven cubes about the table; covered, a red cube on a blue one.
    'spread': {'red_1': ('red', 0.40, -0.15, 0), 'red_2': ('red', 0.55, 0.10, 0),
               'red_3': ('red', 0.62, -0.18, 0), 'blue_1': ('blue', 0.50, 0.00, 0),
               'blue_2': ('blue', 0.38, 0.15, 0), 'green_1': ('green', 0.60, -0.05, 0),
               'green_2': ('green', 0.45, 0.20, 0)},
    'covered': {'blue_1': ('blue', 0.45, -0.10, 0), 'red_1': ('red', 0.45, -0.10, 1),
                'blue_2': ('blue', 0.60, 0.12, 0), 'green_1': ('green', 0.38, 0.10, 0)},
    # Twenty cubes, five of each colour, along the two sides at y +-0.25: seven on the table each
    # side, three of them with a cube on top, the middle left free for a picture (drawing.py: 6
    # rows by 7 columns, out to y +-0.18; the open fingers at a picture's edge clear these
    # cubes). No row across the user's end: x 0.75 is out of the arm's reach.
    'palette': {f'{colour}_{n}': (colour, x, y, level) for (colour, n), (x, y, level) in zip(
        [(colour, n) for n in range(1, 6) for colour in ('red', 'blue', 'green', 'yellow')],
        [(0.34 + i * 0.0567, side * 0.25, 0) for side in (-1, 1) for i in range(7)]
        + [(0.34 + i * 0.0567, side * 0.25, 1) for side in (-1, 1) for i in (1, 3, 5)])},
    # Eight cubes of mixed colours along the two sides, the middle of the table left free for
    # shapes (pick_place shape:=...).
    'edges': {name: (name.split('_')[0], x, y, 0) for name, (x, y) in zip(
        ['red_1', 'green_1', 'blue_1', 'red_2', 'green_2', 'blue_2', 'red_3', 'green_3'],
        [(x, y) for y in (-0.22, 0.22) for x in (0.36, 0.46, 0.56, 0.66)])},
    # A tower of three colours, a tower of two reds, the rest spread out.
    'towers': {'red_1': ('red', 0.40, -0.15, 0), 'blue_1': ('blue', 0.40, -0.15, 1),
               'green_1': ('green', 0.40, -0.15, 2), 'red_2': ('red', 0.55, 0.10, 0),
               'red_3': ('red', 0.55, 0.10, 1), 'blue_2': ('blue', 0.60, -0.15, 0),
               'blue_3': ('blue', 0.35, 0.20, 0), 'green_2': ('green', 0.45, 0.05, 0),
               'green_3': ('green', 0.65, 0.25, 0)},
}
DROP_HEIGHT = 0.005  # m above the table, so a cube settles onto it instead of starting inside it
# The finger joints' names in the asset; ROS commands LEFT, and RIGHT follows it.
LEFT, RIGHT = 'panda_finger_joint1', 'panda_finger_joint2'
READY = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]   # the SRDF's "ready" posture, rad
FINGERS_OPEN = 0.04  # m per finger
PHYSICS_READY_FRAMES = 60   # frames to wait for the arm's physics view before Stop and Play
SETTLE_FRAMES = 5           # frames for Stop to put the bodies back, and for edits to settle
CAMERA = '/World/overhead_camera'   # its last name is the frame id on the camera topics
CAMERA_AT = (0.50, 0.05, 1.0)   # m in panda_link0: above the cubes' area, 1 m over the table
# Pixels; about 0.8 mm a pixel on the table, so a cube is some 60 pixels wide. At 1.6 mm a pixel
# (640 x 480) a 1 mm gap to a neighbour falls under a pixel and a cube is seen 1.1 to 1.3 mm off,
# more than a picture's 1 mm gap.
CAMERA_IMAGE = (1280, 960)
CAMERA_FOCAL_MM = 18.0          # with the default 20.955 mm aperture, 60 degrees across


def compensate_gravity(stage):
    links = [p for p in stage.GetPrimAtPath(ROBOT).GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    for link in links:
        PhysxSchema.PhysxRigidBodyAPI.Apply(link).CreateDisableGravityAttr(True)
    return len(links)


def fit_table_collider(stage):
    """
    Collide with the table's own triangles instead of an approximation of them.

    The sample scene's convex decomposition stands about 5 mm above the visible top (cubes rest
    at 15.3 mm above panda_link0, the top is at 10.4 mm), so cubes look as if they float. The
    table never moves, so PhysX can use its triangle mesh.
    """
    table = stage.GetPrimAtPath(TABLE)
    meshes = [p for p in Usd.PrimRange(table) if p.HasAPI(UsdPhysics.MeshCollisionAPI)]
    for mesh in meshes:
        UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Set('none')
    return len(meshes)


def fit_link_inertia(stage):
    """
    Let PhysX work out each arm link's inertia from its mass and collision shape.

    The asset authors inertias of about 1e-6 kg m^2 for links of 1-3 kg, around 1/10000 of the
    real arm's. With them, moving joints 2 and 3 together pushes joint 1 off a constant target
    by 226 mrad and growing; with computed inertias it stays within 1 mrad.
    """
    links = [p for p in stage.Traverse()
             if str(p.GetPath()).startswith(f'{ROBOT}/') and p.HasAPI(UsdPhysics.RigidBodyAPI)
             and p.HasAPI(UsdPhysics.MassAPI)]
    for link in links:
        UsdPhysics.MassAPI(link).GetDiagonalInertiaAttr().Set(Gf.Vec3f(0, 0, 0))   # 0 = compute
    return len(links)


def drive_fingers_one_by_one(stage):
    """Replace the right finger's mimic joint with a drive like the left's (see 5. above)."""
    left = next(p for p in stage.Traverse() if p.GetName() == LEFT)
    right = next(p for p in stage.Traverse() if p.GetName() == RIGHT)
    right.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, 'rotX')
    source, drive = UsdPhysics.DriveAPI(left, 'linear'), UsdPhysics.DriveAPI.Apply(right, 'linear')
    for name in ('Stiffness', 'Damping', 'MaxForce', 'Type'):
        getattr(drive, f'Create{name}Attr')(getattr(source, f'Get{name}Attr')().Get())


def mirror_finger_targets():
    """
    Before every physics step, give the right finger the left finger's target, less their gap.

    The real gripper drives both fingers from one motor: they are always equally open. Two drives
    with one target are not: squeezing a cube that friction holds to the one below, they can
    settle off centre (one finger 37 mm out, the other 15 mm) and push the cube aside. The right
    finger's target is the left's plus how much further open the left finger is, so it follows
    the left finger's opening: centred, that is the left's target and the squeeze is unchanged;
    off centre, it backs off and the left finger pushes the cube back. Forces stay the drives'
    own (7.2 N at most): no hard coupling to bend the wrist.

    It runs before the step: set after it, the right finger's target lags a step, and on release
    it squeezes for that step while the left finger opens, pushing the cube 0.9 mm sideways.
    """
    from isaacsim.core.experimental.prims import Articulation
    state = {}

    def on_step(_dt):
        if 'arm' not in state:              # the physics views exist only once it is playing
            state['arm'] = Articulation(ROBOT)
            names = list(state['arm'].dof_names)
            state['left'], state['right'] = names.index(LEFT), names.index(RIGHT)
        left, right = state['left'], state['right']
        targets = state['arm'].get_dof_position_targets().numpy()
        at = state['arm'].get_dof_positions().numpy()
        targets[0][right] = targets[0][left] + (at[0][left] - at[0][right])
        state['arm'].set_dof_position_targets(targets)

    # Kept on builtins so a rerun replaces the old subscription instead of adding a second one.
    builtins.franka_finger_mirror = get_physx_interface().subscribe_physics_on_step_events(
        on_step, pre_step=True, order=0)


async def put_arm_at_ready():
    """
    Start the arm at "ready" with the fingers open, positions and targets both.

    Stopping the simulation leaves the arm wherever the last task left it. Until its controllers
    are active, ros2_control commands the arm to its initial positions ("ready"), so MoveIt
    starting up would swing it there at over 1 rad/s and fling the fingers past their 0.04 m
    limit, which the gripper controller takes for a hardware fault and shuts itself down.
    Started at ready, there is nothing to swing.
    """
    from isaacsim.core.experimental.prims import Articulation
    arm = await arm_physics(Articulation)
    names = list(arm.dof_names)
    home = arm.get_dof_positions().numpy()
    for name, value in zip([f'panda_joint{i}' for i in range(1, 8)], READY):
        home[0][names.index(name)] = value
    home[0][names.index(LEFT)] = home[0][names.index(RIGHT)] = FINGERS_OPEN
    arm.set_dof_positions(home)
    arm.set_dof_position_targets(home)
    return [round(float(v), 3) for v in home[0]]


async def arm_physics(Articulation):
    """
    Return the arm's physics view once Isaac has made one, playing it again if it did not.

    Play right after the scene edits at times leaves Isaac without physics views, even frames
    later. The edits settle for a few frames before Play; if the views still do not come, Stop
    and Play makes them.
    """
    app = omni.kit.app.get_app()
    for attempt in range(2):
        for _ in range(PHYSICS_READY_FRAMES):
            await app.next_update_async()
            arm = Articulation(ROBOT)
            if arm.is_physics_tensor_entity_valid():
                return arm
        timeline.stop()
        await app.next_update_async()
        timeline.play()
    raise RuntimeError('Isaac made no physics views for the arm after Play, twice')


def base_to_world(stage):
    """panda_link0 -> world. The sample scene's robot stands on the table, turned 90 degrees."""
    base = UsdGeom.Xformable(stage.GetPrimAtPath(f'{ROBOT}/panda_link0'))
    return base.ComputeLocalToWorldTransform(0)


def cube_material(stage):
    material = UsdShade.Material.Define(stage, f'{CUBES}/Friction')
    UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics = UsdPhysics.MaterialAPI(material.GetPrim())
    physics.CreateStaticFrictionAttr(FRICTION)
    physics.CreateDynamicFrictionAttr(FRICTION)
    PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr('max')
    return material


def dropped(seed, at=(0.50, 0.0), spread=0.08):
    """
    Return nine cubes, three of each colour, dropped one after another above `at`.

    Each starts up to `spread` off the spot, higher than the one before, turned and tilted at
    random, and falls onto the table and the cubes already there; where they come to rest is up
    to the physics. The same `seed` drops them the same way. At a 3 cm spread they pile into
    clusters where each cube boxes the others in for the fingers.
    """
    rng = random.Random(seed)
    names = [f'{colour}_{n}' for n in (1, 2, 3) for colour in ('red', 'green', 'blue')]
    rng.shuffle(names)
    return {name: (name.split('_')[0], at[0] + rng.uniform(-spread, spread),
                   at[1] + rng.uniform(-spread, spread), 0.5 + 1.2 * i,
                   rng.uniform(0, 90), rng.uniform(-40, 40), rng.uniform(-40, 40))
            for i, name in enumerate(names)}


def place_cubes(stage, layout):
    stage.RemovePrim(CUBES)
    UsdGeom.Xform.Define(stage, CUBES)
    material = cube_material(stage)
    to_world = base_to_world(stage)
    turn = Gf.Quatf(to_world.ExtractRotationQuat())     # cube sides square to the robot
    for name, (colour, x, y, level, *angles) in layout.items():
        yaw, tilt_x, tilt_y = (list(angles) + [0.0, 0.0, 0.0])[:3]
        cube = UsdGeom.Cube.Define(stage, f'{CUBES}/{name}')
        cube.GetSizeAttr().Set(CUBE_SIZE)
        cube.GetDisplayColorAttr().Set([Gf.Vec3f(*COLOURS[colour])])
        z = (level + 0.5) * CUBE_SIZE + (level + 1) * DROP_HEIGHT     # settles on the one below
        cube.AddTranslateOp().Set(to_world.Transform(Gf.Vec3d(x, y, z)))
        rotation = (Gf.Rotation(Gf.Vec3d(1, 0, 0), tilt_x) * Gf.Rotation(Gf.Vec3d(0, 1, 0), tilt_y)
                    * Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw))
        cube.AddOrientOp().Set(turn * Gf.Quatf(rotation.GetQuat()))
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collision.CreateContactOffsetAttr().Set(CUBE_CONTACT_OFFSET)
        collision.CreateRestOffsetAttr().Set(0.0)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(CUBE_MASS)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, 'physics')
    return list(layout)


# A shallow open bin on the table, for layouts that use one: centre x, y in panda_link0, inner
# length (x) and width (y), wall height and thickness, m. Static: the walls do not move.
BINS = {'bin': (0.50, -0.02, 0.24, 0.20, 0.05, 0.01)}
BIN = '/World/bin'   # its own prim, so a layout without a bin removes it


def add_bin(stage, bin_size):
    """Put a bin's four walls on the table (or take the bin away, for None); return if it is."""
    stage.RemovePrim(BIN)
    if bin_size is None:
        return False
    to_world = base_to_world(stage)
    cx, cy, length, width, height, wall = bin_size
    # The bin's frame: its floor's centre, square to panda_link0, published with the truth.
    frame = UsdGeom.Xform.Define(stage, BIN)
    frame.AddTranslateOp().Set(to_world.Transform(Gf.Vec3d(cx, cy, -0.0014)))
    frame.AddOrientOp().Set(Gf.Quatf(to_world.ExtractRotationQuat()))
    walls = {'near': (-(length + wall) / 2, 0, wall, width + 2 * wall),
             'far': ((length + wall) / 2, 0, wall, width + 2 * wall),
             'left': (0, (width + wall) / 2, length, wall),
             'right': (0, -(width + wall) / 2, length, wall)}
    for name, (x, y, size_x, size_y) in walls.items():
        box = UsdGeom.Cube.Define(stage, f'{BIN}/{name}')
        box.GetSizeAttr().Set(1.0)
        box.GetDisplayColorAttr().Set([Gf.Vec3f(0.55, 0.45, 0.35)])
        box.AddTranslateOp().Set(Gf.Vec3d(x, y, height / 2))
        box.AddScaleOp().Set(Gf.Vec3f(size_x, size_y, height))
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    return True


def add_camera(stage):
    """A camera at CAMERA_AT looking straight down; image right, up are panda_link0's +x, +y."""
    to_world = base_to_world(stage)
    camera = UsdGeom.Camera.Define(stage, CAMERA)
    width, height = CAMERA_IMAGE
    camera.GetFocalLengthAttr().Set(CAMERA_FOCAL_MM)
    # USD's default near clip is 1 stage unit, here 1 m, which would hide the cubes.
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
    camera.GetVerticalApertureAttr().Set(camera.GetHorizontalApertureAttr().Get() * height / width)
    place = UsdGeom.Xformable(camera)
    place.ClearXformOpOrder()
    place.AddTranslateOp().Set(to_world.Transform(Gf.Vec3d(*CAMERA_AT)))
    place.AddOrientOp().Set(Gf.Quatf(to_world.ExtractRotationQuat()))   # USD cameras look down -z


def publish_camera():
    """
    Render the camera and publish colour, depth (m, along the view axis) and its intrinsics.

    Made once and kept: each new CameraRender node makes a render product that outlives the node
    and is rendered every frame, and deleting a product's prim leaves the renderer holding an
    invalid one. A later run only sets the size.
    """
    if og.get_node_by_path(f'{GRAPH}/CameraRender') is not None:
        for name, value in (('width', CAMERA_IMAGE[0]), ('height', CAMERA_IMAGE[1])):
            og.Controller.set(og.Controller.attribute(f'{GRAPH}/CameraRender.inputs:{name}'),
                              value)
        return
    frame = CAMERA.rsplit('/', 1)[-1]
    helpers = [('CameraRGB', 'rgb', 'camera/rgb'), ('CameraDepth', 'depth', 'camera/depth')]
    nodes = [('CameraRender', 'isaacsim.core.nodes.IsaacCreateRenderProduct'),
             ('CameraInfo', 'isaacsim.ros2.bridge.ROS2CameraInfoHelper')]
    nodes += [(name, 'isaacsim.ros2.bridge.ROS2CameraHelper') for name, _, _ in helpers]
    connections = [('OnPlaybackTick.outputs:tick', 'CameraRender.inputs:execIn')]
    values = [('CameraRender.inputs:cameraPrim', [usdrt.Sdf.Path(CAMERA)]),
              ('CameraRender.inputs:width', CAMERA_IMAGE[0]),
              ('CameraRender.inputs:height', CAMERA_IMAGE[1]),
              ('CameraInfo.inputs:topicName', 'camera/camera_info'),
              ('CameraInfo.inputs:frameId', frame)]
    for name in ['CameraInfo'] + [name for name, _, _ in helpers]:
        connections += [('CameraRender.outputs:execOut', f'{name}.inputs:execIn'),
                        ('CameraRender.outputs:renderProductPath',
                         f'{name}.inputs:renderProductPath'),
                        ('Context.outputs:context', f'{name}.inputs:context')]
    for name, kind, topic in helpers:
        values += [(f'{name}.inputs:type', kind), (f'{name}.inputs:topicName', topic),
                   (f'{name}.inputs:frameId', frame)]
    rebuild_nodes(nodes, connections, values)


def listen_camera_size():
    """
    Let ROS set the camera's resolution, on camera/size ('1280x960').

    The camera is needed only when the robot looks, and rendering 1280 x 960 every frame holds
    the simulation at 0.27 of real time against 0.46 at 640 x 480 or less (viewport off), so
    cube_finder asks for the full size for a look and a small one after it. Messages are taken
    in once a frame on Kit's own loop, as isaac/chat_panel.py does.
    """
    import asyncio
    import omni.kit.app
    import rclpy
    from std_msgs.msg import String
    old = getattr(builtins, 'camera_size_listener', None)
    if old:
        old['task'].cancel()
        old['node'].destroy_node()
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node('camera_size')

    def on_size(msg):
        width, height = (int(v) for v in msg.data.split('x'))
        for name, value in (('width', width), ('height', height)):
            og.Controller.set(og.Controller.attribute(f'{GRAPH}/CameraRender.inputs:{name}'),
                              value)

    node.create_subscription(String, 'camera/size', on_size, 10)

    async def spin():
        app = omni.kit.app.get_app()
        while True:
            await app.next_update_async()
            rclpy.spin_once(node, timeout_sec=0.0)

    builtins.camera_size_listener = {'node': node, 'task': asyncio.ensure_future(spin())}


def rebuild_nodes(nodes, connections, values):
    """(Re)create graph nodes in /ActionGraph: nodes is [(name, type)]; paths relative to it."""
    existing = [name for name, _ in nodes if og.get_node_by_path(f'{GRAPH}/{name}') is not None]
    if existing:
        og.Controller.edit(GRAPH, {og.Controller.Keys.DELETE_NODES: existing})
    og.Controller.edit(GRAPH, {
        og.Controller.Keys.CREATE_NODES: nodes,
        og.Controller.Keys.CONNECT: [(f'{GRAPH}/{a}', f'{GRAPH}/{b}') for a, b in connections],
        og.Controller.Keys.SET_VALUES: [(f'{GRAPH}/{a}', v) for a, v in values],
    })


def publish_truth(targets):
    rebuild_nodes(
        [('PublishTruthTF', 'isaacsim.ros2.bridge.ROS2PublishTransformTree')],
        [('OnPlaybackTick.outputs:tick', 'PublishTruthTF.inputs:execIn'),
         ('Context.outputs:context', 'PublishTruthTF.inputs:context'),
         ('ReadSimTime.outputs:simulationTime', 'PublishTruthTF.inputs:timeStamp')],
        [('PublishTruthTF.inputs:topicName', TRUTH_TOPIC),
         ('PublishTruthTF.inputs:parentPrim', [usdrt.Sdf.Path(f'{ROBOT}/panda_link0')]),
         ('PublishTruthTF.inputs:targetPrims', [usdrt.Sdf.Path(path) for path in targets])])


def listen_for_gripper():
    """Apply finger commands from their own topic (see config/panda_isaac.urdf.xacro)."""
    rebuild_nodes(
        [('SubscribeGripper', 'isaacsim.ros2.bridge.ROS2SubscribeJointState'),
         ('GripperController', 'isaacsim.core.nodes.IsaacArticulationController')],
        [('OnPlaybackTick.outputs:tick', 'SubscribeGripper.inputs:execIn'),
         ('OnPlaybackTick.outputs:tick', 'GripperController.inputs:execIn'),
         ('Context.outputs:context', 'SubscribeGripper.inputs:context'),
         ('SubscribeGripper.outputs:jointNames', 'GripperController.inputs:jointNames'),
         ('SubscribeGripper.outputs:positionCommand', 'GripperController.inputs:positionCommand')],
        [('SubscribeGripper.inputs:topicName', GRIPPER_TOPIC),
         ('GripperController.inputs:robotPath', ROBOT)])


stage = omni.usd.get_context().get_stage()
# Edit with the simulation stopped. Deleting rigid bodies while it plays invalidates the physics
# views that the graph's articulation controllers use ("simulationView was invalidated").
timeline = omni.timeline.get_timeline_interface()
timeline.stop()
# Stop puts the bodies back where the last Play found them a frame later; edits before that get
# the new layout's cubes overwritten by the old ones of the same names.
for _ in range(SETTLE_FRAMES):
    await omni.kit.app.get_app().next_update_async()
count = compensate_gravity(stage)
fit_link_inertia(stage)
if 'fit_table' not in dir() or str(fit_table) != 'no':      # noqa: F821  (an --arg)
    fit_table_collider(stage)
if stage.GetPrimAtPath(f'{ROBOT}/panda_hand/{RIGHT}').HasAPI(PhysxSchema.PhysxMimicJointAPI, 'rotX'):
    drive_fingers_one_by_one(stage)
mirror_finger_targets()
layout_name = str(layout) if 'layout' in dir() else 'classic'     # noqa: F821  (an --arg)
if 'cubes_json' in dir():               # noqa: F821  (an --arg: name -> [colour, x, y, level])
    import json
    with open(str(cubes_json), encoding='utf-8') as file:      # noqa: F821
        cubes = place_cubes(stage, {n: tuple(v) for n, v in json.load(file).items()})
elif layout_name == 'drop':
    drop_seed = int(seed) if 'seed' in dir() else 0                # noqa: F821  (an --arg)
    cubes = place_cubes(stage, dropped(drop_seed))
else:
    cubes = place_cubes(stage, LAYOUTS[layout_name])
has_bin = add_bin(stage, BINS.get(layout_name))
add_camera(stage)
publish_truth([f'{ROBOT}/{link}' for link in ARM_LINKS] + [f'{CUBES}/{name}' for name in cubes]
              + [CAMERA] + ([BIN] if has_bin else []))
publish_camera()
listen_camera_size()
listen_for_gripper()
for _ in range(SETTLE_FRAMES):         # let the edits settle before Play (see arm_physics)
    await omni.kit.app.get_app().next_update_async()
timeline.play()
start = await put_arm_at_ready()
print(f'Gravity off on {count} arm links; cubes {", ".join(cubes)}; true poses on /{TRUTH_TOPIC}; '
      f'arm at ready, fingers open: {start}')
