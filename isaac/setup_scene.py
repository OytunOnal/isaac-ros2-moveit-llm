"""
Prepare the Isaac Sim scene for MoveIt and for measuring it.

Run through the python_server after loading the Franka MoveIt sample (ROS2 > MoveIt > Franka MoveIt),
which creates /Franka on a low table and /ActionGraph. Safe to run again; it puts the cubes back:

    python isaacsim_send.py --file isaac/setup_scene.py

It does four things:
  1. Gravity compensation. The real Franka's controller cancels the arm's own weight; Isaac's joint
     drives do not, and the shoulder and elbow sagged 1-5 mrad, leaving the hand 1-4 mm from the goal.
     Gravity stays on for everything else in the scene.
  2. Cubes on the table in front of the robot, with real physics: the gripper holds them by friction.
  3. Ground truth. The true poses of the hand, the fingers and the cubes relative to panda_link0 (the
     frame MoveIt plans in) go on /isaac_truth_tf, a topic of their own, so what ROS believes can be
     compared with what is.
  4. Finger commands from /isaac_gripper_commands, a topic of their own (see the URDF xacro).
"""
import omni.graph.core as og
import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
import usdrt

ROBOT = '/Franka'
GRAPH = '/ActionGraph'
CUBES = '/World/Cubes'
TRUTH_TOPIC = 'isaac_truth_tf'
GRIPPER_TOPIC = 'isaac_gripper_commands'
ARM_LINKS = ['panda_link7', 'panda_hand', 'panda_leftfinger', 'panda_rightfinger']
CUBE_SIZE = 0.05     # m; the Franka gripper opens to 0.08
CUBE_MASS = 0.1      # kg, a small wooden block
FRICTION = 1.0       # rubber-like fingertips on wood; combined with "max", so the cube's value wins
# name: (x, y) in panda_link0, colour. 0.4-0.6 m in front of the base, inside comfortable reach.
CUBE_LAYOUT = {
    'red_cube': ((0.45, -0.15), (0.85, 0.15, 0.12)),
    'blue_cube': ((0.55, 0.05), (0.15, 0.3, 0.85)),
    'green_cube': ((0.45, 0.25), (0.15, 0.7, 0.25)),
}
DROP_HEIGHT = 0.005  # m above the table, so a cube settles onto it instead of starting inside it


def compensate_gravity(stage):
    links = [p for p in stage.GetPrimAtPath(ROBOT).GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    for link in links:
        PhysxSchema.PhysxRigidBodyAPI.Apply(link).CreateDisableGravityAttr(True)
    return len(links)


def base_to_world(stage):
    """panda_link0 -> world. The robot stands on the table, turned 90 degrees in the sample scene."""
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


def place_cubes(stage):
    stage.RemovePrim(CUBES)
    UsdGeom.Xform.Define(stage, CUBES)
    material = cube_material(stage)
    to_world = base_to_world(stage)
    turn = Gf.Quatf(to_world.ExtractRotationQuat())     # cube sides square to the robot
    for name, ((x, y), colour) in CUBE_LAYOUT.items():
        cube = UsdGeom.Cube.Define(stage, f'{CUBES}/{name}')
        cube.GetSizeAttr().Set(CUBE_SIZE)
        cube.GetDisplayColorAttr().Set([Gf.Vec3f(*colour)])
        cube.AddTranslateOp().Set(to_world.Transform(Gf.Vec3d(x, y, CUBE_SIZE / 2 + DROP_HEIGHT)))
        cube.AddOrientOp().Set(turn)
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(CUBE_MASS)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, 'physics')
    return list(CUBE_LAYOUT)


def rebuild_nodes(nodes, connections, values):
    """(Re)create graph nodes in /ActionGraph: nodes is [(name, type)]; paths are relative to it."""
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
count = compensate_gravity(stage)
cubes = place_cubes(stage)
publish_truth([f'{ROBOT}/{link}' for link in ARM_LINKS] + [f'{CUBES}/{name}' for name in cubes])
listen_for_gripper()
omni.timeline.get_timeline_interface().play()   # adding rigid bodies stops the simulation
print(f'Gravity off on {count} arm links; cubes {", ".join(cubes)}; true poses on /{TRUTH_TOPIC}')
