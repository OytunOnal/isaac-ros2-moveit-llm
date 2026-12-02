"""
Prepare the Franka in a running Isaac Sim for MoveIt and for measuring it.

Run through the python_server after loading the Franka MoveIt sample (ROS2 > MoveIt > Franka MoveIt),
which creates /Franka and /ActionGraph. Safe to run again:

    python isaacsim_send.py --file isaac/setup_robot.py

It does two things:
  1. Gravity compensation. The real Franka's controller cancels the arm's own weight; Isaac's joint
     drives do not, and the shoulder and elbow sagged 1-5 mrad, leaving the hand 1-4 mm from the goal.
     Gravity stays on for everything else in the scene.
  2. Ground truth. The true poses of the hand and fingers relative to panda_link0 (the frame MoveIt
     plans in) go on /isaac_truth_tf, a topic of their own, so ROS's forward kinematics and Isaac's
     truth can be compared side by side.
"""
import omni.graph.core as og
import omni.usd
from pxr import PhysxSchema, UsdPhysics
import usdrt

ROBOT = '/Franka'
GRAPH = '/ActionGraph'
TRUTH_TOPIC = 'isaac_truth_tf'
TRUTH_LINKS = ['panda_link7', 'panda_hand', 'panda_leftfinger', 'panda_rightfinger']


def compensate_gravity(stage):
    links = [p for p in stage.GetPrimAtPath(ROBOT).GetChildren() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    for link in links:
        PhysxSchema.PhysxRigidBodyAPI.Apply(link).CreateDisableGravityAttr(True)
    return len(links)


def publish_truth():
    node = f'{GRAPH}/PublishTruthTF'
    if og.get_node_by_path(node) is not None:
        og.Controller.edit(GRAPH, {og.Controller.Keys.DELETE_NODES: ['PublishTruthTF']})
    og.Controller.edit(GRAPH, {
        og.Controller.Keys.CREATE_NODES: [
            ('PublishTruthTF', 'isaacsim.ros2.bridge.ROS2PublishTransformTree'),
        ],
        og.Controller.Keys.CONNECT: [
            (f'{GRAPH}/OnPlaybackTick.outputs:tick', f'{node}.inputs:execIn'),
            (f'{GRAPH}/Context.outputs:context', f'{node}.inputs:context'),
            (f'{GRAPH}/ReadSimTime.outputs:simulationTime', f'{node}.inputs:timeStamp'),
        ],
        og.Controller.Keys.SET_VALUES: [
            (f'{node}.inputs:topicName', TRUTH_TOPIC),
            (f'{node}.inputs:parentPrim', [usdrt.Sdf.Path(f'{ROBOT}/panda_link0')]),
            (f'{node}.inputs:targetPrims',
             [usdrt.Sdf.Path(f'{ROBOT}/{link}') for link in TRUTH_LINKS]),
        ],
    })


count = compensate_gravity(omni.usd.get_context().get_stage())
publish_truth()
print(f'Gravity off on {count} arm links; true poses of {", ".join(TRUTH_LINKS)} on /{TRUTH_TOPIC}')
