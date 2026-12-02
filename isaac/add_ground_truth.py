"""
Publish the arm's true link poses from Isaac Sim on /isaac_truth_tf.

Run inside a running Isaac Sim through the python_server, after loading the Franka MoveIt sample
(ROS2 > MoveIt > Franka MoveIt), which creates /Franka and /ActionGraph:

    python isaacsim_send.py --file isaac/add_ground_truth.py

The poses are relative to panda_link0, the frame MoveIt plans in. They go on their own topic, not /tf,
so ROS's forward kinematics and Isaac's truth can be compared side by side.
"""
import omni.graph.core as og
import usdrt

ROBOT = '/Franka'
GRAPH = '/ActionGraph'
TOPIC = 'isaac_truth_tf'
LINKS = ['panda_link7', 'panda_hand', 'panda_leftfinger', 'panda_rightfinger']

node = f'{GRAPH}/PublishTruthTF'
if og.get_node_by_path(node) is not None:     # rerun: rebuild it from scratch
    og.Controller.edit(GRAPH, {og.Controller.Keys.DELETE_NODES: ['PublishTruthTF']})
og.Controller.edit(
    GRAPH,
    {
        og.Controller.Keys.CREATE_NODES: [
            ('PublishTruthTF', 'isaacsim.ros2.bridge.ROS2PublishTransformTree'),
        ],
        og.Controller.Keys.CONNECT: [
            (f'{GRAPH}/OnPlaybackTick.outputs:tick', f'{node}.inputs:execIn'),
            (f'{GRAPH}/Context.outputs:context', f'{node}.inputs:context'),
            (f'{GRAPH}/ReadSimTime.outputs:simulationTime', f'{node}.inputs:timeStamp'),
        ],
        og.Controller.Keys.SET_VALUES: [
            (f'{node}.inputs:topicName', TOPIC),
            (f'{node}.inputs:parentPrim', [usdrt.Sdf.Path(f'{ROBOT}/panda_link0')]),
            (f'{node}.inputs:targetPrims', [usdrt.Sdf.Path(f'{ROBOT}/{link}') for link in LINKS]),
        ],
    },
)
print(f'{node} publishes {", ".join(LINKS)} relative to panda_link0 on /{TOPIC}')
