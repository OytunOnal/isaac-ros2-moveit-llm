"""
Check that ROS and Isaac Sim agree on where the arm is.

Drives the arm through fixed joint positions with the arm's trajectory controller (the same path MoveIt
executes through), waits for it to settle, then compares at each position:
  1. tracking: the commanded joint angles against the angles Isaac reports on /joint_states;
  2. model: the hand pose ROS computes from those angles with its URDF (/tf) against the hand pose
     Isaac measures in its own scene (/isaac_truth_tf, see isaac/add_ground_truth.py).

Needs Isaac Sim playing the Franka MoveIt sample with the truth publisher, and the MoveIt demo running
with ros2_control_hardware_type:=isaac. Run in WSL with RMW_IMPLEMENTATION=rmw_zenoh_cpp:

    python3 tools/check_kinematics.py --out results
"""
import argparse
from dataclasses import asdict, dataclass
import datetime
import json
import math
import pathlib
import time

from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

ARM_JOINTS = [f'panda_joint{i}' for i in range(1, 8)]
BASE, HAND = 'panda_link0', 'panda_hand'
# Spread over the workspace, inside the Panda's joint limits, hand well above the floor.
POSES = [
    [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
    [0.5, -0.3, 0.0, -2.0, 0.0, 1.8, 0.8],
    [-0.6, 0.2, 0.3, -1.8, 0.2, 2.0, 0.0],
    [1.2, -0.5, -0.4, -2.4, 0.5, 1.9, 1.2],
    [-1.0, 0.4, 0.0, -1.5, -0.3, 1.9, -0.5],
    [0.0, 0.3, 0.0, -1.6, 0.0, 1.9, 0.785],
    [0.8, -0.1, 0.6, -2.6, -0.6, 2.4, 0.3],
    [-0.3, -1.0, -0.5, -2.8, 0.4, 2.8, 1.5],
]
MOVE_S = 4.0       # trajectory duration: slow enough that the arm does not overshoot
SETTLE_S = 2.0     # wait after the trajectory ends before measuring


@dataclass
class Sample:
    pose: int
    joint_err_max_mrad: float
    hand_pos_err_mm: float
    hand_rot_err_deg: float
    hand_ros: list
    hand_isaac: list


class Checker(Node):

    def __init__(self):
        super().__init__('check_kinematics')
        self.joints = {}
        self.truth = {}
        self.create_subscription(JointState, 'joint_states', self.on_joints, 10)
        self.create_subscription(TFMessage, 'isaac_truth_tf', self.on_truth, 10)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.arm = ActionClient(self, FollowJointTrajectory,
                                '/panda_arm_controller/follow_joint_trajectory')

    def on_joints(self, msg):
        self.joints.update(zip(msg.name, msg.position))

    def on_truth(self, msg):
        for t in msg.transforms:
            if t.header.frame_id == BASE:
                self.truth[t.child_frame_id] = t.transform

    def wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def move_to(self, positions):
        """Send one trajectory point and block until the controller reports the result."""
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS
        point = JointTrajectoryPoint(positions=positions)
        point.time_from_start = Duration(sec=int(MOVE_S), nanosec=int(MOVE_S % 1 * 1e9))
        goal.trajectory.points = [point]
        sent = self.arm.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, sent)
        if not sent.result().accepted:
            raise RuntimeError(f'controller rejected the goal {positions}')
        done = sent.result().get_result_async()
        rclpy.spin_until_future_complete(self, done)
        if done.result().result.error_code != 0:
            raise RuntimeError(f'trajectory failed: {done.result().result.error_string}')

    def measure(self, index, target):
        ros = self.tf.lookup_transform(BASE, HAND, Time()).transform
        isaac = self.truth[HAND]
        joint_err = max(abs(self.joints[j] - t) for j, t in zip(ARM_JOINTS, target))
        return Sample(
            pose=index,
            joint_err_max_mrad=round(joint_err * 1000, 2),
            hand_pos_err_mm=round(distance(ros.translation, isaac.translation) * 1000, 2),
            hand_rot_err_deg=round(angle_between(ros.rotation, isaac.rotation), 3),
            hand_ros=xyz(ros.translation),
            hand_isaac=xyz(isaac.translation),
        )


def xyz(v):
    return [round(v.x, 4), round(v.y, 4), round(v.z, 4)]


def distance(a, b):
    return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))


def angle_between(q1, q2):
    """Smallest rotation between two unit quaternions, in degrees."""
    dot = abs(q1.x * q2.x + q1.y * q2.y + q1.z * q2.z + q1.w * q2.w)
    return math.degrees(2 * math.acos(min(1.0, dot)))


def report(samples, out_dir):
    stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'kinematics-{stamp}'
    path.with_suffix('.jsonl').write_text(''.join(json.dumps(asdict(s)) + '\n' for s in samples))
    lines = ['| pose | joint err max (mrad) | hand position err (mm) | hand rotation err (deg) |',
             '|---|---|---|---|']
    lines += [f'| {s.pose} | {s.joint_err_max_mrad} | {s.hand_pos_err_mm} | {s.hand_rot_err_deg} |'
              for s in samples]
    path.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'Wrote {path}.jsonl and .md')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument('--out', default='results', help='folder for the result files')
    args = parser.parse_args()
    rclpy.init()
    node = Checker()
    if not node.arm.wait_for_server(timeout_sec=20.0):
        raise SystemExit('panda_arm_controller is not running: start the MoveIt demo first')
    node.wait(2.0)
    if HAND not in node.truth:
        raise SystemExit('no /isaac_truth_tf: run isaac/add_ground_truth.py in Isaac Sim and press Play')
    samples = []
    for index, target in enumerate(POSES):
        node.move_to(target)
        node.wait(SETTLE_S)
        samples.append(node.measure(index, target))
    report(samples, pathlib.Path(args.out))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
