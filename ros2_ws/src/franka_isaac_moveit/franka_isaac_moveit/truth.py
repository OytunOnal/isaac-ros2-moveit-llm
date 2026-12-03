"""
Where things really are in Isaac Sim, read from /isaac_truth_tf (see isaac/setup_scene.py).

Poses are relative to panda_link0, the frame MoveIt plans in. They are used to tell the arm where a
cube is, until the camera does that, and to judge every result.
"""
from dataclasses import dataclass
import math
import time

import rclpy
from rclpy.node import Node
from tf2_msgs.msg import TFMessage

BASE = 'panda_link0'
TOPIC = 'isaac_truth_tf'


@dataclass
class Pose:
    x: float
    y: float
    z: float
    yaw: float      # rad about z

    def distance_xy(self, x, y):
        return math.hypot(self.x - x, self.y - y)


class Truth:
    """Keeps the latest true pose of every frame Isaac publishes."""

    def __init__(self, node: Node):
        self._node = node
        self._poses = {}
        node.create_subscription(TFMessage, TOPIC, self._on_message, 10)

    def _on_message(self, msg):
        for t in msg.transforms:
            if t.header.frame_id == BASE:
                self._poses[t.child_frame_id] = to_pose(t.transform)

    def refresh(self, seconds=0.3):
        """Take in the messages that arrived since the last call; nothing else spins the node."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self._node, timeout_sec=0.05)

    def wait_for(self, frames, timeout_s=60.0):
        """
        Wait until Isaac has published every one of `frames`; return the ones still missing.

        A new process can take about 20 s to discover Isaac's publishers over Zenoh, so 15 s at
        times ran out with Isaac publishing.
        """
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            self.refresh()
            missing = sorted(set(frames) - set(self._poses))
            if not missing:
                return []
        return missing

    def pose(self, frame) -> Pose:
        """Return the latest true pose of `frame`; raise KeyError if Isaac has not published it."""
        self.refresh()
        return self._poses[frame]

    def frames(self):
        self.refresh()
        return list(self._poses)


def to_pose(transform) -> Pose:
    t, q = transform.translation, transform.rotation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return Pose(t.x, t.y, t.z, yaw)
