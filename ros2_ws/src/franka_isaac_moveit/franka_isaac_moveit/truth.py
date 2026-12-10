"""
Poses of things relative to panda_link0, the frame MoveIt plans in, kept as they arrive.

Read from /isaac_truth_tf, they are where things really are in Isaac Sim (isaac/setup_scene.py),
used to judge every result. Read from /cube_poses, they are where the camera sees the cubes
(cube_finder.py), used to plan when pick_place runs with source:=camera.

Reads TFMessage transforms from those topics and keeps only the ones whose parent frame is
panda_link0; a transform in any other frame is ignored.
"""
from dataclasses import dataclass
import math
import time

import rclpy
from rclpy.node import Node
from tf2_msgs.msg import TFMessage

BASE = 'panda_link0'     # the only parent frame kept: MoveIt plans in it
TOPIC = 'isaac_truth_tf'     # Isaac's ground truth, published by isaac/setup_scene.py


@dataclass
class Pose:
    x: float
    y: float
    z: float
    yaw: float      # rad about z
    turn: tuple = None  # (x, y, z, w): the full rotation, when it came with one

    def distance_xy(self, x, y):
        return math.hypot(self.x - x, self.y - y)


class Truth:
    """Keeps the latest pose of every frame published on `topic`, and when it came."""

    def __init__(self, node: Node, topic=TOPIC, also=None):
        """Keep the poses on `topic`, and on `also` without counting those as fresh."""
        self._node = node
        self._poses = {}
        self._when = {}     # when each pose last came on `topic`: a fresh sighting
        self._heard = {}    # when each pose last came on either
        node.create_subscription(TFMessage, topic, self._on_message, 10)
        if also:
            node.create_subscription(TFMessage, also, lambda m: self._on_message(m, False), 10)

    def _on_message(self, msg, fresh=True):
        for t in msg.transforms:
            if t.header.frame_id == BASE:
                self._poses[t.child_frame_id] = to_pose(t.transform)
                self._heard[t.child_frame_id] = time.monotonic()
                if fresh:
                    self._when[t.child_frame_id] = time.monotonic()

    def wait_since(self, frames, since, timeout_s=10.0):
        """Wait until each of `frames` came again after `since` (monotonic); return the rest."""
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            self.refresh(0.1)
            missing = sorted(f for f in frames if self._when.get(f, 0.0) <= since)
            if not missing:
                return []
        return missing

    def refresh(self, seconds=0.3):
        """Take in the messages that arrived since the last call; nothing else spins the node."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self._node, timeout_sec=0.05)

    def wait_for(self, frames, timeout_s=60.0):
        """
        Wait until Isaac has published every one of `frames`; return the ones still missing.

        A new process can take about 20 s to discover Isaac's publishers over Zenoh, hence the
        60 s default.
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

    def has(self, frame):
        """Return whether a pose of `frame` has been taken in, without waiting."""
        return frame in self._poses

    def latest(self, frame) -> Pose:
        """Return the pose of `frame` taken in last, without waiting; raise KeyError if none."""
        return self._poses[frame]

    def frames(self):
        self.refresh()
        return list(self._poses)

    def forget_unheard_since(self, since):
        """Drop every pose that has not come since `since`: it is no longer published."""
        for frame in [f for f, t in self._heard.items() if t < since]:
            del self._poses[frame], self._heard[frame]
            self._when.pop(frame, None)

    def fresh_since(self, since):
        """Return the frames that came on the main topic after `since`."""
        return [f for f, t in self._when.items() if t > since]

    def poses(self):
        """Return every latest pose, by frame, after one wait for messages."""
        self.refresh()
        return dict(self._poses)


def to_pose(transform) -> Pose:
    t, q = transform.translation, transform.rotation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    return Pose(t.x, t.y, t.z, yaw, (q.x, q.y, q.z, q.w))
