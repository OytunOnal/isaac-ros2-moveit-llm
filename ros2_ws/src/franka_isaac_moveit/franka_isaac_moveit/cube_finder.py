"""
Find the cubes in the overhead camera's colour and depth images, and publish where they are.

For each colour, the pixels of that hue are the cube's sides and top; the ones nearest the camera
are its top face. The face's centre and median depth give a 3D point through the camera's
intrinsics (/camera/camera_info) and its pose (overhead_camera on /isaac_truth_tf, as a calibrated
camera's would be known); the cube's centre is half a cube below. Its yaw is the face's rotation.

Poses go on /cube_poses, relative to panda_link0, in the same form as Isaac's ground truth, so
pick_place can take cube positions from either. A cube that is hidden (under the hand, or inside a
tower) is not published, and readers keep its last pose.

    ros2 run franka_isaac_moveit cube_finder
"""
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

CUBE_SIZE = 0.05            # m, as in isaac/setup_scene.py
TOP_FACE_DEPTH = 0.004      # m: pixels this close to the nearest one belong to the top face
MIN_TOP_PIXELS = 200        # a whole top face is about 900 pixels; fewer means partly hidden
MIN_COLOUR_PIXELS = 100     # of a cube's hue, sides included
# Frames looked at per second (wall clock). Every frame, some 20 a second, took two to three CPU
# cores and slowed Isaac; pick_place only needs fresh poses when it looks, once a task.
RATE_HZ = 2.0
NEAR_PIXELS = 61            # side of the square round the coloured patch to look in: two cubes
SATURATION, VALUE = 100, 60  # the table and the robot are grey: low saturation
HUES = {                    # OpenCV hue, 0-179
    'red_cube': [(0, 10), (170, 179)],
    'green_cube': [(40, 85)],
    'blue_cube': [(95, 130)],
}


@dataclass
class Seen:
    x: float
    y: float
    z: float
    yaw: float              # rad, folded within 45 degrees: a cube looks the same every 90
    pixels: int             # top-face pixels found


def find_cubes(rgb, depth, intrinsics, camera_rotation, camera_position):
    """
    Return {cube name: Seen} for every cube whose top face shows.

    `rgb` is HxWx3 uint8, `depth` HxW float metres along the view axis, `intrinsics` the 3x3 K;
    the camera's rotation and position are its optical frame (z forward, y down) in panda_link0.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    coloured = (hsv[..., 1] >= SATURATION) & (hsv[..., 2] >= VALUE) & np.isfinite(depth)
    found = {}
    for name, ranges in HUES.items():
        hue = np.zeros(depth.shape, bool)
        for low, high in ranges:
            hue |= (hsv[..., 0] >= low) & (hsv[..., 0] <= high)
        # The cube is the largest patch of its hue: the robot carries small blue and green lights,
        # nearer the camera than any cube, which took the top face's place before.
        mask = largest_region(coloured & hue)
        if mask.sum() < MIN_COLOUR_PIXELS:
            continue
        # The top face is what lies level with the patch's nearest pixel, whatever its colour:
        # under the lamp a top face shows almost white (glare), and only the sides keep the hue.
        near = cv2.dilate(mask.astype(np.uint8), np.ones((NEAR_PIXELS,) * 2, np.uint8)) > 0
        top = largest_region(near & (np.abs(depth - depth[mask].min()) <= TOP_FACE_DEPTH))
        if top.sum() < MIN_TOP_PIXELS:
            continue
        found[name] = locate(top, depth, intrinsics, camera_rotation, camera_position)
    return found


def largest_region(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count <= 1:
        return np.zeros_like(mask)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == biggest


def locate(top, depth, intrinsics, rotation, position):
    """Turn a top face's pixels into the cube's centre and yaw in panda_link0."""
    vs, us = np.nonzero(top)
    us, vs = us + 0.5, vs + 0.5         # pixel centres: by index alone, cubes came out 0.9 mm off
    z = float(np.median(depth[top]))
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    in_camera = np.array([(us.mean() - cx) * z / fx, (vs.mean() - cy) * z / fy, z])
    centre = rotation @ in_camera + position - np.array([0.0, 0.0, CUBE_SIZE / 2])
    corners = cv2.boxPoints(cv2.minAreaRect(np.column_stack([us, vs]).astype(np.float32)))
    edge = rotation @ np.array([*(corners[1] - corners[0]), 0.0])   # one side, in panda_link0
    yaw = math.atan2(edge[1], edge[0])
    quarter = math.pi / 2
    return Seen(*centre, yaw - quarter * round(yaw / quarter), int(top.sum()))


def main():
    import rclpy
    from cv_bridge import CvBridge
    from geometry_msgs.msg import TransformStamped
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_msgs.msg import TFMessage

    rclpy.init()
    node = Node('cube_finder')
    bridge = CvBridge()
    state = {}
    publisher = node.create_publisher(TFMessage, 'cube_poses', 10)

    def on_truth(msg):              # only the camera's pose: its calibration
        for t in msg.transforms:
            if t.child_frame_id == 'overhead_camera' and 'camera' not in state:
                q, p = t.transform.rotation, t.transform.translation
                state['camera'] = (rotation_matrix(q.x, q.y, q.z, q.w), np.array([p.x, p.y, p.z]))

    def on_rgb(msg):
        depth = state.get('depth')
        if 'camera' not in state or 'k' not in state or depth is None:
            return
        if depth.header.stamp != msg.header.stamp:      # colour and depth of the same frame only
            return
        now = time.monotonic()
        if now - state.get('last', 0.0) < 1.0 / RATE_HZ:
            return
        state['last'] = now
        cubes = find_cubes(bridge.imgmsg_to_cv2(msg, 'rgb8'),
                           bridge.imgmsg_to_cv2(depth, '32FC1'), state['k'], *state['camera'])
        transforms = []
        for name, cube in cubes.items():
            t = TransformStamped()
            t.header.stamp, t.header.frame_id = msg.header.stamp, 'panda_link0'
            t.child_frame_id = name
            place, turn = t.transform.translation, t.transform.rotation
            place.x, place.y, place.z = cube.x, cube.y, cube.z
            turn.z, turn.w = math.sin(cube.yaw / 2), math.cos(cube.yaw / 2)
            transforms.append(t)
        publisher.publish(TFMessage(transforms=transforms))

    node.create_subscription(TFMessage, 'isaac_truth_tf', on_truth, 10)
    node.create_subscription(CameraInfo, 'camera/camera_info',
                             lambda m: state.__setitem__('k', np.array(m.k).reshape(3, 3)), 1)
    node.create_subscription(Image, 'camera/depth', lambda m: state.__setitem__('depth', m), 2)
    node.create_subscription(Image, 'camera/rgb', on_rgb, 2)
    rclpy.spin(node)


def rotation_matrix(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


if __name__ == '__main__':
    main()
