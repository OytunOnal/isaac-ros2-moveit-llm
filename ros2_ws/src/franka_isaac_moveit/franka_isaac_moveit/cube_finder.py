"""
Find the cubes in the overhead camera's colour and depth images, and publish where they are.

For each colour, the pixels of that hue are the cube's sides and top; the ones nearest the camera
are its top face. The face's centre and median depth give a 3D point through the camera's
intrinsics (/camera/camera_info) and its pose (overhead_camera on /isaac_truth_tf, as a calibrated
camera's would be known); the cube's centre is half a cube below. Its yaw is the face's rotation.

On a message on /look_request, the first frame rendered after it is looked at: the cubes found
get names from cube_tracker.Tracker (red_1, red_2... kept as cubes move) and go on /cube_poses,
relative to panda_link0, in the same form as Isaac's ground truth, so pick_place can take cube
positions from either. Only then: pick_place asks once the arm is out of the camera's view, as a
frame with the arm in it hid cubes and mixed up their names. A cube out of sight is not published,
and readers keep its last pose; cubes known to be under a cube seen come out as unknown_1... The
robot reports each cube it put down on /cube_moved, so the tracker looks for it there.

    ros2 run franka_isaac_moveit cube_finder
"""
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

CUBE_SIZE = 0.05            # m, as in isaac/setup_scene.py
TABLE_TOP = -0.0014         # m in panda_link0, as in arm.py
TOP_FACE_DEPTH = 0.004      # m: pixels this close to a patch's nearest one are on its level
LEVEL_TOLERANCE = 0.006     # m: a top face must lie this close to a whole number of cubes up
MIN_TOP_PIXELS = 200        # a whole top face is about 900 pixels; fewer means partly hidden
MIN_COLOUR_PIXELS = 100     # of a cube's hue, sides included
FACE_AREA = (0.6, 1.4)      # a face found must be this share of a whole face's pixels
WORKSPACE = ((0.2, 0.8), (-0.4, 0.4))   # m, x and y in panda_link0: the table in front of the arm
# s after a look request: frames received sooner may have been rendered before the arm had left.
FRESH_AFTER_S = 0.5
NEAR_PIXELS = 61            # side of the square round a coloured patch to look in: two cubes
SATURATION, VALUE = 100, 60  # the table and the robot are grey: low saturation
HUES = {                    # OpenCV hue, 0-179
    'red': [(0, 10), (170, 179)],
    'green': [(40, 85)],
    'blue': [(95, 130)],
}


@dataclass
class Seen:
    colour: str
    x: float
    y: float
    z: float                # the cube's centre
    yaw: float              # rad, folded within 45 degrees: a cube looks the same every 90
    pixels: int             # top-face pixels found
    level: int              # 0 on the table, n on n cubes: there are n cubes hidden below


def find_cubes(rgb, depth, intrinsics, camera_rotation, camera_position):
    """
    Return every cube whose top face shows, as Seen; cubes of one colour are not told apart.

    `rgb` is HxWx3 uint8, `depth` HxW float metres along the view axis, `intrinsics` the 3x3 K;
    the camera's rotation and position are its optical frame (z forward, y down) in panda_link0.

    Each patch of a cube colour gives a level, its nearest pixel's depth; the top faces are what
    lies on that level round the patch, whatever its colour (glare washes a top face white), but
    not another cube colour. Cubes of one colour side by side make one face of k cubes' area,
    split in k by k-means.
    """
    camera = (intrinsics, camera_rotation, camera_position)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    coloured = (hsv[..., 1] >= SATURATION) & (hsv[..., 2] >= VALUE) & np.isfinite(depth)
    masks = {colour: coloured & hue_mask(hsv, ranges) for colour, ranges in HUES.items()}
    found = []
    for colour, mask in masks.items():
        others = np.logical_or.reduce([m for c, m in masks.items() if c != colour])
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        for patch_label in range(1, count):
            if stats[patch_label, cv2.CC_STAT_AREA] < MIN_COLOUR_PIXELS:
                continue
            patch = labels == patch_label
            level_depth = float(depth[patch].min())
            near = cv2.dilate(patch.astype(np.uint8), np.ones((NEAR_PIXELS,) * 2, np.uint8)) > 0
            level = near & (np.abs(depth - level_depth) <= TOP_FACE_DEPTH) & ~others
            for face in regions(level, MIN_TOP_PIXELS):
                found += [cube for cube in faces_to_cubes(face, level_depth, colour, depth, camera)
                          if cube is not None]
    return merge_repeats(found)


def hue_mask(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], bool)
    for low, high in ranges:
        mask |= (hsv[..., 0] >= low) & (hsv[..., 0] <= high)
    return mask


def regions(mask, min_pixels):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return [labels == i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_pixels]


def faces_to_cubes(face, face_depth, colour, depth, camera):
    """Split a level region into as many cube faces as its area holds, and locate each."""
    whole_face = (CUBE_SIZE * camera[0][0, 0] / face_depth) ** 2     # pixels of one top face
    count = max(1, round(face.sum() / whole_face))
    if count == 1:
        parts = [face]
    else:
        vs, us = np.nonzero(face)
        points = np.column_stack([us, vs]).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
        _, labels, _ = cv2.kmeans(points, count, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
        parts = []
        for k in range(count):
            part = np.zeros_like(face)
            part[vs[labels.ravel() == k], us[labels.ravel() == k]] = True
            parts.append(part)
    cubes = []
    for part in parts:
        if not FACE_AREA[0] <= part.sum() / whole_face <= FACE_AREA[1]:
            cubes.append(None)
            continue
        cubes.append(locate(part, colour, depth, *camera))
    return cubes


def locate(top, colour, depth, intrinsics, rotation, position):
    """
    Turn a top face's pixels into the cube's centre, yaw and level in panda_link0.

    Return None if the face is not where a cube's top can be: off the table in front of the arm,
    or not a whole number of cubes up (a light on the robot, say).
    """
    vs, us = np.nonzero(top)
    us, vs = us + 0.5, vs + 0.5         # pixel centres: by index alone, cubes came out 0.9 mm off
    z = float(np.median(depth[top]))
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    in_camera = np.array([(us.mean() - cx) * z / fx, (vs.mean() - cy) * z / fy, z])
    top_centre = rotation @ in_camera + position
    cubes_up = (top_centre[2] - TABLE_TOP) / CUBE_SIZE
    (x_low, x_high), (y_low, y_high) = WORKSPACE
    if (abs(cubes_up - round(cubes_up)) * CUBE_SIZE > LEVEL_TOLERANCE or round(cubes_up) < 1
            or not (x_low <= top_centre[0] <= x_high and y_low <= top_centre[1] <= y_high)):
        return None
    corners = cv2.boxPoints(cv2.minAreaRect(np.column_stack([us, vs]).astype(np.float32)))
    edge = rotation @ np.array([*(corners[1] - corners[0]), 0.0])   # one side, in panda_link0
    yaw = math.atan2(edge[1], edge[0])
    quarter = math.pi / 2
    x, y, top_z = top_centre
    return Seen(colour, x, y, top_z - CUBE_SIZE / 2, yaw - quarter * round(yaw / quarter),
                int(top.sum()), round(cubes_up) - 1)


def merge_repeats(cubes):
    """One cube found from two patches (its sides apart, say) counts once: keep the fuller face."""
    kept = []
    for cube in sorted(cubes, key=lambda c: -c.pixels):
        if all(c.colour != cube.colour or math.hypot(c.x - cube.x, c.y - cube.y) > CUBE_SIZE / 2
               or abs(c.z - cube.z) > CUBE_SIZE / 2 for c in kept):
            kept.append(cube)
    return kept


def main():
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_msgs.msg import TFMessage

    from franka_isaac_moveit.cube_tracker import Tracker
    from std_msgs.msg import Empty

    rclpy.init()
    node = Node('cube_finder')
    bridge = CvBridge()
    tracker = Tracker()
    state = {}
    publisher = node.create_publisher(TFMessage, 'cube_poses', 10)
    remembered = node.create_publisher(TFMessage, 'cube_poses_remembered', 10)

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
        asked = state.get('asked')
        if asked is None or time.monotonic() < asked + FRESH_AFTER_S:
            return                                      # only frames asked for: see the docstring
        state['asked'] = None
        cubes = tracker.update(find_cubes(
            bridge.imgmsg_to_cv2(msg, 'rgb8'), bridge.imgmsg_to_cv2(depth, '32FC1'),
            state['k'], *state['camera']))
        shown = {cube.name for cube in cubes}
        out_of_sight = [c for c in tracker.cubes.values() if c.name not in shown]
        publisher.publish(TFMessage(transforms=[as_transform(c, msg.header.stamp) for c in cubes]))
        # Known but not seen now (covered, or half covered by a cube across two): for planning
        # around them, not as a fresh sighting.
        remembered.publish(TFMessage(
            transforms=[as_transform(c, msg.header.stamp) for c in out_of_sight]))

    def on_moved(msg):
        for t in msg.transforms:
            p, q = t.transform.translation, t.transform.rotation
            tracker.moved(t.child_frame_id, p.x, p.y, p.z,
                          math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    node.create_subscription(Empty, 'look_request',
                             lambda m: state.__setitem__('asked', time.monotonic()), 10)
    node.create_subscription(TFMessage, 'cube_moved', on_moved, 10)
    node.create_subscription(TFMessage, 'isaac_truth_tf', on_truth, 10)
    node.create_subscription(CameraInfo, 'camera/camera_info',
                             lambda m: state.__setitem__('k', np.array(m.k).reshape(3, 3)), 1)
    node.create_subscription(Image, 'camera/depth', lambda m: state.__setitem__('depth', m), 2)
    node.create_subscription(Image, 'camera/rgb', on_rgb, 2)
    rclpy.spin(node)


def as_transform(cube, stamp):
    from geometry_msgs.msg import TransformStamped
    t = TransformStamped()
    t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, 'panda_link0', cube.name
    place, turn = t.transform.translation, t.transform.rotation
    place.x, place.y, place.z = cube.x, cube.y, cube.z
    turn.z, turn.w = math.sin(cube.yaw / 2), math.cos(cube.yaw / 2)
    return t


def rotation_matrix(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


if __name__ == '__main__':
    main()
