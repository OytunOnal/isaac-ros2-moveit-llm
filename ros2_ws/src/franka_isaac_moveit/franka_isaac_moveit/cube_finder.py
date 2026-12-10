"""
Find the cubes in the overhead camera's colour and depth images, and publish where they are.

Every pixel becomes a 3D point through the camera's intrinsics (/camera/camera_info) and its pose
(overhead_camera on /isaac_truth_tf, as a calibrated camera's would be known); pose6d groups the
points into cube faces and the faces into cubes, tilted ones included. A cube lying flat goes out
turned about z only, a tilted one with its full rotation.

On a message on /look_request, the first frame rendered after it is looked at: the cubes found
get names from cube_tracker.Tracker (red_1, red_2... kept as cubes move) and go on /cube_poses,
relative to panda_link0, in the same form as Isaac's ground truth, so pick_place can take cube
positions from either. pick_place asks only once the arm is out of the camera's view: the arm
hides cubes, and a frame with it in would give them wrong names. A cube out of sight is not
published, and readers keep its last pose; cubes known to be under a cube seen come out as
unknown_1... The robot reports each cube it put down on /cube_moved, so the tracker looks for it
there. A message on /reset_tracker makes it forget every cube, for a scene set up anew.

It reads /camera/rgb, /camera/depth, /camera/camera_info, the overhead_camera pose on
/isaac_truth_tf (the first one only), /look_request, /cube_moved and /reset_tracker. It ignores
a frame with no look asked for, one received within FRESH_AFTER_S of the request, one not at
LOOK_SIZE, an image whose pair of the same stamp never comes, and every frame until the camera's
pose and intrinsics are known. A camera_info of another size than the images is scaled to them.

    ros2 run franka_isaac_moveit cube_finder
"""
from dataclasses import dataclass
import math
import time

from franka_isaac_moveit.pose6d import find_cubes_3d, quaternion
import numpy as np

CUBE_SIZE = 0.05            # m, as in isaac/setup_scene.py
TABLE_TOP = -0.0014         # m in panda_link0, as in arm.py
FLAT_DEG = 3                # deg: a cube tilted less than this lies flat, turned only about z
# s after a look request: frames received sooner may have been rendered before the arm had left.
FRESH_AFTER_S = 0.5
FRAMES_KEPT = 4             # recent images of each kind kept to pair colour with depth
# The camera's size for a look, and between looks (isaac/setup_scene.py listen_camera_size):
# rendering every frame at 1280 x 960 runs the simulation at 0.27 of real time, 0.46 at 640 x 480.
LOOK_SIZE, IDLE_SIZE = (1280, 960), (64, 48)


@dataclass
class Seen:
    colour: str
    x: float
    y: float
    z: float                # the cube's centre
    yaw: float              # rad, folded within 45 degrees: a cube looks the same every 90
    pixels: int             # of its faces found
    level: int              # lying flat n cubes up: n cubes below it (hidden or not); tilted: 0
    turn: tuple = None      # (x, y, z, w) of a tilted cube; None: flat, turned by yaw alone


def find_cubes(rgb, depth, intrinsics, camera_rotation, camera_position):
    """
    Return every cube with a face showing, as Seen; cubes of one colour are not told apart.

    `rgb` is HxWx3 uint8, `depth` HxW float metres along the view axis, `intrinsics` the 3x3 K;
    the camera's rotation and position are its optical frame (z forward, y down) in panda_link0.
    The faces are found and grouped into cubes by pose6d.find_cubes_3d, tilted cubes included.
    """
    found = find_cubes_3d(rgb, depth, intrinsics, camera_rotation, camera_position)
    return [as_seen(cube) for cube in once_each(found)]


def scaled_intrinsics(k, info_size, image_size):
    """
    Return the intrinsics `k`, given for images of `info_size` (w, h), for images of `image_size`.

    The same lens at another resolution: focal lengths and centre scale with the pixels. Isaac's
    camera_info keeps the first resolution of a running session after the images change size;
    unscaled, every point falls wrong and no cube is found.
    """
    sx, sy = image_size[0] / info_size[0], image_size[1] / info_size[1]
    return np.diag([sx, sy, 1.0]) @ np.asarray(k, float)


def once_each(found):
    """
    Keep one of any two cubes of a colour found closer than half a cube: they are one cube.

    Two cubes cannot be that close. A copy would be remembered beside its cube and leave the
    fingers no way to grip it. The one found from more pixels is kept.
    """
    kept = []
    for cube in sorted(found, key=lambda c: -c.pixels):
        twin = next((k for k in kept if k.colour == cube.colour
                     and np.linalg.norm(k.centre - cube.centre) < CUBE_SIZE / 2), None)
        if twin is None:
            kept.append(cube)
        else:
            print(f'cube_finder: one {cube.colour} cube found twice, '
                  f'{np.linalg.norm(twin.centre - cube.centre) * 1000:.1f} mm apart', flush=True)
    return kept


def as_seen(cube):
    """Return a pose6d cube as Seen: flat by yaw and level, tilted by its full rotation."""
    rotation = cube.rotation
    up = int(np.argmax(np.abs(rotation[2, :])))
    across = rotation[:, (up + 1) % 3]                  # an axis lying (nearly) level
    yaw = math.atan2(across[1], across[0])
    quarter = math.pi / 2
    yaw -= quarter * round(yaw / quarter)
    x, y, z = (float(v) for v in cube.centre)
    if cube.tilt_deg < FLAT_DEG:
        return Seen(cube.colour, x, y, z, yaw, cube.pixels,
                    max(0, round((z - TABLE_TOP - CUBE_SIZE / 2) / CUBE_SIZE)))
    return Seen(cube.colour, x, y, z, yaw, cube.pixels, 0, quaternion(rotation))


def main():
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_msgs.msg import TFMessage

    from franka_isaac_moveit.cube_tracker import Tracker
    from std_msgs.msg import Empty, String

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

    frames = {'rgb': {}, 'depth': {}}   # recent images by stamp, to pair a frame's two

    def on_image(kind, msg):
        """
        Pair a frame's colour and depth images by their stamp, whichever comes first.

        Isaac sends the two in either order, so neither kind can wait on the latest of the other.
        """
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        frames[kind][stamp] = msg
        for images in frames.values():
            for old in sorted(images)[:-FRAMES_KEPT]:
                del images[old]
        if stamp in frames['rgb'] and stamp in frames['depth']:
            look(frames['rgb'].pop(stamp), frames['depth'].pop(stamp))

    def look(msg, depth):
        if 'camera' not in state or 'k' not in state:
            return
        asked = state.get('asked')
        if asked is None or time.monotonic() < asked + FRESH_AFTER_S:
            return                                      # only frames asked for: see the docstring
        if (msg.width, msg.height) != LOOK_SIZE:
            return                                      # the full size is on its way
        state['asked'] = None
        rgb = bridge.imgmsg_to_cv2(msg, 'rgb8')
        k, info_size = state['k']
        image_size = (rgb.shape[1], rgb.shape[0])
        if image_size != info_size and not state.get('told'):
            print(f'cube_finder: images are {image_size[0]}x{image_size[1]}, camera_info says '
                  f'{info_size[0]}x{info_size[1]}: intrinsics scaled to the images', flush=True)
            state['told'] = True
        cubes = tracker.update(find_cubes(
            rgb, bridge.imgmsg_to_cv2(depth, '32FC1'), scaled_intrinsics(k, info_size, image_size),
            *state['camera']))
        shown = {cube.name for cube in cubes}
        out_of_sight = [c for c in tracker.cubes.values() if c.name not in shown]
        publisher.publish(TFMessage(transforms=[as_transform(c, msg.header.stamp) for c in cubes]))
        # Known but not seen now (covered, or half covered by a cube across two): for planning
        # around them, not as a fresh sighting.
        remembered.publish(TFMessage(
            transforms=[as_transform(c, msg.header.stamp) for c in out_of_sight]))
        set_size(IDLE_SIZE)                             # until the next look

    def on_moved(msg):
        for t in msg.transforms:
            p, q = t.transform.translation, t.transform.rotation
            tracker.moved(t.child_frame_id, p.x, p.y, p.z,
                          math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    size_pub = node.create_publisher(String, 'camera/size', 10)

    def set_size(size):
        size_pub.publish(String(data=f'{size[0]}x{size[1]}'))

    def on_look_request(_):
        state['asked'] = time.monotonic()
        set_size(LOOK_SIZE)

    node.create_subscription(Empty, 'look_request', on_look_request, 10)
    # Said again every few seconds between looks: Isaac may start listening after this node.
    node.create_timer(3.0, lambda: state.get('asked') is None and set_size(IDLE_SIZE))
    # A new scene (setup_scene.py run again) without restarting MoveIt: forget the cubes.
    node.create_subscription(Empty, 'reset_tracker', lambda m: tracker.reset(), 10)
    node.create_subscription(TFMessage, 'cube_moved', on_moved, 10)
    node.create_subscription(TFMessage, 'isaac_truth_tf', on_truth, 10)
    node.create_subscription(
        CameraInfo, 'camera/camera_info',
        lambda m: state.__setitem__('k', (np.array(m.k).reshape(3, 3), (m.width, m.height))), 1)
    node.create_subscription(Image, 'camera/depth', lambda m: on_image('depth', m), 2)
    node.create_subscription(Image, 'camera/rgb', lambda m: on_image('rgb', m), 2)
    rclpy.spin(node)


def as_transform(cube, stamp):
    from geometry_msgs.msg import TransformStamped
    t = TransformStamped()
    t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, 'panda_link0', cube.name
    place, turn = t.transform.translation, t.transform.rotation
    place.x, place.y, place.z = cube.x, cube.y, cube.z
    if getattr(cube, 'turn', None):
        turn.x, turn.y, turn.z, turn.w = cube.turn
    else:
        turn.z, turn.w = math.sin(cube.yaw / 2), math.cos(cube.yaw / 2)
    return t


def rotation_matrix(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


if __name__ == '__main__':
    main()
