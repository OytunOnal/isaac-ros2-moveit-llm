"""
Full 3D poses of the cubes in a colour and depth frame, tilted ones included.

cube_finder.find_cubes takes a cube's top face to be level: true on the table, not in a heap in
a bin, where cubes lean on each other and on the walls. Here every visible face is found as it
is, then grouped into cubes:

  1. every pixel becomes a 3D point in panda_link0, with a surface normal from its neighbours;
  2. in each cube colour, neighbouring pixels facing the same way make a face; a flat face of k
     cubes' area (cubes of one colour side by side) is split in k;
  3. faces at right angles that touch belong to one cube;
  4. a cube's axes are its faces' normals (one face only: its normal and the face's edges), and
     its centre lies half a cube behind each face, mid-face along the other axes.

find_cubes_3d returns the cubes as Seen3d: centre, rotation, and how many faces showed.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

CUBE_SIZE = 0.05
SATURATION, VALUE = 100, 60
HUES = {'red': [(0, 10), (170, 179)], 'yellow': [(18, 34)], 'green': [(40, 85)],
        'blue': [(95, 130)]}
SAME_FACE_DEG = 10          # neighbouring normals closer than this lie on one face
MIN_FACE_PIXELS = 60        # a face showing less is not used
FACE_FLATNESS = 0.002       # m: points of a face lie this close to its plane
RIGHT_ANGLE = 0.2           # |cos| between the normals of two faces of one cube, at most
TOUCHING = 0.004            # m: faces of one cube come this close to each other, at their edge
WORKSPACE = ((0.2, 0.8), (-0.4, 0.4), (0.0, 0.4))   # m, x, y and z of a cube's centre
# Faces seen more edge-on than this are not used. In the saved frames real faces are seen at up
# to 85.8 degrees; the depth's fall at a far top edge, at 1280 x 960, made 'faces' at 89.0.
GRAZING_DEG = 87.5
WHOLE = 0.8                 # share of a cube's side a face must span to count as whole there


@dataclass
class Face:
    normal: np.ndarray      # unit, towards the camera
    centre: np.ndarray      # of the visible part
    points: np.ndarray      # Nx3
    pixels: np.ndarray      # Nx2 (u, v)


@dataclass
class Seen3d:
    colour: str
    centre: np.ndarray      # m, panda_link0
    rotation: np.ndarray    # 3x3: the cube's axes as columns
    faces: int              # how many faces showed
    pixels: int

    @property
    def tilt_deg(self):
        """How far the cube is from lying flat: its axis nearest vertical, from vertical."""
        return math.degrees(math.acos(min(1.0, float(np.max(np.abs(self.rotation[2, :]))))))


def find_cubes_3d(rgb, depth, intrinsics, camera_rotation, camera_position):
    """Return every cube with at least one face showing, as Seen3d."""
    points = to_points(depth, intrinsics, camera_rotation, camera_position)
    normals = surface_normals(points, camera_position)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    coloured = (hsv[..., 1] >= SATURATION) & (hsv[..., 2] >= VALUE) & np.isfinite(depth)
    found = []
    for colour, ranges in HUES.items():
        mask = coloured & hue_mask(hsv, ranges) & np.isfinite(normals[..., 0])
        faces = [f for f in split_faces(mask, points, normals, intrinsics, depth)
                 if seen_square_enough(f, camera_position)]
        for group in group_faces(faces):
            cube = cube_from_faces(colour, group)
            if cube is not None:
                found.append(cube)
    return found


def seen_square_enough(face, camera_position):
    """
    Return whether the camera sees `face` at less than GRAZING_DEG from its normal.

    A face seen nearly edge-on has few, mixed pixels: at 1280 x 960, the far top edge of a cube
    0.1 m from the camera's axis, where the depth falls to the table, showed as a 'face' 66 mm
    long, 89 degrees to the view, and the cube grouped with it was thrown away.
    """
    towards = camera_position - face.centre
    return face.normal @ towards / np.linalg.norm(towards) >= math.cos(math.radians(GRAZING_DEG))


def to_points(depth, intrinsics, rotation, position):
    """Return every pixel's 3D point in panda_link0 (HxWx3), from its depth along the view axis."""
    h, w = depth.shape
    fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    us, vs = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    in_camera = np.stack([(us - cx) * depth / fx, (vs - cy) * depth / fy, depth], axis=-1)
    return in_camera @ rotation.T + position


def surface_normals(points, camera_position):
    """Return unit normals (HxWx3) from neighbouring points, facing the camera; NaN at edges."""
    normals = np.full(points.shape, np.nan)
    across = points[1:-1, 2:] - points[1:-1, :-2]
    down = points[2:, 1:-1] - points[:-2, 1:-1]
    n = np.cross(across, down)
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.where(length > 0, length, np.nan)
    towards = camera_position - points[1:-1, 1:-1]
    n *= np.sign(np.sum(n * towards, axis=-1, keepdims=True))
    normals[1:-1, 1:-1] = n
    return normals


def hue_mask(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], bool)
    for low, high in ranges:
        mask |= (hsv[..., 0] >= low) & (hsv[..., 0] <= high)
    return mask


def split_faces(mask, points, normals, intrinsics, depth):
    """Faces in `mask`: connected pixels facing the same way, on one plane."""
    faces = []
    remaining = mask.copy()
    cos_same = math.cos(math.radians(SAME_FACE_DEG))
    rng = np.random.default_rng(0)
    while remaining.sum() >= MIN_FACE_PIXELS:
        candidates = normals[remaining]
        tries = candidates[rng.choice(len(candidates), min(40, len(candidates)), replace=False)]
        agree = (candidates @ tries.T) > cos_same
        best = tries[np.argmax(agree.sum(axis=0))]
        facing = remaining & (np.nan_to_num(normals @ best) > cos_same)
        remaining &= ~facing
        count, labels = cv2.connectedComponents(facing.astype(np.uint8), connectivity=4)
        for label in range(1, count):
            part = labels == label
            if part.sum() < MIN_FACE_PIXELS:
                continue
            faces += planar_faces(part, points, normals, intrinsics, depth)
    return faces


def planar_faces(part, points, normals, intrinsics, depth):
    """One face, or several if it holds k cubes' faces side by side (one colour, one plane)."""
    vs, us = np.nonzero(part)
    pts = points[part]
    centre = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centre, full_matrices=False)
    # Facing the camera, as a visible face does. Set to face up, a side face's normal pointed
    # into its cube about half the time, and the cube came out a whole cube off.
    normal = vt[2] if vt[2] @ normals[part].mean(axis=0) >= 0 else -vt[2]
    if np.abs((pts - centre) @ normal).max() > FACE_FLATNESS * 3:
        return []
    area = len(pts) * (np.median(depth[part]) / intrinsics[0, 0]) ** 2 / max(
        0.2, abs(normal @ np.array([0, 0, 1.0])))
    count = max(1, round(area / CUBE_SIZE ** 2))
    # A side seen almost edge-on shows few pixels for its area. Two cubes of one colour in a
    # tower showed their sides as one face 80 to 90 mm tall and 46 to 48 mm wide, 0.98 to 1.34
    # cubes by area: counted as one, it grouped with the top cube's face and that cube went
    # unseen. A face longer than one and a half cubes and long and narrow (over 1.6 times as long
    # as wide) is split by its length; a tilted cube's face in a bin, 75 by 53 mm with a sliver
    # of a neighbour, is not.
    long_side, short_side = np.ptp((pts - centre) @ vt[:2].T, axis=0)
    if long_side > 1.5 * CUBE_SIZE and long_side > 1.6 * short_side:
        count = max(count, round(long_side / CUBE_SIZE))
    if count == 1:
        return [Face(normal, centre, pts, np.column_stack([us, vs]))]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-5)
    _, labels, _ = cv2.kmeans(pts.astype(np.float32), count, None, criteria, 5,
                              cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    return [Face(normal, pts[labels == k].mean(axis=0), pts[labels == k],
                 np.column_stack([us, vs])[labels == k]) for k in range(count)]


def group_faces(faces):
    """
    Group faces into cubes: touching, and every face of a group at right angles to the others.

    Touching pairs join closest first. A cube shows at most one face per axis, so two groups
    that would hold faces facing the same way stay apart: in a heap, one cube's top touched a
    neighbour's side, which touched the neighbour's top, tilted like the first's; joined, the
    neighbour's top pulled the first cube's centre 27 mm off.
    """
    pairs = sorted((gap, i, j) for i in range(len(faces)) for j in range(i + 1, len(faces))
                   if abs(faces[i].normal @ faces[j].normal) <= RIGHT_ANGLE
                   and (gap := edge_gap(faces[i], faces[j])) <= TOUCHING)
    group_of = list(range(len(faces)))
    members = {i: [i] for i in range(len(faces))}
    for _, i, j in pairs:
        a, b = group_of[i], group_of[j]
        if a == b or any(abs(faces[m].normal @ faces[n].normal) > RIGHT_ANGLE
                         for m in members[a] for n in members[b]):
            continue
        for n in members.pop(b):
            group_of[n] = a
            members[a].append(n)
    return [[faces[n] for n in group] for group in members.values()]


def edge_gap(a, b, reach=2):
    """
    Smallest 3D distance between faces a and b where they meet in the image, or inf.

    Two faces of one cube meet along an edge: next to each other in the image and in space. A
    sample of points far from the edge said they did not touch, and a top face and the strip of
    side below it were taken for two cubes.
    """
    near_b = {(int(u), int(v)) for u, v in b.pixels}
    rows = [i for i, (u, v) in enumerate(a.pixels)
            if any((int(u) + du, int(v) + dv) in near_b
                   for du in range(-reach, reach + 1) for dv in range(-reach, reach + 1))]
    if not rows:
        return math.inf
    edge = a.points[rows]
    b_points = b.points[np.linalg.norm(b.points - edge.mean(axis=0), axis=1) < CUBE_SIZE]
    if not len(b_points):
        return math.inf
    return float(np.sqrt(((edge[:, None, :] - b_points[None, :, :]) ** 2).sum(-1)).min())


def cube_from_faces(colour, faces):
    """Return a cube's rotation and centre from its visible faces, or None if not a cube."""
    faces = sorted(faces, key=lambda f: -len(f.points))[:3]
    axes = [faces[0].normal]
    for face in faces[1:]:
        if all(abs(face.normal @ a) < RIGHT_ANGLE for a in axes):
            axes.append(face.normal)
    if len(axes) == 1:              # one face: its edges give the other two axes
        axes.append(in_plane_edge(faces[0]))
    axes.append(np.cross(axes[0], axes[1]))
    u, _, vt = np.linalg.svd(np.column_stack(axes[:3]))
    rotation = u @ vt               # the nearest orthonormal axes
    if np.linalg.det(rotation) < 0:
        # Three faces' normals can make a mirror image; a cube is the same with an axis flipped,
        # and a mirror is no rotation: as a quaternion, a cube tilted 46.7 degrees read 20.1.
        rotation[:, 2] *= -1
    centre = np.zeros(3)
    for k in range(3):
        axis = rotation[:, k]
        offsets = []
        for face in faces:
            if abs(face.normal @ axis) > 1 - RIGHT_ANGLE:   # this face faces along the axis
                side = np.sign(face.normal @ axis)
                offsets.append(face.centre @ axis - side * CUBE_SIZE / 2)
        if not offsets:             # no face along it: the middle of a face spanning it whole
            spans = [face.points @ axis for face in faces]
            low, high = min(s.min() for s in spans), max(s.max() for s in spans)
            if high - low < WHOLE * CUBE_SIZE:
                return None         # partly hidden along this axis: where it ends is unknown
            offsets = [(low + high) / 2]
        centre += axis * float(np.mean(offsets))
    if not all(low <= c <= high for c, (low, high) in zip(centre, WORKSPACE)):
        return None
    if any(np.ptp(face.points @ rotation, axis=0).max() > CUBE_SIZE * 1.3 for face in faces):
        return None                 # a face larger than a cube's: not one cube
    shown = len({tuple(np.round(np.abs(rotation.T @ f.normal))) for f in faces})
    return Seen3d(colour, centre, rotation, shown, sum(len(f.points) for f in faces))


def in_plane_edge(face):
    """Return the direction of one edge of a face, from the rectangle round it in its plane."""
    normal = face.normal
    other = [1.0, 0, 0] if abs(normal[0]) < 0.9 else [0, 1.0, 0]
    first = np.cross(normal, other)
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    flat = np.column_stack([(face.points - face.centre) @ first,
                            (face.points - face.centre) @ second]).astype(np.float32)
    (_, _), (_, _), angle = cv2.minAreaRect(flat * 10000)
    turn = math.radians(angle)
    edge = math.cos(turn) * first + math.sin(turn) * second
    return edge / np.linalg.norm(edge)


def quaternion(rotation):
    """Return a rotation matrix as x, y, z, w of a unit quaternion."""
    r = rotation
    w = math.sqrt(max(0.0, 1 + r[0, 0] + r[1, 1] + r[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + r[0, 0] - r[1, 1] - r[2, 2])) / 2, r[2, 1] - r[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] + r[1, 1] - r[2, 2])) / 2, r[0, 2] - r[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - r[0, 0] - r[1, 1] + r[2, 2])) / 2, r[1, 0] - r[0, 1])
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    return (x / norm, y / norm, z / norm, w / norm)
