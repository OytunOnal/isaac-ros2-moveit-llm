"""
Full 3D poses of the cubes in a colour and depth frame, tilted ones included.

In a heap in a bin cubes lean on each other and on the walls, so no face can be taken to be
level. Every visible face is found as it is, then grouped into cubes:

  1. every pixel becomes a 3D point in panda_link0, with a surface normal from its neighbours;
  2. in each cube colour, neighbouring pixels facing the same way make a face; a flat face of k
     cubes' area (cubes of one colour side by side) is split in k;
  3. faces at right angles that touch belong to one cube;
  4. a cube's axes are its faces' normals (one face only: its normal and the face's edges), and
     its centre lies half a cube behind each face, mid-face along the other axes.

find_cubes_3d returns the cubes as Seen3d: centre, rotation, and how many faces showed. It reads
a frame's colour, depth and camera pose; it ignores pixels outside HUES, faces smaller than
MIN_FACE_PIXELS or seen past GRAZING_DEG, and cubes centred outside WORKSPACE.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

CUBE_SIZE = 0.05            # m, as in isaac/setup_scene.py
TABLE_TOP = -0.0014         # m in panda_link0, as in arm.py
# OpenCV HSV floors (0-255) for a cube's colour: greyer or darker pixels are table and shadow.
SATURATION, VALUE = 100, 60
# OpenCV hue ranges (0-179) of the scene's cube colours; red wraps round 0.
HUES = {'red': [(0, 10), (170, 179)], 'yellow': [(18, 34)], 'green': [(40, 85)],
        'blue': [(95, 130)]}
SAME_FACE_DEG = 10          # neighbouring normals closer than this lie on one face
MIN_FACE_PIXELS = 60        # a face showing less is not used
FACE_FLATNESS = 0.002       # m: points of a face lie this close to its plane
RIGHT_ANGLE = 0.2           # |cos| between the normals of two faces of one cube, at most
TOUCHING = 0.004            # m: faces of one cube come this close to each other, at their edge
WORKSPACE = ((0.2, 0.8), (-0.4, 0.4), (0.0, 0.4))   # m, x, y and z bounds of a cube's centre
# deg: faces seen more edge-on than this are not used. Real faces show at up to 85.8 degrees; the
# depth's drop at a far top edge, at 1280 x 960, makes false 'faces' at 89.0.
GRAZING_DEG = 87.5
WHOLE = 0.8                 # share of a cube's side a face must span to count as whole there


@dataclass
class Face:
    normal: np.ndarray      # unit, towards the camera
    centre: np.ndarray      # of the visible part
    points: np.ndarray      # Nx3
    pixels: np.ndarray      # Nx2 (u, v)
    # (low, high) z of the cube it belongs to, when known from where in a tower's side it is
    heights: tuple = None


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

    A face seen nearly edge-on has few, mixed pixels: where the depth falls from a cube's far top
    edge to the table, a false 'face' about 89 degrees to the view shows, and the cube it groups
    with is thrown away.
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
    """
    Return the faces in `mask`: connected pixels facing the same way, on one plane.

    Works on the mask's own pixels: over the whole image each round, at 1280 x 960 a look at
    20 cubes would spend 4 of its 6 s here.
    """
    faces = []
    vs, us = np.nonzero(mask)                   # in the order mask indexing gives them
    pixel_normals = normals[vs, us]
    alive = np.ones(len(vs), bool)
    cos_same = math.cos(math.radians(SAME_FACE_DEG))
    rng = np.random.default_rng(0)
    while alive.sum() >= MIN_FACE_PIXELS:
        left = np.flatnonzero(alive)
        candidates = pixel_normals[left]
        tries = candidates[rng.choice(len(candidates), min(40, len(candidates)), replace=False)]
        agree = (candidates @ tries.T) > cos_same
        best = tries[np.argmax(agree.sum(axis=0))]
        facing = left[np.nan_to_num(candidates @ best) > cos_same]
        alive[facing] = False
        image = np.zeros(mask.shape, np.uint8)
        image[vs[facing], us[facing]] = 1
        count, labels = cv2.connectedComponents(image, connectivity=4)
        label_of = labels[vs[facing], us[facing]]
        for label in range(1, count):
            part = facing[label_of == label]
            if len(part) < MIN_FACE_PIXELS:
                continue
            faces += planar_faces((vs[part], us[part]), points, normals, intrinsics, depth)
    return faces


def planar_faces(pixels, points, normals, intrinsics, depth):
    """One face, or several if it holds k cubes' faces side by side (one colour, one plane)."""
    vs, us = pixels                             # rows and columns, as np.nonzero gives them
    pts = points[vs, us]
    centre = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centre, full_matrices=False)
    # Facing the camera, as a visible face does: the fit's sign is arbitrary, and a normal into
    # the cube puts its centre a whole cube off.
    normal = vt[2] if vt[2] @ normals[vs, us].mean(axis=0) >= 0 else -vt[2]
    if np.abs((pts - centre) @ normal).max() > FACE_FLATNESS * 3:
        return []
    area = len(pts) * (np.median(depth[vs, us]) / intrinsics[0, 0]) ** 2 / max(
        0.2, abs(normal @ np.array([0, 0, 1.0])))
    count = max(1, round(area / CUBE_SIZE ** 2))
    # A side seen almost edge-on shows few pixels for its area: two stacked cubes of one colour
    # show one face 80 to 90 mm tall and 46 to 48 mm wide, 0.98 to 1.34 cubes by area. So a face
    # over one and a half cubes long and over 1.6 times as long as wide is split by its length;
    # a tilted cube's face in a bin, 75 by 53 mm with a sliver of a neighbour, is not.
    long_side, short_side = np.ptp((pts - centre) @ vt[:2].T, axis=0)
    if long_side > 1.5 * CUBE_SIZE and long_side > 1.6 * short_side:
        count = max(count, round(long_side / CUBE_SIZE))
    if count == 1:
        return [Face(normal, centre, pts, np.column_stack([us, vs]))]
    if abs(normal[2]) < RIGHT_ANGLE and abs(vt[0][2]) > 1 - RIGHT_ANGLE:
        # A tower's side, its cubes lying flat: they meet every CUBE_SIZE above the table, so the
        # side is cut there. Seen near edge-on its points bunch away from the seams, and k-means
        # would cut them elsewhere. Each piece is a whole cube's side from TABLE_TOP + k CUBE_SIZE
        # up, though its edge pixels are lost: 37 of 50 mm show at 640 x 480.
        level = np.floor((pts[:, 2] - TABLE_TOP) / CUBE_SIZE).astype(int)
        return [Face(normal, pts[level == k].mean(axis=0), pts[level == k],
                     np.column_stack([us, vs])[level == k],
                     (TABLE_TOP + k * CUBE_SIZE, TABLE_TOP + (k + 1) * CUBE_SIZE))
                for k in np.unique(level) if (level == k).sum() >= MIN_FACE_PIXELS]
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
    that would hold faces facing the same way stay apart: in a heap, a chain of touching faces
    can run from one cube's top through a neighbour's side to the neighbour's top, and joined,
    the second top pulls the first cube's centre off (27 mm in a measured heap).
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

    Two faces of one cube meet along an edge: next to each other in the image and in space, so
    only points near that edge tell whether they touch; points far from it would part a top face
    from the strip of side below it. Only the pixels of each within `reach` of the other count,
    found by dilation: pixel by pixel in Python, a look at 20 cubes at 1280 x 960 takes 12 to 17 s.
    """
    low = np.maximum(a.pixels.min(axis=0), b.pixels.min(axis=0)) - reach
    high = np.minimum(a.pixels.max(axis=0), b.pixels.max(axis=0)) + reach
    if np.any(low > high):
        return math.inf                         # their boxes in the image are apart
    corner = np.minimum(a.pixels.min(axis=0), b.pixels.min(axis=0)).astype(int) - reach
    size = (np.maximum(a.pixels.max(axis=0), b.pixels.max(axis=0)).astype(int) - corner
            + reach + 1)
    kernel = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)

    def near(face, other):
        """Return the points of `face` within `reach` pixels of a pixel of `other`."""
        mask = np.zeros((size[1], size[0]), np.uint8)
        at = other.pixels.astype(int) - corner
        mask[at[:, 1], at[:, 0]] = 1
        grown = cv2.dilate(mask, kernel)
        mine = face.pixels.astype(int) - corner
        return face.points[grown[mine[:, 1], mine[:, 0]] > 0]

    edge, b_edge = near(a, b), near(b, a)
    if not len(edge) or not len(b_edge):
        return math.inf
    return float(np.sqrt(((edge[:, None, :] - b_edge[None, :, :]) ** 2).sum(-1)).min())


def cube_from_faces(colour, faces):
    """Return a cube's rotation and centre from its visible faces, or None if not a cube."""
    faces = sorted(faces, key=lambda f: -len(f.points))[:3]
    rotation = fit_rotation(faces)
    centre = locate_centre(faces, rotation)
    if centre is None:
        return None
    if not all(low <= c <= high for c, (low, high) in zip(centre, WORKSPACE)):
        return None
    if any(np.ptp(face.points @ rotation, axis=0).max() > CUBE_SIZE * 1.3 for face in faces):
        return None                 # a face larger than a cube's: not one cube
    shown = len({tuple(np.round(np.abs(rotation.T @ f.normal))) for f in faces})
    return Seen3d(colour, centre, rotation, shown, sum(len(f.points) for f in faces))


def fit_rotation(faces):
    """Return the cube's rotation, its axes as columns, from the normals of `faces`."""
    axes = [faces[0].normal]
    for face in faces[1:]:
        if all(abs(face.normal @ a) < RIGHT_ANGLE for a in axes):
            axes.append(face.normal)
    if len(axes) == 1 and faces[0].heights is not None:     # a flat cube's side in a tower
        up = np.array([0, 0, 1.0]) - axes[0][2] * axes[0]
        axes.append(up / np.linalg.norm(up))
    elif len(axes) == 1:            # one face: its edges give the other two axes
        axes.append(in_plane_edge(faces[0]))
    axes.append(np.cross(axes[0], axes[1]))
    u, _, vt = np.linalg.svd(np.column_stack(axes[:3]))
    rotation = u @ vt               # the nearest orthonormal axes
    if np.linalg.det(rotation) < 0:
        # Three faces' normals can make a mirror image; a cube is the same with an axis flipped,
        # and a mirror is no rotation: as a quaternion, a cube tilted 46.7 degrees reads 20.1.
        rotation[:, 2] *= -1
    return rotation


def locate_centre(faces, rotation):
    """Return the cube's centre from `faces` along each axis of `rotation`, or None if unknown."""
    centre = np.zeros(3)
    for k in range(3):
        axis = rotation[:, k]
        offsets = []
        for face in faces:
            if abs(face.normal @ axis) > 1 - RIGHT_ANGLE:   # this face faces along the axis
                side = np.sign(face.normal @ axis)
                offsets.append(face.centre @ axis - side * CUBE_SIZE / 2)
        if not offsets:             # no face along it: the middle of a face spanning it whole
            spans = [ends(face) @ axis
                     if face.heights is not None and abs(axis[2]) > 1 - RIGHT_ANGLE
                     else face.points @ axis for face in faces]
            low, high = min(s.min() for s in spans), max(s.max() for s in spans)
            if high - low < WHOLE * CUBE_SIZE:
                return None         # partly hidden along this axis: where it ends is unknown
            offsets = [(low + high) / 2]
        centre += axis * float(np.mean(offsets))
    return centre


def ends(face):
    """
    Return the bottom and top of a tower side's piece, at its centre, as two points.

    Projected on the cube's axes like its points are: with plain heights, an axis tilted 0.6
    degrees from a face seen near edge-on puts a cube 0.38 m out 3.8 mm too high.
    """
    return np.array([[*face.centre[:2], z] for z in face.heights])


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
