"""From the camera's pictures to one CSV row per brick, and a hook that makes the planners use it.

For each brick:
  1. segment   keep the points the label image says are that brick, then downsample
  2. footprint the smallest box around the points (seen from above) gives its yaw and size
  3. ICP       align a model of that size to the points, starting from that guess, to get its pose
  4. snap      round the pose to the nearest stud cell, and name its color
"""

import functools

import numpy as np
from manipulation.icp import PoseEstimationGivenCorrespondences
from pydrake.all import BaseField, Fields, PointCloud, RigidTransform, Rgba, RotationMatrix
from scipy.spatial import KDTree

from perception import camera
from physical.lego import brick_models
from physical.lego import specifications as lego

def size(shape):
    """The brick's dimensions (length, width, height, ...) at the simulation's scale."""
    return brick_models.brick_info(brick_models.BrickSpec(*shape), lego.PARAMS)


def perceive(final_configuration, plate="board", noise_mm=0.0, meshcat=None):
    """Look at a plate with the gripper camera and read off every brick on it.

    Args:
        final_configuration: list of bricks (W, L, x, y, rotation, level, color).
            The simulated scene is built from it: the bricks at their targets
            for plate="board", or on the supply plate for plate="supply".
        plate: "board" (read a built structure) or "supply" (find the bricks to pick).
        noise_mm: sensor noise, mm, added to every point (see camera.take_pictures);
            tests whether the pipeline still reads bricks right with an imperfect camera.
        meshcat: if given, show the pictures (see camera.take_pictures) and,
            in magenta, each brick's model at the pose ICP found.

    Returns:
        One row (W, L, x, y, rotation, level, color) per brick, in the order of
        final_configuration; None for a brick hidden from every view.
    """
    pictures, brick_labels = camera.take_pictures(final_configuration, plate, noise_mm, meshcat)
    origin = lego.BOARD_ORIGIN if plate == "board" else lego.SUPPLY_ORIGIN
    rows = []
    for i, label in enumerate(brick_labels):
        cloud = segment(pictures, label)
        if cloud.size() < 50:
            rows.append(None)  # hidden from every view
            continue
        points = cloud.xyzs()
        shape, yaw = footprint(points)
        X_guess = RigidTransform(RotationMatrix.MakeZRotation(yaw),
                                 [*points[:2].mean(axis=1), points[2].max() - size(shape).height])
        X_WB = icp(model_points(shape), points, X_guess)
        if meshcat:
            fit = PointCloud(model_points(shape).shape[1])
            fit.mutable_xyzs()[:] = X_WB @ model_points(shape)
            meshcat.SetObject(f"perception/icp/brick_{i}", fit, point_size=0.003, rgba=Rgba(1, 0, 1))
        rows.append(snap(shape, X_WB, origin) + (color_name(cloud.rgbs()),))
    return rows


def segment(pictures, label):
    """One brick's points from every picture, merged into one downsampled PointCloud."""
    xyz = np.hstack([xyz[:, labels == label] for xyz, _, labels in pictures])
    rgb = np.hstack([rgb[:, labels == label] for _, rgb, labels in pictures])
    seen = np.isfinite(xyz).all(axis=0)  # pixels past the depth range are inf
    cloud = PointCloud(int(seen.sum()), Fields(BaseField.kXYZs | BaseField.kRGBs))
    cloud.mutable_xyzs()[:] = xyz[:, seen]
    cloud.mutable_rgbs()[:] = rgb[:, seen]
    return cloud.VoxelizedDownSample(0.002)


def footprint(points):
    """The brick's shape (W, L) and the yaw of its long side, from its points seen from above.

    Turn a box around the points, from 0 to 90 degrees, and keep the turn
    where the box is smallest: there it lines up with the brick's sides.
    """
    xy = points[:2] - points[:2].mean(axis=1, keepdims=True)
    yaw = min(np.radians(np.arange(0, 90, 2)), key=lambda t: np.prod(spread(xy, t)))
    along, across = spread(xy, yaw)
    if along < across:  # make yaw point along the long side
        yaw, along, across = yaw + np.pi / 2, across, along
    shape = (max(1, round(along)), max(1, round(across)))  # (W, L), W >= L as in the CSVs
    return shape, yaw


def spread(xy, yaw):
    """How far the points spread along the yaw direction and across it, in studs.

    The 2nd to 98th percentile ignores the few noisy stray points at the edges.
    """
    c, s = np.cos(yaw), np.sin(yaw)
    along = np.array([[c, s], [-s, c]]) @ xy
    return (np.percentile(along, 98, axis=1) - np.percentile(along, 2, axis=1)) / lego.PITCH


def model_points(shape, step=0.002):
    """(3, N) points on the top and sides of a brick (the faces a camera can see),
    in the brick frame: origin at the center of the bottom face."""
    b = size(shape)
    xs = np.linspace(-b.length / 2, b.length / 2, round(b.length / step) + 1)
    ys = np.linspace(-b.width / 2, b.width / 2, round(b.width / step) + 1)
    zs = np.linspace(0, b.height, round(b.height / step) + 1)
    x, y, z = np.meshgrid(xs, ys, zs, indexing="ij")
    on_surface = (abs(x) == xs[-1]) | (abs(y) == ys[-1]) | (z == zs[-1])
    return np.stack([x[on_surface], y[on_surface], z[on_surface]])


def icp(p_Bm, p_Ws, X_WB, iterations=30, max_distance=0.01):
    """Iterative closest point with outlier rejection.

    Each iteration matches every scene point to its nearest model point, drops
    matches longer than max_distance (outliers), and solves for the best pose
    with the course's PoseEstimationGivenCorrespondences (SVD).
    """
    model = KDTree(p_Bm.T)
    for _ in range(iterations):
        distance, closest = model.query((X_WB.inverse() @ p_Ws).T)
        inliers = distance < max_distance
        X_WB = PoseEstimationGivenCorrespondences(p_Bm, p_Ws[:, inliers], closest[inliers])
    return X_WB


def snap(shape, X_WB, origin):
    """(W, L, x, y, rotation, level): the stud cell nearest the pose X_WB."""
    W, L = shape
    R = X_WB.rotation().matrix()
    rotation = 0 if W == L else round(np.arctan2(R[1, 0], R[0, 0]) / (np.pi / 2)) % 2
    size_x, size_y = (L, W) if rotation else (W, L)
    x, y, z = X_WB.translation() - np.array(origin)
    return (W, L, round(x / lego.PITCH - size_x / 2), round(y / lego.PITCH - size_y / 2),
            rotation, round(z / size(shape).height))


def color_name(rgbs):
    """The palette color closest to the brick's median color.

    Lighting scales and shifts colors, so colors are compared after removing
    their mean and length. White and black are both gray: tell them apart by brightness.
    """
    median = np.median(rgbs, axis=1)
    if np.ptp(median) < 15:  # gray
        return "white" if median.mean() > 100 else "black"

    def normalize(c):
        c = np.asarray(c[:3], float) - np.mean(c[:3])
        return c / np.linalg.norm(c)

    return max((name for name in lego.COLORS if name not in ("white", "black")),
               key=lambda name: normalize(lego.COLORS[name]) @ normalize(median))


def same_structure(rows, final_configuration):
    """Do the rows describe the final configuration, in any order?
    (A square brick's rotation doesn't matter.)"""
    def canonical(bricks):
        return sorted((W, L, x, y, 0 if W == L else r, level, color)
                      for W, L, x, y, r, level, color in bricks)
    return None not in rows and canonical(rows) == canonical(final_configuration)


######################################################################
## Planners pick each supply brick where the camera saw it
######################################################################
# Planners get brick poses from brick_models.world_pose, and expect brick i on
# the supply plate at brick_models.supply_cells(...)[i]. The bricks may really
# be somewhere else (main.py --shuffle-supply). So while a planner runs,
# with_cameras swaps world_pose for one that sends the robot to the cell where
# the camera saw a brick of the right size and color.

USE_CAMERAS = True  # main.py --exact-state sets this to False


@functools.cache
def look_at_supply(final_configuration):
    """perceive() on the supply plate, remembered so it runs once per structure."""
    return perceive(list(final_configuration), "supply")


def match_to_cells(final_configuration, seen):
    """{cell the planner expects brick i on: cell the camera saw a matching brick on}.

    A seen brick matches if its size (W, L) and color are the brick's; each
    seen brick is used once. (Which brick is which comes only from what the
    camera saw, not from the simulator's labels.)
    """
    unused = [row for row in seen if row is not None]
    cells = {}
    for brick, expected in zip(final_configuration, brick_models.supply_cells(final_configuration)):
        match = next((row for row in unused if row[:2] == tuple(brick[:2]) and row[6] == brick[6]), None)
        if match:
            unused.remove(match)
            cells[expected] = match[2:4]
    return cells


def with_cameras(planner):
    """The planner, but it looks at the supply plate with the camera first."""
    @functools.wraps(planner)
    def plan(final_configuration, *args, **kwargs):
        if not USE_CAMERAS:
            return planner(final_configuration, *args, **kwargs)
        seen_cell = match_to_cells(final_configuration, look_at_supply(tuple(map(tuple, final_configuration))))
        world_pose = brick_models.world_pose  # (the experiments may have swapped it too)

        def world_pose_from_camera(W, L, x, y, rotation, level=0, origin=lego.BOARD_ORIGIN):
            if list(origin) == list(lego.SUPPLY_ORIGIN):
                x, y = seen_cell.get((x, y), (x, y))
            return world_pose(W, L, x, y, rotation, level, origin)

        brick_models.world_pose = world_pose_from_camera
        try:
            return planner(final_configuration, *args, **kwargs)
        finally:
            brick_models.world_pose = world_pose
    return plan
