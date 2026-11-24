"""The test structures, and the pose noise applied to them.

A test structure is never stored. It is named by a StructureId (the random
generator's settings plus a seed) and rebuilt from that id whenever needed.
The same id always builds the same structure, so:
  * every planner is tested on exactly the same structures, and
  * any result can be traced back to the structure it came from.

A structure is a list of bricks, each a tuple (W, L, x, y, rotation, level, color)
as in planners/build_task.py.
"""

import contextlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class StructureId:
    """The name of one random test structure.

    Attributes:
        seed: which structure, among those with these settings.
        min_bricks: fewest bricks the structure may have.
        max_bricks: most bricks it may have (the count is drawn from
            [min_bricks, max_bricks]; equal values fix the count).
        patch: side of the square build area on the baseplate, in studs.
    """

    seed: int
    min_bricks: int
    max_bricks: int
    patch: int

    @property
    def name(self) -> str:
        """A readable, unique name, also used as the CSV file name.

        Returns:
            e.g. "bricks4-10_patch6_seed3".
        """
        return f"bricks{self.min_bricks}-{self.max_bricks}_patch{self.patch}_seed{self.seed}"

    def build(self) -> list:
        """Generate the structure this id names.

        Returns:
            List of bricks (W, L, x, y, rotation, level, color), from
            build_task.generate_random_final_configuration: stable, buildable,
            and the same every time for the same id.
        """
        from planners import build_task

        # Each id gets its own random stream. The settings are part of the
        # stream's seed, so changing a setting gives unrelated structures,
        # not the same structures shifted by one.
        rng = np.random.default_rng([self.seed, self.min_bricks, self.max_bricks, self.patch])
        return build_task.generate_random_final_configuration(
            rng, n_bricks=(self.min_bricks, self.max_bricks), patch=self.patch)


def save_csv(structure_id: StructureId, folder: Path) -> Path:
    """Write a structure as a CSV that main.py can view and build.

    Args:
        structure_id: the structure to write.
        folder: where to write it; created if missing.

    Returns:
        Path of the file written, <folder>/<structure_id.name>.csv. Open it with
        `uv run main.py view --final-configuration <path> --state goal`.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{structure_id.name}.csv"
    lines = ["# W, L, x, y, rotation, level, color"]
    lines += [",".join(map(str, brick)) for brick in structure_id.build()]
    path.write_text("\n".join(lines) + "\n")
    return path


def as_set(structure: list) -> tuple:
    """A form of a structure in which two equal structures compare equal.

    Args:
        structure: list of bricks (W, L, x, y, rotation, level, color).

    Returns:
        Sorted tuple of (W, L, x, y, rotation, level) tuples: brick order and
        colors are dropped, since they don't change what gets built. Hashable,
        so it can go in a set.
    """
    return tuple(sorted(tuple(int(value) for value in brick[:6]) for brick in structure))


######################################################################
## Pose noise
######################################################################
# There is no perception: planners read every brick's pose straight from the
# code, exactly. To test how sensitive each approach is to pose error, the noise
# sweep gives the planner supply-brick poses that are off by random amounts,
# while the full sim places the bricks at their true poses. The robot then
# grasps where it was told the brick is, not where it is.


def pose_errors(structure_id: StructureId, n_bricks: int,
                sigma_mm: float, sigma_deg: float) -> np.ndarray:
    """Random errors to add to each supply brick's pose.

    One standard-normal draw per brick, fixed by the structure's seed, is
    scaled by the noise level. So noise levels differ only in size, not in
    which way each brick's pose is off, and every planner gets the same
    errors on the same structure.

    Args:
        structure_id: the structure whose supply bricks get the errors.
        n_bricks: how many bricks it has.
        sigma_mm: standard deviation of the position error along x and along y, mm.
        sigma_deg: standard deviation of the yaw error, degrees.

    Returns:
        (n_bricks, 3) array; row i is brick i's error (dx in m, dy in m, dyaw in rad).
        All zeros when both sigmas are 0.
    """
    unit_draws = np.random.default_rng([structure_id.seed, 1]).standard_normal((n_bricks, 3))
    return unit_draws * [sigma_mm / 1000, sigma_mm / 1000, math.radians(sigma_deg)]


@contextlib.contextmanager
def noisy_supply_poses(structure: list, errors: np.ndarray):
    """Give the planners each supply brick's pose with an error added.

    Use as `with noisy_supply_poses(structure, errors): plan = ...`. Inside
    the block, every pose a planner looks up for a brick on the supply plate
    is its true seat moved by that brick's error; poses on the baseplate (the
    targets) stay exact. After the block, everything sees true poses again,
    so the full sim puts the bricks where they really are.

    It works by temporarily replacing brick_models.world_pose, the one function
    every planner reads brick poses through (via BuildEnv).

    Args:
        structure: list of bricks (W, L, x, y, rotation, level, color).
        errors: (len(structure), 3) array from pose_errors.

    Yields:
        Nothing; the effect lasts for the body of the `with` block.
    """
    from pydrake.all import RigidTransform, RotationMatrix

    from physical.lego import brick_models
    from physical.lego import specifications as lego

    true_world_pose = brick_models.world_pose
    # Each brick has its own cell on the supply plate, so a cell identifies a brick.
    supply_cells = brick_models.supply_cells(structure)
    error_at_cell = dict(zip(supply_cells, errors))

    def noisy_world_pose(W, L, x, y, rotation, level=0, origin=lego.BOARD_ORIGIN):
        """brick_models.world_pose, but off by the brick's error on the supply plate."""
        X_true = true_world_pose(W, L, x, y, rotation, level, origin)
        if list(origin) != list(lego.SUPPLY_ORIGIN):
            return X_true  # a target on the baseplate: exact
        dx, dy, dyaw = error_at_cell[x, y]
        # Shift in the world frame; turn about the brick's own vertical axis.
        return RigidTransform([dx, dy, 0]) @ X_true @ RigidTransform(RotationMatrix.MakeZRotation(dyaw))

    brick_models.world_pose = noisy_world_pose
    try:
        yield
    finally:
        brick_models.world_pose = true_world_pose  # restored even if planning raises
