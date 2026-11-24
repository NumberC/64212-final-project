"""Tests of the pose noise the noise sweep adds (experiments/core/structures.py).

Run: uv run pytest tests/test_pose_noise.py -s

  test_zero_noise_is_exact         with no noise, the planner sees the true poses
  test_errors_scale_with_sigma     a level only scales the same draws; same seed, same errors
  test_supply_poses_move_by_error  each supply pose is off by exactly its brick's error
  test_targets_stay_exact          poses on the baseplate are never touched
  test_true_poses_come_back        after planning, even a crashed one, poses are true again
  test_grasp_follows_the_error     the gripper goes to the noisy pose, not the true one
"""
import math

import numpy as np
import pytest

from experiments.core.structures import StructureId, noisy_supply_poses, pose_errors
from physical.lego import brick_models
from planners import build_task as E

STRUCTURE_ID = StructureId(seed=0, min_bricks=6, max_bricks=6, patch=6)
STRUCTURE = STRUCTURE_ID.build()
N = len(STRUCTURE)


def supply_and_target_poses():
    """Per brick, (pose on the supply plate, pose at its target), as a planner sees them."""
    env = E.BuildEnv(STRUCTURE)
    return [(X_pick, X_place) for _, X_pick, X_place in env.seats]


def yaw(rotation):
    """Angle in radians of a rotation about the vertical axis."""
    R = rotation.matrix()
    return math.atan2(R[1, 0], R[0, 0])


def test_zero_noise_is_exact():
    true_poses = supply_and_target_poses()
    with noisy_supply_poses(STRUCTURE, pose_errors(STRUCTURE_ID, N, 0.0, 0.0)):
        seen = supply_and_target_poses()
    for (true_pick, true_place), (seen_pick, seen_place) in zip(true_poses, seen):
        assert true_pick.IsExactlyEqualTo(seen_pick) and true_place.IsExactlyEqualTo(seen_place)
    print("[ok] zero noise leaves every pose exact")


def test_errors_scale_with_sigma():
    small = pose_errors(STRUCTURE_ID, N, 1.0, 1.0)
    large = pose_errors(STRUCTURE_ID, N, 4.0, 4.0)
    assert np.allclose(large, 4 * small)  # same directions, 4x the size
    assert np.array_equal(small, pose_errors(STRUCTURE_ID, N, 1.0, 1.0))  # reproducible
    other = pose_errors(StructureId(1, 6, 6, 6), N, 1.0, 1.0)
    assert not np.allclose(small, other)  # another structure, other errors
    print("[ok] noise levels scale the same draws; each structure has its own")


def test_supply_poses_move_by_error():
    errors = pose_errors(STRUCTURE_ID, N, 2.0, 3.0)
    true_poses = supply_and_target_poses()
    with noisy_supply_poses(STRUCTURE, errors):
        seen = supply_and_target_poses()
    for (dx, dy, dyaw), (true_pick, _), (seen_pick, _) in zip(errors, true_poses, seen):
        shift = seen_pick.translation() - true_pick.translation()
        assert np.allclose(shift, [dx, dy, 0], atol=1e-12)
        turn = yaw(seen_pick.rotation()) - yaw(true_pick.rotation())
        assert math.isclose(math.remainder(turn - dyaw, 2 * math.pi), 0, abs_tol=1e-9)
    worst = 1000 * np.abs(errors[:, :2]).max()
    print(f"[ok] {N} supply poses each off by exactly their error (largest {worst:.1f} mm)")


def test_targets_stay_exact():
    true_poses = supply_and_target_poses()
    with noisy_supply_poses(STRUCTURE, pose_errors(STRUCTURE_ID, N, 4.0, 4.0)):
        seen = supply_and_target_poses()
    assert all(true_place.IsExactlyEqualTo(seen_place)
               for (_, true_place), (_, seen_place) in zip(true_poses, seen))
    print("[ok] target poses on the baseplate are unchanged by noise")


def test_true_poses_come_back():
    original = brick_models.world_pose
    with pytest.raises(RuntimeError):
        with noisy_supply_poses(STRUCTURE, pose_errors(STRUCTURE_ID, N, 4.0, 4.0)):
            raise RuntimeError("planning failed")
    assert brick_models.world_pose is original
    true_poses = supply_and_target_poses()
    assert all(a.IsExactlyEqualTo(b) for (a, _), (b, _) in zip(true_poses, supply_and_target_poses()))
    print("[ok] true poses are restored after the block, even when it raises")


def test_grasp_follows_the_error():
    # The gripper's grasp pose is waypoint 1 of each pick_and_place (hover, then descend).
    errors = pose_errors(STRUCTURE_ID, N, 2.0, 0.0)
    clean = E.BuildEnv(STRUCTURE)
    with noisy_supply_poses(STRUCTURE, errors):
        noisy = E.BuildEnv(STRUCTURE)
    for i, (dx, dy, _) in enumerate(errors):
        for axis in range(2):
            grasp_shift = (noisy.waypoints[i, axis][1].X_WG.translation()
                           - clean.waypoints[i, axis][1].X_WG.translation())
            assert np.allclose(grasp_shift, [dx, dy, 0], atol=1e-12)
            release_clean = clean.waypoints[i, axis][6].X_WG
            release_noisy = noisy.waypoints[i, axis][6].X_WG
            assert release_clean.IsExactlyEqualTo(release_noisy)  # the target is exact
    print("[ok] grasps move with the noise; releases at the targets do not")
