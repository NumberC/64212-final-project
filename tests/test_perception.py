"""Tests of perception/.  Run: uv run pytest tests/test_perception.py -s"""
import numpy as np
from pydrake.all import RigidTransform, RotationMatrix

from perception import camera, perceive
from physical.lego import brick_models, final_configurations
from simulation import arm_motion


def test_icp_recovers_pose():
    """ICP finds a 4x2 brick's pose to within 1 mm from a partial, noisy view.

    The scene is the brick's model points with one long side hidden (as a
    camera would see it), moved to a known pose, plus 0.5 mm of noise. ICP
    starts from a guess 0.1 rad and about 1.4 cm off.
    """
    model = perceive.model_points((4, 2))
    X_true = RigidTransform(RotationMatrix.MakeZRotation(0.4), [0.6, 0.05, 0.0])
    seen = model[:, model[1] > -0.01]  # a partial view: one long side is hidden
    scene = X_true @ seen + np.random.default_rng(0).normal(0, 0.0005, seen.shape)
    X = perceive.icp(model, scene, RigidTransform(RotationMatrix.MakeZRotation(0.3), [0.61, 0.06, 0.0]))
    assert np.linalg.norm(X.translation() - X_true.translation()) < 0.001


def test_camera_poses_are_reachable():
    """The arm can hold the camera at every look pose, for both plates (IK finds a solution)."""
    for plate in ("board", "supply"):
        for X_WC in camera.camera_poses(plate):
            assert arm_motion.inverse_kinematics(X_WC @ camera.X_GC.inverse(), arm_motion.home_joints()) is not None


def test_reads_every_csv():
    """With 1 mm of sensor noise, the camera reads every stored final configuration
    built on the board back into exactly its CSV rows."""
    for name in final_configurations.names():
        final_configuration = final_configurations.load(name)
        assert perceive.same_structure(perceive.perceive(final_configuration, "board", 1.0), final_configuration), name


def test_finds_supply_bricks():
    """Every twoLayerWall brick on the supply plate is found on its own cell,
    unrotated, with the right size and color."""
    final_configuration = final_configurations.load("twoLayerWall")
    rows = perceive.perceive(final_configuration, "supply", 1.0)
    for row, brick, cell in zip(rows, final_configuration, brick_models.supply_cells(final_configuration)):
        assert row == (*brick[:2], *cell, 0, 0, brick[6])
