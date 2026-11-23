"""Tests of the simulated brick models (physical/lego/brick_models.py).

Run: uv run pytest tests/test_brick_models.py -s

  test_parse_all  every preset brick loads in Drake, in each collision and contact mode
  test_stack      three stacked bricks settle on their grid poses; studs resist
                  a sideways push that slides a plain box
"""
import numpy as np
from pydrake.all import (
    AddMultibodyPlantSceneGraph, DiagramBuilder, Parser, Simulator,
    ExternallyAppliedSpatialForce, SpatialForce, AbstractValue, LeafSystem,
    RigidTransform, AddDefaultVisualization, DiscreteContactApproximation,
)
from physical.lego.brick_models import (BrickSpec, brick_info, add_brick, grid_pose,
                                 generate_baseplate_sdf, all_preset_specs)
from physical.lego.specifications import SimParams, STUD_H_MM


class Pusher(LeafSystem):
    """Applies a constant force to one body after t_on."""
    def __init__(self, body_index, force, t_on):
        super().__init__()
        self.b, self.f, self.t_on = body_index, np.array(force), t_on
        self.DeclareAbstractOutputPort(
            "forces", lambda: AbstractValue.Make([ExternallyAppliedSpatialForce()]),
            self.calc)

    def calc(self, context, out):
        F = ExternallyAppliedSpatialForce()
        F.body_index = self.b
        F.p_BoBq_B = np.array([0, 0, 0.0])
        f = self.f if context.get_time() >= self.t_on else np.zeros(3)
        F.F_Bq_W = SpatialForce(np.zeros(3), f)
        out.set_value([F])


def test_parse_all():
    for coll in ["interlock", "box"]:
        for cm in ["point", "hydroelastic"]:
            p = SimParams(collision=coll, contact_model=cm)
            builder = DiagramBuilder()
            plant, _ = AddMultibodyPlantSceneGraph(builder, time_step=1e-3)
            parser = Parser(plant)
            for k, spec in enumerate(all_preset_specs()):
                add_brick(plant, spec, name=f"b{k}", params=p, parser=parser)
            plant.Finalize()
    print("[ok] all presets parse (interlock/box x point/hydroelastic)")


def run_stack(params, push_N=0.0, meshcat=None, T=2.0):
    builder = DiagramBuilder()
    plant, sg = AddMultibodyPlantSceneGraph(builder, time_step=5e-4)
    plant.set_discrete_contact_approximation(
        __import__("pydrake.multibody.plant", fromlist=["x"]).DiscreteContactApproximation.kLagged)
    parser = Parser(plant)
    (bp,) = parser.AddModelsFromString(generate_baseplate_sdf(8, 8, params), "sdf")
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("plate", bp))

    s24, s22 = BrickSpec(4, 2, "red"), BrickSpec(2, 2, "blue")
    i24, i22 = brick_info(s24, params), brick_info(s22, params)
    bricks = [  # (name, spec, info, gx, gy, level, yaw)
        ("A", s24, i24, 1, 1, 0, 0),
        ("B", s24, i24, 2, 1, 1, 0),    # offset by one stud
        ("C", s22, i22, 3, 1, 2, 90),   # rotated 2x2 on top
    ]
    for name, spec, *_ in bricks:
        add_brick(plant, spec, name=name, params=params, parser=parser)
    plant.Finalize()

    top_body = plant.GetBodyByName("brick", plant.GetModelInstanceByName("C"))
    pusher = builder.AddSystem(Pusher(top_body.index(), [push_N, 0, 0], t_on=T / 2))
    builder.Connect(pusher.get_output_port(), plant.get_applied_spatial_force_input_port())
    if meshcat:
        AddDefaultVisualization(builder, meshcat)
    diagram = builder.Build()
    sim = Simulator(diagram)
    ctx = plant.GetMyMutableContextFromRoot(sim.get_mutable_context())

    targets = {}
    for name, spec, info, gx, gy, lvl, yaw in bricks:
        X = grid_pose(info, gx, gy, lvl, yaw)
        targets[name] = X
        drop = RigidTransform(X.rotation(), X.translation() + [0, 0, 0.001 + 0.0005 * lvl])
        plant.SetFreeBodyPose(ctx, plant.GetBodyByName("brick", plant.GetModelInstanceByName(name)), drop)

    if meshcat:
        meshcat.StartRecording()
    sim.AdvanceTo(T / 2)
    settle = {}
    for name in targets:
        X = plant.EvalBodyPoseInWorld(ctx, plant.GetBodyByName("brick", plant.GetModelInstanceByName(name)))
        settle[name] = np.linalg.norm(X.translation() - targets[name].translation())
    sim.AdvanceTo(T)
    Xc = plant.EvalBodyPoseInWorld(ctx, top_body)
    push_disp = Xc.translation()[0] - targets["C"].translation()[0]
    if meshcat:
        meshcat.StopRecording(); meshcat.PublishRecording()
    return settle, push_disp


def test_stack():
    moved = {}
    for coll in ["interlock", "box"]:
        p = SimParams(collision=coll)
        settle, _ = run_stack(p)
        # Push with ~1.5x the top brick's friction-limited force.
        F = 1.5 * p.mu_static * brick_info(BrickSpec(2, 2), p).mass * 9.81
        moved[coll] = abs(run_stack(p, push_N=F)[1])
        errors = ", ".join(f"{k}={v*1e3:.2f}" for k, v in settle.items())
        print(f"{coll:9s} settle error (mm): {errors}"
              f"; a {F*1e3:.0f} mN push moves the top brick {moved[coll]*1e3:.2f} mm")
        assert coll == "box" or all(v < 2e-3 for v in settle.values())
    assert moved["interlock"] < 1e-3 < moved["box"]  # studs resist, a plain box slides


def _height_after_force(params, start_height, force_z):
    """Return the final height of a 2×2 brick relative to its seat, in meters.

    Start the brick at `start_height` meters above the seat. After 50 ms,
    apply `force_z` newtons (positive upward) for another 50 ms.
    """
    builder = DiagramBuilder()
    plant, _ = AddMultibodyPlantSceneGraph(builder, time_step=0.001)
    plant.set_discrete_contact_approximation(DiscreteContactApproximation.kLagged)
    parser = Parser(plant)
    (plate,) = parser.AddModelsFromString(generate_baseplate_sdf(2, 2, params), "sdf")
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("plate", plate))
    spec = BrickSpec(2, 2)
    brick = plant.GetBodyByName("brick", add_brick(plant, spec, params=params, parser=parser))
    plant.Finalize()

    pusher = builder.AddSystem(Pusher(brick.index(), [0, 0, force_z], t_on=0.05))
    builder.Connect(pusher.get_output_port(), plant.get_applied_spatial_force_input_port())
    diagram = builder.Build()
    sim = Simulator(diagram)
    context = plant.GetMyMutableContextFromRoot(sim.get_mutable_context())
    seat = grid_pose(brick_info(spec, params), 0, 0, 0).translation()
    plant.SetFreeBodyPose(context, brick, RigidTransform(seat + [0, 0, start_height]))
    sim.AdvanceTo(0.1)
    return plant.EvalBodyPoseInWorld(context, brick).translation()[2] - seat[2]


def test_press_fit():
    """With the README's realistic settings, a 2x2 needs ~4 N to seat or pull
    off, like a real one. A loose-fit brick comes off under a light pull."""
    loose = SimParams(point_stiffness=60_000)
    tight = SimParams(clearance_mm=-0.01, point_stiffness=60_000)
    stud_height = STUD_H_MM * tight.scale * 1e-3
    assert _height_after_force(tight, 0.004, -1.0) > 0.0001       # too light to seat
    assert abs(_height_after_force(tight, 0.004, -8.0)) < 0.0003  # seats
    assert abs(_height_after_force(tight, 0.0, 2.0)) < 0.0001     # holds
    assert _height_after_force(loose, 0.0, 0.5) > stud_height
    assert _height_after_force(tight, 0.0, 8.0) > stud_height     # pulls off


def test_grip_force():
    """The commanded squeeze grips a brick with at least 10 N per finger, so
    the fingers can seat and pull off press-fit bricks without slipping."""
    from pydrake.all import SchunkWsgPositionController
    from physical.arm import specifications as arm
    controller = SchunkWsgPositionController()
    context = controller.CreateDefaultContext()
    width = brick_info(BrickSpec(2, 2), SimParams()).width
    controller.get_desired_position_input_port().FixValue(context, [width - arm.FINGER_SQUEEZE])
    controller.get_force_limit_input_port().FixValue(context, [40.0])
    controller.get_state_input_port().FixValue(context, [-width / 2, width / 2, 0, 0])
    Simulator(controller, context).AdvanceTo(1.0)
    force = controller.get_generalized_force_output_port().Eval(context)
    assert min(abs(force)) >= 10.0


def test_point_stiffness_changes_pull_off():
    """Check that increasing point stiffness at fixed clearance resists pull-off.

    The same 2 N pull releases the softer fit and leaves the stiffer fit seated.
    """
    soft = SimParams(clearance_mm=-0.005, point_stiffness=30_000)
    stiff = SimParams(clearance_mm=-0.005, point_stiffness=300_000)
    assert _height_after_force(soft, 0.0, 2.0) > STUD_H_MM * soft.scale * 1e-3
    assert abs(_height_after_force(stiff, 0.0, 2.0)) < 0.0001
