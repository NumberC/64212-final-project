"""One job: one planner on one structure, recorded as a row.

A run has three stages:
  1. plan       the planner plans the structure, given the supply bricks' poses
                with the job's noise added (exact when the noise is 0)
  2. rules      BuildEnv's rules say how many bricks the plan places; we also
                measure how close the build comes to tipping
  3. full sim   (full-sim jobs only) Drake executes the plan, and we measure
                how far each brick ends up from its target

A row is a plain dict, so it can be saved as JSON. Its fields:

  job                 the Job, as a dict
  bricks, levels      how many bricks and levels the structure has
  placed_by_rules     bricks in the plan; BuildEnv's rules say each can be placed.
                      Fewer than `bricks` means the planner's order dead-ended.
  placed_in_full_sim  bricks within evaluation.TOLERANCE of their target after
                      Drake executes the plan (None when not simulated)
  success             True if every brick was placed: in the full sim if
                      simulated, else by the rules
  balance_margin      how close the build came to tipping, in studs: the smallest
                      build_task.stability_margin over the states after each step.
                      Negative means some load's center of mass left its support.
  robot_seconds       how long the robot takes to execute the plan
  planning_seconds    how long the planner took to make it
  steps               one dict per placement, in plan order: step, brick (index),
                      shape ("4x2"), level, rotation and grasp ("short"/"long");
                      in a full sim also error_mm, error_deg and placed (bool)
  crash               "ExceptionType: message" if planning or simulation raised, else None
  sim_params          the brick simulation parameters (lego.PARAMS) in effect
"""

import dataclasses
import time

from experiments.core.structures import noisy_supply_poses, pose_errors
from experiments.core.jobs import Job


def run_job(job: Job) -> dict:
    """Run one job from start to finish.

    A crash (e.g. no inverse kinematics solution for a gripper pose) fails
    the run but does not raise: it is recorded in the row, so a sweep keeps going.

    Args:
        job: the planner, structure, noise level and whether to use full sim.

    Returns:
        The run's row; see this module's docstring for its fields.
    """
    from physical.lego import specifications as lego

    structure = job.structure.build()
    row = dict(
        job=dataclasses.asdict(job),
        bricks=len(structure),
        levels=1 + max(brick[5] for brick in structure),
        placed_by_rules=0,
        placed_in_full_sim=0 if job.full_sim else None,
        success=False,
        balance_margin=None,
        robot_seconds=None,
        planning_seconds=None,
        steps=[],
        crash=None,
        sim_params=dataclasses.asdict(lego.PARAMS),
    )
    try:
        plan = _plan(job, structure, row)
        _check_by_rules(structure, plan, row)
        if job.full_sim:
            _execute_in_drake(structure, plan, row)
    except Exception as error:
        row["crash"] = f"{type(error).__name__}: {str(error).splitlines()[0]}"
        if job.full_sim:
            row["placed_in_full_sim"] = 0  # an unexecutable plan places nothing

    placed = row["placed_in_full_sim"] if job.full_sim else row["placed_by_rules"]
    row["success"] = row["crash"] is None and placed == row["bricks"]
    return row


def _plan(job: Job, structure: list, row: dict):
    """Stage 1: plan the structure, given supply poses with the job's noise added.

    Args:
        job: whose planner, structure and noise level to use.
        structure: the job's structure, already built from job.structure.
        row: the run's row; planning_seconds and robot_seconds are filled in.

    Returns:
        The planner's build_task.Plan (its order and gripper waypoints).
    """
    from planners import PLANNERS

    errors = pose_errors(job.structure, len(structure), job.noise_mm, job.noise_deg)
    start = time.perf_counter()
    with noisy_supply_poses(structure, errors):
        plan = PLANNERS[job.planner](structure, seed=job.structure.seed)
    row["planning_seconds"] = time.perf_counter() - start
    row["robot_seconds"] = plan.seconds
    return plan


def _check_by_rules(structure: list, plan, row: dict):
    """Stage 2: record what the plan places, step by step, and how close it comes to tipping.

    Args:
        structure: list of bricks (W, L, x, y, rotation, level, color).
        plan: the build_task.Plan from stage 1.
        row: the run's row; placed_by_rules, steps and balance_margin are filled in.

    Returns:
        None.
    """
    from planners import build_task

    row["placed_by_rules"] = len(plan.order)
    for step, (brick, axis) in enumerate(plan.order):
        W, L, _, _, rotation, level, _ = structure[brick]
        row["steps"].append(dict(step=step, brick=brick, shape=f"{W}x{L}", level=level,
                                 rotation=rotation, grasp=build_task.AXES[axis]))

    # The structure as it stands after each step: the first brick, the first two, ...
    built_after_each_step = [[structure[brick] for brick, _ in plan.order[:k]]
                             for k in range(1, len(plan.order) + 1)]
    margins = [build_task.stability_margin(built) for built in built_after_each_step]
    row["balance_margin"] = min(margins, default=None)


def _execute_in_drake(structure: list, plan, row: dict):
    """Stage 3: simulate the plan and measure where each brick ended up.

    Args:
        structure: list of bricks (W, L, x, y, rotation, level, color).
        plan: the build_task.Plan from stage 1.
        row: the run's row; each step gains error_mm, error_deg and placed,
            and placed_in_full_sim is filled in.

    Returns:
        None.
    """
    import evaluation

    tolerance_mm, tolerance_deg = evaluation.TOLERANCE
    # simulate_plan returns one (mm, degrees) error per step, in plan order.
    for step, (mm, deg) in zip(row["steps"], evaluation.simulate_plan(structure, plan)):
        step.update(error_mm=mm, error_deg=deg,
                    placed=bool(mm <= tolerance_mm and deg <= tolerance_deg))
    row["placed_in_full_sim"] = sum(step["placed"] for step in row["steps"])
