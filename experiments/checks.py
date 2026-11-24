"""Checks on the test structures themselves, before any planner touches them.

settle   Is each structure physically stable? Spawn it already built in Drake,
         with the arm parked out of the way, let it stand a few seconds, and
         check that every brick stays within evaluation.TOLERANCE of where it
         was put. Results: results/report/settle.json.

overlap  Is each structure new to PPO? Training draws its structures from
         seeded random streams; replay those streams and look for every test
         structure among them. Results: results/report/train_overlap.json.
         held_out() then leaves those structures out of the analysis.
"""

import inspect
import json
import time

import numpy as np

from experiments.core.runner import DEFAULT_WORKERS, RESULTS, in_parallel
from experiments.core.structures import StructureId, as_set, save_csv
from experiments.sweeps import all_test_structures

SETTLE_SECONDS = 3.0                         # how long each structure stands in Drake
SETTLE_FILE = RESULTS / "settle.json"
OVERLAP_FILE = RESULTS / "train_overlap.json"
STRUCTURE_FOLDER = RESULTS / "structures"    # the structures as CSVs, written by settle


######################################################################
## settle
######################################################################


def settle_one(structure_id: StructureId) -> dict:
    """Let one structure stand in Drake and measure how far each brick moves.

    Args:
        structure_id: the structure to check.

    Returns:
        Dict with:
          structure   the structure's name
          bricks      how many bricks it has
          stands      True if every brick stayed within evaluation.TOLERANCE
          moved_mm    per brick, how far it moved (mm)
          turned_deg  per brick, how far it turned (degrees)
    """
    import evaluation
    from physical.lego import brick_models
    from simulation import scene

    structure = structure_id.build()
    system = scene.build_diagram(scene.make_scenario(structure, state="goal"))
    simulator = scene.simulate(system, SETTLE_SECONDS)
    plant = system.GetSubsystemByName("station").GetSubsystemByName("plant")
    context = plant.GetMyContextFromRoot(simulator.get_context())

    moved_mm, turned_deg = [], []
    for i, brick in enumerate(structure):
        body = plant.GetBodyByName("brick", plant.GetModelInstanceByName(f"lego_{i}"))
        X_now = plant.EvalBodyPoseInWorld(context, body)
        X_placed = brick_models.world_pose(*brick[:6])
        moved_mm.append(1000 * float(np.linalg.norm(X_now.translation() - X_placed.translation())))
        rotation_between = X_placed.rotation().inverse() @ X_now.rotation()
        turned_deg.append(float(np.degrees(rotation_between.ToAngleAxis().angle())))

    tolerance_mm, tolerance_deg = evaluation.TOLERANCE
    return dict(structure=structure_id.name, bricks=len(structure),
                stands=max(moved_mm) <= tolerance_mm and max(turned_deg) <= tolerance_deg,
                moved_mm=moved_mm, turned_deg=turned_deg)


def settle(seeds_per_setting: int = 10, workers: int = DEFAULT_WORKERS):
    """Save the sweeps' structures as CSVs, and check that each one stands in Drake.

    Prints one line per structure as it finishes, then how many stand.

    Args:
        seeds_per_setting: check the structures with seeds 0 .. seeds_per_setting - 1
            of every sweep setting.
        workers: how many structures to simulate at once.

    Returns:
        None; writes STRUCTURE_FOLDER/<name>.csv for each structure, and
        SETTLE_FILE with one settle_one() result per structure.
    """
    structures = [s for s in all_test_structures() if s.seed < seeds_per_setting]
    for structure_id in structures:
        save_csv(structure_id, STRUCTURE_FOLDER)
    print(f"saved {len(structures)} structures to {STRUCTURE_FOLDER}; "
          f"letting each stand {SETTLE_SECONDS:g} s in Drake")

    results = []
    for result in in_parallel(settle_one, structures, workers):
        results.append(result)
        verdict = "stands" if result["stands"] else "MOVES"
        print(f"[{len(results)}/{len(structures)}] {result['structure']}: {verdict} "
              f"(worst {max(result['moved_mm']):.2f} mm, {max(result['turned_deg']):.1f} deg)",
              flush=True)
    SETTLE_FILE.write_text(json.dumps(results, indent=1) + "\n")

    moving = [result["structure"] for result in results if not result["stands"]]
    print(f"\n{len(results) - len(moving)} of {len(results)} structures stand")
    for name in moving:
        print(f"  moves: {name}")


######################################################################
## overlap
######################################################################


def _draw_stream(stream: tuple) -> tuple:
    """Replay one of train.py's random streams of structures.

    Args:
        stream: (set name, seed, count): which training set, the seed of its
            numpy stream, and how many structures it draws.

    Returns:
        (set name, list of structures in as_set() form, in the order drawn).
    """
    from planners import build_task

    name, seed, count = stream
    rng = np.random.default_rng(seed)
    return name, [as_set(build_task.generate_random_final_configuration(rng)) for _ in range(count)]


def training_structures(training_seed: int = 0, workers: int = DEFAULT_WORKERS) -> dict[str, set]:
    """Every structure that `main.py train --seed training_seed` draws.

    train.py draws each set from its own numpy stream, seeded
    train.SEEDS[name] + training_seed and used for nothing else, so replaying
    the stream gives exactly the structures training saw.

    Args:
        training_seed: the --seed the checkpoints were trained with.
        workers: how many streams to replay at once.

    Returns:
        {set name: set of structures in as_set() form}, for the sets
        "train" (behavior cloning), "monitor", "test" and "ppo". The counts
        mirror train.train_all (2000 / 200 / 500) and the defaults of train.ppo
        (batches x episodes per batch).
    """
    from planners.ppo import train

    ppo_defaults = inspect.signature(train.ppo).parameters
    counts = dict(train=2000, monitor=200, test=500,
                  ppo=ppo_defaults["batches"].default * ppo_defaults["episodes"].default)
    streams = [(name, train.SEEDS[name] + training_seed, count) for name, count in counts.items()]
    return {name: set(drawn) for name, drawn in in_parallel(_draw_stream, streams, workers)}


def overlap(training_seed: int = 0, workers: int = DEFAULT_WORKERS):
    """Find the test structures PPO also saw in training, and save the list.

    Prints how many were found and which.

    Args:
        training_seed: the --seed the checkpoints were trained with.
        workers: how many training streams to replay at once.

    Returns:
        None; writes OVERLAP_FILE with the training seed, the size of each
        training set, the names of all structures checked, and
        {structure name: [training sets it appears in]} for those found.
    """
    start = time.perf_counter()
    print("replaying the structure streams of the training run...", flush=True)
    seen_in_training = training_structures(training_seed, workers)

    tested = all_test_structures()
    in_training = {}
    for structure_id in tested:
        structure = as_set(structure_id.build())
        sets = [name for name, structures in seen_in_training.items() if structure in structures]
        if sets:
            in_training[structure_id.name] = sets

    RESULTS.mkdir(parents=True, exist_ok=True)
    OVERLAP_FILE.write_text(json.dumps(dict(
        training_seed=training_seed,
        training_set_sizes={name: len(structures) for name, structures in seen_in_training.items()},
        checked=[structure_id.name for structure_id in tested],
        in_training=in_training), indent=1) + "\n")

    print(f"{len(in_training)} of {len(tested)} test structures also appear in training "
          f"({time.perf_counter() - start:.0f} s)")
    for name, sets in in_training.items():
        print(f"  {name}: in {', '.join(sets)}; left out of the analysis")


def held_out(rows: list[dict]) -> list[dict]:
    """Drop the runs on structures PPO trained on, per the last `overlap`.

    Prints a warning if `overlap` has not been run, or if some rows use
    structures it did not check (they are kept).

    Args:
        rows: runs' rows (see core/runs.py).

    Returns:
        The rows whose structure is not in OVERLAP_FILE's list, in the same order.
        All rows if `overlap` has not been run.
    """
    if not OVERLAP_FILE.exists():
        print("warning: `report.py overlap` has not been run; rows are not checked against training")
        return rows
    log = json.loads(OVERLAP_FILE.read_text())
    checked, in_training = set(log["checked"]), set(log["in_training"])

    def structure_name(row: dict) -> str:
        return StructureId(**row["job"]["structure"]).name

    unchecked = {structure_name(row) for row in rows} - checked
    if unchecked:
        print(f"warning: {len(unchecked)} structure(s) were not checked by `overlap` "
              f"(settings or seeds beyond the defaults in sweeps.py); they are kept")
    kept = [row for row in rows if structure_name(row) not in in_training]
    if len(kept) < len(rows):
        print(f"left out {len(rows) - len(kept)} run(s) on structures PPO trained on")
    return kept
