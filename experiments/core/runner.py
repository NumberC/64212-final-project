"""Running jobs in parallel, and saving and loading their rows.

A sweep's rows go to results/report/<sweep>.jsonl, one JSON object per line,
appended the moment each run finishes. A job whose row is already in the file
is skipped, so a long sweep can be stopped and restarted without losing work.
"""

import dataclasses
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results" / "report"  # <repo>/results/report
DEFAULT_WORKERS = max(1, (os.cpu_count() or 2) - 1)  # leave one core for everything else


######################################################################
## Saving and loading rows
######################################################################


def rows_file(sweep_name: str) -> Path:
    """Where a sweep's rows are saved.

    Args:
        sweep_name: e.g. "clutter".

    Returns:
        results/report/<sweep_name>.jsonl (it may not exist yet).
    """
    return RESULTS / f"{sweep_name}.jsonl"


def load_rows(sweep_name: str) -> list[dict]:
    """Every row a sweep has saved so far.

    Args:
        sweep_name: e.g. "clutter".

    Returns:
        List of rows (see runs.py for their fields); empty if the sweep has
        never been run.
    """
    path = rows_file(sweep_name)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def job_key(job_as_dict: dict) -> str:
    """A string that is equal for equal jobs, for telling which jobs are done.

    Args:
        job_as_dict: a Job as dataclasses.asdict gives it (as stored in row["job"]).

    Returns:
        The job as JSON with sorted keys.
    """
    return json.dumps(job_as_dict, sort_keys=True)


######################################################################
## Running in parallel
######################################################################


def _set_up_worker():
    """Run once in each worker process when it starts.

    Each worker writes its brick model files into its own folder, so no
    process rewrites a file while another one is reading it.

    Returns:
        None.
    """
    from physical.lego import specifications as lego

    lego.GENERATED = lego.GENERATED / f"worker_{os.getpid()}"


def in_parallel(function, items: list, workers: int = DEFAULT_WORKERS):
    """Call a function on every item, several at once, in separate processes.

    Args:
        function: a module-level function of one argument (it is sent to the
            worker processes, so it can't be a lambda or nested function).
        items: the arguments, one call each.
        workers: how many processes run at once.

    Yields:
        function(item) for every item, in the order the calls finish (not the
        order of `items`).
    """
    # "spawn" starts each worker fresh, which Drake needs (forking it is unsafe).
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                             initializer=_set_up_worker) as pool:
        futures = [pool.submit(function, item) for item in items]
        for future in as_completed(futures):
            yield future.result()


def run_sweep(sweep, workers: int = DEFAULT_WORKERS):
    """Run every job of a sweep that has no saved row yet, saving each row as it finishes.

    Prints one progress line per finished run, with an estimate of the time left.

    Args:
        sweep: a jobs.Sweep.
        workers: how many runs at once.

    Returns:
        None; the rows are appended to rows_file(sweep.name).
    """
    from experiments.core.runs import run_job

    done = {job_key(row["job"]) for row in load_rows(sweep.name)}
    todo = [job for job in sweep.jobs() if job_key(dataclasses.asdict(job)) not in done]
    print(f"{sweep.name}: {len(done)} runs already saved, {len(todo)} to go, {workers} at a time")
    if not todo:
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with rows_file(sweep.name).open("a") as file:
        for finished, row in enumerate(in_parallel(run_job, todo, workers), start=1):
            file.write(json.dumps(row) + "\n")
            file.flush()  # on disk now, so stopping the sweep loses nothing finished
            seconds_per_run = (time.perf_counter() - start) / finished
            minutes_left = seconds_per_run * (len(todo) - finished) / 60
            print(f"[{finished}/{len(todo)}, ~{minutes_left:.0f} min left] {describe(row)}", flush=True)


def describe(row: dict) -> str:
    """A one-line summary of a run, for progress output.

    Args:
        row: a run's row (see runs.py).

    Returns:
        e.g. "ppo      bricks4-10_patch6_seed3 noise 2 mm: 6/6 by rules, 5/6 in full sim".
    """
    from experiments.core.structures import StructureId

    job = row["job"]
    what = f"{job['planner']:8s} {StructureId(**job['structure']).name}"
    if job["noise_mm"]:
        what += f" noise {job['noise_mm']:g} mm"
    result = f"{row['placed_by_rules']}/{row['bricks']} by rules"
    if row["placed_in_full_sim"] is not None:
        result += f", {row['placed_in_full_sim']}/{row['bricks']} in full sim"
    if row["crash"]:
        result += f"  [crashed: {row['crash']}]"
    return f"{what}: {result}"
