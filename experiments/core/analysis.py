"""Numbers from the sweeps' rows, and the tables in results/report/tables.

Rows are as runs.run_job records them; see runs.py for their fields.

Tables written by write_tables():
  <sweep>.csv    every metric in summarize(), per approach and x-axis value
  outcomes.csv   per sweep and approach, how runs ended: complete, dead-ended
                 under the rules, lost bricks in full sim, or crashed
  bricks.csv     full sim runs only: how often each kind of brick (shape, level,
                 grasp) ended up within tolerance, per approach
  balance.csv    per sweep and approach, how many plans came near tipping
  overview.tex   the headline numbers per approach, as a LaTeX table
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.core.jobs import PLANNERS

# How each sweep's x axis is read off a row: name -> (axis label, function row -> x value).
X_AXES = {
    "bricks": ("bricks in the structure",
               lambda row: row["bricks"]),
    "density": ("bricks per stud² of build area",
                lambda row: round(row["bricks"] / row["job"]["structure"]["patch"] ** 2, 3)),
    "noise": ("supply pose noise σ (mm)",
              lambda row: row["job"]["noise_mm"]),
}


######################################################################
## Statistics
######################################################################


def wilson_interval(successes: int, runs: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a success rate (the Wilson score interval).

    Unlike the textbook p ± 1.96 sqrt(p(1-p)/n), it stays inside [0, 1] and is
    not zero-width at 0% or 100%, which matters with tens of runs per point.

    Args:
        successes: how many runs succeeded.
        runs: how many runs there were.
        z: the normal quantile; 1.96 gives 95%.

    Returns:
        (low, high), both in [0, 1]; (nan, nan) if runs is 0.
    """
    if runs == 0:
        return math.nan, math.nan
    p = successes / runs
    denominator = 1 + z * z / runs
    middle = (p + z * z / (2 * runs)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / runs + z * z / (4 * runs * runs)) / denominator
    # In exact arithmetic low <= p <= high; the min/max undo floating-point
    # rounding (e.g. high = 0.9999999999999999 at p = 1), which would make an
    # error bar's length negative.
    return min(p, max(0.0, middle - half_width)), max(p, min(1.0, middle + half_width))


def bricks_placed(row: dict) -> int:
    """How many bricks a run placed.

    Args:
        row: a run's row.

    Returns:
        placed_in_full_sim if the run was simulated, else placed_by_rules.
    """
    return row["placed_in_full_sim"] if row["job"]["full_sim"] else row["placed_by_rules"]


def _mean(values) -> float:
    """Mean that skips missing values.

    Args:
        values: iterable of numbers or None.

    Returns:
        Mean of the numbers (float); nan if there are none.
    """
    numbers = [value for value in values if value is not None]
    return float(np.mean(numbers)) if numbers else math.nan


def summarize(rows: list[dict]) -> dict:
    """The metrics of a group of runs, e.g. one approach at one x-axis value.

    Args:
        rows: the group's rows (at least one).

    Returns:
        Dict with:
          runs                     how many runs
          success_rate             fraction that placed every brick
          success_low/high         95% Wilson interval of success_rate
          fraction_placed          mean fraction of bricks placed per run
          complete_by_rules        fraction whose plan placed every brick by the rules
          robot_seconds_per_brick  mean robot time per brick the plan places
          planning_seconds         mean planning time
          planning_seconds_max     longest planning time
          error_mm_median/q1/q3    median and quartiles of the placement error
                                   over every simulated placement (nan without full sim)
          crashes                  how many runs crashed
    """
    successes = sum(row["success"] for row in rows)
    low, high = wilson_interval(successes, len(rows))
    errors_mm = [step["error_mm"] for row in rows for step in row["steps"] if "error_mm" in step]
    return dict(
        runs=len(rows),
        success_rate=successes / len(rows),
        success_low=low,
        success_high=high,
        fraction_placed=_mean(bricks_placed(row) / row["bricks"] for row in rows),
        complete_by_rules=_mean(row["placed_by_rules"] == row["bricks"] for row in rows),
        robot_seconds_per_brick=_mean(row["robot_seconds"] / max(row["placed_by_rules"], 1)
                                      for row in rows if row["robot_seconds"] is not None),
        planning_seconds=_mean(row["planning_seconds"] for row in rows),
        planning_seconds_max=max((row["planning_seconds"] or 0 for row in rows), default=math.nan),
        error_mm_median=float(np.median(errors_mm)) if errors_mm else math.nan,
        error_mm_q1=float(np.percentile(errors_mm, 25)) if errors_mm else math.nan,
        error_mm_q3=float(np.percentile(errors_mm, 75)) if errors_mm else math.nan,
        crashes=sum(row["crash"] is not None for row in rows),
    )


def by_planner_and_x(rows: list[dict], x_axis: str) -> dict:
    """Group rows by approach, then by their value on a sweep's x axis.

    Args:
        rows: runs' rows.
        x_axis: a key of X_AXES ("bricks", "density" or "noise").

    Returns:
        {planner key: {x value: [rows]}}: planners in PLANNERS order (those
        with rows only), x values in increasing order.
    """
    x_of_row = X_AXES[x_axis][1]
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["job"]["planner"]][x_of_row(row)].append(row)
    return {planner: dict(sorted(groups[planner].items())) for planner in PLANNERS if planner in groups}


######################################################################
## Tables
######################################################################


def _write_csv(path: Path, header: list, lines: list):
    """Write a CSV, with floats rounded to 4 significant digits.

    Args:
        path: file to write; its folder is created if missing.
        header: column names.
        lines: one list of values per row.

    Returns:
        None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for line in lines:
            writer.writerow([f"{value:.4g}" if isinstance(value, float) else value for value in line])


def write_sweep_table(name: str, x_axis: str, rows: list[dict], folder: Path):
    """Write <folder>/<name>.csv: summarize() for every approach at every x value.

    Args:
        name: the table's name (the sweep's name).
        x_axis: the sweep's x axis, a key of X_AXES.
        rows: the sweep's rows.
        folder: where to write.

    Returns:
        None.
    """
    lines = []
    for planner, by_x in by_planner_and_x(rows, x_axis).items():
        for x, group in by_x.items():
            lines.append([planner, x, *summarize(group).values()])
    header = ["planner", x_axis, *summarize(rows).keys()]
    _write_csv(folder / f"{name}.csv", header, lines)


def write_outcomes_table(rows_by_sweep: dict, folder: Path):
    """Write <folder>/outcomes.csv: how runs ended, per sweep and approach.

    Columns: runs, complete, dead_end_by_rules (the plan stopped short; not
    counted for crashes), lost_bricks_in_full_sim (simulated runs where some
    brick the plan placed ended up off target; not counted for crashes),
    crashed. The columns after `runs` overlap: a run can dead-end under the
    rules and also lose a brick it did place.

    Args:
        rows_by_sweep: {sweep name: its rows}.
        folder: where to write.

    Returns:
        None.
    """
    lines = []
    for sweep, rows in rows_by_sweep.items():
        for planner in PLANNERS:
            mine = [row for row in rows if row["job"]["planner"] == planner]
            if not mine:
                continue
            not_crashed = [row for row in mine if not row["crash"]]
            simulated = [row for row in not_crashed if row["job"]["full_sim"]]
            lines.append([
                sweep, planner, len(mine),
                sum(row["success"] for row in mine),
                sum(row["placed_by_rules"] < row["bricks"] for row in not_crashed),
                sum(row["placed_in_full_sim"] < row["placed_by_rules"] for row in simulated),
                len(mine) - len(not_crashed),
            ])
    _write_csv(folder / "outcomes.csv",
               ["sweep", "planner", "runs", "complete", "dead_end_by_rules",
                "lost_bricks_in_full_sim", "crashed"], lines)


def write_bricks_table(rows_by_sweep: dict, folder: Path):
    """Write <folder>/bricks.csv: in full sim, how often each kind of brick ended up on target.

    Columns: planner, shape, level, grasp, placed (within tolerance), handled
    (attempted), fraction (placed / handled). Only simulated placements count.

    Args:
        rows_by_sweep: {sweep name: its rows}.
        folder: where to write.

    Returns:
        None.
    """
    counts = defaultdict(lambda: [0, 0])  # (planner, shape, level, grasp) -> [placed, handled]
    for rows in rows_by_sweep.values():
        for row in rows:
            for step in row["steps"]:
                if "placed" in step:  # only simulated steps have it
                    kind = (row["job"]["planner"], step["shape"], step["level"], step["grasp"])
                    counts[kind][0] += step["placed"]
                    counts[kind][1] += 1
    lines = [[*kind, placed, handled, placed / handled]
             for kind, (placed, handled) in sorted(counts.items())]
    _write_csv(folder / "bricks.csv",
               ["planner", "shape", "level", "grasp", "placed", "handled", "fraction"], lines)


def write_balance_table(rows_by_sweep: dict, folder: Path):
    """Write <folder>/balance.csv: how close plans came to tipping, per sweep and approach.

    Uses each row's balance_margin (see runs.py). Columns: plans, tipping
    (margin < 0: some load's center of mass left its support), under_half_stud,
    under_one_stud, smallest_margin. The finished structures all have at least
    build_task.SUPPORT_MARGIN; a plan only has to pass BuildEnv's looser
    support rule at each step, so it can pass closer to the edge on the way.

    Args:
        rows_by_sweep: {sweep name: its rows}.
        folder: where to write.

    Returns:
        None.
    """
    lines = []
    for sweep, rows in rows_by_sweep.items():
        for planner in PLANNERS:
            margins = [row["balance_margin"] for row in rows
                       if row["job"]["planner"] == planner and row["balance_margin"] is not None]
            if margins:
                lines.append([sweep, planner, len(margins),
                              sum(margin < 0 for margin in margins),
                              sum(margin < 0.5 for margin in margins),
                              sum(margin < 1.0 for margin in margins),
                              min(margins)])
    _write_csv(folder / "balance.csv",
               ["sweep", "planner", "plans", "tipping", "under_half_stud", "under_one_stud",
                "smallest_margin"], lines)


def write_overview_table(rows_by_sweep: dict, folder: Path):
    """Write <folder>/overview.tex: one LaTeX table row per approach.

    Columns: success by the rules (clutter sweep, all brick counts pooled),
    success in full sim (noise sweep at zero noise), fraction of bricks placed
    in full sim, robot seconds per brick, planning seconds. Success rates show
    their 95% Wilson interval in brackets; "--" where there are no runs.

    Args:
        rows_by_sweep: {sweep name: its rows}.
        folder: where to write.

    Returns:
        None.
    """
    by_rules = rows_by_sweep.get("clutter", [])
    in_full_sim = [row for row in rows_by_sweep.get("noise", []) if row["job"]["noise_mm"] == 0]

    def success_cell(rows: list[dict]) -> str:
        """e.g. "72% [58%, 83%]", or "--" for no runs."""
        if not rows:
            return "--"
        s = summarize(rows)
        return f"{s['success_rate']:.0%} [{s['success_low']:.0%}, {s['success_high']:.0%}]"

    def structure_count(rows: list[dict]) -> int:
        return len({row["job"]["structure"]["seed"] for row in rows})

    lines = []
    for planner, label in PLANNERS.items():
        rules = [row for row in by_rules if row["job"]["planner"] == planner]
        full_sim = [row for row in in_full_sim if row["job"]["planner"] == planner]
        if not rules and not full_sim:
            continue
        timing = summarize(rules or full_sim)
        placed = f"{summarize(full_sim)['fraction_placed']:.0%}" if full_sim else "--"
        cells = [label, success_cell(rules), success_cell(full_sim), placed,
                 f"{timing['robot_seconds_per_brick']:.1f}", f"{timing['planning_seconds']:.2f}"]
        lines.append(" & ".join(cells).replace("%", r"\%") + r" \\")

    tex = [
        r"\begin{tabular}{lccccc}", r"\toprule",
        r"Approach & Success (rules) & Success (full sim) & Bricks placed (full sim) & "
        r"Robot s/brick & Planning s \\",
        r"\midrule", *lines, r"\bottomrule", r"\end{tabular}",
        f"% rules: clutter sweep, {structure_count(by_rules)} structures per brick count, pooled.",
        f"% full sim: noise sweep at 0 mm, {structure_count(in_full_sim)} structures. "
        "Brackets: 95% Wilson interval.",
    ]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "overview.tex").write_text("\n".join(tex) + "\n")


def write_tables(sweeps: dict, rows_by_sweep: dict, folder: Path):
    """Write every table.

    Args:
        sweeps: {sweep name: jobs.Sweep}, for each sweep's x axis.
        rows_by_sweep: {sweep name: its rows}; sweeps without rows are skipped.
        folder: where to write (results/report/tables).

    Returns:
        None.
    """
    for name, rows in rows_by_sweep.items():
        if rows:
            write_sweep_table(name, sweeps[name].x_axis, rows, folder)
    write_outcomes_table(rows_by_sweep, folder)
    write_bricks_table(rows_by_sweep, folder)
    write_balance_table(rows_by_sweep, folder)
    write_overview_table(rows_by_sweep, folder)
    print(f"wrote tables to {folder}")
