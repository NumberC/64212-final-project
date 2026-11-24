"""Figures for the report, saved as PNG in results/report/figures.

Figures written by draw_figures():
  <sweep>.png             three panels along the sweep: structures completed,
                          fraction of bricks placed, and planning time (or, with
                          full sim, placement error)
  <sweep>_robot_time.png  robot seconds per placed brick along the sweep
  fidelity.png            on the same runs with no noise: completed by the rules
                          vs completed in Drake
  training.png            BC's agreement with its teacher; PPO's learning curve

A sweep run both with and without full sim (clutter --full-sim) gets a second
set of figures, suffixed _full_sim.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files; never open a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from experiments.core.analysis import X_AXES, by_planner_and_x, summarize
from experiments.core.jobs import PLANNERS

# One color and marker per approach, the same in every figure.
COLORS = {"scripted": "#7f7f7f", "cloned": "#9467bd", "ppo": "#1f77b4", "rrt": "#d62728"}
MARKERS = {"scripted": "s", "cloned": "v", "ppo": "o", "rrt": "^"}

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False,
    "savefig.bbox": "tight", "figure.dpi": 150,
})


######################################################################
## Helpers
######################################################################


def _save(fig, folder: Path, name: str):
    """Save a figure as <folder>/<name>.png and close it.

    Args:
        fig: the matplotlib Figure.
        folder: where to save; created if missing.
        name: file name without extension.

    Returns:
        None.
    """
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)
    print(f"wrote {folder / name}.png")


def _plot_lines(ax, groups: dict, metric: str, band: tuple = None, spread: float = 0.0):
    """Draw one line per approach: a summarize() metric at each x value.

    Args:
        ax: the matplotlib Axes to draw on.
        groups: {planner: {x value: [rows]}}, from analysis.by_planner_and_x.
        metric: a key of summarize()'s result, e.g. "success_rate".
        band: optional (low metric, high metric), e.g. ("success_low",
            "success_high"), drawn as error bars.
        spread: how far apart along x to shift the approaches, so their
            error bars don't sit on top of each other (0 for no shift).

    Returns:
        None.
    """
    for k, (planner, by_x) in enumerate(groups.items()):
        shift = spread * (k - (len(groups) - 1) / 2)  # centered around the true x
        xs = np.array(list(by_x), dtype=float) + shift
        stats = [summarize(rows) for rows in by_x.values()]
        ys = np.array([s[metric] for s in stats])
        style = dict(color=COLORS[planner], marker=MARKERS[planner], ms=4, lw=1.5,
                     label=PLANNERS[planner])
        if band:
            below = ys - [s[band[0]] for s in stats]
            above = np.array([s[band[1]] for s in stats]) - ys
            ax.errorbar(xs, ys, yerr=[below, above], capsize=2, **style)
        else:
            ax.plot(xs, ys, **style)


def _note_runs(ax, groups: dict):
    """Write, small, in the top-right corner, how many runs each point averages.

    Args:
        ax: the matplotlib Axes to write on.
        groups: {planner: {x value: [rows]}}, as drawn on `ax`.

    Returns:
        None.
    """
    counts = sorted({len(rows) for by_x in groups.values() for rows in by_x.values()})
    if len(counts) == 1:
        text = f"{counts[0]} runs per point"
    else:
        text = f"{counts[0]}–{counts[-1]} runs per point"
    ax.text(1, 1.02, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="0.4")


######################################################################
## Figures
######################################################################


def plot_sweep(name: str, sweep, rows: list[dict], folder: Path):
    """Draw <name>.png (three panels) and <name>_robot_time.png for one sweep.

    Args:
        name: file name to use, e.g. "clutter" or "clutter_full_sim".
        sweep: the jobs.Sweep, for its x axis and noise settings.
        rows: the sweep's rows; all simulated, or all checked by the rules only.
        folder: where to save.

    Returns:
        None.
    """
    groups = by_planner_and_x(rows, sweep.x_axis)
    x_label = X_AXES[sweep.x_axis][0]
    if sweep.x_axis == "noise":
        x_label += f"\nyaw σ = {sweep.yaw_deg_per_mm:g}° per mm"
    spread = {"bricks": 0.12, "density": 0.002, "noise": 0.04}[sweep.x_axis]  # ~ x spacing / 15
    full_sim = rows[0]["job"]["full_sim"]

    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(10, 2.9), layout="constrained")
    _plot_lines(left, groups, "success_rate", band=("success_low", "success_high"), spread=spread)
    left.set(ylabel="structures completed\n(95% interval)", ylim=(-0.03, 1.03))
    _plot_lines(middle, groups, "fraction_placed")
    middle.set(ylabel="fraction of bricks placed", ylim=(None, 1.01))
    if full_sim:
        import evaluation

        _plot_lines(right, groups, "error_mm_median", band=("error_mm_q1", "error_mm_q3"), spread=spread)
        right.axhline(evaluation.TOLERANCE[0], color="k", ls=":", lw=1)
        right.set_yscale("symlog", linthresh=1)  # linear below 1 mm, logarithmic above
        right.set(ylabel="placement error (mm)\nmedian, quartiles; dotted: tolerance", ylim=(0, None))
    else:
        _plot_lines(right, groups, "planning_seconds")
        right.set(ylabel="planning time (s)", yscale="log")
    for ax in (left, middle, right):
        ax.set_xlabel(x_label, fontsize=8)
    left.legend(fontsize=7)
    _note_runs(right, groups)
    fig.suptitle("executed in Drake" if full_sim else "checked by the rules (no full sim)", fontsize=9)
    _save(fig, folder, name)

    fig, ax = plt.subplots(figsize=(3.4, 2.6), layout="constrained")
    _plot_lines(ax, groups, "robot_seconds_per_brick")
    ax.set(xlabel=x_label, ylabel="robot time per placed brick (s)")
    ax.legend(fontsize=7)
    _save(fig, folder, f"{name}_robot_time")


def plot_fidelity(noise_rows: list[dict], folder: Path):
    """Draw fidelity.png: how many structures each approach completes by the
    rules (pale bar) and in Drake (solid bar), on the same runs with no noise.

    Each bar is labelled with its count (e.g. "7/10"), so a bar at zero still
    reads as one. The solid bar's black line is its 95% Wilson interval.

    Args:
        noise_rows: the noise sweep's rows; only those at 0 mm are used.
        folder: where to save.

    Returns:
        None; draws nothing if there are no zero-noise rows.
    """
    rows = [row for row in noise_rows if row["job"]["noise_mm"] == 0]
    if not rows:
        return
    planners = [planner for planner in PLANNERS if any(row["job"]["planner"] == planner for row in rows)]
    fig, ax = plt.subplots(figsize=(3.6, 2.6), layout="constrained")
    width = 0.38
    for k, planner in enumerate(planners):
        mine = [row for row in rows if row["job"]["planner"] == planner]
        runs = len(mine)
        complete_by_rules = sum(row["placed_by_rules"] == row["bricks"] for row in mine)
        complete_in_drake = sum(row["success"] for row in mine)
        s = summarize(mine)

        ax.bar(k - width / 2, complete_by_rules / runs, width, color=COLORS[planner], alpha=0.4)
        ax.bar(k + width / 2, complete_in_drake / runs, width, color=COLORS[planner])
        rate = complete_in_drake / runs
        ax.errorbar(k + width / 2, rate, color="k", lw=1, capsize=2,
                    yerr=[[rate - s["success_low"]], [s["success_high"] - rate]])
        # count labels: above the pale bar, and above the solid bar's error bar
        for dx, count, top in ((-width / 2, complete_by_rules, complete_by_rules / runs),
                               (width / 2, complete_in_drake, s["success_high"])):
            ax.text(k + dx, top + 0.02, f"{count}/{runs}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(range(len(planners)), [PLANNERS[planner] for planner in planners], fontsize=7)
    ax.set(ylabel="structures completed", ylim=(0, 1.15))
    ax.legend(handles=[Patch(color="0.6", alpha=0.4, label="by the rules"),
                       Patch(color="0.3", label="in Drake")], fontsize=7, loc="upper left")
    _save(fig, folder, "fidelity")


def plot_training(log_path: Path, folder: Path):
    """Draw training.png from the training log.

    Left: BC's agreement with the scripted teacher on held-out structures,
    per epoch. Right: PPO's completion rate on the monitoring set per batch,
    with each approach's final completion rate on the test set as dashed lines.

    Args:
        log_path: results/train.json, written by `main.py train`.
        folder: where to save.

    Returns:
        None; draws nothing if the log does not exist.
    """
    if not log_path.exists():
        return
    log = json.loads(log_path.read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(7, 2.6), layout="constrained")

    bc_history = log["bc"]["history"]
    left.plot([h["epoch"] for h in bc_history], [h["accuracy"] for h in bc_history],
              color=COLORS["cloned"])
    left.set(xlabel="BC epoch", ylabel="agreement with the scripted\nteacher (held out)", ylim=(None, 1.0))

    ppo_history = log["ppo"]
    right.plot([h["batch"] for h in ppo_history], [h["completion"] for h in ppo_history],
               color=COLORS["ppo"], label="BC + PPO, monitoring set")
    names_in_older_logs = {"scripted": "teacher", "cloned": "bc", "ppo": "ppo"}
    for planner in ("scripted", "cloned", "ppo"):
        key = planner if planner in log["test"] else names_in_older_logs[planner]
        right.axhline(log["test"][key]["completion"], color=COLORS[planner], ls="--", lw=1,
                      label=f"{PLANNERS[planner]}, test set")
    right.set(xlabel="PPO batch", ylabel="structures completed\n(by the rules)", ylim=(0, 1.02))
    right.legend(fontsize=7, loc="lower right")
    _save(fig, folder, "training")


def draw_figures(sweeps: dict, rows_by_sweep: dict, train_log: Path, folder: Path):
    """Draw every figure.

    Args:
        sweeps: {sweep name: jobs.Sweep}.
        rows_by_sweep: {sweep name: its rows}; sweeps without rows are skipped.
        train_log: results/train.json.
        folder: where to save (results/report/figures).

    Returns:
        None.
    """
    for name, rows in rows_by_sweep.items():
        for full_sim in (False, True):
            subset = [row for row in rows if row["job"]["full_sim"] == full_sim]
            if subset:
                # A full sim run of a sweep that is normally rules-only gets its own files.
                suffix = "_full_sim" if full_sim and not sweeps[name].full_sim else ""
                plot_sweep(name + suffix, sweeps[name], subset, folder)
    plot_fidelity(rows_by_sweep.get("noise", []), folder)
    plot_training(train_log, folder)
