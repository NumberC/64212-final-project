"""Experiments for the report. Everything is written under results/report/.

Check the test structures (once, or after changing the generator):
  uv run report.py settle      do they stand in Drake?            ~5 min
  uv run report.py overlap     are they new to PPO's training?    ~2 min

Run the sweeps (each can be stopped and restarted; finished runs are kept):
  uv run report.py clutter     4 to 12 bricks in a 6 x 6 area     minutes (rules only)
  uv run report.py density     8 bricks in 8 x 8 down to 5 x 5    minutes (rules only)
  uv run report.py noise       supply pose noise, in Drake        ~35 min

Make the figures and tables from whatever has been run:
  uv run report.py plot

How it works: see experiments/__init__.py.
"""

import argparse

from experiments import checks
from experiments.core import analysis, figures, runner
from experiments.core.jobs import PLANNERS
from experiments.sweeps import SWEEPS

TRAIN_LOG = runner.RESULTS.parent / "train.json"


def plot():
    rows_by_sweep = {name: checks.held_out(runner.load_rows(name)) for name in SWEEPS}
    rows_by_sweep = {name: rows for name, rows in rows_by_sweep.items() if rows}
    for name, rows in rows_by_sweep.items():
        crashed = [row for row in rows if row["crash"]]
        if crashed:
            print(f"{name}: {len(crashed)} run(s) crashed, e.g. {crashed[0]['crash']}")
    analysis.write_tables(SWEEPS, rows_by_sweep, runner.RESULTS / "tables")
    figures.draw_figures(SWEEPS, rows_by_sweep, TRAIN_LOG, runner.RESULTS / "figures")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    for name, sweep in SWEEPS.items():
        command = commands.add_parser(name, help=f"run the {name} sweep")
        command.add_argument("--seeds", type=int, help=f"structures per setting (default {sweep.seeds})")
        command.add_argument("--planners", nargs="+", choices=list(PLANNERS),
                             help=f"default: {' '.join(sweep.planners)}")
        command.add_argument("--workers", type=int, default=runner.DEFAULT_WORKERS)
        if not sweep.full_sim:
            command.add_argument("--full-sim", action="store_true", default=None,
                                 help="execute in Drake instead of checking by the rules (slow)")

    command = commands.add_parser("settle", help="check each test structure stands in Drake")
    command.add_argument("--seeds", type=int, default=10, help="structures per setting to check")
    command.add_argument("--workers", type=int, default=runner.DEFAULT_WORKERS)

    command = commands.add_parser("overlap", help="find test structures PPO trained on")
    command.add_argument("--training-seed", type=int, default=0, help="the --seed given to main.py train")
    command.add_argument("--workers", type=int, default=runner.DEFAULT_WORKERS)

    commands.add_parser("plot", help="figures and tables from the runs so far")
    args = parser.parse_args()

    if args.command in SWEEPS:
        sweep = SWEEPS[args.command].with_options(
            seeds=args.seeds, planners=args.planners, full_sim=getattr(args, "full_sim", None))
        runner.run_sweep(sweep, args.workers)
        plot()
    elif args.command == "settle":
        checks.settle(args.seeds, args.workers)
    elif args.command == "overlap":
        checks.overlap(args.training_seed, args.workers)
    else:
        plot()


if __name__ == "__main__":
    main()
