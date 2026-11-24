"""Experiments for the report: how each approach copes with clutter and with noise in the brick poses it is given.

Run them with report.py (see its help). Everything is written under results/report/.

The experiments themselves, here:

  sweeps.py      the sweeps (clutter, density, noise): which structures, which
                 planners, which noise levels
  checks.py      checks on the test structures themselves: do they stand in Drake
                 (settle), and are they disjoint from the structures PPO trained on
                 (overlap)

The machinery they run on, in core/ (in the order data flows):

  structures.py  the test structures: a StructureId (seed + generator settings)
                 always builds the same structure, so every planner sees the same
                 ones; and the pose noise added to the supply bricks
  jobs.py        the approaches compared (PLANNERS), a Job (one run) and a Sweep
                 (every planner on every structure at every noise level)
  runs.py        one job: plan one structure with one planner, check it by the rules,
                 optionally execute it in Drake, and record the result as a row
  runner.py      run a sweep's jobs in parallel; rows are saved as they finish and a
                 restarted sweep skips the jobs already done
  analysis.py    numbers from rows: success rates with confidence intervals, tables
  figures.py     plots of those numbers

To add a sweep along an existing x axis (bricks, density, noise), add it to
sweeps.py; a new kind of x axis also needs an entry in core/analysis.py X_AXES.
"""
