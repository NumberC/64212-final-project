# 6.4212 Final Project

## Setup

[uv](https://docs.astral.sh/uv/) is required. run:

```sh
uv sync          # creates .venv with the locked dependencies
uv run pytest    # optional: about 10 s
```

## Sample Commands

to view a final configuration, run:

```sh
uv run main.py view --final-configuration twoLayerWall
uv run main.py view --final-configuration twoLayerWall --state goal
```

to run a policy, run:

```sh
uv run main.py run --planner rrt --final-configuration twoLayerWall
uv run main.py run --planner ppo --final-configuration twoLayerWall --meshcat
uv run main.py run --planner rrt --final-configuration twoLayerWall --runs 10 --seed 0
```

to directly compare policies, run:
```sh
uv run main.py run --planner ppo rrt scripted --final-configuration random --runs 100 --plan-only
```

to retrain the ppo policy:
```sh
uv run main.py train --seed 0
```

### Command arguments

| Argument |  |
|---|---|
| `--planner` | specify `ppo`, `rrt`, `scripted` (a fixed rule), `cloned` (BC without PPO) |
| `--final-configuration` | a final config in `physical/lego/final_configurations/` or `random` |
| `--runs N` `--seed S` | n runs, each with diff seed specified by n+i|
| `--meshcat` | launch meshcat viewer alongside run |
| `--plan-only` | use fast rule based checker isntead of physics based checker |
| `--planner-option KEY=VALUE ...` | `iterations=5000` for rrt; `sample=true checkpoint=bc.pt` for ppo |

`--collision {interlock,box}` and `--contact {point,hydroelastic}` go before the
command (`uv run main.py --contact hydroelastic run ...`) and change how bricks
are simulated. With `box`, bricks have no studs and builds fail.

## Simulating LEGO clutch force

```sh
uv run main.py --clearance-mm -0.01 --point-stiffness 60000 run --planner scripted
uv run pytest tests/test_brick_models.py -k "press_fit or stiffness or grip"
```

A negative `--clearance-mm` (real-LEGO mm; the sim is 2× scale) makes the studs
overlap the walls and tubes of the brick above, and friction from the contact
forces holds bricks together. With these values a 2×2 takes ~4 N to seat or
pull off and a 2×4 ~8 N, close to real LEGO. `--point-stiffness` (N/m) applies
to every contact a brick is part of, including the gripper fingers. Press fit
only works with point contact, not hydroelastic. Bricks spawn seated, the
gripper holds each brick with ~20 N per finger, and it pushes 1.5 stud heights
past the seat before opening.

## Layout

```
main.py        command line
evaluation.py  plan, simulate, score, repeat
physical/      lego/ (brick models, specifications, final configurations) and arm/
simulation/    scene.py builds the world, arm_motion.py moves the arm
planners/      build_task.py is the shared problem; ppo/ and rrt/ are the two approaches
tests/
```

## Experiments for the report

`report.py` runs the experiments comparing the approaches and draws the
report's figures and tables into `results/report/`. The code is in
`experiments/` (start with `experiments/__init__.py`).

```sh
uv run report.py settle     # do the test structures stand in Drake?
uv run report.py overlap    # are they disjoint from PPO's training structures?
uv run report.py clutter    # success as structures grow (rules only, minutes)
uv run report.py density    # success as the same bricks are packed tighter
uv run report.py noise      # success as noise in the supply brick poses grows (Drake, ~35 min)
uv run report.py plot       # figures and tables from the runs so far
```

A sweep can be stopped and restarted; finished runs are kept.
