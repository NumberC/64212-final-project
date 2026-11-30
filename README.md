# 6.4212 Final Project

A KUKA iiwa with a parallel gripper builds LEGO structures in Drake. A
structure (a "final configuration") is a CSV of bricks, one row per brick:
`W, L, x, y, rotation, level, color`. The bricks start on a supply plate; the
robot picks each one and places it on the baseplate.

## Setup

[uv](https://docs.astral.sh/uv/) is required. run:

```sh
uv sync          # creates .venv with the locked dependencies
uv run pytest    # optional: about 30 s
```

## Approaches

Every planner answers the same question: in what order, and with which grasp,
should the bricks be placed so that none is blocked by one already placed?
Then the arm executes the plan.

| Approach | `--planner` | What it does | Code |
|---|---|---|---|
| Scripted | `scripted` | Fixed rule: lowest level first, then file order; grasp across the short side unless blocked. The baseline, and BC's teacher. | `planners/build_task.py` (`scripted_order`) |
| RRT | `rrt` | Sheet-RRT searches over build orders and arm motions together, so it can back out of orders that dead-end. | `planners/rrt/` |
| Behavior cloning (BC) | `cloned` | A policy network trained to imitate the scripted planner's choices. | `planners/ppo/train.py`, `planners/ppo/checkpoints/bc.pt` |
| PPO | `ppo` | Starts from the BC policy and improves it with PPO (reinforcement learning) on random structures. | `planners/ppo/`, `planners/ppo/checkpoints/ppo.pt` |
| Perception | (all planners) | An RGB-D camera on the gripper finds the bricks: point clouds, bounding box for size and yaw, ICP for pose, snapped to the stud grid. | `perception/` |

Supporting pieces:

- **Brick physics:** bricks have real studs and an optional press fit, so they
  clutch like real LEGO (see [Simulating LEGO clutch force](#simulating-lego-clutch-force)).
- **Pick and place:** a fixed grasp, lift and place motion per brick, solved
  with inverse kinematics (`planners/build_task.py`, `simulation/arm_motion.py`).

### Perception

Before planning, every planner looks at the supply plate with the gripper
camera and picks each brick where the camera found it. Bricks are matched by
the size and color the camera saw, not by the simulator's IDs. For each brick:

1. **Segment:** keep the points that the label image says belong to the brick, from every picture, and downsample them.
2. **Footprint:** the smallest box around the points, seen from above, gives the brick's size (W × L) and yaw.
3. **ICP:** align a box model of that size to the points, starting from that guess. Uses `PoseEstimationGivenCorrespondences` from the course's `manipulation` package, with outlier rejection.
4. **Snap:** round the pose to the nearest stud cell and level, and name the color.

The board is pictured from straight above and from 4 angled spots around it,
because stacked bricks hide the ones under them; the supply plate needs only
the view from above. `main.py perceive` reads a built structure back into a CSV.

Limits: each brick's pixels come from Drake's label image rather than a
learned segmenter, and the arm is placed at the look poses directly, not
simulated moving there.

## Running

to view a final configuration, run:

```sh
uv run main.py view --final-configuration twoLayerWall
uv run main.py view --final-configuration twoLayerWall --state goal
```

to run a planner (plan, then execute in Drake), run:

```sh
uv run main.py run --planner rrt --final-configuration twoLayerWall
uv run main.py run --planner ppo --final-configuration twoLayerWall --meshcat
uv run main.py run --planner rrt --final-configuration twoLayerWall --runs 10 --seed 0
```

to directly compare planners, run:

```sh
uv run main.py run --planner ppo rrt scripted cloned --final-configuration random --runs 100 --plan-only
```

to retrain BC and then PPO:

```sh
uv run main.py train --seed 0
```

to see perception:

```sh
# read a built structure back into a CSV with the camera (Meshcat shows the
# look poses, point clouds and ICP fits)
uv run main.py perceive --final-configuration twoLayerWall --noise-mm 2 --meshcat

# shuffle the supply plate so only the camera knows where each brick is, then build
uv run main.py --shuffle-supply run --planner scripted --final-configuration twoLayerWall --meshcat
```

### Running on random structures

`--final-configuration random` makes a new buildable structure for each run:
run `i` uses seed `--seed + i`, so the same seeds always give the same
structures and every planner can be compared on them.

```sh
uv run main.py run --planner scripted --final-configuration random --runs 20 --seed 0
uv run main.py run --planner rrt      --final-configuration random --runs 20 --seed 0 --meshcat
uv run main.py run --planner ppo      --final-configuration random --runs 20 --seed 0 --plan-only
uv run main.py run --planner cloned   --final-configuration random --runs 20 --seed 0 --plan-only
uv run main.py perceive --final-configuration random --seed 3 --noise-mm 2
uv run main.py --shuffle-supply run --planner rrt --final-configuration random --runs 5
```

Training always uses random structures (`uv run main.py train --seed 0`).

Note: more importantly (in my opinion) you can also generate random or shuffled starting positions for each LEGO which is what distinguishes our project from the other paper we read. To do that, just use the `--shuffle-supply` argument

### Command arguments

| Argument |  |
|---|---|
| `--planner` | `ppo`, `rrt`, `scripted` (a fixed rule), `cloned` (BC without PPO); several to compare |
| `--final-configuration` | a final config in `physical/lego/final_configurations/`, a CSV path, or `random` |
| `--runs N` `--seed S` | N runs; run `i` uses seed `S + i` (which random structure, and the planner's seed) |
| `--meshcat` | launch the Meshcat viewer (for `run`, the first run) |
| `--plan-only` | score plans with the fast rule-based checker instead of executing them in Drake |
| `--planner-option KEY=VALUE ...` | `iterations=5000` for rrt; `sample=true checkpoint=bc.pt` for ppo |
| `--noise-mm` | (`perceive`) sensor noise added to every camera point, in mm |

These go before the command (`uv run main.py --shuffle-supply run ...`):

| Argument |  |
|---|---|
| `--shuffle-supply` | put the supply bricks in a random order the planners aren't told; prints its seed |
| `--shuffle-seed N` | with `--shuffle-supply`, repeat the order seed `N` gives |
| `--exact-state` | turn the camera off: planners assume each supply brick is on its default cell |
| `--collision {interlock,box}` | brick collision geometry. With `box`, bricks have no studs and builds fail |
| `--contact {point,hydroelastic}` | brick contact model |
| `--clearance-mm` `--point-stiffness` | press fit (see below) |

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

## Testing and results

### Tests

```sh
uv run pytest                                # everything, about 30 s
uv run pytest tests/test_perception.py -s    # one file; -s prints each check's [ok] line
uv run pytest -k icp                         # tests whose name matches
```

| File | Checks |
|---|---|
| `tests/test_brick_models.py` | brick geometry, press fit, clutch and grip forces |
| `tests/test_build_task.py` | the placement rules (blocked, supported, reachable) and the scripted order |
| `tests/test_planners.py` | every planner's plan obeys the rules; RRT gets out of a scripted dead end, keeps its travel clear and goes over towers |
| `tests/test_pose_noise.py` | the experiments' supply pose noise |
| `tests/test_perception.py` | ICP recovers a pose; the camera poses are reachable; every stored CSV and the supply plate are read back exactly |

### Quick numbers

Every `main.py run` prints each run and a summary line (success rate, bricks
placed, build time), and saves its rows to `results/<planner>_<structure>_seed<S>x<N>.json`.
For example, to compare all four planners on the same 100 random structures:

```sh
uv run main.py run --planner scripted cloned ppo rrt --final-configuration random --runs 100 --plan-only
```

and to compare perception with the default layout, on the same structures in Drake:

```sh
uv run main.py run --planner scripted --final-configuration random --runs 10
uv run main.py --shuffle-supply --shuffle-seed 0 run --planner scripted --final-configuration random --runs 10
uv run main.py --exact-state --shuffle-supply --shuffle-seed 0 run --planner scripted --final-configuration random --runs 10
```

The first two should match (the camera finds every brick). The third shows
what happens without the camera when the bricks aren't where the planner assumes.

### Figures and tables for the paper

`report.py` runs the experiments that compare the approaches, and draws the
figures and tables into `results/report/`. The code is in `experiments/`
(start with `experiments/__init__.py`).

```sh
uv run report.py settle     # do the test structures stand in Drake?          ~5 min
uv run report.py overlap    # are they disjoint from PPO's training structures? ~2 min
uv run report.py clutter    # success as structures grow, 4 to 12 bricks         minutes (rules only)
uv run report.py density    # success as the same bricks are packed tighter      minutes (rules only)
uv run report.py noise      # success as noise in the supply brick poses grows   ~35 min (Drake)
uv run report.py plot       # figures and tables from the runs so far
```

Each sweep takes `--seeds N` (structures per setting), `--planners ...` and
`--workers N`; `clutter` and `density` also take `--full-sim` to execute in
Drake instead of checking by the rules. A sweep can be stopped and restarted;
finished runs are kept. Run `settle` and `overlap` first, so the conclusions
rest on structures that stand and that PPO never trained on.

What `plot` writes, and what to read from it:

| File | Shows | Use it to answer |
|---|---|---|
| `figures/<sweep>.png` | per planner along the sweep: structures completed, fraction of bricks placed, planning time (or placement error in Drake) | which approach copes best with clutter, density or noise, and at what cost |
| `figures/<sweep>_robot_time.png` | robot seconds per placed brick | which plans are fastest to execute |
| `figures/fidelity.png` | completed by the rules vs completed in Drake | whether the fast rule checker predicts real (physics) success |
| `figures/training.png` | BC's agreement with the scripted planner; PPO's learning curve | whether BC learned its teacher and PPO improved on it |
| `tables/<sweep>.csv` | every metric per planner and sweep value, with confidence intervals | exact numbers for the paper's tables |
| `tables/outcomes.csv` | how runs ended (complete, dead-ended, ...) | why a planner fails, not just how often |
| `tables/bricks.csv` | Drake runs: success by kind of brick (shape, level, ...) | which bricks are hard to place |
| `tables/balance.csv` | how many plans came near tipping | whether partial structures stay stable |
| `tables/overview.tex` | the headline numbers per approach, as a LaTeX table | drop straight into the paper |

## Layout

```
main.py        command line
evaluation.py  plan, simulate, score, repeat
report.py      experiments and figures for the paper (code in experiments/)
physical/      lego/ (brick models, specifications, final configurations) and arm/
simulation/    scene.py builds the world, arm_motion.py moves the arm
planners/      build_task.py is the shared problem; ppo/ (BC and PPO) and rrt/ are the approaches
perception/    the gripper camera (camera.py) and point clouds -> bricks (perceive.py)
tests/
```
