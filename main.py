"""Entry point.

  uv run main.py view  --final-configuration twoLayerWall [--state goal]
  uv run main.py run   --planner rrt --final-configuration twoLayerWall --runs 20 --seed 0 [--meshcat]
  uv run main.py run   --planner ppo rrt scripted --final-configuration random --runs 100 --plan-only
  uv run main.py train --seed 0
  uv run main.py perceive --final-configuration twoLayerWall [--noise-mm 2] [--meshcat]
  uv run main.py --shuffle-supply run --planner scripted --final-configuration twoLayerWall [--meshcat]
"""

import argparse
import dataclasses
import json
import math

import numpy as np

from physical.lego import specifications as lego


def option(text):
    """key=value, the value read as JSON when it parses (1.5, false) and as text otherwise."""
    key, value = text.split("=", 1)
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--collision", choices=["interlock", "box"], default=lego.PARAMS.collision,
                        help="brick collision geometry")
    parser.add_argument("--contact", choices=["point", "hydroelastic"],
                        default=lego.PARAMS.contact_model, help="brick contact model")
    parser.add_argument("--clearance-mm", type=float, default=lego.PARAMS.clearance_mm,
                        help="real-scale stud clearance in mm (negative gives a press fit)")
    parser.add_argument("--exact-state", action="store_true",
                        help="give the planners the supply bricks' exact poses instead of "
                             "what the cameras see")
    parser.add_argument("--shuffle-supply", action="store_true",
                        help="put the supply bricks in a random order the planners aren't told "
                             "(only the camera can find them); a new order every time")
    parser.add_argument("--shuffle-seed", type=int,
                        help="with --shuffle-supply, repeat the order this seed gives")
    parser.add_argument("--point-stiffness", type=float, default=lego.PARAMS.point_stiffness,
                        help="point contact stiffness in N/m")
    commands = parser.add_subparsers(dest="command", required=True)

    view = commands.add_parser("view", help="show a final configuration in Meshcat")
    view.add_argument("--final-configuration", default="twoLayerWall",
                      help="name in physical/lego/final_configurations, or a CSV")
    view.add_argument("--state", choices=["start", "goal"], default="start",
                      help="bricks on the supply plate, or at their targets")

    run = commands.add_parser("run", help="plan a build, simulate it, report the success rate")
    run.add_argument("--planner", nargs="+", default=["rrt"], help="ppo, rrt, scripted, cloned")
    run.add_argument("--final-configuration", default="twoLayerWall",
                     help="name, CSV path, or 'random'")
    run.add_argument("--runs", type=int, default=1)
    run.add_argument("--seed", type=int, default=0, help="run i uses seed + i")
    run.add_argument("--meshcat", action="store_true", help="watch the first run in real time")
    run.add_argument("--plan-only", action="store_true", help="plan and score by the rules only")
    run.add_argument("--planner-option", nargs="*", type=option, default=[], metavar="KEY=VALUE",
                     help="iterations=5000 for rrt; sample=true checkpoint=bc.pt for ppo")

    train = commands.add_parser("train", help="behavior cloning then PPO")
    train.add_argument("--seed", type=int, default=0)

    perceive = commands.add_parser("perceive", help="read a built structure back with the gripper camera")
    perceive.add_argument("--final-configuration", default="twoLayerWall",
                          help="name, CSV path, or 'random'")
    perceive.add_argument("--seed", type=int, default=0, help="which random structure")
    perceive.add_argument("--noise-mm", type=float, default=0.0, help="sensor noise added to every point, in mm")
    perceive.add_argument("--meshcat", action="store_true",
                          help="show the look poses, point clouds and ICP fits in Meshcat")

    args = parser.parse_args()
    if not math.isfinite(args.clearance_mm):
        parser.error("--clearance-mm must be a number and finite")
    if args.clearance_mm < 0 and args.collision == "box":
        parser.error("negative clearance requires interlock collision geometry")
    if args.point_stiffness is not None and (
            not math.isfinite(args.point_stiffness) or args.point_stiffness <= 0):
        parser.error("--point-stiffness must be positive and finite")
    lego.PARAMS = dataclasses.replace(
        lego.PARAMS, collision=args.collision, contact_model=args.contact,
        clearance_mm=args.clearance_mm, point_stiffness=args.point_stiffness)
    if args.shuffle_supply:
        import random

        from simulation import scene

        scene.SHUFFLE_SUPPLY = random.randrange(10**6) if args.shuffle_seed is None else args.shuffle_seed
        print(f"supply shuffled with seed {scene.SHUFFLE_SUPPLY} (--shuffle-seed {scene.SHUFFLE_SUPPLY} repeats it)")
    if args.exact_state:
        from perception import perceive as perception

        perception.USE_CAMERAS = False

    if args.command == "view":
        from physical.lego import final_configurations
        from simulation import scene

        final_configuration = final_configurations.load(args.final_configuration)
        scenario = scene.make_scenario(final_configuration, args.state)
        scene.simulate(scene.build_diagram(scenario, scene.viewer()), 2.0, realtime=True)
        input("Press Enter to quit.")
    elif args.command == "run":
        import evaluation

        for planner in args.planner:
            evaluation.evaluate(planner, args.final_configuration, args.runs, args.seed,
                                not args.plan_only,
                           args.meshcat, **dict(args.planner_option))
        if args.meshcat and not args.plan_only:
            input("Press Enter to quit.")
    elif args.command == "perceive":
        from perception import perceive as perception
        from physical.lego import final_configurations

        from simulation import scene

        from planners import build_task

        final_configuration = (
            build_task.generate_random_final_configuration(np.random.default_rng(args.seed))
            if args.final_configuration == "random" else final_configurations.load(args.final_configuration))
        meshcat = scene.viewer() if args.meshcat else None
        rows = perception.perceive(final_configuration, "board", args.noise_mm, meshcat)
        print("# W, L, x, y, rotation, level, color")
        for row in rows:
            print(",".join(map(str, row)) if row else "(a brick the camera never saw)")
        print("matches the CSV:", perception.same_structure(rows, final_configuration))
        if args.meshcat:
            input("Press Enter to quit.")
    else:
        from planners.ppo import train as ppo_train

        ppo_train.train_all(args.seed)


if __name__ == "__main__":
    main()
