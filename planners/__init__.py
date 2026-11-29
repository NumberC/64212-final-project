"""The planners, each a function (final_configuration, seed=0, **options) -> Plan.

Each one first looks at the supply plate with the cameras (perception/perceive.py)
and plans with the brick poses it sees, not the exact ones; set
perception.perceive.USE_CAMERAS = False (main.py --exact-state) to skip that.

  build_task.py  what both approaches share: placement rules, pick-and-place, Plan
  ppo/           approach 1: learned build order
  rrt/           approach 2: motion planning
"""

from functools import partial

from perception.perceive import with_cameras
from planners import build_task
from planners.ppo.planner import plan as learned
from planners.rrt.planner import plan as sheet_rrt

PLANNERS = {name: with_cameras(planner) for name, planner in {
    "ppo": learned,
    "rrt": sheet_rrt,
    "cloned": partial(learned, checkpoint="bc.pt"),  # what PPO starts from: scripted, imitated
    "scripted": lambda final_configuration, seed=0: build_task.plan_with_fixed_motion(
        final_configuration, build_task.scripted_order),
}.items()}
