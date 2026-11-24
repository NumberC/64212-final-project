"""The three experiments. Each is a sweep: one variable changes, everything else is fixed.

  clutter  more bricks in the same 6 x 6 stud area: more bricks in each
           other's way, so more ways for a build order to dead-end
  density  the same 8 bricks in a smaller and smaller area
  noise    growing error in where the robot thinks each supply brick is;
           executed in a full Drake simulation (the only sweep that needs full sim)

Their settings live here and nowhere else: running a sweep, `settle` and
`overlap` all read them from SWEEPS. What a Sweep is: experiments/core/jobs.py.
"""

from experiments.core.jobs import Sweep
from experiments.core.structures import StructureId

SWEEPS = {
    "clutter": Sweep(
        name="clutter", x_axis="bricks", seeds=50,
        # 4 to 12 bricks, each count exactly, in a 6 x 6 area.
        # (14 bricks no longer fit stably in 6 x 6.)
        settings=tuple((n, n, 6) for n in (4, 6, 8, 10, 12))),
    "density": Sweep(
        name="density", x_axis="density", seeds=50,
        # 8 bricks in an 8 x 8, 7 x 7, 6 x 6, then 5 x 5 area.
        settings=tuple((8, 8, patch) for patch in (8, 7, 6, 5))),
    "noise": Sweep(
        name="noise", x_axis="noise", seeds=10, full_sim=True,
        planners=("scripted", "ppo", "rrt"),  # BC behaves like scripted; full sim is slow
        settings=((4, 10, 6),),                # 4 to 10 bricks, as main.py's "random"
        noise_levels_mm=(0.0, 0.5, 1.0, 2.0, 4.0)),
}


def all_test_structures() -> list[StructureId]:
    """Every structure any sweep uses at its default settings.

    Returns:
        List of StructureId without repeats (clutter and density share the
        8-brick, 6 x 6 structures), in sweep order.
    """
    every_use = [structure for sweep in SWEEPS.values() for structure in sweep.structures()]
    return list(dict.fromkeys(every_use))  # drops repeats, keeps order
