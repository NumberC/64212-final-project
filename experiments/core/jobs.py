"""What an experiment is made of: the approaches compared, a Job (one run) and a Sweep (many).

The sweeps themselves (clutter, density, noise) are defined in experiments/sweeps.py.
"""

from dataclasses import dataclass, replace

from experiments.core.structures import StructureId

# The approaches compared: key as in planners.PLANNERS -> name in tables and legends.
# Tables and legends list them in this order.
PLANNERS = {
    "scripted": "Scripted (BC teacher)",  # fixed rule: lowest level first, then file order
    "cloned": "BC",                       # behavior cloning of the scripted rule
    "ppo": "BC + PPO",                    # BC, then fine-tuned with PPO
    "rrt": "Sheet-RRT",                   # task-and-motion planning by search
}


@dataclass(frozen=True)
class Job:
    """One run: one planner on one structure at one noise level.

    Attributes:
        planner: key of the planner in PLANNERS.
        structure: the structure to build.
        noise_mm: standard deviation of the supply pose error along x and y, mm.
        noise_deg: standard deviation of the supply yaw error, degrees.
        full_sim: True to execute the plan in Drake (slow); False to check it
            by BuildEnv's rules only.
    """

    planner: str
    structure: StructureId
    noise_mm: float = 0.0
    noise_deg: float = 0.0
    full_sim: bool = False


@dataclass(frozen=True)
class Sweep:
    """One experiment: every planner on every structure at every noise level.

    Attributes:
        name: the sweep's name, also its command in report.py and its results file.
        x_axis: what varies along the sweep, as analysis.X_AXES names it
            ("bricks", "density" or "noise").
        settings: one (min_bricks, max_bricks, patch) per point on the x axis.
        seeds: structures per setting.
        planners: keys of the planners to run, from PLANNERS.
        noise_levels_mm: position noise levels to run each structure at, mm.
        yaw_deg_per_mm: yaw noise per mm of position noise (both grow together).
        full_sim: whether runs execute in Drake.
    """

    name: str
    x_axis: str
    settings: tuple
    seeds: int
    planners: tuple = tuple(PLANNERS)
    noise_levels_mm: tuple = (0.0,)
    yaw_deg_per_mm: float = 1.0
    full_sim: bool = False

    def structures(self) -> list[StructureId]:
        """The structures this sweep tests.

        Returns:
            One StructureId per (setting, seed): `seeds` per setting, seeds
            0, 1, 2, ... for each.
        """
        return [StructureId(seed, *setting) for setting in self.settings for seed in range(self.seeds)]

    def jobs(self) -> list[Job]:
        """Every run this sweep consists of.

        Returns:
            One Job per (structure, noise level, planner).
        """
        return [Job(planner, structure, noise_mm, noise_mm * self.yaw_deg_per_mm, self.full_sim)
                for structure in self.structures()
                for noise_mm in self.noise_levels_mm
                for planner in self.planners]

    def with_options(self, seeds: int = None, planners: list = None, full_sim: bool = None) -> "Sweep":
        """This sweep with some settings overridden (from the command line).

        Args:
            seeds: structures per setting, or None to keep the default.
            planners: planner keys to run, or None (or empty) to keep the default.
            full_sim: whether to execute in Drake, or None to keep the default.

        Returns:
            A new Sweep; this one is unchanged.
        """
        overrides = dict(seeds=seeds, planners=tuple(planners) if planners else None, full_sim=full_sim)
        return replace(self, **{key: value for key, value in overrides.items() if value is not None})
