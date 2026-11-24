"""The task both approaches solve: build a final configuration one brick at a time.

BuildEnv is a fast, symbolic stand-in for the simulation. Each step places one
brick at its target with one grasp axis; three rules, taken from the scene's
geometry, decide whether that can succeed:

  * covered:   no placed brick may sit above it (bricks only go on top),
  * supported: off the baseplate, its center must lie over placed bricks
               directly below (gravity alone holds bricks),
  * reachable: the fingers come down beside the brick and close on it; no
               placed brick at its level or higher may be in their way.

Time is arm_motion.travel_seconds over the waypoints, so an episode's seconds are
what the simulation takes to execute it. A final configuration is a list of
bricks (W, L, x, y, rotation, level, color); a Plan is what every planner returns.
"""

from dataclasses import dataclass

import numpy as np
from pydrake.all import RigidTransform, RotationMatrix

from physical.arm import specifications as arm
from physical.lego import brick_models
from physical.lego import specifications as lego
from simulation import arm_motion

AXES = ("short", "long")
# Shapes random final configurations use. 1x1s are left out: the gripper drops
# or spins them in simulation (4 of 52 placed), so they test the gripper, not the planners.
SHAPES = [(2, 2), (4, 2)]
MAX_LEVEL = 2
TIME_COST = 0.01  # reward per second of robot time; a placed brick is worth 1
GRAZE = 0.0005    # a pad passing this close to a neighbor's face hits it (m)
CLEARANCE = 0.10  # hover height above a pick or a place (m)
PLACE_GAP = 0.001 # let go this far above the seated pose (m)
PRESS_STUDS = 1.5  # press-fit mode: gripper travel past the seat, in stud heights
SUPPORT_MARGIN = 1.0  # random structures: centers of mass this far inside their support (studs)

_GAP = lego.SIDE_GAP_MM / lego.PITCH_MM  # brick face inset from its cells, in studs


@dataclass
class Plan:
    order: list      # (brick, axis) steps
    waypoints: list  # arm_motion.Waypoint, for the whole build

    @property
    def seconds(self):
        """How long the robot takes to execute the plan.

        Returns:
            Seconds (float) to move the gripper from its home pose through every
            waypoint in order, by arm_motion.travel_seconds.
        """
        poses = [arm_motion.home_pose()] + [w.X_WG for w in self.waypoints]
        return sum(arm_motion.travel_seconds(u, v) for u, v in zip(poses, poses[1:]))


def overhead_grasp(info, axis: str = "short") -> tuple[RigidTransform, float]:
    """The gripper pose for a top-down grasp of a brick, relative to the brick.

    The pads sit high on the brick, so their lower edge clears the studs of the
    level below, which poke up beside the brick.

    Args:
        info: the brick's BrickInfo (from brick_models.brick_info): its
            dimensions, including width, length and stud_height.
        axis: the side the fingers close across: "short" (the brick's y) or
            "long" (the brick's x).

    Returns:
        (X_BG, width): X_BG is the gripper frame G's pose in the brick body
        frame B (a RigidTransform); width is the brick's size across the
        fingers, in meters.

    Raises:
        ValueError: if `axis` is neither "short" nor "long".
    """
    if axis not in ("short", "long"):
        raise ValueError(f"axis must be 'short' or 'long', got {axis!r}")
    x_G = np.array([0.0, 1.0, 0.0] if axis == "short" else [1.0, 0.0, 0.0])
    y_G = np.array([0.0, 0.0, -1.0])
    R_BG = RotationMatrix(np.column_stack([x_G, y_G, np.cross(x_G, y_G)]))
    pad_center = np.array([0.0, 0.0, info.stud_height + 1.5 * arm.PAD_HALF_LENGTH])
    p_BG = pad_center - R_BG @ np.array([0.0, arm.GRIPPER_REACH, 0.0])
    width = info.width if axis == "short" else info.length
    return RigidTransform(R_BG, p_BG), width


def pick_and_place(info, X_WB_pick, X_WB_place, axis="short") -> list:
    """The gripper waypoints that carry one brick from its pick pose to its place pose.

    The eight waypoints are: hover over the brick, descend, close, lift, carry
    to above the target, descend, open, lift. With a press fit the gripper
    pushes the brick down onto its studs before opening.

    Args:
        info: the brick's BrickInfo (from brick_models.brick_info).
        X_WB_pick: pose in the world of the brick body frame B (center of its
            bottom face) when seated where it is picked from.
        X_WB_place: the same, seated at its target.
        axis: grasp axis, "short" or "long" (see overhead_grasp).

    Returns:
        List of 8 arm_motion.Waypoint, each a gripper pose in the world and
        a finger opening.
    """
    X_BG, width = overhead_grasp(info, axis)
    lift = RigidTransform([0, 0, CLEARANCE])
    X_WG_pick = X_WB_pick @ X_BG
    # With a press fit, push the brick down onto its studs before letting go.
    release_offset = -PRESS_STUDS * info.stud_height if lego.PARAMS.press_fit else PLACE_GAP
    X_WG_place = RigidTransform([0, 0, release_offset]) @ X_WB_place @ X_BG
    # `closed` may be negative: the fingers stop on the brick, and the grip force
    # comes from how far past the brick they are commanded.
    opened, closed = width + arm.FINGER_OPEN_MARGIN, width - arm.FINGER_SQUEEZE
    return [
        arm_motion.Waypoint(lift @ X_WG_pick, opened),
        arm_motion.Waypoint(X_WG_pick, opened),
        arm_motion.Waypoint(X_WG_pick, closed),
        arm_motion.Waypoint(lift @ X_WG_pick, closed),
        arm_motion.Waypoint(lift @ X_WG_place, closed),
        arm_motion.Waypoint(X_WG_place, closed),
        arm_motion.Waypoint(X_WG_place, opened),
        arm_motion.Waypoint(lift @ X_WG_place, opened),
    ]


def footprint(brick):
    """The stud cells a brick covers on the board.

    Args:
        brick: (W, L, x, y, rotation, ...) as in a final configuration.

    Returns:
        Set of (x, y) integer stud cells.
    """
    W, L, x, y, rot = brick[:5]
    sx, sy = (L, W) if rot else (W, L)
    return {(x + i, y + j) for i in range(sx) for j in range(sy)}


def center(brick):
    """The center of a brick's footprint.

    Args:
        brick: (W, L, x, y, rotation, ...) as in a final configuration.

    Returns:
        (x, y) in stud coordinates (floats; half-integers for odd sizes).
    """
    W, L, x, y, rot = brick[:5]
    sx, sy = (L, W) if rot else (W, L)
    return x + sx / 2, y + sy / 2


def finger_cells(brick, axis):
    """The stud cells, other than its own, the fingers pass through when placing a brick.

    Each finger is a FINGER_THICKNESS x FINGER_WIDTH box that travels from
    FINGER_OPEN_MARGIN/2 out (open) to the brick face it closes on. A cell
    counts if a brick seated in it would come within GRAZE of that box: the
    pads are wider than a 1x1, so they graze any neighbor flush with its faces.

    Args:
        brick: (W, L, x, y, rotation, ...) as in a final configuration.
        axis: grasp axis, "short" or "long" (see overhead_grasp).

    Returns:
        Set of (x, y) stud cells. A brick seated in any of them, at the placed
        brick's level or higher, would be in the fingers' way.
    """
    W, L, _, _, rot = brick[:5]
    cx, cy = center(brick)
    along_x = (axis == "long") == (rot == 0)  # do the fingers close along x?
    half = ((L, W) if rot else (W, L))[0 if along_x else 1] / 2
    near = half - _GAP - GRAZE / lego.PITCH
    far = half - _GAP + (arm.FINGER_OPEN_MARGIN / 2 + arm.FINGER_THICKNESS) / lego.PITCH
    across = arm.FINGER_WIDTH / 2 / lego.PITCH
    cells = set()
    for side in (-1, 1):
        lo, hi = sorted((side * near, side * far))
        u_range, v_range = (lo, hi), (-across, across)
        (x0, x1), (y0, y1) = (u_range, v_range) if along_x else (v_range, u_range)
        for i in range(int(np.floor(cx + x0)), int(np.ceil(cx + x1))):
            for j in range(int(np.floor(cy + y0)), int(np.ceil(cy + y1))):
                if (min(i + 1 - _GAP, cx + x1) > max(i + _GAP, cx + x0)
                        and min(j + 1 - _GAP, cy + y1) > max(j + _GAP, cy + y0)):
                    cells.add((i, j))
    return cells - footprint(brick)


def center_supported(point, cells):
    """Whether a point lies over the bounding box of the supporting stud cells.

    This is BuildEnv's support rule. It is looser than support_margin: it uses
    the bounding box, not the convex hull, and accepts a point on its edge.

    Args:
        point: (x, y) in stud coordinates, e.g. a brick's center.
        cells: set of (x, y) stud cells under the brick.

    Returns:
        True if `point` is inside or on the edge of the box spanning `cells`;
        False if it is outside or `cells` is empty.
    """
    if not cells:
        return False
    xs, ys = zip(*cells)
    return min(xs) <= point[0] <= max(xs) + 1 and min(ys) <= point[1] <= max(ys) + 1


class BuildEnv:
    """Place the bricks of one final configuration, one (brick, axis) action at a time.

    An action is a brick index i and a grasp axis a (0: "short", 1: "long").
    """

    def __init__(self, final_configuration):
        """Precompute everything about the structure that does not depend on order.

        Args:
            final_configuration: list of bricks (W, L, x, y, rotation, level, color).

        Sets blocks, covers, below and centers (the placement rules), and per
        action its waypoints, first and last gripper pose, and inner travel
        time; then reset()s.
        """
        self.final_configuration = final_configuration
        n = self.n = len(final_configuration)
        feet = [footprint(b) for b in final_configuration]
        level = [b[5] for b in final_configuration]
        fingers = [[finger_cells(b, a) for a in AXES] for b in final_configuration]
        # blocks[i, a, j]: once j is placed, i can't be placed with axis a.
        self.blocks = np.array([[[j != i and level[j] >= level[i] and bool(feet[j] & fingers[i][a])
                                  for j in range(n)] for a in range(2)] for i in range(n)],
                               dtype=bool).reshape(n, 2, n)
        # covers[i, j]: j sits above i, so i must go first.
        self.covers = np.array([[level[j] > level[i] and bool(feet[j] & feet[i])
                                 for j in range(n)] for i in range(n)], dtype=bool).reshape(n, n)
        # below[i]: (j, cells of i resting on j) for bricks directly under i.
        self.below = [[(j, feet[i] & feet[j]) for j in range(n)
                       if level[j] == level[i] - 1 and feet[i] & feet[j]] for i in range(n)]
        self.centers = [center(b) for b in final_configuration]

        # Every macro's waypoints are fixed by its brick and axis; only the
        # leg from the previous hand pose depends on the order.
        cells = brick_models.supply_cells(final_configuration)
        self.waypoints, self.first, self.last, self.inner = {}, {}, {}, {}
        self.seats = []  # per brick: (info, seated pose on the supply, at its target)
        for i, ((W, L, x, y, rot, lvl, _), (sx, sy)) in enumerate(zip(final_configuration, cells)):
            info = brick_models.brick_info(brick_models.BrickSpec(W, L), lego.PARAMS)
            X_pick = brick_models.world_pose(W, L, sx, sy, 0, 0, lego.SUPPLY_ORIGIN)
            X_place = brick_models.world_pose(W, L, x, y, rot, lvl)
            self.seats.append((info, X_pick, X_place))
            for a, axis in enumerate(AXES):
                wps = self.waypoints[i, a] = pick_and_place(info, X_pick, X_place, axis)
                self.first[i, a], self.last[i, a] = wps[0].X_WG, wps[-1].X_WG
                self.inner[i, a] = sum(arm_motion.travel_seconds(u.X_WG, v.X_WG)
                                       for u, v in zip(wps, wps[1:]))
        self.reset()

    def reset(self):
        """Start over with nothing placed and the arm at home.

        Returns:
            This BuildEnv, so `env = BuildEnv(...).reset()` reads naturally.
        """
        self.placed = np.zeros(self.n, dtype=bool)
        self.X_WG = arm_motion.home_pose()
        self.seconds = 0.0
        self.order = []  # the (brick, axis) steps taken
        return self

    def feasible(self, placed=None):
        """Which (brick, axis) actions can succeed by the three rules.

        Args:
            placed: optional (n,) boolean array of which bricks are placed;
                defaults to the env's current state.

        Returns:
            (n, 2) boolean array: [i, a] is True if brick i can be placed with
            axis a now (not placed yet, nothing placed above it, fingers not
            blocked, center supported).
        """
        p = self.placed if placed is None else placed
        ok = ~p[:, None] & ~(self.blocks & p).any(-1) & ~(self.covers & p).any(-1)[:, None]
        for i in range(self.n):
            if self.below[i] and ok[i].any():
                support = set().union(*(c for j, c in self.below[i] if p[j]))
                ok[i] &= center_supported(self.centers[i], support)
        return ok

    @property
    def done(self):
        """Whether the episode is over.

        Returns:
            True if every brick is placed or no action is feasible (a dead end).
        """
        return self.placed.all() or not self.feasible().any()

    def step(self, i, a):
        """Place one brick.

        Args:
            i: index of the brick in the final configuration.
            a: grasp axis index, 0 ("short") or 1 ("long").

        Returns:
            (reward, done, seconds): reward is 1 - TIME_COST * seconds; done
            is self.done after the step; seconds is the robot time this
            placement took, from the previous gripper pose.

        Raises:
            ValueError: if the action is not feasible now.
        """
        if not self.feasible()[i, a]:
            raise ValueError(f"brick {i} with axis {AXES[a]} is not feasible now")
        seconds = arm_motion.travel_seconds(self.X_WG, self.first[i, a]) + self.inner[i, a]
        self.placed[i] = True
        self.order.append((i, a))
        self.X_WG = self.last[i, a]
        self.seconds += seconds
        return 1.0 - TIME_COST * seconds, self.done, seconds


def rollout(final_configuration, choose):
    """Build a structure, letting a chooser pick every action, until done.

    Args:
        final_configuration: list of bricks (W, L, x, y, rotation, level, color).
        choose: function of a BuildEnv that returns a feasible (brick, axis).

    Returns:
        The BuildEnv at the end, with its order, placed and seconds filled in.
    """
    env = BuildEnv(final_configuration)
    while not env.done:
        env.step(*choose(env))
    return env


def plan_with_fixed_motion(final_configuration, choose):
    """A plan whose order comes from a chooser and whose motion is pick_and_place.

    Args:
        final_configuration: list of bricks (W, L, x, y, rotation, level, color).
        choose: function of a BuildEnv that returns a feasible (brick, axis).

    Returns:
        A Plan: the (brick, axis) order, and the pick_and_place waypoints of
        each step concatenated.
    """
    env = rollout(final_configuration, choose)
    return Plan(env.order, [w for key in env.order for w in env.waypoints[key]])


def scripted_order(env):
    """The scripted planner's choice: lowest level first, then file order;
    the short axis unless it is blocked.

    Args:
        env: a BuildEnv in its current state.

    Returns:
        (brick index, axis index) of the first feasible brick by that rule, or
        None if no action is feasible.
    """
    ok = env.feasible()
    for i in sorted(range(env.n), key=lambda i: (env.final_configuration[i][5], i)):
        if ok[i].any():
            return i, int(not ok[i, 0])
    return None


def max_placeable(final_configuration):
    """The most bricks any order can place, by exhaustive search over placed sets.

    Args:
        final_configuration: list of bricks (W, L, x, y, rotation, level, color).

    Returns:
        The largest number of bricks (int) some order places under BuildEnv's
        rules; equal to the brick count if the structure can be completed.
    """
    env = BuildEnv(final_configuration)
    frontier, seen = [np.zeros(env.n, dtype=bool)], set()
    best = 0
    while frontier:
        placed = frontier.pop()
        best = max(best, int(placed.sum()))
        for i in np.flatnonzero(env.feasible(placed).any(1)):
            nxt = placed.copy()
            nxt[i] = True
            key = nxt.tobytes()
            if key not in seen:
                seen.add(key)
                frontier.append(nxt)
    return best


def support_margin(point, cells) -> float:
    """How far a point lies inside a set of supporting studs.

    A rigid load resting on some studs can only tip over an edge of their
    convex hull (picture a rubber band stretched around them, like the polygon
    around a table's legs). This is the distance from `point` to the nearest
    such edge. Its sign is the yes/no answer: positive means a load centered at
    `point` stays up, negative means it tips. Its size says how far from
    tipping it is (the "static stability margin").

    Args:
        point: (x, y) position in stud coordinates on the board, e.g. a center of mass.
        cells: set of (x, y) stud cells the load rests on; each is a 1 x 1 square
            whose corner is (x, y).

    Returns:
        Distance in studs from `point` to the nearest edge of the convex hull of
        `cells`: positive inside, zero on an edge, negative outside, and -inf if
        `cells` is empty (nothing to rest on).
    """
    if not cells:
        return -np.inf
    # every corner of every supporting 1 x 1 stud cell
    corners = sorted({(x + dx, y + dy) for x, y in cells for dx in (0, 1) for dy in (0, 1)})

    def cross(o, a, b):  # > 0 when o -> a -> b turns counterclockwise
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    # Convex hull, counterclockwise (Andrew's monotone chain): the lower half
    # from left to right, then the upper half from right to left.
    hull = []
    for points in (corners, corners[::-1]):
        start = len(hull)
        for p in points:
            while len(hull) >= start + 2 and cross(hull[-2], hull[-1], p) <= 0:
                hull.pop()
            hull.append(p)
        hull.pop()  # each half ends where the other begins

    # Going counterclockwise, the inside is to the left of every edge a -> b;
    # cross / edge length is the distance of `point` to the left of the edge.
    return min(cross(a, b, point) / np.hypot(b[0] - a[0], b[1] - a[1])
               for a, b in zip(hull, hull[1:] + hull[:1]))


def is_point_inside_support(point, cells, margin: float = SUPPORT_MARGIN) -> bool:
    """Whether a point lies at least `margin` studs inside a set of supporting studs.

    Args:
        point: (x, y) position in stud coordinates.
        cells: set of (x, y) stud cells the load rests on.
        margin: how far inside, in studs, the point must be.

    Returns:
        True if support_margin(point, cells) >= margin.
    """
    return support_margin(point, cells) >= margin


def stability_margin(final_configuration) -> float:
    """How close a structure is to tipping, standing by gravity alone (no clutch).

    For every brick, its load is the brick plus everything stacked on it,
    directly or through other bricks. Its support is the studs it rests on:
    where it overlaps the level below, or its own footprint on the baseplate.
    The structure's margin is the smallest support_margin of any load's center
    of mass (weighed by footprint area: bricks share a height and material).

    A brick resting on two others is counted in full, at its center, toward
    each. That is an approximation of how its weight splits, which can be wrong
    for bridges; `report.py settle` checks generated structures in Drake.

    Args:
        final_configuration: list of bricks (W, L, x, y, rotation, level, color),
            as in BuildEnv. May be partial, e.g. the bricks placed so far.

    Returns:
        The smallest margin over all bricks, in studs: positive if every load
        is over its support (the structure stands), negative if some load
        tips. inf for an empty structure.
    """
    feet = [footprint(b) for b in final_configuration]
    level = [b[5] for b in final_configuration]
    n = len(final_configuration)
    resting_on = [[j for j in range(n) if level[j] == level[i] + 1 and feet[i] & feet[j]]
                  for i in range(n)]
    worst = np.inf
    for i in range(n):
        load, todo = {i}, [i]
        while todo:
            for j in resting_on[todo.pop()]:
                if j not in load:
                    load.add(j)
                    todo.append(j)
        mass = np.array([len(feet[k]) for k in load], dtype=float)
        center_of_mass = mass @ np.array([center(final_configuration[k]) for k in load]) / mass.sum()
        support = feet[i] if level[i] == 0 else set().union(
            *(feet[i] & feet[j] for j in range(n) if level[j] == level[i] - 1))
        worst = min(worst, support_margin(center_of_mass, support))
    return worst


def is_stable(final_configuration, margin: float = SUPPORT_MARGIN) -> bool:
    """Whether a structure stands by gravity alone with `margin` studs to spare.

    Args:
        final_configuration: list of bricks (W, L, x, y, rotation, level, color).
        margin: how far inside its support, in studs, every load's center of
            mass must be. 0 is the physical yes/no; the generator asks for
            SUPPORT_MARGIN as a safety buffer.

    Returns:
        True if stability_margin(final_configuration) >= margin.
    """
    return stability_margin(final_configuration) >= margin


def generate_random_final_configuration(rng, n_bricks=(4, 10), patch=6, corner=(5, 5)):
    """A random structure that is stable and can be built.

    Bricks of SHAPES are dropped at random into a patch x patch area and
    stacked up to MAX_LEVEL, each with its center SUPPORT_MARGIN inside the
    studs below it. The result is shuffled, so the file order says nothing,
    and kept only if it fits on the supply plate, is stable(), and some order
    can place every brick; otherwise it draws again.

    Args:
        rng: numpy Generator; the same generator state gives the same structure.
        n_bricks: (min, max) bricks, inclusive; the count is drawn uniformly.
        patch: side of the square build area, in studs.
        corner: (x, y) stud cell of the area's corner on the board.

    Returns:
        List of bricks (W, L, x, y, rotation, level, color).
    """
    colors = list(lego.COLORS)
    while True:
        n = rng.integers(n_bricks[0], n_bricks[1] + 1)
        final_configuration, height = [], {}
        for _ in range(50 * n):
            if len(final_configuration) == n:
                break
            W, L = SHAPES[rng.integers(len(SHAPES))]
            rot = int(rng.integers(2))
            sx, sy = (L, W) if rot else (W, L)
            x = corner[0] + int(rng.integers(patch - sx + 1))
            y = corner[1] + int(rng.integers(patch - sy + 1))
            brick = (W, L, x, y, rot, 0, colors[len(final_configuration) % len(colors)])
            feet = footprint(brick)
            level = max(height.get(c, -1) for c in feet) + 1
            below = {c for c in feet if height.get(c) == level - 1}
            if level > MAX_LEVEL or (level > 0 and not is_point_inside_support(center(brick), below)):
                continue
            final_configuration.append(brick[:5] + (level, brick[6]))
            height.update({c: level for c in feet})
        if len(final_configuration) < n:
            continue
        final_configuration = [final_configuration[k] for k in rng.permutation(n)]
        try:
            brick_models.supply_cells(final_configuration)
        except ValueError:
            continue
        if is_stable(final_configuration) and max_placeable(final_configuration) == n:
            return final_configuration
