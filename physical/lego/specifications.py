"""Every LEGO number: real brick dimensions, how bricks are simulated, and
where the board and the supply plate sit."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

# Real LEGO dimensions (mm). Everything below is real scale; the simulation
# multiplies lengths by SimParams.scale, so mass grows as scale**3.
# Sources:
#   [D] measured drawing of a 2x4 brick (part 3001), C. Bartneck, 2019:
#       https://www.bartneck.de/wp-content/uploads/2019/04/lego-2x4-brick-dimensions-measurements-3001.pdf
#   [B] https://brickfact.com/blog/guidebooks/lego-brick-dimensions
#   [K] https://kapycad.com/en/academy/standards/lego-system
PITCH_MM = 8.0            # stud-to-stud spacing [D][B]
SIDE_GAP_MM = 0.1         # each outer face is inset 0.1 mm from the grid; 2x4 = 31.8 x 15.8 [D][B]
BRICK_H_MM = 9.6          # brick height without stud [D][B]
PLATE_H_MM = 3.2          # plate height (1/3 brick) [B]
STUD_D_MM = 4.8           # stud diameter, nominal; real studs measure 4.87-4.90 [D][B][K]
STUD_H_MM = 1.7           # stud height; sources range 1.6-1.8 [D][B][K]
TOP_THICK_MM = 1.0        # thickness of the top deck [D]
# Not constants, derived in brick_models._primitives from the values above:
# - Tube outer diameter = 2 * (sqrt(2)/2 * pitch - stud radius) = 6.51 mm, so a
#   tube touches its 4 surrounding studs [D][K].
# - Wall contact thickness = 3.9 - (4 + 2.4 - 4) = 1.5 mm, so a stud touches the
#   wall. Real outer walls are 1.2 mm with small inner ribs that close the gap
#   to the studs [D][K]; the 1.5 mm wall models the rib contact.
# Mass: a real 2x4 weighs 2.32 g (BrickLink figure, https://tilt.day/weight/lego-brick).
# ABS is 1.060-1.080 g/cm^3 (https://en.wikipedia.org/wiki/Acrylonitrile_butadiene_styrene).
ABS_DENSITY = 1070.0      # kg/m^3
REAL_2X4_MASS_KG = 2.32e-3
# Fraction of the solid envelope that is plastic (~0.45). Dimensionless, so it
# holds at any scale.
FILL_FRACTION = REAL_2X4_MASS_KG / (
    ABS_DENSITY * (4 * PITCH_MM - 2 * SIDE_GAP_MM) * (2 * PITCH_MM - 2 * SIDE_GAP_MM)
    * BRICK_H_MM * 1e-9)

# Colors (RGBA, 0..1). Distinct hues to make the classifier's job tractable.
COLORS: Dict[str, Tuple[float, float, float, float]] = {
    "red":    (0.80, 0.07, 0.07, 1.0),
    "blue":   (0.05, 0.30, 0.75, 1.0),
    "yellow": (0.98, 0.80, 0.05, 1.0),
    "green":  (0.10, 0.55, 0.20, 1.0),
    "white":  (0.95, 0.95, 0.95, 1.0),
    "black":  (0.08, 0.08, 0.08, 1.0),
    "orange": (0.95, 0.45, 0.05, 1.0),
    "purple": (0.45, 0.20, 0.60, 1.0),
}


@dataclass(frozen=True)
class SimParams:
    """How the brick is simulated (shared by every brick in a scene)."""
    scale: float = 2.0
    collision: str = "interlock"        # "interlock" | "box"
    clearance_mm: float = 0.15          # real-scale mm; negative creates interference (press)
    mu_static: float = 0.6              # ABS-on-ABS is ~0.3-0.5; a bit higher helps grasping
    mu_dynamic: float = 0.5
    contact_model: str = "point"        # "point" | "hydroelastic"
    hydroelastic_modulus: float = 5.0e7 # Pa, only used for hydroelastic
    hunt_crossley_dissipation: float = 1.0
    mass_override: Optional[float] = None  # kg; None = derived from size
    point_stiffness: Optional[float] = None  # N/m; None = Drake default

    @property
    def press_fit(self) -> bool:
        return self.collision == "interlock" and self.clearance_mm < 0


PARAMS = SimParams()
PITCH = PITCH_MM * PARAMS.scale * 1e-3  # stud spacing in the simulation (m)

# Baseplate size in studs, and where its (0, 0) corner sits in the world; its
# top surface is at z = 0, centered about 0.6 m in front of the iiwa base.
BOARD_STUDS = (16, 16)
BOARD_ORIGIN = [0.6 - BOARD_STUDS[0] * PITCH / 2, -BOARD_STUDS[1] * PITCH / 2, 0.0]

# Supply plate: where bricks start, at rotation 0, to the robot's right of the
# board. SUPPLY_GAP free studs between neighbors let the open fingers fit.
SUPPLY_STUDS = (16, 12)
SUPPLY_ORIGIN = [0.5 - SUPPLY_STUDS[0] * PITCH / 2, -0.35 - SUPPLY_STUDS[1] * PITCH / 2, 0.0]
SUPPLY_GAP = 2

SPAWN_CLEARANCE = 0.001  # bricks spawn this far above their seat and settle (m)
GENERATED = Path(__file__).parent / "generated_models"  # SDF cache
