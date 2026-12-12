"""Terminal and launch use the same defaults and checks."""
import math

# Each slot leaves clear straight track before and after a pass.
BOX_SLOTS = (60, 89, 197, 335, 364, 393, 536, 599, 686, 918, 983)
PACE_OPTIONS = (0.5, 1.0, 1.5, 2.0)
FIELDS = {
    "seed": ("Layout seed", 2),
    "boxes": (f"Boxes (0-{len(BOX_SLOTS)})", 1),
    "pace": ("Sim target (x)", 1.0),
    "max_speed": ("Maximum speed (m/s)", 5.0),
    "corner_speed": ("Cornering cap (m/s)", 3.0),
    "pass_speed": ("Overtaking cap (m/s)", 2.5),
    "detection": ("Obstacle detection (m)", 10.0),
}


def validate(values):
    if values["pace"] not in PACE_OPTIONS:
        raise ValueError("Choose 0.5, 1, 1.5 or 2 for the simulation target.")
    if not 0 <= values["boxes"] <= len(BOX_SLOTS):
        raise ValueError(f"Choose 0 to {len(BOX_SLOTS)} boxes.")
    for key in ("max_speed", "corner_speed", "pass_speed", "detection"):
        if not math.isfinite(values[key]) or values[key] <= 0:
            raise ValueError(f"{FIELDS[key][0]} must be positive and finite.")
    if values["detection"] > 16:
        raise ValueError("LiDAR range is 16 m. Choose a shorter detection distance.")
