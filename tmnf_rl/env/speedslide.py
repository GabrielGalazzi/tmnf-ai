"""The perfect speedslide angle of TMNF's Stadium car, after TM-AlgoCrack.

TM-AlgoCrack (https://github.com/TomashuTTTT7/TM-AlgoCrack: cracks/speedslide_writeup.md,
cracks/sd_quality.as, cracks/speedslide_crack.py) reverse-engineered the car's side friction from the
game's code. While sliding, the car gets a constant 10 N of acceleration whatever its speed, against
5.5 N when driving normally above 400 km/h, which is why a speedslide gains speed there. The slide
is used fully when the side friction, 20 x |lateral speed| (m/s, car frame), reaches twice the
maximum side friction for the forward speed; more only costs speed. The perfect lateral speed is
therefore max side friction / 10 m/s, and the perfect slip angle atan(that / forward speed).

The maximum side friction falls from 80 (up to 100 km/h) to 55 (500 km/h and above), times the
surface's multiplier: 0.25 on dirt, 0.15 on grass, 1 on road, platform and everything else
(TM-AlgoCrack treats only Dirt and Grass apart).

Checked 2026-11-04 on the A01 world record ghost (Example_replay.gbx, scratch script): through both
slide zones at 400 km/h or more, its |slip| / perfect angle has median 1.04 (10-90%: 0.60-1.09);
the perfect angle falls from 3.08 deg at 401 km/h to 2.20 at 515 km/h.
"""

from __future__ import annotations

import math

import numpy as np

# Maximum side friction by forward speed (km/h), interpolated linearly, constant past both ends
MAX_SIDE_FRICTION_KMH = (0.0, 100.0, 200.0, 300.0, 400.0, 500.0)
MAX_SIDE_FRICTION = (80.0, 80.0, 75.0, 67.0, 60.0, 55.0)
# TM::PlugSurfaceMaterialId values (the order of tools/probe.py's MATERIALS)
GRASS, DIRT = 2, 6
MATERIAL_SIDE_FRICTION = {GRASS: 0.15, DIRT: 0.25}  # every other surface: 1.0


def max_side_friction(forward_kmh: float) -> float:
    return float(np.interp(forward_kmh, MAX_SIDE_FRICTION_KMH, MAX_SIDE_FRICTION))


def surface_multiplier(wheel_contact: np.ndarray, wheel_material: np.ndarray) -> float:
    """Mean side-friction multiplier of the wheels touching the ground; 0 with none."""
    touching = [MATERIAL_SIDE_FRICTION.get(int(m), 1.0) for c, m in zip(wheel_contact, wheel_material) if c]
    return sum(touching) / len(touching) if touching else 0.0


def perfect_slip_deg(forward_mps: float, multiplier: float = 1.0) -> float:
    """The slip angle (degrees, unsigned) of a perfect speedslide at this forward speed (m/s, > 0)."""
    lateral = max_side_friction(forward_mps * 3.6) * multiplier / 10
    return math.degrees(math.atan2(lateral, forward_mps))


def closeness(slip_deg: float, perfect_deg: float, tolerance: float) -> float:
    """1 at |slip| = the perfect angle, linearly down to 0 at tolerance x the perfect angle away from it."""
    return max(0.0, 1.0 - abs(abs(slip_deg) - perfect_deg) / (tolerance * perfect_deg))
