"""Discrete action sets: steering levels x {accelerate, coast, brake}.

The default (binary) set steers with the left/right keys, {left, straight, right}
x {accelerate, coast, brake} = 9 actions. With analog steering the steering is
a fraction of full lock from -1 (full left) to +1 (full right), sent through
TMInterface's analog input; the left/right keys stay released. The levels come
from one of three EnvConfig fields: analog_steer_step (every multiple of the
step, 0.1 = 21 levels), steer_levels (that many evenly spaced levels, odd so
that straight is one of them: 21, or 13 for 39 actions) or steer_values (an
explicit list that includes 0). Both sets number the actions steering-major:
index = steering level * 3 + throttle.

The sign convention (negative = left, as TMInterface documents it) is still
unverified live (tools/probe step 5). Level counts are symmetric, so nothing
here depends on it; an asymmetric steer_values list would.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .protocol import STEER_FULL

STEERS = ("left", "straight", "right")
THROTTLES = ("accelerate", "coast", "brake")
STEER_VALUES = {"left": -1.0, "straight": 0.0, "right": 1.0}  # fraction of full lock, negative = left


class Inputs(NamedTuple):
    left: bool
    right: bool
    accelerate: bool
    brake: bool


@dataclass(frozen=True)
class ActionSet:
    steer_levels: tuple[float, ...]  # fractions of full lock, ascending (full left first)
    analog: bool  # False: the levels are -1, 0, 1 and steer with the binary keys

    @classmethod
    def binary(cls) -> ActionSet:
        return cls((-1.0, 0.0, 1.0), analog=False)

    @classmethod
    def analog_steps(cls, step: float) -> ActionSet:
        """Levels -1, -1 + step, ..., 1; step must divide 1 (0.1 gives 21 levels)."""
        k = round(1.0 / step) if 0 < step <= 1 else 0
        if k == 0 or abs(k * step - 1.0) > 1e-9:
            raise ValueError(f"the analog steering step must divide 1 (e.g. 0.1, 0.25, 0.5), got {step}")
        return cls(tuple(i / k for i in range(-k, k + 1)), analog=True)

    @classmethod
    def analog_count(cls, count: int) -> ActionSet:
        """count evenly spaced levels from -1 to 1; odd, so that 0 (straight) is one of them."""
        if count < 3 or count % 2 == 0:
            raise ValueError(f"steer_levels must be an odd number of levels, at least 3 (21, 13, ...), got {count}")
        k = (count - 1) // 2
        return cls(tuple(i / k for i in range(-k, k + 1)), analog=True)

    @classmethod
    def analog_values(cls, values) -> ActionSet:
        """Explicit levels (fractions of full lock); sorted, and 0 must be one of them."""
        levels = tuple(sorted({float(v) for v in values}))
        if len(levels) < 2 or levels[0] < -1 or levels[-1] > 1 or 0.0 not in levels:
            raise ValueError(f"steer_values must hold at least 2 distinct levels in [-1, 1], 0 among them; got {values}")
        return cls(levels, analog=True)

    @classmethod
    def for_step(cls, step: float | None) -> ActionSet:
        return cls.binary() if step is None else cls.analog_steps(step)

    @classmethod
    def from_config(cls, step: float | None, count: int | None = None, values=None) -> ActionSet:
        """The action set of EnvConfig's analog_steer_step, steer_levels and steer_values (at most one set)."""
        given = [name for name, v in (("analog_steer_step", step), ("steer_levels", count), ("steer_values", values))
                 if v is not None]
        if len(given) > 1:
            raise ValueError(f"set at most one of {', '.join(given)}")
        if count is not None:
            return cls.analog_count(count)
        if values is not None:
            return cls.analog_values(values)
        return cls.for_step(step)

    @property
    def n(self) -> int:
        return len(self.steer_levels) * len(THROTTLES)

    def steer_prior(self, beta: float) -> np.ndarray:
        """Probability of each action under a symmetric Beta(beta, beta) over the steering levels.

        Level k (full left first) gets the Beta mass of the k-th of len(steer_levels) equal slices of
        [0, 1], split equally among the throttles. Below 1 the levels get likelier the closer they are
        to full lock, on both sides (equal slices of a U-shaped density); 1 is uniform; above 1 favors
        straight ahead.
        """
        from scipy.special import betainc

        if beta <= 0:
            raise ValueError(f"the Beta parameter must be positive, got {beta}")
        per_level = np.diff(betainc(beta, beta, np.linspace(0.0, 1.0, len(self.steer_levels) + 1)))
        return np.repeat(per_level / len(THROTTLES), len(THROTTLES))

    @property
    def no_op(self) -> int:
        return self.index("straight", "coast")

    @property
    def names(self) -> tuple[str, ...]:
        if not self.analog:
            return tuple(f"{s}+{t}" for s in STEERS for t in THROTTLES)
        return tuple(f"steer{v:+.0%}+{t}" for v in self.steer_levels for t in THROTTLES)

    def index(self, steer: str | float, throttle: str) -> int:
        """Action for a steering ('left', 'straight', 'right' or a fraction of full lock, rounded to
        the nearest level) and a throttle ('accelerate', 'coast', 'brake')."""
        value = STEER_VALUES[steer] if isinstance(steer, str) else float(steer)
        level = int(np.argmin(np.abs(np.asarray(self.steer_levels) - value)))
        return level * len(THROTTLES) + THROTTLES.index(throttle)

    def steer(self, a: int) -> float:
        """Steering of action a as a fraction of full lock (negative = left)."""
        return self.steer_levels[a // len(THROTTLES)]

    def steer_units(self, a: int) -> int:
        """Steering of action a in TMInterface's analog units, [-STEER_FULL, STEER_FULL]."""
        return round(self.steer(a) * STEER_FULL)

    def throttle(self, a: int) -> str:
        return THROTTLES[a % len(THROTTLES)]

    def inputs(self, a: int) -> Inputs:
        """The binary inputs of action a; with analog steering the left/right keys stay released."""
        steer, throttle = self.steer(a), self.throttle(a)
        return Inputs(
            not self.analog and steer < 0, not self.analog and steer > 0, throttle == "accelerate", throttle == "brake"
        )

    @property
    def feature_size(self) -> int:
        return self.n if not self.analog else 1 + len(THROTTLES)

    def features(self, a: int) -> np.ndarray:
        """Action a for the observation: a one-hot with binary steering; with analog steering the
        steering fraction (negative = left) and a throttle one-hot, so that neighbouring levels
        look alike."""
        out = np.zeros(self.feature_size, dtype=np.float32)
        if not self.analog:
            out[a] = 1.0
        else:
            out[0] = self.steer(a)
            out[1 + a % len(THROTTLES)] = 1.0
        return out


BINARY = ActionSet.binary()


def action_index(steer: str, throttle: str) -> int:
    """Index in the binary action set."""
    return BINARY.index(steer, throttle)


ACTIONS: tuple[Inputs, ...] = tuple(BINARY.inputs(a) for a in range(BINARY.n))
ACTION_NAMES: tuple[str, ...] = BINARY.names
N_ACTIONS = BINARY.n
NO_OP = action_index("straight", "coast")
