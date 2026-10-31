"""Discrete action sets: steering levels x {accelerate, coast, brake}.

The default (binary) set steers with the left/right keys, {left, straight, right}
x {accelerate, coast, brake} = 9 actions. With analog steering (EnvConfig
analog_steer_step) the steering is a fraction of full lock from -1 (full left)
to +1 (full right) in steps of analog_steer_step, sent through TMInterface's
analog input; the left/right keys stay released. Both number the actions
steering-major: index = steering level * 3 + throttle.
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
    def for_step(cls, step: float | None) -> ActionSet:
        return cls.binary() if step is None else cls.analog_steps(step)

    @property
    def n(self) -> int:
        return len(self.steer_levels) * len(THROTTLES)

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
