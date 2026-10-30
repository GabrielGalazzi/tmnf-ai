"""Discrete action set: {left, straight, right} x {accelerate, coast, brake}."""

from __future__ import annotations

from typing import NamedTuple

STEERS = ("left", "straight", "right")
THROTTLES = ("accelerate", "coast", "brake")


class Inputs(NamedTuple):
    left: bool
    right: bool
    accelerate: bool
    brake: bool


def action_index(steer: str, throttle: str) -> int:
    return STEERS.index(steer) * len(THROTTLES) + THROTTLES.index(throttle)


ACTIONS: tuple[Inputs, ...] = tuple(
    Inputs(steer == "left", steer == "right", throttle == "accelerate", throttle == "brake")
    for steer in STEERS
    for throttle in THROTTLES
)
ACTION_NAMES: tuple[str, ...] = tuple(f"{s}+{t}" for s in STEERS for t in THROTTLES)
N_ACTIONS = len(ACTIONS)
NO_OP = action_index("straight", "coast")
