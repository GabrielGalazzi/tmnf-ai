"""One episode with a fixed policy: the unit of every evaluation.

The game is deterministic and so are the learned policies (argmax over
logits), so an episode from a given start state always ends the same way and
one episode per policy is an exact score. The env's first_steer_noise makes
the start differ between episodes; the same seed gives the same episode.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from tmnf_rl.env.actions import BINARY, ActionSet
from tmnf_rl.env.tmnf_env import TMNFEnv

Policy = Callable[[np.ndarray], int]


@dataclass(frozen=True)
class EpisodeResult:
    total_reward: float
    steps: int
    finished: bool
    finish_time_ms: int | None  # race time at the finish: the lap time from the standard start
    progress: float  # fraction of the center line reached when the episode ended
    reason: str  # finished, off_track, no_progress, left_race or time_limit
    actions: tuple[int, ...]
    seed: int | None = None  # passed to env.reset (draws the env's first_steer_noise)
    landing_bonus: bool = False  # the finish earned the env's landing_bonus
    slide_reward: float = 0.0  # total of the env's slide-zone reward
    zone_slip_deg: float | None = None  # mean |slip angle| over the steps in slide zones (None: none)
    # Wall-clock measurements, left out of comparisons: equal results mean equal episodes.
    real_s: float = field(default=0.0, compare=False)
    timing_anomalies: int = field(default=0, compare=False)

    def summary(self) -> str:
        if self.finished:
            return f"finished in {self.finish_time_ms / 1000:.2f} s"
        return f"{self.reason} at {self.progress:.0%}"


def run_episode(
    env: TMNFEnv,
    policy: Policy,
    prefix: Sequence[int] = (),
    options: dict | None = None,
    seed: int | None = None,
) -> EpisodeResult:
    """Runs one episode from the env's start state (or options["start_state"]).

    The first len(prefix) actions come from `prefix` instead of the policy,
    e.g. to hand the policy a perturbed state.
    """
    t0 = time.perf_counter()
    anomalies = env.timing_anomalies
    obs, info = env.reset(seed=seed, options=options)
    actions: list[int] = []
    total = 0.0
    while True:
        action = int(prefix[len(actions)]) if len(actions) < len(prefix) else int(policy(obs))
        obs, reward, terminated, truncated, info = env.step(action)
        actions.append(action)
        total += reward
        if terminated or truncated:
            break
    return EpisodeResult(
        total_reward=float(total),
        steps=len(actions),
        finished=bool(info["finished"]),
        finish_time_ms=info["finish_time_ms"],
        progress=float(info["progress"]),
        reason=str(info["reason"]),
        actions=tuple(actions),
        seed=seed,
        landing_bonus=bool(info["landing_bonus"]),
        slide_reward=float(info["slide_reward_total"]),
        zone_slip_deg=info["zone_slip_deg"],
        real_s=time.perf_counter() - t0,
        timing_anomalies=env.timing_anomalies - anomalies,
    )


def random_actions(n: int, seed: int, actions: ActionSet = BINARY) -> list[int]:
    """Sticky random actions, biased toward accelerating so the car goes somewhere.

    The steering level is uniform over the action set's levels (with binary
    steering: left, straight, right)."""
    rng = np.random.default_rng(seed)
    out: list[int] = []
    while len(out) < n:
        steer = actions.steer_levels[rng.choice(len(actions.steer_levels))]
        throttle = rng.choice(["accelerate", "coast", "brake"], p=[0.75, 0.15, 0.10])
        out += [actions.index(steer, throttle)] * int(rng.integers(1, 8))
    return out[:n]
