"""A deterministic continuous-action policy (TD3's actor) that plays the env's discrete actions.

The network (the MLP or the road-and-car network, built as for PPO) has
ACTION_DIM = 2 outputs, squashed by tanh into [-1, 1]: steering, a fraction
of full lock (negative = left, as in tmnf_rl.env.actions), and throttle.
`ContinuousSpec.to_index` maps them onto the env's action set: the nearest
steering level, and accelerate above +1/3, brake below -1/3, coast in
between (the nearest of +1, 0 and -1). So the env, its observation (the last
actions' steering fractions and throttle one-hots) and the exported files
stay those of PPO, and the steering is as fine as the env's levels
(analog_steer_step 0.1: 21 levels).

Saved like every policy (.npz with params, spec, meta and the normalization);
the spec's kind is "continuous" and holds the network's spec and the
steering levels, so tmnf_rl.nets.policies.load_policy, tmnf_rl.es.pool.score
and tmnf_rl.tools.evaluate play it like any other policy.

torch-free: the rollout workers use it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tmnf_rl.env.actions import THROTTLES

from .normalization import ObsNorm

ACTION_DIM = 2  # steering, throttle
THROTTLE_SPLIT = 1.0 / 3.0  # throttle above this accelerates, below minus this brakes, coasts in between
_ACCELERATE, _COAST, _BRAKE = (THROTTLES.index(name) for name in ("accelerate", "coast", "brake"))


@dataclass(frozen=True)
class ContinuousSpec:
    net: Any  # MLPSpec or SimbaSpec with n_actions == ACTION_DIM (the outputs before tanh)
    steer_levels: tuple[float, ...]  # the env's steering levels (ActionSet.steer_levels), ascending

    def __post_init__(self):
        object.__setattr__(self, "steer_levels", tuple(float(v) for v in self.steer_levels))
        if self.net.n_actions != ACTION_DIM:
            raise ValueError(f"a continuous policy's network has {ACTION_DIM} outputs, got {self.net.n_actions}")
        levels = self.steer_levels
        if len(levels) < 2 or list(levels) != sorted(levels) or levels[0] < -1 or levels[-1] > 1:
            raise ValueError(f"steer_levels must be at least 2 ascending fractions in [-1, 1], got {levels}")

    @property
    def obs_size(self) -> int:
        return self.net.obs_size

    @property
    def n_actions(self) -> int:
        """The env's discrete actions it plays (steering levels x throttles), as check_fits compares."""
        return len(self.steer_levels) * len(THROTTLES)

    @property
    def n_params(self) -> int:
        return self.net.n_params

    def to_index(self, action: np.ndarray) -> int:
        """The env's action for a continuous (steering, throttle) in [-1, 1]^2."""
        steer, throttle = float(action[0]), float(action[1])
        level = int(np.argmin(np.abs(np.asarray(self.steer_levels) - steer)))
        if throttle > THROTTLE_SPLIT:
            t = _ACCELERATE
        elif throttle < -THROTTLE_SPLIT:
            t = _BRAKE
        else:
            t = _COAST
        return level * len(THROTTLES) + t


class ContinuousPolicy:
    """The actor in numpy: action(obs) in [-1, 1]^2, and on call the env action it maps to (deterministic)."""

    def __init__(self, spec: ContinuousSpec, params: np.ndarray, meta: dict | None = None, norm: ObsNorm | None = None):
        from .policies import make_policy  # policies imports this module

        self.spec = spec
        self.meta = dict(meta or {})
        self.norm = norm
        self._net = make_policy(spec.net, params, norm=norm)  # validates the sizes
        self.params = self._net.params

    def action(self, obs: np.ndarray) -> np.ndarray:
        """tanh of the network's outputs: (steering, throttle), or (..., 2) for a batch."""
        return np.tanh(self._net.logits(obs))

    def __call__(self, obs: np.ndarray) -> int:
        return self.spec.to_index(self.action(obs))

    def save(self, path: str | Path) -> None:
        from .policies import spec_to_dict

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        params = self.params.astype(np.float32) if self.params.dtype == np.float32 else self.params
        np.savez(
            path,
            params=params,
            spec=json.dumps(spec_to_dict(self.spec)),
            meta=json.dumps(self.meta),
            **(self.norm.arrays() if self.norm is not None else {}),
        )
