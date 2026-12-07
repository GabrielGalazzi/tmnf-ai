"""Observation normalization as a policy applies it: (obs - mean) / std, clipped.

The learner keeps running statistics of the continuous inputs (in
tmnf_rl.ppo.agent.ActorCritic, updated from every batch) and hands their
current values to the rollout workers with the weights each iteration, so a
rollout is a function of what it was sent and stays reproducible. Exported
policies (.npz) carry them too, so every place a policy runs (collectors,
tmnf_rl.tools.evaluate, compare_policies) applies the same normalization.

Binary and one-hot inputs have mean 0 and std 1 here, i.e. pass unchanged
(they are 0 or 1, inside the clip).

torch-free: the rollout workers use it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObsNorm:
    mean: np.ndarray  # (n,) float64
    std: np.ndarray  # (n,) float64, > 0
    clip: float = 5.0

    def __post_init__(self):
        object.__setattr__(self, "mean", np.asarray(self.mean, dtype=np.float64))
        object.__setattr__(self, "std", np.asarray(self.std, dtype=np.float64))
        if self.mean.shape != self.std.shape or self.mean.ndim != 1:
            raise ValueError(f"mean and std must be vectors of one size, got {self.mean.shape} and {self.std.shape}")
        if np.any(self.std <= 0):
            raise ValueError("std must be positive")

    @property
    def size(self) -> int:
        return len(self.mean)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(obs, dtype=np.float64) - self.mean) / self.std, -self.clip, self.clip)

    def head(self, n: int) -> ObsNorm:
        """The normalization of the first n inputs (the actor's, of the critic's observation)."""
        return ObsNorm(self.mean[:n], self.std[:n], self.clip)

    @classmethod
    def identity(cls, n: int, clip: float = 5.0) -> ObsNorm:
        return cls(np.zeros(n), np.ones(n), clip)

    # ------------------------------------------------------------------ io (.npz entries)

    def arrays(self) -> dict[str, np.ndarray]:
        return {"norm_mean": self.mean, "norm_std": self.std, "norm_clip": np.float64(self.clip)}

    @classmethod
    def from_arrays(cls, data) -> ObsNorm | None:
        """From an .npz written with arrays(); None if it has no normalization."""
        if "norm_mean" not in data:
            return None
        return cls(data["norm_mean"], data["norm_std"], float(data["norm_clip"]))
