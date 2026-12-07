"""TD3's replay buffer: a ring of the latest transitions, sampled uniformly.

Observations are stored raw (float32) and the rewards unscaled: the learner
normalizes the observations and scales the rewards with its current
statistics when it samples, so that old transitions read like new ones.
`terminated` marks transitions into a terminal state (no bootstrap); a
truncated episode (time limit, lost connection) bootstraps as usual.

A transition can span several steps (`n_step_segment`): its reward is then
the discounted sum of the rewards of `horizon` steps, next_obs the
observation after the last of them, and the learner bootstraps with
gamma ** horizon. Plain transitions have horizon 1 (also in files saved
before horizons existed).

torch-free.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tmnf_rl.ppo.collector import Segment

_FIELDS = ("obs", "actions", "rewards", "next_obs", "terminated", "horizon")


def n_step_segment(segment: Segment, n: int, gamma: float) -> tuple[Segment, np.ndarray]:
    """The segment's transitions with n-step targets, and their horizons k: for step i, reward = sum over
    j < k of gamma^j r_(i+j), next_obs and terminated those of step i+k-1, where k = n, or fewer where the
    episode ends (terminated or truncated) or the segment does (its last step is a cut: the bootstrap
    observation is then next_obs there). n = 1 returns the segment unchanged (horizons 1)."""
    size = len(segment)
    if n == 1 or size == 0:
        return segment, np.ones(size, dtype=np.int16)
    ends = np.asarray(segment.terminated, dtype=bool) | np.asarray(segment.truncated, dtype=bool)
    stop = np.empty(size, dtype=np.int64)  # the last step of each step's episode within the segment
    last = size - 1
    for i in range(size - 1, -1, -1):
        if ends[i]:
            last = i
        stop[i] = last
    rewards = np.asarray(segment.rewards, dtype=np.float64)
    powers = gamma ** np.arange(n)
    out = np.empty(size)
    horizon = np.empty(size, dtype=np.int16)
    boot = np.empty(size, dtype=np.int64)
    for i in range(size):
        j = min(i + n, stop[i] + 1)
        out[i] = powers[: j - i] @ rewards[i:j]
        horizon[i], boot[i] = j - i, j - 1
    multi = Segment(segment.obs, segment.actions, out, segment.next_obs[boot], np.asarray(segment.terminated)[boot],
                    np.asarray(segment.truncated)[boot], starts=segment.starts)
    return multi, horizon


class ReplayBuffer:
    def __init__(self, capacity: int, obs_size: int, action_dim: int):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, obs_size), dtype=np.float32)
        self.actions = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_size), dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=bool)
        self.horizon = np.ones(self.capacity, dtype=np.int16)  # steps a transition spans (n-step targets)
        self.pos = 0  # where the next transition goes
        self.size = 0

    def __len__(self) -> int:
        return self.size

    @property
    def nbytes(self) -> int:
        return sum(getattr(self, name).nbytes for name in _FIELDS)

    def add(self, segment: Segment, horizon: np.ndarray | None = None) -> None:
        """Adds the segment's transitions; `horizon` = the steps each spans (n_step_segment), None = 1."""
        n = len(segment)
        if n > self.capacity:  # only the last `capacity` transitions fit
            self.add(_tail(segment, self.capacity), None if horizon is None else horizon[-self.capacity:])
            return
        idx = (self.pos + np.arange(n)) % self.capacity
        self.obs[idx] = segment.obs
        self.actions[idx] = np.asarray(segment.actions, dtype=np.float32).reshape(n, -1)
        self.rewards[idx] = segment.rewards
        self.next_obs[idx] = segment.next_obs
        self.terminated[idx] = segment.terminated
        self.horizon[idx] = 1 if horizon is None else horizon
        self.pos = int((self.pos + n) % self.capacity)
        self.size = min(self.capacity, self.size + n)

    def sample(self, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        if self.size == 0:
            raise ValueError("the replay buffer is empty")
        idx = rng.integers(0, self.size, n)
        return {name: getattr(self, name)[idx] for name in _FIELDS}

    def _ordered(self) -> np.ndarray:
        """Indices of the stored transitions, oldest first."""
        start = self.pos if self.size == self.capacity else 0
        return (start + np.arange(self.size)) % self.capacity

    def save(self, path: str | Path) -> None:
        """Writes the stored transitions, oldest first (uncompressed .npz; written to a temporary file, then
        renamed, so that an interrupted save leaves the previous file)."""
        path = Path(path)
        idx = self._ordered()
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, **{name: getattr(self, name)[idx] for name in _FIELDS})
        tmp.replace(path)

    def load(self, path: str | Path) -> int:
        """Adds the transitions of a saved buffer (the newest `capacity` if there are more); returns how many."""
        with np.load(path) as data:
            arrays = {name: data[name] for name in _FIELDS if name in data}  # older files: no horizon (all 1)
        n = len(arrays["rewards"])
        if n and arrays["obs"].shape[1] != self.obs.shape[1]:
            raise ValueError(f"{path} holds observations of {arrays['obs'].shape[1]} inputs, the run has "
                             f"{self.obs.shape[1]}")
        seg = Segment(arrays["obs"], arrays["actions"], arrays["rewards"].astype(np.float64), arrays["next_obs"],
                      arrays["terminated"], np.zeros(n, dtype=bool))
        if n:
            self.add(seg, arrays.get("horizon"))
        return min(n, self.capacity)


def _tail(segment: Segment, n: int) -> Segment:
    return Segment(segment.obs[-n:], segment.actions[-n:], segment.rewards[-n:], segment.next_obs[-n:],
                   segment.terminated[-n:], segment.truncated[-n:])
