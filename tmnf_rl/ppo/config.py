from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from tmnf_rl.env.config import EnvConfig


@dataclass(frozen=True)
class PPOConfig:
    env: str  # environment config: YAML of EnvConfig fields
    env_overrides: dict = field(default_factory=dict)  # EnvConfig fields changed for training only
    ports: tuple[int, ...] | None = None  # one per game instance; None = the env config's port

    # Budget
    total_steps: int = 3_000_000  # training env steps, all instances together
    n_steps: int = 512  # steps per instance per iteration (512 x 50 ms = 25.6 s of race time)

    # PPO
    learning_rate: float = 3e-4  # Adam
    epochs: int = 10  # passes over each iteration's batch
    minibatches: int = 4  # per epoch
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5  # applied to the actor and the critic separately
    target_kl: float | None = None  # end an iteration's epochs early once the approximate KL exceeds this
    # Entropy bonus, annealed linearly from ent_coef to ent_coef_final over the first ent_anneal_steps
    # training steps (0 = ent_coef throughout): high early on so that the policy keeps exploring.
    ent_coef: float = 0.02
    ent_coef_final: float = 0.002
    ent_anneal_steps: int = 1_000_000
    seed: int = 0

    # Policy network: the same as ES, so that the comparison is fair. The critic has the same
    # hidden layers and its own weights.
    hidden: tuple[int, ...] = (64, 64)
    activation: str = "tanh"
    # Learner threads (the games wait during the update). 2048 samples x 10 epochs take ~0.25 s
    # at 64x64 on any thread count; at 256x256, 0.77 s on 1 thread and 0.51 s on 4.
    torch_threads: int = 1

    # Bookkeeping
    eval_every: int = 5  # greedy episode on every instance every N iterations (0 = only after the last)
    checkpoint_every: int = 25  # keep a copy of the policy every N iterations
    stop_after_finishes: int = 0  # stop once all greedy episodes finished this many evaluations in a row (0 = never)

    def __post_init__(self):
        if self.n_steps < 1 or self.epochs < 1 or self.minibatches < 1:
            raise ValueError("n_steps, epochs and minibatches must be at least 1")
        if self.minibatches > self.n_steps:
            raise ValueError(f"{self.minibatches} minibatches out of {self.n_steps} steps per instance")
        if not (0 < self.gamma <= 1 and 0 <= self.gae_lambda <= 1):
            raise ValueError("gamma must be in (0, 1] and gae_lambda in [0, 1]")
        if self.ent_anneal_steps < 0:
            raise ValueError("ent_anneal_steps must be 0 (no annealing) or positive")

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> PPOConfig:
        data = yaml.safe_load(Path(path).read_text()) or {}
        data.update(overrides)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
        for key in ("hidden", "ports"):
            if key in data and data[key] is not None:
                data[key] = tuple(data[key])
        if data.get("env_overrides") is None:
            data.pop("env_overrides", None)
        return cls(**data)

    def env_config(self) -> EnvConfig:
        return EnvConfig.from_yaml(self.env, **self.env_overrides)

    def entropy_coef(self, train_steps: int) -> float:
        """The entropy coefficient after `train_steps` training steps."""
        if self.ent_anneal_steps == 0:
            return self.ent_coef
        frac = min(1.0, train_steps / self.ent_anneal_steps)
        return self.ent_coef + frac * (self.ent_coef_final - self.ent_coef)

    def replace(self, **changes) -> PPOConfig:
        return dataclasses.replace(self, **changes)
