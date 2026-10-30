from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from tmnf_rl.env.config import EnvConfig

ALGORITHMS = ("openai_es", "sep_cmaes")


@dataclass(frozen=True)
class ESConfig:
    env: str  # environment config: YAML of EnvConfig fields
    env_overrides: dict = field(default_factory=dict)  # EnvConfig fields changed for training only
    ports: tuple[int, ...] | None = None  # one per game instance; None = the env config's port

    # Search
    algorithm: str = "openai_es"  # or "sep_cmaes"
    generations: int = 500
    population: int = 48  # one episode each; OpenAI-ES needs an even number (mirrored pairs)
    sigma: float = 0.02  # OpenAI-ES: perturbation std; sep-CMA-ES: initial step size
    learning_rate: float = 0.01  # OpenAI-ES only: Adam step size
    weight_decay: float = 0.005  # OpenAI-ES only: L2 coefficient
    seed: int = 0

    # Policy network
    hidden: tuple[int, ...] = (64, 64)
    activation: str = "tanh"

    # Bookkeeping
    eval_center_every: int = 1  # also score the unperturbed policy every N generations (0 = never)
    checkpoint_every: int = 25  # keep a copy of the center policy every N generations
    stop_after_finishes: int = 0  # stop once the center has finished this many evaluations in a row (0 = never)

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"unknown algorithm {self.algorithm!r}, expected one of {ALGORITHMS}")
        if self.algorithm == "openai_es" and self.population % 2:
            raise ValueError(f"openai_es needs an even population (mirrored pairs), got {self.population}")

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> ESConfig:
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

    def replace(self, **changes) -> ESConfig:
        return dataclasses.replace(self, **changes)
