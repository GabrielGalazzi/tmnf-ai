"""The ES policy that seeds Phase 4's PPO by distillation, and the checks that it fits.

A seed is any MLPPolicy .npz, normally an ES run's center.npz. Its network
can differ from the PPO actor's (the actor learns its actions, it does not
copy its weights), but it must act in the same observation and action
space: the same observation size and number of actions, and an env config
(the one saved next to it by the trainers) that builds the same observation
from the same state (tmnf_rl.env.compat). Anything else raises
SeedMismatchError.

The actor learns the seed's argmax actions by cross-entropy with label
smoothing; label_smoothing_for_entropy gives the smoothing whose target
distribution has a chosen entropy.

torch-free: the tools and the rollout workers import tmnf_rl.ppo.
"""

from __future__ import annotations

import csv
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.env.compat import observation_differences, other_differences
from tmnf_rl.es.policy import MLPPolicy, MLPSpec

log = logging.getLogger(__name__)


class SeedMismatchError(ValueError):
    """The seed does not act in the PPO run's observation and action space."""


@dataclass(frozen=True)
class Seed:
    path: Path
    policy: MLPPolicy  # the ES network, as saved
    env_config_path: Path  # the env config the seed was trained with

    @property
    def spec(self) -> MLPSpec:
        return self.policy.spec


def describe(spec: MLPSpec) -> str:
    return f"{spec.obs_size} -> {' -> '.join(map(str, spec.hidden))} -> {spec.n_actions} ({spec.activation})"


def seed_env_config_path(path: Path, policy: MLPPolicy, override: str | Path | None = None) -> Path:
    """The env config a checkpoint was trained with: `override`, or the one its meta names next to it."""
    if override is not None:
        return Path(override)
    return path.parent / policy.meta.get("env_config", "env_config.yaml")


def load_seed(path: str | Path, env_cfg: EnvConfig, seed_env_config: str | Path | None = None) -> Seed:
    """Loads a checkpoint to label states of the env `env_cfg`.

    Raises SeedMismatchError if it expects another observation or action space.
    """
    path = Path(path)
    if not path.exists():
        raise SeedMismatchError(f"seed checkpoint {path} does not exist (train ES first, or pass another one)")
    policy = MLPPolicy.load(path)
    env = TMNFEnv(env_cfg)  # loads the center line and walls, does not connect
    sizes = (env.observation_space.shape[0], int(env.action_space.n))
    if (policy.spec.obs_size, policy.spec.n_actions) != sizes:
        raise SeedMismatchError(
            f"the seed's network is {describe(policy.spec)} but the PPO env gives {sizes[0]} observations and "
            f"{sizes[1]} actions: use the env config the seed was trained with"
        )

    env_path = seed_env_config_path(path, policy, seed_env_config)
    if not env_path.exists():
        raise SeedMismatchError(
            f"no env config for the seed at {env_path}: pass seed_env_config, the env config it was trained with"
        )
    seed_env = EnvConfig.from_yaml(env_path)
    diffs = observation_differences(seed_env, env_cfg)
    if diffs:
        raise SeedMismatchError(
            f"the seed was trained on observations built differently ({env_path} vs the PPO env config):\n  "
            + "\n  ".join(diffs)
        )
    other = other_differences(seed_env, env_cfg)
    if other:
        log.warning("the seed's env config differs in reward or termination settings (allowed): %s", "; ".join(other))
    if policy.meta.get("source") != "es":
        log.warning("%s is not an ES checkpoint (source %s); seeding from it anyway", path, policy.meta.get("source"))
    return Seed(path, policy, env_path)


def es_run_budget(seed: Seed) -> dict | None:
    """The environment steps of the ES run the seed comes from, from its log.csv (None without one).

    env_steps is the whole run's (candidates and center evaluations), env_steps_to_seed those up to
    the generation the checkpoint was saved at.
    """
    log_path = seed.path.parent / "log.csv"
    if not log_path.exists():
        log.warning("no log.csv next to %s: the ES run's steps are unknown", seed.path)
        return None
    with log_path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    generation = seed.policy.meta.get("generation")
    at_seed = next((r for r in rows if generation is not None and int(r["generation"]) == generation), rows[-1])
    last = rows[-1]
    return {
        "run_dir": str(seed.path.parent),
        "generations": int(last["generation"]) + 1,
        "seed_generation": generation,
        "episodes": int(last["episodes"]),
        "env_steps": int(last["env_steps"]),
        "env_steps_to_seed": int(at_seed["env_steps"]),
        "wall_s": float(last["wall_s"]),
    }


# ---------------------------------------------------------------------- entropy


def log_softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def entropy(logits: np.ndarray) -> np.ndarray:
    """Entropy in nats of softmax(logits), per row."""
    log_p = log_softmax(logits)
    return -(np.exp(log_p) * log_p).sum(axis=-1)


def smoothed_entropy(n_actions: int, smoothing: float) -> float:
    """Entropy of the label-smoothed target: 1 - smoothing + smoothing / n on the label, smoothing / n elsewhere."""
    other = smoothing / n_actions
    top = 1.0 - smoothing + other
    return -sum(p * math.log(p) for p in (top, *[other] * (n_actions - 1)) if p > 0)


def label_smoothing_for_entropy(n_actions: int, target: float) -> float:
    """The label smoothing whose target distribution has `target` nats of entropy (bisection).

    The entropy grows with the smoothing up to the uniform distribution (smoothing 1, ln n_actions).
    """
    if not 0 <= target <= math.log(n_actions):
        raise ValueError(f"target entropy {target} is outside [0, ln {n_actions} = {math.log(n_actions):.3f}]")
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if smoothed_entropy(n_actions, mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
