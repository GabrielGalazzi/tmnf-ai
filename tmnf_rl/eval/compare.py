"""Deterministic evaluation of saved policies, side by side.

Each policy plays the same greedy episodes (argmax actions, as deployed and
as tmnf_rl.tools.evaluate plays them), one per env seed 0, 1, ..., n - 1.
The game is deterministic, so the seed is what makes the episodes differ:
it draws the env's first_steer_noise (without the noise every episode is
the same one). The summary: completion rate, best and mean lap, mean return
and progress. Phase 4 compares its seed, the seeded PPO run and the PPO run
from scratch this way (tmnf_rl.tools.compare_policies), and the seeded
trainer measures the seed's baseline with the same summary.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.es.policy import MLPPolicy

from .rollout import EpisodeResult


@dataclass(frozen=True)
class EvalSummary:
    episodes: int
    finished: int
    best_lap_ms: int | None
    mean_lap_ms: float | None
    mean_return: float
    mean_progress: float

    @property
    def completion_rate(self) -> float:
        return self.finished / self.episodes if self.episodes else math.nan

    def as_dict(self) -> dict:
        return {**asdict(self), "completion_rate": self.completion_rate}

    def line(self) -> str:
        text = f"{self.finished}/{self.episodes} finished ({self.completion_rate:.0%})"
        if self.finished:
            text += f", lap best {self.best_lap_ms / 1000:.2f} s, mean {self.mean_lap_ms / 1000:.2f} s"
        return text + f", return mean {self.mean_return:.2f}, progress mean {self.mean_progress:.0%}"


def summarize(results: Sequence[EpisodeResult]) -> EvalSummary:
    laps = [r.finish_time_ms for r in results if r.finished]
    return EvalSummary(
        episodes=len(results),
        finished=len(laps),
        best_lap_ms=min(laps) if laps else None,
        mean_lap_ms=float(np.mean(laps)) if laps else None,
        mean_return=float(np.mean([r.total_reward for r in results])) if results else math.nan,
        mean_progress=float(np.mean([r.progress for r in results])) if results else math.nan,
    )


def resolve_checkpoint(path: Path) -> Path:
    """A policy .npz as given, or for a run directory its latest policy: policy.npz (PPO) or center.npz (ES)."""
    if path.is_dir():
        for name in ("policy.npz", "center.npz"):
            if (path / name).exists():
                return path / name
        raise ValueError(f"{path} has no policy.npz or center.npz")
    return path


def checkpoint_label(policy: MLPPolicy) -> str:
    """What a checkpoint is, from its meta: e.g. "es, generation 120" or "ppo seeded, iteration 40"."""
    meta = policy.meta
    kind = meta.get("source", "?")
    if meta.get("run") in ("seeded", "scratch"):
        kind += f" {meta['run']}"
    for key in ("generation", "iteration"):
        if key in meta:
            return f"{kind}, {key} {meta[key]}"
    return kind


def load_for_eval(path: Path, config: Path | None = None, **overrides) -> tuple[MLPPolicy, EnvConfig]:
    """The policy and its env config (`config`, or the one saved next to it), checked to fit each other."""
    policy = MLPPolicy.load(path)
    config_path = config or path.parent / policy.meta.get("env_config", "env_config.yaml")
    if not config_path.exists():
        raise ValueError(f"no env config for {path} at {config_path}; pass one")
    env_cfg = EnvConfig.from_yaml(config_path, **overrides)
    env = TMNFEnv(env_cfg)  # does not connect
    if (policy.spec.obs_size, policy.spec.n_actions) != (env.observation_space.shape[0], env.action_space.n):
        raise ValueError(
            f"{path} expects {policy.spec.obs_size} observations and {policy.spec.n_actions} actions, but "
            f"{config_path} gives {env.observation_space.shape[0]} and {env.action_space.n}"
        )
    return policy, env_cfg


def evaluate_policy(
    policy: MLPPolicy, env_cfg: EnvConfig, episodes: int, ports: Sequence[int] | None = None
) -> list[EpisodeResult]:
    """`episodes` greedy episodes with env seeds 0 .. episodes - 1, spread over the game instances."""
    from tmnf_rl.es.pool import make_evaluator  # not at the top: tmnf_rl.es imports this package

    with make_evaluator(env_cfg, policy.spec, ports) as evaluator:
        return evaluator.evaluate([policy.params] * episodes, list(range(episodes)))


def format_table(rows: Sequence[tuple[str, str, EvalSummary]]) -> str:
    """One line per (policy, label, summary)."""
    header = ("policy", "what", "finished", "best lap", "mean lap", "mean return", "mean progress")
    lines = [header]
    for name, label, s in rows:
        lines.append((
            name,
            label,
            f"{s.finished}/{s.episodes} ({s.completion_rate:.0%})",
            f"{s.best_lap_ms / 1000:.2f} s" if s.best_lap_ms is not None else "-",
            f"{s.mean_lap_ms / 1000:.2f} s" if s.mean_lap_ms is not None else "-",
            f"{s.mean_return:.2f}",
            f"{s.mean_progress:.0%}",
        ))
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    return "\n".join("   ".join(cell.ljust(w) for cell, w in zip(line, widths)).rstrip() for line in lines)
