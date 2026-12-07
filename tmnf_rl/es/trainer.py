"""Phase 1 training loop: evolution strategies over the MLP policy.

Each generation the optimizer proposes `population` parameter vectors, one
episode scores each, and the scores update the search distribution. All the
episodes of a generation share one seed (the env's first_steer_noise), so the
candidates are compared on the same start while each generation gets a new
one. Everything needed to continue is saved after every generation.

Run directory:
    es_config.yaml, env_config.yaml   the configs as used
    log.csv                           one row per generation
    center.npz                        the unperturbed policy of the latest generation
    center_gNNNN.npz                  a copy of it every checkpoint_every generations
    best.npz                          the best episode so far: params, result and actions
    state.pkl                         optimizer state, for resuming
"""

from __future__ import annotations

import csv
import dataclasses
import logging
import math
import os
import pickle
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import yaml

from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.eval.rollout import EpisodeResult

from .cmaes import SepCMAES
from .config import ESConfig
from .openai_es import OpenAIES
from .policy import MLPPolicy, MLPSpec
from .pool import Evaluator

log = logging.getLogger(__name__)

Optimizer = OpenAIES | SepCMAES


@dataclass
class TrainState:
    optimizer: Optimizer
    spec: MLPSpec
    generation: int = 0  # next generation to run
    episodes: int = 0
    env_steps: int = 0
    wall_s: float = 0.0
    best_return: float = -math.inf
    best_lap_ms: int | None = None
    finish_streak: int = 0  # consecutive center evaluations that finished


def make_optimizer(cfg: ESConfig, theta: np.ndarray, seed: np.random.SeedSequence | int) -> Optimizer:
    if cfg.algorithm == "openai_es":
        return OpenAIES(theta, cfg.population, cfg.sigma, cfg.learning_rate, cfg.weight_decay, seed)
    return SepCMAES(theta, cfg.population, cfg.sigma, seed)


# ---------------------------------------------------------------------- run directory


def start_run(cfg: ESConfig, env_cfg: EnvConfig, run_dir: Path) -> TrainState:
    """Creates the run directory and the initial search distribution."""
    env = TMNFEnv(env_cfg)  # loads the center line, does not connect
    spec = MLPSpec(env.actor_size, int(env.action_space.n), cfg.hidden, cfg.activation)
    init_seed, search_seed = np.random.SeedSequence(cfg.seed).spawn(2)
    theta = spec.init_params(np.random.default_rng(init_seed))
    run_dir.mkdir(parents=True, exist_ok=False)
    save_configs(run_dir, cfg, env_cfg)
    state = TrainState(make_optimizer(cfg, theta, search_seed), spec)
    save_state(run_dir, state)
    return state


def load_run(run_dir: Path) -> tuple[ESConfig, EnvConfig, TrainState]:
    cfg = ESConfig.from_yaml(run_dir / "es_config.yaml")
    env_cfg = EnvConfig.from_yaml(run_dir / "env_config.yaml")
    with (run_dir / "state.pkl").open("rb") as f:
        state = pickle.load(f)
    return cfg, env_cfg, state


def save_configs(run_dir: Path, cfg: ESConfig, env_cfg: EnvConfig) -> None:
    for name, config in (("es_config.yaml", cfg), ("env_config.yaml", env_cfg)):
        plain = {f.name: _plain(getattr(config, f.name)) for f in fields(config)}
        (run_dir / name).write_text(yaml.safe_dump(plain, sort_keys=False))


def save_state(run_dir: Path, state: TrainState) -> None:
    tmp = run_dir / "state.pkl.tmp"
    with tmp.open("wb") as f:
        pickle.dump(state, f)
    os.replace(tmp, run_dir / "state.pkl")


def _plain(value):
    """Config values as YAML-safe types."""
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


# ---------------------------------------------------------------------- training


def episode_seed(cfg: ESConfig, generation: int) -> int:
    """The env seed of every episode in a generation (a function of the run's seed, so resuming is exact)."""
    return int(np.random.SeedSequence([cfg.seed, generation]).generate_state(1)[0])


def same_actions_fraction(results: Sequence[EpisodeResult]) -> float:
    """Share of the episodes that played the most common action sequence: 1 = every candidate drove alike."""
    return max(Counter(r.actions for r in results).values()) / len(results)


def adapt_sigma(cfg: ESConfig, sigma: float, same_actions: float) -> float:
    """OpenAI-ES mutation strength for the next generation (see ESConfig.sigma_max)."""
    if same_actions >= cfg.stall_fraction:
        return min(cfg.sigma_max, sigma * cfg.sigma_growth)
    return max(cfg.sigma, sigma / cfg.sigma_growth)


def check_instances_agree(evaluator: Evaluator, params: np.ndarray, seed: int | None = None, norm=None) -> bool:
    """Scores are only comparable if every game instance plays a policy identically.

    `norm`: the policy's input normalization (PPO collectors only)."""
    results = evaluator.evaluate_on_all(params, seed) if norm is None else evaluator.evaluate_on_all(params, seed, norm)
    if all(r == results[0] for r in results[1:]):
        log.info("all %d game instances agree on the initial policy (%s)", len(results), results[0].summary())
        return True
    log.error(
        "the game instances disagree on the same policy (%s): scores will not be comparable. "
        "Check that every instance runs the same map with the same settings.",
        "; ".join(f"return {r.total_reward:.3f}, {r.summary()}" for r in results),
    )
    return False


def train(cfg: ESConfig, run_dir: Path, state: TrainState, evaluator: Evaluator) -> TrainState:
    """Runs generations up to cfg.generations, cfg.max_wall_hours or the stop criterion, updating state in place."""
    opt = state.optimizer
    if state.generation == 0 and evaluator.n_instances > 1:
        check_instances_agree(evaluator, opt.center, episode_seed(cfg, 0))

    while state.generation < cfg.generations:
        if cfg.max_wall_hours is not None and state.wall_s >= cfg.max_wall_hours * 3600:
            log.info("wall-clock cap reached (%s of %g h): stopping at generation %d",
                     _duration(state.wall_s), cfg.max_wall_hours, state.generation)
            break
        g = state.generation
        t0 = time.perf_counter()
        candidates = opt.ask()
        center = opt.center.copy()
        with_center = cfg.eval_center_every > 0 and g % cfg.eval_center_every == 0
        jobs = [*candidates, center] if with_center else list(candidates)
        results = evaluator.evaluate(jobs, [episode_seed(cfg, g)] * len(jobs))
        fitness = np.array([r.total_reward for r in results[: len(candidates)]])
        stats = opt.tell(fitness)
        same = same_actions_fraction(results[: len(candidates)])
        if cfg.algorithm == "openai_es" and cfg.sigma_max:
            opt.sigma = adapt_sigma(cfg, opt.sigma, same)
        elapsed = time.perf_counter() - t0
        center_result = results[-1] if with_center else None

        steps = sum(r.steps for r in results)
        state.episodes += len(results)
        state.env_steps += steps
        state.wall_s += elapsed
        laps = [r.finish_time_ms for r in results if r.finished]
        if laps and (state.best_lap_ms is None or min(laps) < state.best_lap_ms):
            state.best_lap_ms = min(laps)

        i = int(np.argmax([r.total_reward for r in results]))
        if results[i].total_reward > state.best_return:
            state.best_return = results[i].total_reward
            _save_policy(run_dir / "best.npz", state.spec, jobs[i], cfg, g, results[i])
        _save_policy(run_dir / "center.npz", state.spec, center, cfg, g, center_result)
        if cfg.checkpoint_every > 0 and g % cfg.checkpoint_every == 0:
            _save_policy(run_dir / f"center_g{g:04d}.npz", state.spec, center, cfg, g, center_result)
        if center_result is not None:
            state.finish_streak = state.finish_streak + 1 if center_result.finished else 0

        state.generation += 1
        _append_csv(run_dir / "log.csv", _log_row(g, state, fitness, results, center_result, elapsed, same, stats))
        save_state(run_dir, state)
        log.info(_progress_line(cfg, state, fitness, results, center_result, elapsed, same, stats))

        if cfg.stop_after_finishes and state.finish_streak >= cfg.stop_after_finishes:
            log.info("the center policy finished %d evaluations in a row: stopping", state.finish_streak)
            break
    return state


def _save_policy(
    path: Path, spec: MLPSpec, params: np.ndarray, cfg: ESConfig, generation: int, result: EpisodeResult | None
) -> None:
    meta = {
        "source": "es",
        "algorithm": cfg.algorithm,
        "generation": generation,
        "env_config": "env_config.yaml",
        "result": dataclasses.asdict(result) if result is not None else None,
    }
    MLPPolicy(spec, params, meta).save(path)


def _log_row(
    g: int,
    state: TrainState,
    fitness: np.ndarray,
    results: list[EpisodeResult],
    center: EpisodeResult | None,
    elapsed: float,
    same_actions: float,
    stats: dict[str, float],
) -> dict:
    population = results[: len(fitness)]
    laps = [r.finish_time_ms for r in population if r.finished]
    steps = sum(r.steps for r in results)
    return {
        "generation": g,
        "episodes": state.episodes,
        "env_steps": state.env_steps,
        "wall_s": round(state.wall_s, 1),
        "gen_s": round(elapsed, 2),
        "steps_per_s": round(steps / elapsed, 1),
        "return_max": round(float(fitness.max()), 4),
        "return_mean": round(float(fitness.mean()), 4),
        "return_median": round(float(np.median(fitness)), 4),
        "return_min": round(float(fitness.min()), 4),
        "finished": len(laps),
        "lap_min_ms": min(laps) if laps else "",
        "same_actions": round(same_actions, 3),
        "center_return": round(center.total_reward, 4) if center else "",
        "center_finished": int(center.finished) if center else "",
        "center_lap_ms": center.finish_time_ms if center and center.finished else "",
        "center_progress": round(center.progress, 4) if center else "",
        "best_return": round(state.best_return, 4),
        "best_lap_ms": state.best_lap_ms if state.best_lap_ms is not None else "",
        "timing_anomalies": sum(r.timing_anomalies for r in results),
        **{k: float(f"{v:.6g}") for k, v in stats.items()},
    }


def _append_csv(path: Path, row: dict) -> None:
    new = not path.exists() or path.stat().st_size == 0
    if new:
        fieldnames = list(row)
    else:  # keep the existing columns, e.g. in a run started by an older version
        with path.open(newline="") as f:
            fieldnames = next(csv.reader(f))
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="", extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)


def _progress_line(
    cfg: ESConfig,
    state: TrainState,
    fitness: np.ndarray,
    results: list[EpisodeResult],
    center: EpisodeResult | None,
    elapsed: float,
    same_actions: float,
    stats: dict[str, float],
) -> str:
    finished = sum(r.finished for r in results[: len(fitness)])
    parts = [
        f"gen {state.generation - 1}/{cfg.generations}",
        f"return max {fitness.max():.2f} mean {fitness.mean():.2f}",
        f"finished {finished}/{len(fitness)}",
        f"same actions {same_actions:.0%}",
    ]
    if cfg.algorithm == "openai_es" and cfg.sigma_max:
        parts.append(f"sigma {stats['sigma']:.3g}")
    if center is not None:
        parts.append(f"center {center.total_reward:.2f} ({center.summary()})")
    if state.best_lap_ms is not None:
        parts.append(f"best lap {state.best_lap_ms / 1000:.2f} s")
    remaining = max(0, cfg.generations - state.generation)
    eta = _duration(state.wall_s / state.generation * remaining) if state.generation else "?"
    parts.append(f"{elapsed:.1f} s, {sum(r.steps for r in results) / elapsed:.0f} steps/s, eta {eta}")
    return " | ".join(parts)


def _duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m{int(seconds % 60):02d}s"
