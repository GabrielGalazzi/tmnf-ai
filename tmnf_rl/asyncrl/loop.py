"""The asynchronous learner's loop, shared by A3C and TD3 (torch).

The learner hands rollout jobs to idle instances, takes the segments as they
arrive (AsyncCollector.poll) and learns from them in between; the algorithms
(tmnf_rl.asyncrl.a3c, .td3) decide when an instance may start another job,
what to do with a segment, and when and how to learn. Before a job starts,
the actor's current weights go to the shared block, so every job plays the
newest weights there are.

Bookkeeping follows PPO's (tmnf_rl.ppo.trainer): an iteration is
iteration_steps training steps, with one log.csv row each (PPO's columns,
then the algorithm's); every eval_every iterations every instance plays one
greedy episode of the same weights (a snapshot: the learner keeps training
meanwhile, and instances join the round as they finish their jobs), with
PPO's env seeds; best.npz keeps the best of them with the weights that
played it; policy.npz is the latest actor, policy_iNNNN.npz a copy every
checkpoint_every iterations; state.pt is saved with every row. When the
budget is spent, the jobs in progress are trained on, then a last greedy
round is played.

Unlike PPO's, a run with several instances is not reproducible: which
segment arrives first depends on the games' timing. With one instance (the
jobs run in this process) it is.

Run directory:
    <algorithm>_config.yaml, env_config.yaml   the configs as used
    log.csv                                    one row per iteration
    policy.npz, policy_iNNNN.npz, best.npz     policies, as PPO's (TD3: the continuous actor)
    state.pt                                   networks, optimizers and counters, for resuming
    replay.npz                                 TD3's replay buffer (when the run stops)
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
import time
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import yaml

from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.es.trainer import _append_csv, _duration, _plain
from tmnf_rl.eval.rollout import EpisodeResult
from tmnf_rl.nets.normalization import ObsNorm
from tmnf_rl.ppo.collector import Segment
from tmnf_rl.ppo.maps import RewardScaler
from tmnf_rl.ppo.trainer import (
    END_REASONS, _end_counts, _log_row, _seed, _zone_slips, eval_seed, final_air_seconds, ghost_leads,
    speedslide_ratios,
)

from .shared import SharedWeights

log = logging.getLogger(__name__)

_ROLLOUT = 1  # seed key of the rollout jobs, as PPO's rollouts (2 = greedy episodes, via eval_seed)


@dataclass
class AsyncState:
    iteration: int = 0  # rows written to log.csv
    train_steps: int = 0  # steps of the segments received
    env_steps: int = 0  # training and greedy steps together
    episodes: int = 0  # every episode that ended, training and greedy
    wall_s: float = 0.0
    best_return: float = -math.inf  # best greedy episode
    best_lap_ms: int | None = None  # fastest finish of any episode, training or greedy
    finish_streak: int = 0  # consecutive greedy rounds in which every episode finished
    updates: int = 0  # gradient updates (TD3: of the critics); the version of the weights the workers get
    jobs: int = 0  # rollout jobs handed out: each draws its seed from this count
    evaluations: int = 0  # greedy rounds started
    eval_due: int = 0  # training steps at which the next greedy round starts (0: not set yet)
    last_eval_steps: int = -1  # training steps when the last greedy round started
    map_slots: dict = field(default_factory=dict)  # the critic's map one-hot: map name -> slot
    obs_schema: list | None = None  # ObservationSchema.as_list() of the run's env
    reward_stats: dict = field(default_factory=dict)  # map key -> [count, mean, var] of discounted returns
    extra: dict = field(default_factory=dict)  # the algorithm's own counters

    def policy_meta(self) -> dict:
        return {"obs_schema": self.obs_schema, "map_slots": self.map_slots}


COUNTERS = tuple(f.name for f in fields(AsyncState))


def initial_state(env: TMNFEnv) -> AsyncState:
    return AsyncState(map_slots={env.map_key: env.cfg.map_slot}, obs_schema=env.schema.as_list())


# ---------------------------------------------------------------------- run directory


def config_file(algorithm: str) -> str:
    return f"{algorithm}_config.yaml"


def plain_config(config) -> dict:
    return {f.name: _plain(getattr(config, f.name)) for f in fields(config)}


def save_configs(run_dir: Path, algorithm: str, cfg, env_cfg: EnvConfig) -> None:
    for name, config in ((config_file(algorithm), cfg), ("env_config.yaml", env_cfg)):
        (run_dir / name).write_text(yaml.safe_dump(plain_config(config), sort_keys=False))


def save_torch(run_dir: Path, data: dict) -> None:
    tmp = run_dir / "state.pt.tmp"
    torch.save(data, tmp)
    os.replace(tmp, run_dir / "state.pt")


def load_torch(run_dir: Path) -> dict:
    return torch.load(run_dir / "state.pt", weights_only=True, map_location="cpu")


# ---------------------------------------------------------------------- the loop


@dataclass
class _Round:
    """A greedy round: every instance plays one episode of the same weights."""

    params: np.ndarray
    norm: ObsNorm | None
    seeds: list[int]
    final: bool
    sent: set = field(default_factory=set)
    results: dict = field(default_factory=dict)


@dataclass
class _Window:
    """What happened since the last log row."""

    episodes: list = field(default_factory=list)
    steps: int = 0
    anomalies: int = 0
    learn_s: float = 0.0


class AsyncLearner:
    """The loop; subclasses implement the algorithm (the methods that raise NotImplementedError)."""

    algorithm = "?"
    mode = "discrete"  # how the workers play (tmnf_rl.asyncrl.collector.MODES)
    stat_columns: tuple[str, ...] = ()  # the algorithm's log.csv columns, after PPO's

    def __init__(self, cfg, run_dir: Path, state: AsyncState, env: TMNFEnv):
        self.cfg, self.run_dir, self.state = cfg, Path(run_dir), state
        self.map_key = env.map_key
        self.collector = None
        self.weights: SharedWeights | None = None
        self.scalers: list[RewardScaler] = []
        self._dirty = True  # the weights or normalization changed since they were last published
        self._round: _Round | None = None
        self._pending_evals: list[EpisodeResult] = []
        self._window = _Window()
        self._in_flight: dict[int, int] = {}  # instance -> steps of its rollout job
        self._stop = False  # stop_after_finishes reached
        self.training = True  # rollouts are still handed out (False once the budget is spent or the run stops)
        if not state.eval_due and cfg.eval_every:
            state.eval_due = cfg.eval_every * cfg.iteration_steps

    # ------------------------------------------------------------------ the algorithm

    def worker_spec(self):
        """The spec the workers play: the actor's (A3C), or the continuous policy's (TD3)."""
        raise NotImplementedError

    def policy_params(self) -> np.ndarray:
        raise NotImplementedError

    def policy_norm(self) -> ObsNorm | None:
        raise NotImplementedError

    def make_policy(self, params: np.ndarray, norm: ObsNorm | None, meta: dict):
        """The numpy policy of these weights, for the .npz files."""
        raise NotImplementedError

    def rollout_kwargs(self) -> dict:
        """The next rollout job's arguments besides n_steps and seed."""
        return {}

    def may_dispatch(self, k: int) -> bool:
        """Whether instance k may start another rollout now."""
        return True

    def on_segment(self, k: int, segment: Segment, version: int | None) -> None:
        raise NotImplementedError

    def wants_to_learn(self) -> bool:
        raise NotImplementedError

    def learn(self) -> None:
        raise NotImplementedError

    def take_stats(self) -> dict[str, float]:
        """The algorithm's statistics since the last row (stat_columns), and resets them."""
        return {}

    def stats_text(self, stats: dict[str, float]) -> str:
        return ""

    def state_dict(self) -> dict:
        """state.pt besides the counters."""
        raise NotImplementedError

    def on_stop(self) -> None:
        """Called once when the run stops (the end, or an interruption): TD3 saves its replay buffer."""

    def description(self) -> str:
        return ""

    # ------------------------------------------------------------------ shared

    def attach(self, collector, weights: SharedWeights) -> None:
        self.collector, self.weights = collector, weights
        self.scalers = [RewardScaler(self.cfg.gamma, self.state.reward_stats) for _ in range(collector.n_instances)]
        self._dirty = True

    def save_state(self) -> None:
        save_torch(self.run_dir, {**self.state_dict(), "counters": {n: getattr(self.state, n) for n in COUNTERS}})

    def mark_dirty(self) -> None:
        self._dirty = True

    def publish(self) -> None:
        if self._dirty:
            self.weights.write(self.policy_params(), self.policy_norm(), self.state.updates)
            self._dirty = False

    def scale_rewards(self, k: int, segment: Segment) -> tuple[Segment, float]:
        """With reward_scaling, merges the segment into instance k's running return and the shared statistics;
        returns it with scaled rewards, and the scale."""
        if not self.cfg.reward_scaling:
            return segment, 1.0
        scaled, scales = self.scalers[k].scale([segment], [self.map_key])
        return scaled[0], scales[self.map_key]

    def reward_scale(self) -> float:
        return self.scalers[0].scale_of(self.map_key) if self.cfg.reward_scaling and self.scalers else 1.0

    def run(self) -> AsyncState:
        """Trains up to cfg.total_steps training steps or the stop criterion, updating the state in place."""
        cfg, state, c = self.cfg, self.state, self.collector
        if c is None:
            raise RuntimeError("attach() a collector first")
        self._t_tick = self._t_row = time.perf_counter()
        self.publish()
        if state.env_steps == 0 and c.n_instances > 1:
            self._check_instances_agree()
        while True:
            self._tick()
            training = self.training = not self._stop and state.train_steps < cfg.total_steps
            if training:
                self._open_due_round()
            self._dispatch(training)
            if not any(c.busy) and not self.wants_to_learn() and self._round is None:
                if training:
                    raise RuntimeError("the learner stalled: no job in progress, nothing to learn")
                if not self._stop and state.last_eval_steps != state.train_steps:
                    self._open_round(final=True)
                    continue
                break
            for k, kind, result, version in c.poll(0.0 if self.wants_to_learn() else 1.0):
                if kind == "rollout":
                    self._on_rollout(k, result, version)
                else:
                    self._on_eval(k, result)
            if self.wants_to_learn():
                t0 = time.perf_counter()
                self.learn()
                self._window.learn_s += time.perf_counter() - t0
            if state.train_steps >= (state.iteration + 1) * cfg.iteration_steps:
                self._write_row()
        self._tick()
        if self._window.steps or self._pending_evals:
            self._write_row()
        self.on_stop()
        return state

    def _tick(self) -> None:
        now = time.perf_counter()
        self.state.wall_s += now - self._t_tick
        self._t_tick = now

    def _dispatch(self, training: bool) -> None:
        cfg, state, c = self.cfg, self.state, self.collector
        for k in range(c.n_instances):
            if c.busy[k]:
                continue
            r = self._round
            if r is not None and k not in r.sent:
                r.sent.add(k)
                c.submit(k, "evaluate", params=r.params, seed=r.seeds[k], norm=r.norm)
                continue
            if not training or state.train_steps + sum(self._in_flight.values()) >= cfg.total_steps:
                continue
            if not self.may_dispatch(k):
                continue
            self.publish()
            seed = _seed(cfg, _ROLLOUT, state.jobs)
            state.jobs += 1
            self._in_flight[k] = cfg.n_steps
            c.submit(k, "rollout", n_steps=cfg.n_steps, seed=seed, **self.rollout_kwargs())

    def _on_rollout(self, k: int, segment: Segment, version: int | None) -> None:
        state = self.state
        self._in_flight.pop(k, None)
        state.train_steps += len(segment)
        state.env_steps += len(segment)
        state.episodes += len(segment.episodes)
        self._window.episodes += segment.episodes
        self._window.steps += len(segment)
        self._window.anomalies += segment.timing_anomalies
        self._note_laps(segment.episodes)
        self.on_segment(k, segment, version)

    def _note_laps(self, results: list[EpisodeResult]) -> None:
        laps = [r.finish_time_ms for r in results if r.finished]
        if laps and (self.state.best_lap_ms is None or min(laps) < self.state.best_lap_ms):
            self.state.best_lap_ms = min(laps)

    # ------------------------------------------------------------------ greedy rounds

    def _open_due_round(self) -> None:
        cfg, state = self.cfg, self.state
        if self._round is not None or not cfg.eval_every or state.train_steps < state.eval_due:
            return
        while state.eval_due <= state.train_steps:
            state.eval_due += cfg.eval_every * cfg.iteration_steps
        self._open_round(final=False)

    def _open_round(self, final: bool) -> None:
        state = self.state
        state.evaluations += 1
        state.last_eval_steps = state.train_steps
        seeds = [eval_seed(self.cfg, state.evaluations, k) for k in range(self.collector.n_instances)]
        self._round = _Round(self.policy_params(), self.policy_norm(), seeds, final)

    def _on_eval(self, k: int, result: EpisodeResult) -> None:
        r, state = self._round, self.state
        r.results[k] = result
        if len(r.results) < self.collector.n_instances:
            return
        self._round = None
        evals = [r.results[k] for k in range(self.collector.n_instances)]
        state.env_steps += sum(e.steps for e in evals)
        state.episodes += len(evals)
        self._note_laps(evals)
        best = max(evals, key=lambda e: e.total_reward)
        if best.total_reward > state.best_return:
            state.best_return = best.total_reward
            self.make_policy(r.params, r.norm, self._meta(best)).save(self.run_dir / "best.npz")
        state.finish_streak = state.finish_streak + 1 if all(e.finished for e in evals) else 0
        self._pending_evals += evals
        n = self.cfg.stop_after_finishes
        if n and state.finish_streak >= n:
            log.info("every greedy episode finished %d rounds in a row: stopping", state.finish_streak)
            self._stop = True

    def _check_instances_agree(self) -> None:
        """Every instance plays the same greedy episode; they must agree (same map, same settings)."""
        c = self.collector
        params, norm, seed = self.policy_params(), self.policy_norm(), eval_seed(self.cfg, 0, 0)
        for k in range(c.n_instances):
            c.submit(k, "evaluate", params=params, seed=seed, norm=norm)
        results: dict[int, EpisodeResult] = {}
        while len(results) < c.n_instances:
            for k, _, result, _ in c.poll(5.0):
                results[k] = result
        first = results[0]
        if all(results[k] == first for k in results):
            log.info("all %d game instances agree on the initial policy (%s)", c.n_instances, first.summary())
        else:
            log.error("the game instances disagree on the same policy (%s): check that every instance runs the "
                      "same map with the same settings", "; ".join(results[k].summary() for k in sorted(results)))

    # ------------------------------------------------------------------ logging

    def _meta(self, result: EpisodeResult | None) -> dict:
        state = self.state
        return {
            "source": self.algorithm,
            "algorithm": self.algorithm,
            "iteration": state.iteration,
            "train_steps": state.train_steps,
            "updates": state.updates,
            "config": plain_config(self.cfg),
            "env_config": "env_config.yaml",
            **state.policy_meta(),
            "result": dataclasses.asdict(result) if result is not None else None,
        }

    def _write_row(self) -> None:
        cfg, state, w = self.cfg, self.state, self._window
        now = time.perf_counter()
        elapsed, self._t_row = max(now - self._t_row, 1e-9), now
        state.iteration = max(state.iteration + 1, state.train_steps // cfg.iteration_steps)
        evals, self._pending_evals = self._pending_evals, []
        stats = self.take_stats()
        stats["learner_busy"] = w.learn_s / elapsed  # share of the wall time spent learning
        row = _log_row(state, w.episodes, evals, elapsed, w.steps, w.anomalies, {})
        row["updates"] = state.updates
        for name in (*self.stat_columns, "learner_busy"):
            value = stats.get(name)
            row[name] = "" if value is None or (isinstance(value, float) and math.isnan(value)) else float(f"{value:.6g}")
        _append_csv(self.run_dir / "log.csv", row)
        meta = self._meta(None)
        policy = self.make_policy(self.policy_params(), self.policy_norm(), meta)
        policy.save(self.run_dir / "policy.npz")
        if cfg.checkpoint_every and state.iteration % cfg.checkpoint_every == 0:
            policy.save(self.run_dir / f"policy_i{state.iteration:04d}.npz")
        self.save_state()
        log.info(self._progress_line(w, evals, elapsed, stats))
        self._window = _Window()

    def _progress_line(self, w: _Window, evals: list[EpisodeResult], elapsed: float, stats: dict) -> str:
        cfg, state, episodes = self.cfg, self.state, w.episodes
        parts = [f"iter {state.iteration}", f"steps {state.train_steps}/{cfg.total_steps}"]
        if episodes:
            returns = [r.total_reward for r in episodes]
            ends = _end_counts(episodes)
            others = ", ".join(f"{reason} {ends[reason]}" for reason in END_REASONS
                               if reason != "finished" and ends[reason])
            parts.append(f"{len(episodes)} episodes: return mean {np.mean(returns):.2f} max {max(returns):.2f}, "
                         f"finished {ends['finished']}" + (f" ({others})" if others else ""))
        else:
            parts.append("no episode ended")
        airs = final_air_seconds(episodes)
        if airs:
            parts.append(f"final flight {np.mean(airs):.2f} s (max {max(airs):.2f})")
        slips = _zone_slips(episodes)
        if slips:
            parts.append(f"slide {np.mean([r.slide_reward for r in episodes]):.2f} (slip {np.mean(slips):.1f} deg)")
        ratios = speedslide_ratios(episodes)
        if ratios:
            parts.append(f"speedslide {np.mean([r.speedslide_reward for r in episodes]):.2f} "
                         f"(slip/perfect {np.mean(ratios):.2f})")
        leads = ghost_leads(episodes)
        if leads:
            parts.append(f"ghost {np.mean([r.ghost_reward for r in episodes]):.2f} (lead {np.mean(leads):+.2f} s)")
        if any(r.wall_hits_m for r in episodes):
            parts.append(f"walls {np.mean([len(r.wall_hits_m) for r in episodes]):.2f} hits")
        if evals:
            laps = [r.finish_time_ms for r in evals if r.finished]
            lap = f", {min(laps) / 1000:.2f} s" if laps else f", {evals[0].summary()}"
            parts.append(f"greedy {np.mean([r.total_reward for r in evals]):.2f} "
                         f"({sum(r.finished for r in evals)}/{len(evals)} finished{lap})")
        text = self.stats_text(stats)
        if text:
            parts.append(text)
        parts.append(f"{state.updates} updates, learner busy {stats['learner_busy']:.0%}")
        if state.best_lap_ms is not None:
            parts.append(f"best lap {state.best_lap_ms / 1000:.2f} s")
        steps = w.steps + sum(r.steps for r in evals)
        remaining = max(0, cfg.total_steps - state.train_steps)
        eta = _duration(state.wall_s / state.train_steps * remaining) if state.train_steps else "?"
        parts.append(f"{elapsed:.1f} s, {steps / elapsed:.0f} steps/s, eta {eta}")
        return " | ".join(parts)

    def summary(self) -> str:
        state = self.state
        best_lap = f"{state.best_lap_ms / 1000:.2f} s" if state.best_lap_ms is not None else "none yet"
        best = f"{state.best_return:.2f}" if state.best_return > -math.inf else "none yet"
        return (f"{state.train_steps} training steps ({state.env_steps} with the greedy episodes), {state.updates} "
                f"updates, in {_duration(state.wall_s)}; best greedy return {best}, best lap {best_lap}")
