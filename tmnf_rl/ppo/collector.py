"""Experience collection for PPO on one or more game instances.

Each instance has a RolloutWorker that plays the stochastic policy (actions
sampled from the softmax of the MLP's logits) for a fixed number of steps per
iteration and returns them as a Segment. The episode in progress at the end
of a segment carries on in the next one, with the next policy. The workers
only need the actor's weights, in the numpy MLPPolicy format: values and log
probabilities are computed by the learner, so this module does not import
torch (each worker process would otherwise spend seconds loading it).

A greedy evaluation (argmax actions, as tmnf_rl.tools.evaluate plays it)
abandons the episode in progress, and the next rollout starts a new one.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import signal
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, wait
from typing import Protocol

import numpy as np

from tmnf_rl.env import EnvConfig, TMIError, TMNFEnv
from tmnf_rl.es.policy import MLPPolicy, MLPSpec
from tmnf_rl.es.pool import score
from tmnf_rl.eval.rollout import EpisodeResult

log = logging.getLogger(__name__)


@dataclass
class Segment:
    """Consecutive steps of one game instance; episodes can start and end anywhere in it.

    `next_obs` is the observation after each step: the final one of an episode
    when the step ended it. `truncated` marks steps after which the episode
    stopped without a terminal state (time limit, or cut short by a lost
    connection), so the learner bootstraps from next_obs there. The last step
    of a segment is a cut of the same kind unless it ended the episode.
    """

    obs: np.ndarray  # (T, obs_size) float32
    actions: np.ndarray  # (T,) int64
    rewards: np.ndarray  # (T,) float64
    next_obs: np.ndarray  # (T, obs_size) float32
    terminated: np.ndarray  # (T,) bool
    truncated: np.ndarray  # (T,) bool
    episodes: list[EpisodeResult] = field(default_factory=list)  # episodes that ended in this segment
    real_s: float = 0.0
    timing_anomalies: int = 0

    def __len__(self) -> int:
        return len(self.actions)


def sample_action(logits: np.ndarray, rng: np.random.Generator) -> int:
    """Draws from softmax(logits)."""
    cdf = np.cumsum(np.exp(logits - logits.max()))
    return int(min(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"), len(cdf) - 1))


class _Episode:
    """Running totals of the training episode in progress."""

    def __init__(self, seed: int, timing_anomalies: int):
        self.seed = seed
        self.actions: list[int] = []
        self.total_reward = 0.0
        self.t0 = time.perf_counter()
        self.anomalies0 = timing_anomalies

    def result(self, info: dict, timing_anomalies: int) -> EpisodeResult:
        return EpisodeResult(
            total_reward=float(self.total_reward),
            steps=len(self.actions),
            finished=bool(info["finished"]),
            finish_time_ms=info["finish_time_ms"],
            progress=float(info["progress"]),
            reason=str(info["reason"]),
            actions=tuple(self.actions),
            seed=self.seed,
            landing_bonus=bool(info["landing_bonus"]),
            slide_reward=float(info["slide_reward_total"]),
            zone_slip_deg=info["zone_slip_deg"],
            real_s=time.perf_counter() - self.t0,
            timing_anomalies=timing_anomalies - self.anomalies0,
        )


class RolloutWorker:
    """Plays the stochastic policy on one game instance, continuing its episode from one rollout to the next."""

    def __init__(self, env: TMNFEnv, spec: MLPSpec, retries: int = 2):
        self.env = env
        self.spec = spec
        self.retries = retries  # lost connections tolerated per job (the env reconnects on reset)
        self._obs: np.ndarray | None = None  # observation of the episode in progress; None = start a new one
        self._episode: _Episode | None = None

    def rollout(
        self,
        params: np.ndarray,
        n_steps: int,
        seed: int,
        spec: MLPSpec | None = None,
        epsilon: float | None = None,
    ) -> Segment:
        """`n_steps` steps of the policy with weights `params`; `seed` draws the actions and the episodes' env seeds.

        Actions are sampled from softmax(logits); with `epsilon` they are the argmax instead, or with
        that probability a uniformly random action (Phase 4's distillation data). `spec`: the
        network of `params` if not the worker's (the ES seed's).
        """
        env, rng = self.env, np.random.default_rng(seed)
        policy = MLPPolicy(spec or self.spec, params)
        size = env.observation_space.shape[0]
        obs = np.zeros((n_steps, size), dtype=np.float32)
        next_obs = np.zeros((n_steps, size), dtype=np.float32)
        actions = np.zeros(n_steps, dtype=np.int64)
        rewards = np.zeros(n_steps)
        terminated = np.zeros(n_steps, dtype=bool)
        truncated = np.zeros(n_steps, dtype=bool)
        episodes: list[EpisodeResult] = []
        t0, anomalies0 = time.perf_counter(), env.timing_anomalies
        failures, t = 0, 0
        while t < n_steps:
            try:
                if self._obs is None:
                    episode_seed = int(rng.integers(2**31))
                    self._obs, _ = env.reset(seed=episode_seed)
                    self._episode = _Episode(episode_seed, env.timing_anomalies)
                logits = policy.logits(self._obs)
                if epsilon is None:
                    action = sample_action(logits, rng)
                elif rng.random() < epsilon:
                    action = int(rng.integers(len(logits)))
                else:
                    action = int(np.argmax(logits))
                ob, reward, term, trunc, info = env.step(action)
            except TMIError as err:
                failures += 1
                if failures > self.retries:
                    raise
                log.warning("lost the game on port %d (%s); starting a new episode", env.cfg.port, err)
                if t > 0 and not (terminated[t - 1] or truncated[t - 1]):
                    truncated[t - 1] = True  # the episode stops there: bootstrap from its last observation
                self._obs = self._episode = None
                continue
            obs[t], next_obs[t], actions[t], rewards[t] = self._obs, ob, action, reward
            terminated[t], truncated[t] = term, trunc
            self._episode.actions.append(action)
            self._episode.total_reward += reward
            if term or trunc:
                episodes.append(self._episode.result(info, env.timing_anomalies))
                self._obs = self._episode = None
            else:
                self._obs = ob
            t += 1
        return Segment(
            obs, actions, rewards, next_obs, terminated, truncated, episodes,
            real_s=time.perf_counter() - t0,
            timing_anomalies=env.timing_anomalies - anomalies0,
        )

    def evaluate(self, params: np.ndarray, seed: int | None, spec: MLPSpec | None = None) -> EpisodeResult:
        """One greedy episode from the start; the training episode in progress is abandoned."""
        self._obs = self._episode = None
        return score(self.env, spec or self.spec, params, seed, self.retries)

    def close(self) -> None:
        self.env.close()


class Collector(Protocol):
    n_instances: int

    def collect(
        self,
        params: np.ndarray,
        n_steps: int,
        seeds: Sequence[int],
        spec: MLPSpec | None = None,
        epsilon: float | None = None,
    ) -> list[Segment]:
        """One rollout per instance, with seeds[k] on instance k (see RolloutWorker.rollout)."""

    def evaluate(
        self, params: np.ndarray, seeds: Sequence[int | None], spec: MLPSpec | None = None
    ) -> list[EpisodeResult]:
        """One greedy episode per instance, with seeds[k] on instance k."""

    def evaluate_on_all(self, params: np.ndarray, seed: int | None = None) -> list[EpisodeResult]:
        """The same greedy episode on every instance, to check that they agree."""

    def close(self) -> None: ...


class SerialCollector:
    """Every instance in this process, one after the other (the others wait, paused)."""

    def __init__(self, config: EnvConfig, ports: Sequence[int], spec: MLPSpec):
        self.workers = [RolloutWorker(TMNFEnv(config.replace(port=port)), spec) for port in ports]
        self.n_instances = len(self.workers)

    def collect(
        self,
        params: np.ndarray,
        n_steps: int,
        seeds: Sequence[int],
        spec: MLPSpec | None = None,
        epsilon: float | None = None,
    ) -> list[Segment]:
        _check_seeds(self.n_instances, seeds)
        return [w.rollout(params, n_steps, seed, spec, epsilon) for w, seed in zip(self.workers, seeds)]

    def evaluate(
        self, params: np.ndarray, seeds: Sequence[int | None], spec: MLPSpec | None = None
    ) -> list[EpisodeResult]:
        _check_seeds(self.n_instances, seeds)
        return [w.evaluate(params, seed, spec) for w, seed in zip(self.workers, seeds)]

    def evaluate_on_all(self, params: np.ndarray, seed: int | None = None) -> list[EpisodeResult]:
        return self.evaluate(params, [seed] * self.n_instances)

    def close(self) -> None:
        for w in self.workers:
            w.close()

    def __enter__(self) -> SerialCollector:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _worker(conn: Connection, config: EnvConfig, spec: MLPSpec, log_level: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C reaches every process; the parent shuts us down
    logging.basicConfig(
        level=log_level,
        format=f"%(asctime)s %(levelname)-7s [port {config.port}] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    worker = RolloutWorker(TMNFEnv(config), spec)
    try:
        while True:
            job = conn.recv()
            if job is None:
                break
            kind, *args = job
            try:
                result = worker.rollout(*args) if kind == "rollout" else worker.evaluate(*args)
                conn.send((result, None))
            except Exception:
                conn.send((None, traceback.format_exc()))
    except (EOFError, OSError):
        pass  # the parent is gone
    finally:
        try:
            worker.close()
        except Exception:
            pass


class ParallelCollector:
    """One worker process per game instance (port), see tmnf_rl.tools.launch."""

    def __init__(self, config: EnvConfig, ports: Sequence[int], spec: MLPSpec, log_level: int = logging.INFO):
        ctx = mp.get_context("spawn")
        self.ports = list(ports)
        self.n_instances = len(self.ports)
        self._conns: list[Connection] = []
        self._procs: list[mp.process.BaseProcess] = []
        for port in self.ports:
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=_worker,
                args=(child, config.replace(port=port), spec, log_level),
                name=f"ppo-worker-{port}",
                daemon=True,
            )
            proc.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(proc)

    def collect(
        self,
        params: np.ndarray,
        n_steps: int,
        seeds: Sequence[int],
        spec: MLPSpec | None = None,
        epsilon: float | None = None,
    ) -> list[Segment]:
        _check_seeds(self.n_instances, seeds)
        return self._run_on_each([("rollout", params, n_steps, seed, spec, epsilon) for seed in seeds])

    def evaluate(
        self, params: np.ndarray, seeds: Sequence[int | None], spec: MLPSpec | None = None
    ) -> list[EpisodeResult]:
        _check_seeds(self.n_instances, seeds)
        return self._run_on_each([("evaluate", params, seed, spec) for seed in seeds])

    def evaluate_on_all(self, params: np.ndarray, seed: int | None = None) -> list[EpisodeResult]:
        return self.evaluate(params, [seed] * self.n_instances)

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(None)
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()
        for conn in self._conns:
            conn.close()
        self._conns, self._procs = [], []

    def __enter__(self) -> ParallelCollector:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _run_on_each(self, jobs: list[tuple]) -> list:
        """jobs[k] on worker k, all at once; results in worker order."""
        for k, job in enumerate(jobs):
            try:
                self._conns[k].send(job)
            except OSError:
                raise RuntimeError(f"the worker for port {self.ports[k]} exited") from None
        return [self._receive(k) for k in range(len(jobs))]

    def _receive(self, k: int):
        conn, port = self._conns[k], self.ports[k]
        while not wait([conn], timeout=5.0):
            if not self._procs[k].is_alive():
                raise RuntimeError(f"the worker for port {port} died (exit code {self._procs[k].exitcode})")
        try:
            result, error = conn.recv()
        except (EOFError, OSError):
            raise RuntimeError(f"the worker for port {port} exited") from None
        if error:
            raise RuntimeError(f"the job on port {port} failed:\n{error}")
        return result


def _check_seeds(n_instances: int, seeds: Sequence) -> None:
    if len(seeds) != n_instances:
        raise ValueError(f"{n_instances} game instances but {len(seeds)} seeds")


def make_collector(config: EnvConfig, spec: MLPSpec, ports: Sequence[int] | None = None) -> Collector:
    """In-process for one instance, one worker process per instance otherwise."""
    if ports and len(ports) > 1:
        return ParallelCollector(config, ports, spec)
    return SerialCollector(config, ports or [config.port], spec)
