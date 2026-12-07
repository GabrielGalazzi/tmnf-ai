"""Asynchronous experience collection: every game instance plays on its own, and the learner trains as segments arrive.

PPO's collectors (tmnf_rl.ppo.collector) run one rollout on every instance
and wait for all of them. Here the learner hands a job to any idle instance
(AsyncCollector.submit) and picks up whatever has finished (poll), so no
instance waits for another: the asynchrony of A3C, and TD3's acting in
parallel with learning.

A rollout job reads the actor's latest weights and normalization from the
shared block (tmnf_rl.asyncrl.shared) when it starts, and returns a Segment
(as PPO's) with the version of the weights that played it. Two kinds of
player:

    discrete    PPO's RolloutWorker: actions sampled from softmax(logits) (A3C)
    continuous  ContinuousRolloutWorker: TD3's deterministic actor plus Gaussian noise, or random actions;
                the segment's actions are the continuous (steering, throttle) as played, (T, 2) float32,
                and the episodes record the env actions they mapped to

A greedy evaluation job carries its own weights (a snapshot, so that every
instance evaluates the same policy) and abandons the episode in progress.

AsyncCollector runs one worker process per instance; InlineCollector runs
the jobs in this process, one at a time (one instance, and the tests).

torch-free.
"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import os
import signal
import time
import traceback
from collections.abc import Sequence
from multiprocessing.connection import Connection, wait

import numpy as np

from tmnf_rl.env import EnvConfig, TMIError, TMNFEnv
from tmnf_rl.eval.rollout import EpisodeResult
from tmnf_rl.nets.continuous import ACTION_DIM, ContinuousPolicy, ContinuousSpec
from tmnf_rl.nets.normalization import ObsNorm
from tmnf_rl.ppo.collector import BLAS_THREAD_VARIABLES, RolloutWorker, Segment, _Episode, instance_configs

from .shared import SharedWeights, WeightsHandle

log = logging.getLogger(__name__)

MODES = ("discrete", "continuous")
Result = tuple[int, str, object, "int | None"]  # (instance, job kind, Segment or EpisodeResult, weights version)


class ContinuousRolloutWorker(RolloutWorker):
    """Plays TD3's actor with exploration noise on one instance, continuing its episode from one job to the next."""

    def __init__(self, env: TMNFEnv, spec: ContinuousSpec, retries: int = 2):
        super().__init__(env, spec, retries)
        # The episode's exploration state, carried from one job to the next like the episode itself.
        self._noise: np.ndarray | None = None  # last noise (AR(1) with noise_corr)
        self._held: np.ndarray | None = None  # last random action (kept with probability noise_corr)

    def explore(
        self,
        params: np.ndarray | None,
        n_steps: int,
        seed: int,
        norm: ObsNorm | None = None,
        noise: float = 0.1,
        random_actions: bool = False,
        steer_beta: float | None = None,
        noise_corr: float = 0.0,
    ) -> Segment:
        """`n_steps` steps of the actor with weights `params` plus N(0, noise) on each output, clipped to [-1, 1];
        or with `random_actions` uniform random actions, the steering by a symmetric Beta(steer_beta, steer_beta)
        over [-1, 1] if given. With `noise_corr` c > 0 the noise is AR(1), n_t = c n_(t-1) + sqrt(1 - c^2) N(0,
        noise), and a random action is kept for the next step with probability c; both restart with each
        episode. `seed` draws the noise and the episodes' env seeds."""
        env, rng, spec = self.env, np.random.default_rng(seed), self.spec
        innovation = math.sqrt(1.0 - noise_corr**2)
        policy = None if random_actions else ContinuousPolicy(spec, params, norm=norm)
        size = env.observation_space.shape[0]
        obs = np.zeros((n_steps, size), dtype=np.float32)
        next_obs = np.zeros((n_steps, size), dtype=np.float32)
        actions = np.zeros((n_steps, ACTION_DIM), dtype=np.float32)
        rewards = np.zeros(n_steps)
        terminated = np.zeros(n_steps, dtype=bool)
        truncated = np.zeros(n_steps, dtype=bool)
        starts = np.zeros(n_steps, dtype=bool)
        episodes: list[EpisodeResult] = []
        t0, anomalies0 = time.perf_counter(), env.timing_anomalies
        failures, t = 0, 0
        while t < n_steps:
            try:
                if self._obs is None:
                    episode_seed = int(rng.integers(2**31))
                    self._obs, _ = env.reset(seed=episode_seed, options={"random_start": True})
                    self._episode = _Episode(episode_seed, env.timing_anomalies)
                    self._noise = self._held = None
                    starts[t] = True
                if random_actions:
                    if noise_corr and self._held is not None and rng.random() < noise_corr:
                        action = self._held
                    else:
                        steer = 2.0 * rng.beta(steer_beta, steer_beta) - 1.0 if steer_beta else rng.uniform(-1.0, 1.0)
                        action = self._held = np.array([steer, rng.uniform(-1.0, 1.0)])
                else:
                    action = policy.action(self._obs)
                    if noise:
                        draw = rng.normal(0.0, noise, ACTION_DIM)
                        if noise_corr and self._noise is not None:
                            draw = noise_corr * self._noise + innovation * draw
                        self._noise = draw
                        action = np.clip(action + draw, -1.0, 1.0)
                index = spec.to_index(action)
                ob, reward, term, trunc, info = env.step(index)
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
            self._episode.actions.append(index)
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
            starts=starts,
        )


def make_worker(env: TMNFEnv, spec, mode: str) -> RolloutWorker:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return ContinuousRolloutWorker(env, spec) if mode == "continuous" else RolloutWorker(env, spec)


def run_job(worker: RolloutWorker, mode: str, weights: SharedWeights, kind: str, kwargs: dict):
    """Runs one job; returns (result, version of the shared weights it played, None for an evaluation)."""
    if kind == "evaluate":
        return worker.evaluate(kwargs["params"], kwargs["seed"], norm=kwargs.get("norm")), None
    if kind != "rollout":
        raise ValueError(f"unknown job kind {kind!r}")
    random_actions = kwargs.get("random_actions", False)
    if random_actions:  # TD3 before learning_starts: no weights needed
        version, params, norm = -1, None, None
    else:
        version, params, norm = weights.read()
    if mode == "discrete":
        return worker.rollout(params, kwargs["n_steps"], kwargs["seed"], norm=norm), version
    return worker.explore(params, norm=norm, **kwargs), version


# ---------------------------------------------------------------------- in this process


class InlineCollector:
    """Every instance in this process: submit() runs the job to its end, poll() returns what has finished."""

    def __init__(self, config: EnvConfig | Sequence[EnvConfig], ports: Sequence[int], spec, mode: str,
                 weights: SharedWeights):
        self.ports = list(ports)
        self.workers = [make_worker(TMNFEnv(c), spec, mode) for c in instance_configs(config, self.ports)]
        self.n_instances = len(self.workers)
        self.mode, self.weights = mode, weights
        self.busy = [False] * self.n_instances
        self._done: list[Result] = []

    def submit(self, k: int, kind: str, **kwargs) -> None:
        if self.busy[k]:
            raise RuntimeError(f"instance {k} (port {self.ports[k]}) already has a job")
        self.busy[k] = True
        result, version = run_job(self.workers[k], self.mode, self.weights, kind, kwargs)
        self._done.append((k, kind, result, version))

    def poll(self, timeout: float | None = None) -> list[Result]:
        done, self._done = self._done, []
        for k, *_ in done:
            self.busy[k] = False
        return done

    def close(self) -> None:
        for w in self.workers:
            w.close()

    def __enter__(self) -> InlineCollector:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------- one process per instance


def _worker_main(conn: Connection, config: EnvConfig, spec, mode: str, handle: WeightsHandle, log_level: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C reaches every process; the parent shuts us down
    logging.basicConfig(
        level=log_level,
        format=f"%(asctime)s %(levelname)-7s [port {config.port}] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    weights = handle.attach()
    worker = make_worker(TMNFEnv(config), spec, mode)
    try:
        while True:
            job = conn.recv()
            if job is None:
                break
            kind, kwargs = job
            try:
                result, version = run_job(worker, mode, weights, kind, kwargs)
                conn.send((kind, result, version, None))
            except Exception:
                conn.send((kind, None, None, traceback.format_exc()))
    except (EOFError, OSError):
        pass  # the parent is gone
    finally:
        try:
            worker.close()
        except Exception:
            pass
        weights.close()


class AsyncCollector:
    """One worker process per game instance (port); jobs go to the instance the learner names."""

    def __init__(self, config: EnvConfig | Sequence[EnvConfig], ports: Sequence[int], spec, mode: str,
                 weights: SharedWeights, log_level: int = logging.INFO):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        ctx = mp.get_context("spawn")
        self.ports = list(ports)
        self.n_instances = len(self.ports)
        self.busy = [False] * self.n_instances
        self._conns: list[Connection] = []
        self._procs: list[mp.process.BaseProcess] = []
        # One BLAS thread per worker, as in tmnf_rl.ppo.collector.ParallelCollector.
        blas = {name: os.environ.get(name) for name in BLAS_THREAD_VARIABLES}
        os.environ.update({name: "1" for name in BLAS_THREAD_VARIABLES if blas[name] is None})
        try:
            for port, port_config in zip(self.ports, instance_configs(config, self.ports)):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_worker_main, args=(child, port_config, spec, mode, weights.handle(),
                                                              log_level), name=f"async-worker-{port}", daemon=True)
                proc.start()
                child.close()
                self._conns.append(parent)
                self._procs.append(proc)
        finally:
            for name, value in blas.items():
                if value is None:
                    os.environ.pop(name, None)

    def submit(self, k: int, kind: str, **kwargs) -> None:
        if self.busy[k]:
            raise RuntimeError(f"instance {k} (port {self.ports[k]}) already has a job")
        try:
            self._conns[k].send((kind, kwargs))
        except OSError:
            raise RuntimeError(f"the worker for port {self.ports[k]} exited") from None
        self.busy[k] = True

    def poll(self, timeout: float | None = None) -> list[Result]:
        """The jobs that have finished, waiting up to `timeout` s for the first (None = until one does)."""
        busy = [k for k in range(self.n_instances) if self.busy[k]]
        if not busy:
            return []
        ready = wait([self._conns[k] for k in busy], timeout)
        if not ready:
            for k in busy:
                if not self._procs[k].is_alive():
                    raise RuntimeError(f"the worker for port {self.ports[k]} died (exit code {self._procs[k].exitcode})")
            return []
        out = []
        for k in busy:
            if self._conns[k] not in ready:
                continue
            try:
                kind, result, version, error = self._conns[k].recv()
            except (EOFError, OSError):
                raise RuntimeError(f"the worker for port {self.ports[k]} exited") from None
            self.busy[k] = False
            if error:
                raise RuntimeError(f"the {kind} job on port {self.ports[k]} failed:\n{error}")
            out.append((k, kind, result, version))
        return out

    def close(self, drain_s: float = 60.0) -> None:
        """Lets the jobs in progress finish (a worker stopped mid-step leaves its game paused), then stops."""
        deadline = time.monotonic() + drain_s
        for k, conn in enumerate(self._conns):
            if self.busy[k]:
                try:
                    if conn.poll(max(0.0, deadline - time.monotonic())):
                        conn.recv()
                except (EOFError, OSError):
                    pass
                self.busy[k] = False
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

    def __enter__(self) -> AsyncCollector:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def make_async_collector(config: EnvConfig | Sequence[EnvConfig], spec, mode: str, weights: SharedWeights,
                         ports: Sequence[int] | None = None):
    """One worker process per instance with several ports; in this process with one."""
    if ports and len(ports) > 1:
        return AsyncCollector(config, ports, spec, mode, weights)
    first = config if isinstance(config, EnvConfig) else config[0]
    return InlineCollector(config, ports or [first.port], spec, mode, weights)
