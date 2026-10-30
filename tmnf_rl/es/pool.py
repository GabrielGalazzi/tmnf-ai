"""Scores parameter vectors on one or more game instances.

A job is one episode of the MLP policy from the start state. Episodes are
deterministic, so every candidate is evaluated exactly once. With several
instances each one gets its own worker process, and jobs go to whichever
worker is free next, since episodes differ in length (a crash ends one early).
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import signal
import traceback
from collections.abc import Sequence
from multiprocessing.connection import Connection, wait
from typing import Protocol

import numpy as np

from tmnf_rl.env import EnvConfig, TMIError, TMNFEnv
from tmnf_rl.eval.rollout import EpisodeResult, run_episode

from .policy import MLPPolicy, MLPSpec

log = logging.getLogger(__name__)


class Evaluator(Protocol):
    n_instances: int

    def evaluate(self, params: Sequence[np.ndarray]) -> list[EpisodeResult]:
        """One episode per parameter vector, results in the same order."""

    def evaluate_on_all(self, params: np.ndarray) -> list[EpisodeResult]:
        """The same parameters once on every instance, to check that they agree."""

    def close(self) -> None: ...


def score(env: TMNFEnv, spec: MLPSpec, params: np.ndarray, retries: int = 2) -> EpisodeResult:
    """One episode; retried after a lost connection (the env reconnects on reset)."""
    policy = MLPPolicy(spec, params)
    for attempt in range(retries + 1):
        try:
            return run_episode(env, policy)
        except TMIError as err:
            if attempt == retries:
                raise
            log.warning("episode failed on port %d (%s); retrying", env.cfg.port, err)
    raise AssertionError("unreachable")


class SerialEvaluator:
    """Every episode in this process, on one game instance."""

    def __init__(self, config: EnvConfig, spec: MLPSpec):
        self.env = TMNFEnv(config)
        self.spec = spec
        self.n_instances = 1

    def evaluate(self, params: Sequence[np.ndarray]) -> list[EpisodeResult]:
        return [score(self.env, self.spec, p) for p in params]

    def evaluate_on_all(self, params: np.ndarray) -> list[EpisodeResult]:
        return self.evaluate([params])

    def close(self) -> None:
        self.env.close()

    def __enter__(self) -> SerialEvaluator:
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
    env = TMNFEnv(config)
    try:
        while True:
            job = conn.recv()
            if job is None:
                break
            job_id, params = job
            try:
                conn.send((job_id, score(env, spec, params), None))
            except Exception:
                conn.send((job_id, None, traceback.format_exc()))
    except (EOFError, OSError):
        pass  # the parent is gone
    finally:
        try:
            env.close()
        except Exception:
            pass


class ParallelEvaluator:
    """One worker process per game instance (port), see tmnf_rl.tools.launch."""

    def __init__(self, config: EnvConfig, ports: Sequence[int], spec: MLPSpec, log_level: int = logging.INFO):
        ctx = mp.get_context("spawn")
        self.ports = list(ports)
        self.spec = spec
        self.n_instances = len(self.ports)
        self._conns: list[Connection] = []
        self._procs: list[mp.process.BaseProcess] = []
        for port in self.ports:
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=_worker,
                args=(child, config.replace(port=port), spec, log_level),
                name=f"es-worker-{port}",
                daemon=True,
            )
            proc.start()
            child.close()
            self._conns.append(parent)
            self._procs.append(proc)

    def evaluate(self, params: Sequence[np.ndarray]) -> list[EpisodeResult]:
        results: list[EpisodeResult | None] = [None] * len(params)
        todo = list(range(len(params)))[::-1]
        busy: dict[Connection, int] = {}

        def feed(conn: Connection) -> None:
            if todo:
                job = todo.pop()
                self._send(conn, (job, params[job]))
                busy[conn] = job

        for conn in self._conns:
            feed(conn)
        while busy:
            ready = wait(list(busy), timeout=5.0)
            if not ready:
                self._check_alive()
            for conn in ready:
                job, result = self._receive(conn)
                results[job] = result
                del busy[conn]
                feed(conn)
        return results

    def evaluate_on_all(self, params: np.ndarray) -> list[EpisodeResult]:
        for conn in self._conns:
            self._send(conn, (0, params))
        return [self._receive(conn)[1] for conn in self._conns]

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

    def __enter__(self) -> ParallelEvaluator:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _send(self, conn: Connection, job: tuple[int, np.ndarray]) -> None:
        try:
            conn.send(job)
        except OSError:
            raise RuntimeError(f"the worker for port {self.ports[self._conns.index(conn)]} exited") from None

    def _receive(self, conn: Connection) -> tuple[int, EpisodeResult]:
        port = self.ports[self._conns.index(conn)]
        try:
            job, result, error = conn.recv()
        except (EOFError, OSError):
            raise RuntimeError(f"the worker for port {port} exited") from None
        if error:
            raise RuntimeError(f"episode on port {port} failed:\n{error}")
        return job, result

    def _check_alive(self) -> None:
        for proc, port in zip(self._procs, self.ports):
            if not proc.is_alive():
                raise RuntimeError(f"the worker for port {port} died (exit code {proc.exitcode})")


def make_evaluator(config: EnvConfig, spec: MLPSpec, ports: Sequence[int] | None = None) -> Evaluator:
    """In-process for one instance, one worker process per instance otherwise."""
    if ports and len(ports) > 1:
        return ParallelEvaluator(config, ports, spec)
    return SerialEvaluator(config.replace(port=ports[0]) if ports else config, spec)
