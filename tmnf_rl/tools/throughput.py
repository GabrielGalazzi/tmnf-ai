"""Aggregate throughput of N game instances over a fixed time, e.g. to choose between 6 and 8.

    python -m tmnf_rl.tools.throughput --config configs/a01.yaml --ports 8478 8479 8480 8481 8482 8483 8484 8485 --counts 6 8
    python -m tmnf_rl.tools.throughput --config configs/a01.yaml --ports 8478 8479 --seconds 120 --policy runs/<run>/best.npz

Every instance steps its own env in its own process, as the trainers'
workers do (episodes reset when they end), for --seconds, all starting
together once every instance is connected and at its start state. Actions
are a policy's greedy ones with --policy (realistic episode lengths), random
ones otherwise (many short episodes, so more resets). --counts runs the
first N ports for each N in turn; instances outside a count stay connected
to nothing and keep running at 1x, which still costs CPU, so close them
(or launch only N) for the cleanest comparison.

Reported for each count: aggregate env steps/s; the per-instance rate
(slowest, mean, fastest: PPO's fixed assignment waits for the slowest
instance every iteration, ES hands jobs to whichever is free); the
simulated speed-up; the race-time interval between control ticks (it
should always be step_ms; anomalies are ticks that were not); the
wall-clock time per step (p50, p95, p99, max); and the resets.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import signal
import time
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.nets.policies import load_policy

from . import setup_logging


def _worker(conn: Connection, config: EnvConfig, policy_path: Path | None, speed: float | None, seed: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    logging.basicConfig(level=logging.WARNING, format=f"%(asctime)s [port {config.port}] %(message)s")
    env = None
    try:
        env = TMNFEnv(config)
        policy = load_policy(policy_path) if policy_path else None
        rng = np.random.default_rng(seed)
        obs, _ = env.reset()
        if speed:
            env.set_game_speed(speed)
        conn.send(("ready", None))
        seconds = conn.recv()
        race_dt, step_ms, reset_ms = [], [], []
        t0 = time.perf_counter()
        end = t0 + seconds
        while time.perf_counter() < end:
            action = policy(obs) if policy is not None else int(rng.integers(env.action_space.n))
            obs, _, terminated, truncated, info = env.step(action)
            race_dt.append(info["race_dt_ms"])
            step_ms.append(env.last_step_real_ms)
            if terminated or truncated:
                r0 = time.perf_counter()
                obs, _ = env.reset()
                reset_ms.append((time.perf_counter() - r0) * 1000)
        wall = time.perf_counter() - t0
        conn.send(("done", {
            "port": config.port, "wall_s": wall, "race_dt": np.array(race_dt, dtype=np.int32),
            "step_ms": np.array(step_ms), "reset_ms": np.array(reset_ms),
        }))
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


def measure(config: EnvConfig, ports: list[int], seconds: float, policy: Path | None, speed: float | None) -> list[dict]:
    """Runs one process per port for `seconds` (all starting together); returns each instance's raw timings."""
    ctx = mp.get_context("spawn")
    conns, procs = [], []
    try:
        for k, port in enumerate(ports):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, config.replace(port=port), policy, speed, k), daemon=True)
            proc.start()
            child.close()
            conns.append(parent)
            procs.append(proc)
        for conn, port in zip(conns, ports):  # connected and at the start state
            kind, payload = conn.recv()
            if kind != "ready":
                raise RuntimeError(f"instance on port {port} failed:\n{payload}")
        for conn in conns:
            conn.send(seconds)
        results = []
        for conn, port in zip(conns, ports):
            kind, payload = conn.recv()
            if kind != "done":
                raise RuntimeError(f"instance on port {port} failed:\n{payload}")
            results.append(payload)
        return results
    finally:
        for conn in conns:  # a worker still waiting for its go then exits on EOF
            conn.close()
        for proc in procs:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()


def summarize(results: list[dict], step_ms: int) -> dict[str, str]:
    """The report for one count of instances, as printable cells."""
    rates = np.array([len(r["race_dt"]) / r["wall_s"] for r in results])
    race_dt = np.concatenate([r["race_dt"] for r in results])
    real = np.concatenate([r["step_ms"] for r in results])
    resets = np.concatenate([r["reset_ms"] for r in results])
    sim_x = np.mean([r["race_dt"].sum() / 1000 / r["wall_s"] for r in results])
    anomalies = int((race_dt != step_ms).sum())
    return {
        "instances": str(len(results)),
        "steps/s, all": f"{rates.sum():.0f}",
        "steps/s, per instance": f"{rates.min():.0f} / {rates.mean():.0f} / {rates.max():.0f}",
        "slowest / mean": f"{rates.min() / rates.mean():.0%}",
        "simulated speed-up": f"{sim_x:.1f}x",
        "steps": str(len(race_dt)),
        f"tick interval (expect {step_ms} ms)": f"{race_dt.min()} / {race_dt.mean():.1f} / {race_dt.max()} ms",
        "tick anomalies": f"{anomalies} ({anomalies / max(1, len(race_dt)):.2%})",
        "step wall ms p50/p95/p99": " / ".join(f"{np.percentile(real, q):.2f}" for q in (50, 95, 99)),
        "step wall ms max": f"{real.max():.1f}",
        "resets (mean ms)": f"{len(resets)} ({resets.mean():.0f})" if len(resets) else "0",
    }


def format_columns(summaries: list[dict[str, str]]) -> str:
    keys = list(summaries[0])
    key_width = max(map(len, keys))
    widths = [max(len(s[k]) for k in keys) for s in summaries]
    return "\n".join(
        f"{k.ljust(key_width)}   " + "   ".join(s[k].ljust(w) for s, w in zip(summaries, widths)).rstrip() for k in keys
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="env config (the map, step_ms, game speed)")
    parser.add_argument("--ports", type=int, nargs="+", required=True, help="one per game instance")
    parser.add_argument("--counts", type=int, nargs="+", help="numbers of instances to try (first N ports); default all")
    parser.add_argument("--seconds", type=float, default=60.0, help="measured time per count")
    parser.add_argument("--policy", type=Path, help=".npz policy to drive with (greedy); default random actions")
    parser.add_argument("--speed", type=float, help="game speed; default the config's")
    args = parser.parse_args()
    setup_logging()

    cfg = EnvConfig.from_yaml(args.config)
    counts = args.counts or [len(args.ports)]
    if max(counts) > len(args.ports):
        raise SystemExit(f"--counts up to {max(counts)} but only {len(args.ports)} ports")
    driver = f"policy {args.policy}" if args.policy else "random actions"
    print(f"{args.seconds:g} s per count, {driver}, game speed {args.speed or cfg.game_speed:g}, step {cfg.step_ms} ms")
    summaries = []
    for n in counts:
        print(f"{n} instance(s) ...", flush=True)
        summaries.append(summarize(measure(cfg, args.ports[:n], args.seconds, args.policy, args.speed), cfg.step_ms))
    print()
    print(format_columns(summaries))


if __name__ == "__main__":
    main()
