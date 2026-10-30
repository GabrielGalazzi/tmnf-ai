"""Measures environment throughput and control-tick timing at several game speeds.

With one port the steps run in this process; with several ports (one game
instance each, see tmnf_rl.tools.launch) they run in parallel subprocesses.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from tmnf_rl.env import EnvConfig, PursuitController, TMNFEnv, make_vec_env

from . import setup_logging


def bench_single(env: TMNFEnv, speed: float, steps: int, policy: str, rng: np.random.Generator) -> dict:
    controller = PursuitController(env.obs_builder)
    obs, _ = env.reset()
    env.set_game_speed(speed)
    step_ms, resets, anomalies0 = [], 0, env.timing_anomalies
    sim_ms = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        action = controller(obs) if policy == "baseline" else int(rng.integers(env.action_space.n))
        obs, _, terminated, truncated, info = env.step(action)
        step_ms.append(env.last_step_real_ms)
        sim_ms += info["race_dt_ms"]
        if terminated or truncated:
            obs, _ = env.reset()
            resets += 1
    wall = time.perf_counter() - t0
    return {
        "steps/s": steps / wall,
        "sim x": sim_ms / 1000 / wall,
        "p50 ms": float(np.percentile(step_ms, 50)),
        "p95 ms": float(np.percentile(step_ms, 95)),
        "max ms": float(np.max(step_ms)),
        "anomalies": env.timing_anomalies - anomalies0,
        "resets": resets,
    }


def bench_vector(config: str, ports: list[int], speed: float, steps: int, rng: np.random.Generator) -> dict:
    envs = make_vec_env(config, ports)
    envs.reset()
    envs.call("set_game_speed", speed)
    n = len(ports)
    step_ms = []
    t0 = time.perf_counter()
    for _ in range(steps // n):
        envs.step(rng.integers(9, size=n))
        step_ms += list(envs.get_attr("last_step_real_ms"))
    wall = time.perf_counter() - t0
    anomalies = sum(envs.get_attr("timing_anomalies"))
    envs.close()
    return {
        "steps/s": (steps // n) * n / wall,
        "p50 ms": float(np.percentile(step_ms, 50)),
        "p95 ms": float(np.percentile(step_ms, 95)),
        "max ms": float(np.max(step_ms)),
        "anomalies": anomalies,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--speeds", type=float, nargs="+", default=[1, 10, 50, 100])
    parser.add_argument("--steps", type=int, default=1000, help="steps per speed (in total across instances)")
    parser.add_argument("--policy", choices=["baseline", "random"], default="baseline")
    parser.add_argument("--ports", type=int, nargs="+", help="one per game instance; default: the config's port")
    args = parser.parse_args()
    setup_logging()
    rng = np.random.default_rng(0)

    if args.ports and len(args.ports) > 1:
        print(f"{len(args.ports)} instances, random policy")
        for speed in args.speeds:
            r = bench_vector(args.config, args.ports, speed, args.steps, rng)
            print(f"speed {speed:>5g}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items()))
        return

    cfg = EnvConfig.from_yaml(args.config)
    if args.ports:
        cfg = cfg.replace(port=args.ports[0])
    env = TMNFEnv(cfg)
    step_s = cfg.step_ms / 1000
    print(f"one instance, {args.policy} policy, {cfg.step_ms} ms control step")
    for speed in args.speeds:
        r = bench_single(env, speed, args.steps, args.policy, rng)
        print(f"speed {speed:>5g}: " + ", ".join(f"{k} {v:.1f}" for k, v in r.items())
              + f"  ({r['steps/s'] * step_s:.1f}x real time)")
    env.close()


if __name__ == "__main__":
    main()
