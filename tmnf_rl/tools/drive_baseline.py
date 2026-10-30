"""Drives the map with the hand-written pursuit controller (Phase 0 exit test)."""

from __future__ import annotations

import argparse

from tmnf_rl.env import EnvConfig, PursuitController, TMNFEnv

from . import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--speed", type=float, default=1.0, help="game speed (1 = watch it drive)")
    parser.add_argument("--max-speed", type=float, default=80.0, help="m/s on straights")
    parser.add_argument("--corner-speed", type=float, default=22.0, help="m/s for a 90 degree corner")
    parser.add_argument("--deadband", type=float, default=0.04, help="steering deadband, radians")
    args = parser.parse_args()
    setup_logging()

    overrides = {"game_speed": args.speed}
    if args.port:
        overrides["port"] = args.port
    env = TMNFEnv(EnvConfig.from_yaml(args.config, **overrides))
    controller = PursuitController(
        env.obs_builder,
        max_speed_mps=args.max_speed,
        corner_speed_mps=args.corner_speed,
        deadband_rad=args.deadband,
    )

    finishes = 0
    for episode in range(1, args.episodes + 1):
        obs, info = env.reset()
        total, steps = 0.0, 0
        while True:
            obs, reward, terminated, truncated, info = env.step(controller(obs))
            total += reward
            steps += 1
            if terminated or truncated:
                break
        finishes += info["finished"]
        lap = f"lap {info['finish_time_ms'] / 1000:.2f} s" if info["finished"] else f"stopped: {info['reason']}"
        print(f"episode {episode}: {lap}, progress {info['progress']:.0%}, {steps} steps, return {total:.2f}")

    env.close()
    print(f"{finishes}/{args.episodes} laps finished")
    raise SystemExit(0 if finishes == args.episodes else 1)


if __name__ == "__main__":
    main()
