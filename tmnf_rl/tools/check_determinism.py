"""Replays one random action sequence several times and compares trajectories.

TMNF physics is deterministic, so every run from the start savestate must
match bit for bit. ES relies on this: a policy's score is then noise-free.
"""

from __future__ import annotations

import argparse

import numpy as np

from tmnf_rl.env import ACTION_NAMES, EnvConfig, TMNFEnv, action_index

from . import setup_logging


def random_actions(n: int, seed: int) -> list[int]:
    """Sticky random actions, biased toward accelerating so the car goes somewhere."""
    rng = np.random.default_rng(seed)
    actions: list[int] = []
    while len(actions) < n:
        steer = rng.choice(["left", "straight", "right"])
        throttle = rng.choice(["accelerate", "coast", "brake"], p=[0.75, 0.15, 0.10])
        actions += [action_index(steer, throttle)] * int(rng.integers(1, 8))
    return actions[:n]


def rollout(env: TMNFEnv, actions: list[int]) -> np.ndarray:
    env.reset()
    rows = []
    for a in actions:
        _, _, terminated, truncated, _ = env.step(a)
        s = env.client.last_state
        rows.append(np.concatenate([[s.race_time], s.position, s.rotation.ravel(), s.linear_speed, s.angular_speed]))
        if terminated or truncated:
            break
    return np.array(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed", type=float, help="override game_speed")
    args = parser.parse_args()
    setup_logging()

    overrides = dict(no_progress_ms=10**9, max_center_distance_m=1e9, max_episode_ms=10**9)  # only a finish ends a run
    if args.port:
        overrides["port"] = args.port
    if args.speed:
        overrides["game_speed"] = args.speed
    env = TMNFEnv(EnvConfig.from_yaml(args.config, **overrides))

    actions = random_actions(args.steps, args.seed)
    print(f"{len(actions)} actions, e.g. {[ACTION_NAMES[a] for a in actions[:4]]}")
    reference = rollout(env, actions)
    print(f"run 1: {len(reference)} steps, final position {np.round(reference[-1, 1:4], 3)}")

    ok = True
    for k in range(2, args.runs + 1):
        traj = rollout(env, actions)
        n = min(len(traj), len(reference))
        diff = np.abs(traj[:n] - reference[:n]).max() if n else np.inf
        same = len(traj) == len(reference) and np.array_equal(traj, reference)
        ok &= same
        print(f"run {k}: {len(traj)} steps, max difference {diff:.3e} -> {'identical' if same else 'DIFFERENT'}")
        if not same and n:
            first = int(np.argmax(np.any(traj[:n] != reference[:n], axis=1)))
            print(f"         first divergence at step {first} (race time {reference[first, 0]:.0f} ms)")

    env.close()
    print("deterministic" if ok else "NOT deterministic")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
