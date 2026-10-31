"""Replays one random action sequence several times and compares trajectories.

TMNF physics is deterministic, so every run from the start savestate must
match bit for bit. ES relies on this: a policy's score is then noise-free.
The env's first_steer_noise is turned off for this check.

With --noise it stays on and every run gets another seed: runs that drew
different steering offsets should then differ, and runs that drew the same
offset should still match. This shows whether the noise reaches the game.
"""

from __future__ import annotations

import argparse

import numpy as np

from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.eval.rollout import random_actions

from . import setup_logging


def rollout(env: TMNFEnv, actions: list[int], seed: int) -> np.ndarray:
    env.reset(seed=seed)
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
    parser.add_argument("--noise", action="store_true", help="keep the config's first_steer_noise (see above)")
    args = parser.parse_args()
    setup_logging()

    overrides = dict(no_progress_ms=10**9, max_center_distance_m=1e9, max_episode_ms=10**9)  # only a finish ends a run
    if args.port:
        overrides["port"] = args.port
    if args.speed:
        overrides["game_speed"] = args.speed
    if not args.noise:
        overrides["first_steer_noise"] = 0.0
    env = TMNFEnv(EnvConfig.from_yaml(args.config, **overrides))
    if args.noise and not env.cfg.first_steer_noise:
        raise SystemExit(f"{args.config} sets no first_steer_noise")

    def offset() -> str:
        return f" (steer offset {env.first_steer_offset:+d})" if args.noise else ""

    actions = random_actions(args.steps, args.seed, env.actions)
    print(f"{len(actions)} actions, e.g. {[env.actions.names[a] for a in actions[:4]]}")
    reference = rollout(env, actions, seed=1)
    reference_offset = env.first_steer_offset
    print(f"run 1{offset()}: {len(reference)} steps, final position {np.round(reference[-1, 1:4], 3)}")

    ok, noise_tested = True, False
    for k in range(2, args.runs + 1):
        traj = rollout(env, actions, seed=k)
        n = min(len(traj), len(reference))
        diff = np.abs(traj[:n] - reference[:n]).max() if n else np.inf
        same = len(traj) == len(reference) and np.array_equal(traj, reference)
        expect_same = env.first_steer_offset == reference_offset
        noise_tested |= not expect_same
        ok &= same == expect_same
        verdict = "identical" if same else "DIFFERENT"
        print(f"run {k}{offset()}: {len(traj)} steps, max difference {diff:.3e} -> {verdict}")
        if not same and n:
            first = int(np.argmax(np.any(traj[:n] != reference[:n], axis=1)))
            print(f"         first divergence at step {first} (race time {reference[first, 0]:.0f} ms)")

    env.close()
    if not args.noise:
        print("deterministic" if ok else "NOT deterministic")
    elif not noise_tested:
        print("every run drew the same steering offset: try more --runs")
        ok = False
    else:
        print("the noise changes the trajectory, and equal offsets replay exactly" if ok else
              "UNEXPECTED: a different offset gave the same run (the noise does not reach the game), "
              "or the same offset gave a different run")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
