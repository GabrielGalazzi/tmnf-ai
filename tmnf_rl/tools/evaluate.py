"""Evaluates a saved policy: lap time from the race start, and how robust it is.

    python -m tmnf_rl.tools.evaluate runs/<run>/best.npz --speed 1             # watch it drive
    python -m tmnf_rl.tools.evaluate runs/<run>/center.npz --perturbed 20      # robustness
    python -m tmnf_rl.tools.evaluate runs/<run>/best.npz --export-inputs best.txt

The clean run starts from the race start exactly as in training, so it ends
the same way every time (and should match the episode recorded in training:
with first_steer_noise it reuses that episode's seed, else --seed).
--perturbed N adds N runs that open with a short random action sequence
before the policy takes over: a policy that only memorized one trajectory
falls apart there. --export-inputs writes the clean run as a TMInterface
input script (see tmnf_rl/eval/export.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.es import MLPPolicy
from tmnf_rl.eval import random_actions, run_episode, tmi_input_script

from . import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path, help=".npz saved by a trainer")
    parser.add_argument("--config", type=Path, help="env config; default: env_config.yaml next to the policy")
    parser.add_argument("--port", type=int)
    parser.add_argument("--speed", type=float, help="game speed (1 = watch it drive); default: the config's")
    parser.add_argument("--perturbed", type=int, default=0, help="number of runs with a random opening")
    parser.add_argument("--prefix-steps", type=int, default=20, help="longest random opening, in steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--export-inputs", type=Path, help="write the clean run as a TMInterface input script")
    parser.add_argument("--offset-ms", type=int, default=0, help="time shift for --export-inputs")
    args = parser.parse_args()
    setup_logging()

    policy = MLPPolicy.load(args.policy)
    config_path = args.config or args.policy.parent / policy.meta.get("env_config", "env_config.yaml")
    if not config_path.exists():
        raise SystemExit(f"no env config at {config_path}; pass --config")
    overrides = {}
    if args.port:
        overrides["port"] = args.port
    if args.speed:
        overrides["game_speed"] = args.speed
    cfg = EnvConfig.from_yaml(config_path, **overrides)
    env = TMNFEnv(cfg)
    if policy.spec.obs_size != env.observation_space.shape[0]:
        raise SystemExit(
            f"the policy expects {policy.spec.obs_size} observations but {config_path} gives "
            f"{env.observation_space.shape[0]} (different lookahead_m or include_progress?)"
        )
    if policy.spec.n_actions != env.action_space.n:
        raise SystemExit(
            f"the policy has {policy.spec.n_actions} actions but {config_path} gives {env.action_space.n} "
            f"(different analog_steer_step?)"
        )
    recorded = policy.meta.get("result")
    origin = "".join(f", {key} {policy.meta[key]}" for key in ("generation", "iteration") if key in policy.meta)
    print(f"{args.policy}: {policy.spec.n_params} parameters{origin}, env config {config_path}")

    seed = (recorded or {}).get("seed")
    clean = run_episode(env, policy, seed=args.seed if seed is None else seed)
    offset = f" (steer offset {env.first_steer_offset:+d})" if env.first_steer_offset is not None else ""
    print(f"clean start{offset}: {clean.summary()}, return {clean.total_reward:.2f}, {clean.steps} steps")
    if recorded:
        same = recorded["total_reward"] == clean.total_reward and tuple(recorded["actions"]) == clean.actions
        print("  identical to the episode recorded in training" if same else
              f"  DIFFERS from the episode recorded in training (return {recorded['total_reward']:.2f}, "
              f"{recorded['steps']} steps): another map, config or game setting?")

    if args.export_inputs:
        args.export_inputs.parent.mkdir(parents=True, exist_ok=True)
        script = tmi_input_script(clean.actions, cfg.step_ms, args.offset_ms, env.actions, env.first_steer_offset)
        args.export_inputs.write_text(script)
        print(f"inputs written to {args.export_inputs} (copy to Documents/TMInterface/Scripts, then `load` it)")

    if args.perturbed:
        rng = np.random.default_rng(args.seed)
        laps = []
        for k in range(args.perturbed):
            n = int(rng.integers(1, args.prefix_steps + 1))
            prefix = random_actions(n, seed=args.seed + 1 + k, actions=env.actions)
            r = run_episode(env, policy, prefix=prefix, seed=args.seed + 1 + k)
            if r.finished:
                laps.append(r.finish_time_ms / 1000)
            print(f"  perturbed {k + 1:>3}: {n:>3} random steps, then {r.summary()}")
        line = f"perturbed starts: {len(laps)}/{args.perturbed} finished"
        if laps:
            line += f", lap mean {np.mean(laps):.2f} s (min {min(laps):.2f}, max {max(laps):.2f})"
        print(line)

    env.close()
    raise SystemExit(0 if clean.finished else 1)


if __name__ == "__main__":
    main()
