"""Deterministic evaluation of saved policies, side by side (Phase 4: seed, seeded PPO, PPO from scratch).

    python -m tmnf_rl.tools.compare_policies runs/phase4/phase4_seeded-<date>/seed.npz \\
        runs/phase4/phase4_seeded-<date> runs/phase4/phase4_scratch-<date> --episodes 16 --ports 8478 8479

Every policy plays the same greedy episodes (argmax actions), one per env
seed 0 .. --episodes - 1, on the env config saved next to it (or --config);
the seed draws the env's first_steer_noise, which is what makes the
episodes differ. A run directory stands for its latest policy: policy.npz
(PPO) or center.npz (ES); name best.npz to take the best greedy episode
instead (picked on one episode, so an optimistic choice). Prints, per
policy, the completion rate, best and mean lap, mean return and progress.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tmnf_rl.eval import evaluate_policy, summarize
from tmnf_rl.eval.compare import checkpoint_label, format_table, load_for_eval, resolve_checkpoint

from . import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", type=Path, nargs="+", help=".npz files or run directories")
    parser.add_argument("--episodes", type=int, default=16, help="greedy episodes per policy (env seeds 0, 1, ...)")
    parser.add_argument("--config", type=Path, help="env config for every policy; default: the one next to each")
    parser.add_argument("--ports", type=int, nargs="+", help="one per game instance; default: each config's port")
    parser.add_argument("--speed", type=float, help="game speed; default: the config's")
    args = parser.parse_args()
    setup_logging()

    overrides = {"game_speed": args.speed} if args.speed else {}
    rows = []
    for given in args.policies:
        try:
            path = resolve_checkpoint(given)
            policy, env_cfg = load_for_eval(path, args.config, **overrides)
        except ValueError as err:
            raise SystemExit(str(err)) from None
        if not env_cfg.first_steer_noise and args.episodes > 1:
            print(f"note: {path}'s env config has no first_steer_noise, so its {args.episodes} episodes are identical")
        label = checkpoint_label(policy)
        print(f"{path} ({label}): {args.episodes} greedy episodes ...", flush=True)
        summary = summarize(evaluate_policy(policy, env_cfg, args.episodes, args.ports))
        print(f"  {summary.line()}")
        rows.append((f"{path.parent.name}/{path.name}", label, summary))  # run directory and file

    print()
    print(format_table(rows))


if __name__ == "__main__":
    main()
