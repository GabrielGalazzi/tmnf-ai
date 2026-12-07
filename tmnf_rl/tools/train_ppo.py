"""Phase 2: trains the MLP policy with PPO.

    python -m tmnf_rl.tools.train_ppo --config configs/ppo_toy90.yaml
    python -m tmnf_rl.tools.train_ppo --config configs/ppo_toy90.yaml --ports 8478 8479 8480 8481
    python -m tmnf_rl.tools.train_ppo --resume runs/ppo_toy90-20261031-101500

Each run gets a directory under runs/ (see tmnf_rl/ppo/trainer.py for its
contents). The state is saved after every iteration, so a run stopped by
Ctrl+C or a game crash continues with --resume; the training episodes in
progress start over.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from tmnf_rl.env import TMNFEnv
from tmnf_rl.nets.policies import describe_spec
from tmnf_rl.ppo import PPOConfig, make_collector

from . import setup_logging

# torch is imported inside main(): the worker processes import this module again
# (multiprocessing's spawn), and they do not need it.


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="PPO config (YAML of PPOConfig fields), for a new run")
    source.add_argument("--resume", type=Path, help="run directory to continue")
    parser.add_argument("--env", help="env config to use instead of the one named in the PPO config (new runs)")
    parser.add_argument("--run-dir", type=Path, help="default: runs/<config name>-<date>-<time>")
    parser.add_argument("--ports", type=int, nargs="+", help="one per game instance (see tmnf_rl.tools.launch)")
    parser.add_argument("--total-steps", type=int, help="training steps in total (also to extend a run)")
    parser.add_argument("--seed", type=int, help="override the config's seed (new runs)")
    args = parser.parse_args()
    setup_logging()

    import torch

    from tmnf_rl.ppo.trainer import load_run, save_configs, start_run, train

    if args.resume:
        run_dir = args.resume
        cfg, env_cfg, state = load_run(run_dir)
        if args.total_steps:
            cfg = cfg.replace(total_steps=args.total_steps)
            save_configs(run_dir, cfg, env_cfg)
        print(f"resuming {run_dir} at iteration {state.iteration} ({state.train_steps} training steps)")
    else:
        overrides = {key: value for key, value in (("env", args.env), ("seed", args.seed)) if value is not None}
        if args.total_steps:
            overrides["total_steps"] = args.total_steps
        cfg = PPOConfig.from_yaml(args.config, **overrides)
        env_cfg = cfg.env_config()
        run_dir = args.run_dir or Path("runs") / f"{Path(args.config).stem}-{time.strftime('%Y%m%d-%H%M%S')}"
        if run_dir.exists():
            raise SystemExit(f"{run_dir} already exists; continue it with --resume {run_dir}")
        state = start_run(cfg, env_cfg, run_dir)
        print(f"new run in {run_dir}")
    torch.set_num_threads(cfg.torch_threads)

    ports = args.ports or (list(cfg.ports) if cfg.ports else [env_cfg.port])
    spec = state.spec
    print(TMNFEnv(env_cfg).schema.describe())  # loads the center line and walls, does not connect
    if state.agent.normalized:
        frozen = " (frozen)" if cfg.freeze_obs_norm else ""
        print(f"observation normalization{frozen}: running mean/std of the continuous inputs, clip "
              f"{cfg.obs_norm_clip:g}, {int(state.agent.norm_count.max().item()) if len(state.agent.norm_count) else 0} "
              "samples so far")
    print(f"ppo, {cfg.n_steps} steps x {len(ports)} instance(s) = {cfg.n_steps * len(ports)} per iteration, "
          f"{spec.n_params} policy parameters ({describe_spec(spec)}), "
          f"{state.agent.value_spec.n_params} critic parameters on {state.agent.device}, critic input {state.agent.critic_obs_size}, port(s) {' '.join(map(str, ports))}")

    collector = make_collector(env_cfg, spec, ports)
    try:
        train(cfg, run_dir, state, collector)
    except KeyboardInterrupt:
        print(f"\ninterrupted during iteration {state.iteration + 1}; continue with --resume {run_dir}")
        raise SystemExit(130)
    finally:
        collector.close()

    best_lap = f"{state.best_lap_ms / 1000:.2f} s" if state.best_lap_ms is not None else "none yet"
    print(f"done: {state.iteration} iterations, {state.train_steps} training steps ({state.env_steps} with the "
          f"greedy episodes) in {state.wall_s / 3600:.2f} h; best greedy return {state.best_return:.2f}, "
          f"best lap {best_lap}")
    print(f"watch it: python -m tmnf_rl.tools.evaluate {run_dir / 'best.npz'} --speed 1")


if __name__ == "__main__":
    main()
