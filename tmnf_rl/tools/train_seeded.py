"""Phase 4: PPO seeded with an ES policy by distillation, or PPO from scratch (the control runs).

    python -m tmnf_rl.tools.train_seeded --config configs/phase4_seeded.yaml
    python -m tmnf_rl.tools.train_seeded --config configs/phase4_scratch.yaml
    python -m tmnf_rl.tools.train_seeded --config configs/phase4_scratch_phase3.yaml
    python -m tmnf_rl.tools.train_seeded --config configs/phase4_seeded.yaml --seed-checkpoint runs/<es run>/center.npz
    python -m tmnf_rl.tools.train_seeded --resume runs/phase4/phase4_seeded-20261101-101500
    python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_speedslide.yaml --init-from runs/curriculum/1_level3
    python -m tmnf_rl.tools.train_seeded --resume runs/curriculum/2_speedslide --critic-warmup 50000

A seeded run collects states labelled by the ES policy, distills them into a
new actor, measures the seed's and the distilled actor's greedy baselines,
warms up a new critic with the actor frozen, then runs PPO (see
tmnf_rl/ppo/seeded.py); without seed_checkpoint it is PPO from scratch. Each
run gets a directory under runs/<group>/ (the config's group, default
phase4), so that the runs can be compared with
`python -m tmnf_rl.tools.compare_runs --group runs/phase4`. Start the seeded
run before a control with match_total_budget: it records the ES run's steps
in runs/<group>/group.json. The state is saved after every iteration, so a
run stopped by Ctrl+C or a game crash continues with --resume; the episodes
in progress start over.

Phase 5: a config with `maps` trains one network on several maps at once
(instances split by map_weights, in the order of --ports; each instance must
be in a race on its map, or the run stops). `init_from` / --init-from starts
a new run from another run's network, normalization, reward scales, map
slots and optimizer (a transfer); --critic-warmup N adds a critic warm-up of
N steps (actor frozen) when resuming.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from tmnf_rl.env import MapMismatchError, TMNFEnv
from tmnf_rl.nets.policies import describe_spec
from tmnf_rl.ppo import Phase4Config, SeedMismatchError, make_collector

from . import setup_logging

# torch is imported inside main(): the worker processes import this module again
# (multiprocessing's spawn), and they do not need it.


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="Phase 4 config (YAML of Phase4Config fields), for a new run")
    source.add_argument("--resume", type=Path, help="run directory to continue")
    parser.add_argument("--env", help="env config to use instead of the one named in the config (new runs)")
    parser.add_argument("--run-dir", type=Path, help="default: runs/<group>/<config name>-<date>-<time>")
    parser.add_argument("--ports", type=int, nargs="+", help="one per game instance (see tmnf_rl.tools.launch)")
    parser.add_argument("--total-steps", type=int,
                        help="training steps in total, distillation and warm-up included (also to extend)")
    parser.add_argument("--seed", type=int, help="override the config's random seed (new runs)")
    parser.add_argument("--seed-checkpoint", help="override the config's seed_checkpoint, the ES policy (new runs)")
    parser.add_argument("--init-from", help="override the config's init_from: a run directory to transfer from (new runs)")
    parser.add_argument("--critic-warmup", type=int, default=0,
                        help="steps of critic warm-up (actor frozen) before PPO continues (with --resume)")
    args = parser.parse_args()
    setup_logging()

    import torch

    from tmnf_rl.ppo.seeded import (
        load_run, make_plan, run_summary, save_configs, save_state, start_run, start_warmup, train,
    )

    if args.resume:
        run_dir = args.resume
        cfg, env_cfg, state = load_run(run_dir)
        if args.total_steps:
            cfg = cfg.replace(total_steps=args.total_steps)
            save_configs(run_dir, cfg, env_cfg)
        if args.critic_warmup:
            if state.phase == "distill":
                raise SystemExit("--critic-warmup: the run is still collecting distillation data")
            start_warmup(cfg, state, args.critic_warmup)
            save_state(run_dir, state)
            print(f"critic warm-up of {args.critic_warmup} steps first (actor frozen)")
        print(f"resuming {run_dir} in the {state.phase} phase, at {state.train_steps} training steps")
    else:
        overrides = {
            key: value
            for key, value in (
                ("env", args.env), ("seed", args.seed), ("total_steps", args.total_steps),
                ("seed_checkpoint", args.seed_checkpoint), ("init_from", args.init_from),
            )
            if value is not None
        }
        cfg = Phase4Config.from_yaml(args.config, **overrides)
        env_cfg = cfg.env_config()
        name = f"{Path(args.config).stem}-{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir = args.run_dir or Path("runs") / cfg.group / name
        if run_dir.exists():
            raise SystemExit(f"{run_dir} already exists; continue it with --resume {run_dir}")
        try:
            cfg, state = start_run(cfg, env_cfg, run_dir)
        except SeedMismatchError as err:
            raise SystemExit(f"cannot seed PPO with {cfg.seed_checkpoint}:\n{err}") from None
        except ValueError as err:  # no budget in group.json, a transfer that does not fit, maps that differ
            raise SystemExit(str(err)) from None
        print(f"new run in {run_dir}, {cfg.total_steps} training steps")
    torch.set_num_threads(cfg.torch_threads)

    ports = args.ports or (list(cfg.ports) if cfg.ports else [env_cfg.port])
    spec = state.spec
    print(TMNFEnv(env_cfg).schema.describe())  # loads the center line and walls, does not connect
    if state.agent.normalized:
        frozen = " (frozen)" if cfg.freeze_obs_norm else ""
        print(f"observation normalization{frozen}: running mean/std of the continuous inputs, clip "
              f"{cfg.obs_norm_clip:g}, {int(state.agent.norm_count[0].item()) if len(state.agent.norm_count) else 0} "
              "samples so far")
    kind = f"seeded by distilling {cfg.seed_checkpoint}" if cfg.seeded else "from scratch"
    print(f"ppo {kind}; {cfg.n_steps} steps x {len(ports)} instance(s) = {cfg.n_steps * len(ports)} per iteration, "
          f"{spec.n_params} policy parameters ({describe_spec(spec)}), "
          f"{state.agent.value_spec.n_params} critic parameters on {state.agent.device}, critic input {state.agent.critic_obs_size}, port(s) {' '.join(map(str, ports))}")

    try:
        plan = make_plan(cfg, run_dir, state, len(ports))
    except ValueError as err:
        raise SystemExit(str(err)) from None
    if plan.multi or state.transferred_from:
        for m in plan.maps:
            on = [p for p, label in zip(ports, plan.instances) if label == m.label]
            print(f"map {m.label} ({m.key}, critic slot {m.config.map_slot}): port(s) {' '.join(map(str, on))}")
        if state.transferred_from:
            print(f"transferred from {state.transferred_from}")

    collector = make_collector(plan.configs(ports), spec, ports)
    try:
        train(cfg, run_dir, state, collector, plan)
    except KeyboardInterrupt:
        print(f"\ninterrupted in the {state.phase} phase; continue with --resume {run_dir}")
        raise SystemExit(130)
    except (MapMismatchError, RuntimeError) as err:
        text = f"{type(err).__name__} {err}"
        if "MapMismatchError" in text:
            raise SystemExit(f"stopped: an instance is on the wrong map\n{err}") from None
        if "InputsIgnoredError" in text:
            raise SystemExit(f"stopped: an instance ignores the inputs; click its window, then --resume {run_dir}\n"
                             f"{err}") from None
        raise
    finally:
        collector.close()

    print(f"done: {run_summary(cfg, state)}")
    print(f"watch it: python -m tmnf_rl.tools.evaluate {run_dir / 'best.npz'} --speed 1")


if __name__ == "__main__":
    main()
