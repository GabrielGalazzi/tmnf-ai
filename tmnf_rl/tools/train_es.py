"""Phase 1: trains the MLP policy with evolution strategies (OpenAI-ES or sep-CMA-ES).

    python -m tmnf_rl.tools.train_es --config configs/es_toy90.yaml
    python -m tmnf_rl.tools.train_es --config configs/es_toy90.yaml --ports 8478 8479 8480 8481
    python -m tmnf_rl.tools.train_es --resume runs/es_toy90-20261030-101500
    python -m tmnf_rl.tools.train_es --config configs/es_a01.yaml --run-dir runs/phase4/es_a01 --max-hours 3

Each run gets a directory under runs/ (see tmnf_rl/es/trainer.py for its
contents). The state is saved after every generation, so a run stopped by
Ctrl+C or a game crash continues with --resume. A run ends after
`generations` generations, at the max_wall_hours wall-clock cap (--max-hours),
or at the stop criterion, whichever comes first.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from tmnf_rl.es import ESConfig, load_run, make_evaluator, start_run, train
from tmnf_rl.es.trainer import save_configs

from . import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help="ES config (YAML of ESConfig fields), for a new run")
    source.add_argument("--resume", type=Path, help="run directory to continue")
    parser.add_argument("--env", help="env config to use instead of the one named in the ES config (new runs)")
    parser.add_argument("--run-dir", type=Path, help="default: runs/<config name>-<date>-<time>")
    parser.add_argument("--ports", type=int, nargs="+", help="one per game instance (see tmnf_rl.tools.launch)")
    parser.add_argument("--generations", type=int, help="total number of generations (also to extend a run)")
    parser.add_argument("--seed", type=int, help="override the config's seed (new runs)")
    parser.add_argument("--max-hours", type=float, help="wall-clock cap in hours, resumed runs included "
                        "(also to extend one)")
    args = parser.parse_args()
    setup_logging()

    if args.resume:
        run_dir = args.resume
        cfg, env_cfg, state = load_run(run_dir)
        if args.generations or args.max_hours:
            cfg = cfg.replace(generations=args.generations or cfg.generations,
                              max_wall_hours=args.max_hours or cfg.max_wall_hours)
            save_configs(run_dir, cfg, env_cfg)
        print(f"resuming {run_dir} at generation {state.generation}")
    else:
        overrides = {key: value for key, value in (("env", args.env), ("seed", args.seed)) if value is not None}
        if args.generations:
            overrides["generations"] = args.generations
        if args.max_hours:
            overrides["max_wall_hours"] = args.max_hours
        cfg = ESConfig.from_yaml(args.config, **overrides)
        env_cfg = cfg.env_config()
        run_dir = args.run_dir or Path("runs") / f"{Path(args.config).stem}-{time.strftime('%Y%m%d-%H%M%S')}"
        if run_dir.exists():
            raise SystemExit(f"{run_dir} already exists; continue it with --resume {run_dir}")
        state = start_run(cfg, env_cfg, run_dir)
        print(f"new run in {run_dir}")

    ports = args.ports or (list(cfg.ports) if cfg.ports else [env_cfg.port])
    print(f"{cfg.algorithm}, population {cfg.population}, {state.spec.n_params} parameters "
          f"({state.spec.obs_size} -> {' -> '.join(map(str, state.spec.hidden))} -> {state.spec.n_actions}), "
          f"{len(ports)} game instance(s) on port(s) {' '.join(map(str, ports))}")

    evaluator = make_evaluator(env_cfg, state.spec, ports)
    try:
        train(cfg, run_dir, state, evaluator)
    except KeyboardInterrupt:
        print(f"\ninterrupted during generation {state.generation}; continue with --resume {run_dir}")
        raise SystemExit(130)
    finally:
        evaluator.close()

    best_lap = f"{state.best_lap_ms / 1000:.2f} s" if state.best_lap_ms is not None else "none yet"
    print(f"done: {state.generation} generations, {state.episodes} episodes, {state.env_steps} steps "
          f"in {state.wall_s / 3600:.2f} h; best return {state.best_return:.2f}, best lap {best_lap}")
    print(f"watch it: python -m tmnf_rl.tools.evaluate {run_dir / 'best.npz'} --speed 1")


if __name__ == "__main__":
    main()
