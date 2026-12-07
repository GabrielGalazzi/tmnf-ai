"""The command line of tmnf_rl.tools.train_a3c and train_td3 (one implementation for both).

torch is imported inside main(): the worker processes import the tool's module again (multiprocessing's
spawn), and they do not need it.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from tmnf_rl.env import MapMismatchError, TMNFEnv

from .config import A3CConfig, TD3Config

CONFIGS = {"a3c": A3CConfig, "td3": TD3Config}


def main(algorithm: str, doc: str) -> None:
    config_class = CONFIGS[algorithm]
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help=f"{algorithm.upper()} config (YAML of {config_class.__name__} fields), for a new run")
    source.add_argument("--resume", type=Path, help="run directory to continue")
    parser.add_argument("--env", help="env config to use instead of the one named in the config (new runs)")
    parser.add_argument("--run-dir", type=Path, help="default: runs/<group>/<config name>-<date>-<time>")
    parser.add_argument("--ports", type=int, nargs="+", help="one per game instance (see tmnf_rl.tools.launch)")
    parser.add_argument("--total-steps", type=int, help="training steps in total (also to extend a run)")
    parser.add_argument("--seed", type=int, help="override the config's random seed (new runs)")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"),
                        help="the learner's device, instead of the config's (new runs and --resume)")
    args = parser.parse_args()

    from tmnf_rl.tools import setup_logging

    setup_logging()

    import torch

    if algorithm == "a3c":
        from . import a3c as module
    else:
        from . import td3 as module
    from .shared import SharedWeights
    from .collector import make_async_collector

    if args.resume:
        run_dir = args.resume
        overrides = {key: value for key, value in (("total_steps", args.total_steps), ("device", args.device))
                     if value is not None}
        learner = module.load_run(run_dir, **overrides)
        print(f"resuming {run_dir} at {learner.state.train_steps} training steps")
    else:
        overrides = {key: value for key, value in (("env", args.env), ("seed", args.seed),
                                                   ("total_steps", args.total_steps), ("device", args.device))
                     if value is not None}
        try:
            cfg = config_class.from_yaml(args.config, **overrides)
        except ValueError as err:
            raise SystemExit(str(err)) from None
        name = f"{Path(args.config).stem}-{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir = args.run_dir or Path("runs") / cfg.group / name
        if run_dir.exists():
            raise SystemExit(f"{run_dir} already exists; continue it with --resume {run_dir}")
        learner = module.start_run(cfg, cfg.env_config(), run_dir)
        print(f"new run in {run_dir}, {cfg.total_steps} training steps")
    cfg = learner.cfg
    torch.set_num_threads(cfg.torch_threads)

    from tmnf_rl.env import EnvConfig

    env_cfg = EnvConfig.from_yaml(run_dir / "env_config.yaml")
    ports = args.ports or (list(cfg.ports) if cfg.ports else [env_cfg.port])
    print(TMNFEnv(env_cfg).schema.describe())  # loads the center line and walls, does not connect
    print(learner.description())
    print(f"{len(ports)} instance(s), {cfg.n_steps} steps per job, port(s) {' '.join(map(str, ports))}")

    norm = learner.policy_norm()
    weights = SharedWeights.for_params(learner.policy_params(), norm.size if norm is not None else 0)
    collector = None
    try:
        collector = make_async_collector(env_cfg, learner.worker_spec(), learner.mode, weights, ports)
        learner.attach(collector, weights)
        learner.run()
    except KeyboardInterrupt:
        learner.on_stop()
        print(f"\ninterrupted; continue with --resume {run_dir} (from the last iteration saved)")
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
        if collector is not None:
            collector.close()
        weights.close()

    print(f"done: {learner.summary()}")
    print(f"watch it: python -m tmnf_rl.tools.evaluate {run_dir / 'best.npz'} --speed 1")
