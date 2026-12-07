"""Starts several game instances through TMLoader, each with its own bridge port, and arranges their
windows (tmnf_rl.env.launcher.WINDOW_SLOTS). --arrange only arranges the instances already running."""

from __future__ import annotations

import argparse
from pathlib import Path

from tmnf_rl.env.launcher import (
    DEFAULT_PROFILE,
    WINDOW_SLOTS,
    arrange_windows,
    default_tmloader,
    game_pid,
    launch_instances,
)
from tmnf_rl.env.protocol import DEFAULT_PORT

from . import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1, help="number of instances")
    parser.add_argument("--base-port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--profile", default=DEFAULT_PROFILE, help="TMLoader profile with TMInterface enabled")
    parser.add_argument("--tmloader", type=Path, default=default_tmloader())
    parser.add_argument("--stagger", type=float, default=5.0, help="seconds between launches")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--no-arrange", action="store_true", help="leave the new windows where the game opens them")
    group.add_argument("--arrange", action="store_true",
                       help="launch nothing: move the windows of the games already on the --n ports into place")
    args = parser.parse_args()
    setup_logging()

    if args.arrange:
        ports = [args.base_port + i for i in range(args.n)]
        pids = [game_pid(port) for port in ports]
        missing = [port for port, pid in zip(ports, pids) if pid is None]
        if missing:
            raise SystemExit(f"no game listens on port(s) {' '.join(map(str, missing))}")
        placed = arrange_windows(pids, timeout_s=0.0, settle_s=0.0)
        print(f"arranged {placed} of {len(pids)} game windows")
        return

    instances = launch_instances(args.n, args.base_port, args.profile, args.tmloader, args.stagger,
                                 slots=None if args.no_arrange else WINDOW_SLOTS)
    for i, (port, pid) in enumerate(instances):
        print(f"instance {i}: pid {pid}, port {port}")
    print("ports:", " ".join(str(port) for port, _ in instances))


if __name__ == "__main__":
    main()
