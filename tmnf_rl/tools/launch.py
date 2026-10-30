"""Starts several game instances through TMLoader, each with its own bridge port."""

from __future__ import annotations

import argparse
from pathlib import Path

from tmnf_rl.env.launcher import DEFAULT_PROFILE, default_tmloader, launch_instances
from tmnf_rl.env.protocol import DEFAULT_PORT

from . import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1, help="number of instances")
    parser.add_argument("--base-port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--profile", default=DEFAULT_PROFILE, help="TMLoader profile with TMInterface enabled")
    parser.add_argument("--tmloader", type=Path, default=default_tmloader())
    parser.add_argument("--stagger", type=float, default=5.0, help="seconds between launches")
    args = parser.parse_args()
    setup_logging()

    instances = launch_instances(args.n, args.base_port, args.profile, args.tmloader, args.stagger)
    for i, (port, pid) in enumerate(instances):
        print(f"instance {i}: pid {pid}, port {port}")
    print("ports:", " ".join(str(port) for port, _ in instances))


if __name__ == "__main__":
    main()
