"""Copies plugin/TMRLBridge.as into TMInterface's plugin folder."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[2] / "plugin" / "TMRLBridge.as"


def default_plugin_dir() -> Path:
    return Path.home() / "Documents" / "TMInterface" / "Plugins"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=default_plugin_dir(), help="TMInterface Plugins folder")
    args = parser.parse_args()

    if not args.dest.is_dir():
        raise SystemExit(f"{args.dest} does not exist. Start the game with TMInterface once, or pass --dest.")
    target = args.dest / PLUGIN.name
    shutil.copy2(PLUGIN, target)
    print(f"installed {target}")
    print("TMInterface loads it on start-up (or immediately, if auto_reload_plugins is on).")


if __name__ == "__main__":
    main()
