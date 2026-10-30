"""Starting game instances through TMLoader, one bridge port per instance."""

from __future__ import annotations

import logging
import os
import subprocess
import time
from pathlib import Path

import psutil

log = logging.getLogger(__name__)

DEFAULT_PROFILE = "RF Profile"  # TMLoader profile that enables TMInterface


def default_tmloader() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", "")) / "TMLoader" / "TMLoader.exe"


def _game_pids() -> set[int]:
    return {p.pid for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() == "tmforever.exe"}


def launch_game(
    port: int, profile: str = DEFAULT_PROFILE, tmloader: Path | None = None, timeout_s: float = 60.0
) -> int:
    """Starts TMNF with the bridge listening on `port`. Returns the game's PID."""
    tmloader = tmloader or default_tmloader()
    if not tmloader.exists():
        raise FileNotFoundError(f"TMLoader not found at {tmloader}")

    before = _game_pids()
    # Passed as one string: TMNF parses /configstring="..." from the raw command line.
    command = f'"{tmloader}" run TmForever "{profile}" /configstring="set tmrl_port {port}"'
    loader = subprocess.Popen(command)

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for proc in psutil.process_iter(["name", "ppid"]):
            if (proc.info["name"] or "").lower() == "tmforever.exe" and proc.info["ppid"] == loader.pid:
                return proc.pid
        new = _game_pids() - before
        if len(new) == 1:
            return new.pop()
        time.sleep(0.25)
    raise TimeoutError(f"TmForever.exe did not start within {timeout_s:.0f} s")


def launch_instances(
    n: int,
    base_port: int,
    profile: str = DEFAULT_PROFILE,
    tmloader: Path | None = None,
    stagger_s: float = 5.0,
) -> list[tuple[int, int]]:
    """Starts n instances on base_port, base_port+1, ... Returns (port, pid) pairs."""
    instances = []
    for i in range(n):
        port = base_port + i
        pid = launch_game(port, profile, tmloader)
        log.info("instance %d: port %d, pid %d", i, port, pid)
        instances.append((port, pid))
        if i < n - 1:
            time.sleep(stagger_s)  # let each instance get through start-up before the next
    return instances


def kill_game(pid: int) -> None:
    try:
        psutil.Process(pid).kill()
    except psutil.NoSuchProcess:
        pass
