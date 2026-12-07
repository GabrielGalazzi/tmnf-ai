"""Starting game instances through TMLoader, one bridge port per instance."""

from __future__ import annotations

import logging
import os
import subprocess
import time
from collections.abc import Sequence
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


# Window positions (top-left corner, physical pixels) for instances 0-7, as the user arranged them on
# 2026-12-06 on the 2560x1600 laptop screen at 150% scaling: two columns of three on the right half
# (ports 8478-8483, top to bottom, right column first in each row), then two more along the bottom of
# the left half (8484, 8485), leaving the top-left quarter free for a terminal. The game windows are
# 662x536 there, including the ~7 px invisible borders Windows 11 adds, hence the -7.
WINDOW_SLOTS: tuple[tuple[int, int], ...] = (
    (1910, 0), (1268, 0),
    (1910, 526), (1268, 526),
    (1910, 1001), (1268, 1001), (626, 1001), (-7, 1001),
)


def launch_instances(
    n: int,
    base_port: int,
    profile: str = DEFAULT_PROFILE,
    tmloader: Path | None = None,
    stagger_s: float = 5.0,
    slots: Sequence[tuple[int, int]] | None = WINDOW_SLOTS,
) -> list[tuple[int, int]]:
    """Starts n instances on base_port, base_port+1, ... Returns (port, pid) pairs.

    With slots, instance i's window is then moved to slots[i] (see arrange_windows)."""
    instances = []
    for i in range(n):
        port = base_port + i
        pid = launch_game(port, profile, tmloader)
        log.info("instance %d: port %d, pid %d", i, port, pid)
        instances.append((port, pid))
        if i < n - 1:
            time.sleep(stagger_s)  # let each instance get through start-up before the next
    if slots:
        arrange_windows([pid for _, pid in instances], slots)
    return instances


def _game_windows(pid: int) -> list[int]:
    import win32gui
    import win32process

    windows = []

    def collect(hwnd, _):
        if (win32gui.IsWindowVisible(hwnd) and win32process.GetWindowThreadProcessId(hwnd)[1] == pid
                and "TrackMania" in win32gui.GetWindowText(hwnd)):
            windows.append(hwnd)

    win32gui.EnumWindows(collect, None)
    return windows


def arrange_windows(
    pids: Sequence[int], slots: Sequence[tuple[int, int]] = WINDOW_SLOTS, timeout_s: float = 30.0, settle_s: float = 3.0
) -> int:
    """Moves game i's window to slots[i] (size and z-order kept; games past the last slot stay put).

    Waits up to timeout_s for windows that are not there yet, then checks again after settle_s and
    moves back any window the game moved while starting up. Returns how many windows were placed;
    0 off Windows."""
    try:
        import ctypes

        import win32con
        import win32gui
    except ImportError:
        return 0
    ctypes.windll.user32.SetProcessDPIAware()  # slots are physical pixels
    flags = win32con.SWP_NOSIZE | win32con.SWP_NOZORDER | win32con.SWP_NOACTIVATE
    targets = list(zip(pids, slots))
    if len(pids) > len(slots):
        log.warning("only %d window slots: %d game window(s) left where they are", len(slots), len(pids) - len(slots))

    def place() -> int:
        placed = 0
        for pid, (x, y) in targets:
            windows = _game_windows(pid)
            if not windows:
                continue
            for hwnd in windows:
                left, top, _, _ = win32gui.GetWindowRect(hwnd)
                if (left, top) != (x, y):
                    win32gui.SetWindowPos(hwnd, 0, x, y, 0, 0, flags)
            placed += 1
        return placed

    deadline = time.monotonic() + timeout_s
    while place() < len(targets) and time.monotonic() < deadline:
        time.sleep(0.5)
    time.sleep(settle_s)
    placed = place()
    if placed < len(targets):
        log.warning("placed %d of %d game windows (no window found for the rest)", placed, len(targets))
    return placed


def kill_game(pid: int) -> None:
    try:
        psutil.Process(pid).kill()
    except psutil.NoSuchProcess:
        pass


def game_pid(port: int) -> int | None:
    """PID of the game whose bridge plugin listens on 127.0.0.1:port (None if none does)."""
    for conn in psutil.net_connections(kind="tcp"):
        if conn.laddr and conn.laddr.port == port and conn.status == psutil.CONN_LISTEN and conn.pid:
            return conn.pid
    return None


def wake_inputs(port: int) -> bool:
    """Posts an activate and a click message to the window of the game on `port`.

    After TMInterface's map command loads a race, the game ignores every input (its InputGas stays 0
    with accelerate held) until its window is clicked: seen 2026-11-01 on both maps it loaded, while
    an instance on a map loaded by hand drove. The posted messages end it without moving the cursor
    or taking the focus, but only while the game runs on its own: posted while the bridge plugin holds
    the game in lockstep, they have no effect (TMNFEnv disconnects first). Call it only in a race (a
    click in a menu could press a button). Returns whether a window was found; False off Windows.
    """
    try:
        import win32api
        import win32con
        import win32gui
        import win32process
    except ImportError:
        return False
    pid = game_pid(port)
    if pid is None:
        return False
    windows = []

    def collect(hwnd, _):
        if (win32gui.IsWindowVisible(hwnd) and win32process.GetWindowThreadProcessId(hwnd)[1] == pid
                and "TrackMania" in win32gui.GetWindowText(hwnd)):
            windows.append(hwnd)

    win32gui.EnumWindows(collect, None)
    for hwnd in windows:
        _, _, width, height = win32gui.GetClientRect(hwnd)
        point = win32api.MAKELONG(width // 2, height // 2)
        win32gui.PostMessage(hwnd, win32con.WM_ACTIVATE, win32con.WA_CLICKACTIVE, 0)
        win32gui.PostMessage(hwnd, win32con.WM_LBUTTONDOWN, win32con.MK_LBUTTON, point)
        win32gui.PostMessage(hwnd, win32con.WM_LBUTTONUP, 0, point)
    return bool(windows)


# Where the buttons of the race-end screens are, as fractions of the game window's client area
# (measured 2026-12-06 on a 640x480 window): the "You set a new personal record!" dialog's Ok, then
# the end menu's Improve, which restarts the race.
RACE_END_OK = (0.5, 0.52)
RACE_END_IMPROVE = (0.5, 0.917)


def leave_race_end(port: int, pause_s: float = 1.0) -> bool:
    """Clicks Ok on the race-end dialog, then Improve on the end menu, of the game on `port`.

    A race that finishes for real (not held by the plugin: a car left alone in the final jump) ends on
    the podium. A lap faster than the session's best shows the "new personal record" dialog first, and
    neither screen lets the bridge restart the race. Posted clicks and keys (wake_inputs) are ignored
    there, and so is a real Enter key, so this uses real mouse clicks: it brings the window to the front,
    moves the cursor for about a second, then puts both back. Clicks that land on another screen do
    nothing there (the end replay, a race). Returns whether a window was found; False off Windows.
    """
    try:
        import ctypes

        import win32api
        import win32con
        import win32gui
        import win32process
    except ImportError:
        return False
    pid = game_pid(port)
    if pid is None:
        return False
    windows = []

    def collect(hwnd, _):
        if (win32gui.IsWindowVisible(hwnd) and win32process.GetWindowThreadProcessId(hwnd)[1] == pid
                and "TrackMania" in win32gui.GetWindowText(hwnd)):
            windows.append(hwnd)

    win32gui.EnumWindows(collect, None)
    if not windows:
        return False
    hwnd = windows[0]
    ctypes.windll.user32.SetProcessDPIAware()  # screen coordinates in physical pixels, as the cursor's
    previous, cursor = win32gui.GetForegroundWindow(), win32api.GetCursorPos()
    try:
        # Windows lets a process take the foreground right after a key press of its own.
        win32api.keybd_event(win32con.VK_MENU, 0, 0, 0)
        win32gui.SetForegroundWindow(hwnd)
        win32api.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
        time.sleep(0.3)
        _, _, width, height = win32gui.GetClientRect(hwnd)
        for fx, fy in (RACE_END_OK, RACE_END_IMPROVE):
            x, y = win32gui.ClientToScreen(hwnd, (int(width * fx), int(height * fy)))
            for _ in range(3):  # the game samples the cursor; a single move can be missed
                win32api.SetCursorPos((x, y))
                time.sleep(0.05)
            win32api.mouse_event(win32con.MOUSEEVENTF_LEFTDOWN, 0, 0)
            time.sleep(0.08)
            win32api.mouse_event(win32con.MOUSEEVENTF_LEFTUP, 0, 0)
            time.sleep(pause_s)
    finally:
        win32api.SetCursorPos(cursor)
        try:
            win32gui.SetForegroundWindow(previous)
        except Exception:  # noqa: BLE001 - the previous window may be gone or refuse the focus
            pass
    return True
