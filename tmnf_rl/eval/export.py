"""Action sequences as TMInterface input scripts.

Put the script in Documents/TMInterface/Scripts and run `load <name>` in the
TMInterface console to replay a run without Python, e.g. to watch it or to
save a real replay. Each key hold becomes one `<start>-<end> press <key>`
line with times in seconds, the format Linesight writes.

Unverified: that an input the plugin sets on the control tick at race time t
lines up with script time t. If the loaded script does not reproduce the
run (compare the finish time), try offset_ms = -10 or +10.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tmnf_rl.env.actions import ACTIONS

KEYS = ("left", "right", "up", "down")  # same order as the fields of actions.Inputs


def tmi_input_script(actions: Sequence[int], step_ms: int, offset_ms: int = 0) -> str:
    """Script for a sequence of discrete actions, each held for step_ms."""
    pressed = np.array([ACTIONS[a] for a in actions], dtype=int).reshape(-1, len(KEYS))
    lines: list[tuple[int, int, str]] = []
    for k, key in enumerate(KEYS):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], pressed[:, k], [0]])))
        for start, end in zip(edges[::2], edges[1::2]):
            t0 = max(0, int(start) * step_ms + offset_ms)
            t1 = max(0, int(end) * step_ms + offset_ms)
            lines.append((t0, k, f"{t0 / 1000:.2f}-{t1 / 1000:.2f} press {key}"))
    lines.sort()
    return "".join(text + "\n" for _, _, text in lines)
