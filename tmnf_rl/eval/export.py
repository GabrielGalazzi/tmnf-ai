"""Action sequences as TMInterface input scripts.

Put the script in Documents/TMInterface/Scripts and run `load <name>` in the
TMInterface console to replay a run without Python, e.g. to watch it or to
save a real replay. Each key hold becomes one `<start>-<end> press <key>`
line with times in seconds, the format Linesight writes; analog steering
becomes a `<time> steer <value>` line at every change (value in
[-65536, 65536], negative = left), as the env sends it.

Unverified: that an input the plugin sets on the control tick at race time t
lines up with script time t. If the loaded script does not reproduce the
run (compare the finish time), try offset_ms = -10 or +10. Also unverified:
that TMInterface reads the `steer` lines as written here.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from tmnf_rl.env.actions import BINARY, ActionSet
from tmnf_rl.env.protocol import STEER_FULL

KEYS = ("left", "right", "up", "down")  # same order as the fields of actions.Inputs


def tmi_input_script(
    actions: Sequence[int],
    step_ms: int,
    offset_ms: int = 0,
    action_set: ActionSet = BINARY,
    first_steer_offset: int | None = None,
) -> str:
    """Script for a sequence of discrete actions, each held for step_ms.

    first_steer_offset: the env's offset from first_steer_noise, if any; the
    first step then steers through the analog input, as in TMNFEnv.
    """
    pressed = np.array([action_set.inputs(a) for a in actions], dtype=int).reshape(-1, len(KEYS))
    steer: list[int | None] = [action_set.steer_units(a) if action_set.analog else None for a in actions]
    if first_steer_offset is not None and len(actions):
        units = action_set.steer_units(actions[0]) + first_steer_offset
        if abs(units) > STEER_FULL:  # past full lock: the offset points inward instead (TMNFEnv)
            units = int(np.sign(units)) * (STEER_FULL - abs(first_steer_offset))
        steer[0] = units
        pressed[0, :2] = 0
        if not action_set.analog and len(actions) > 1:
            steer[1] = 0  # back to the binary keys

    lines: list[tuple[int, int, str]] = []
    for k, key in enumerate(KEYS):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], pressed[:, k], [0]])))
        for start, end in zip(edges[::2], edges[1::2]):
            t0 = max(0, int(start) * step_ms + offset_ms)
            t1 = max(0, int(end) * step_ms + offset_ms)
            lines.append((t0, k, f"{t0 / 1000:.2f}-{t1 / 1000:.2f} press {key}"))
    current = 0  # the analog input at race start
    for i, units in enumerate(steer):
        if units is not None and units != current:
            t = max(0, i * step_ms + offset_ms)
            lines.append((t, len(KEYS), f"{t / 1000:.2f} steer {units}"))
            current = units
    lines.sort()
    return "".join(text + "\n" for _, _, text in lines)
