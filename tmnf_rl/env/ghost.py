"""A reference ghost's race time along a center line, for the ghost-time shaping reward.

GhostTimes maps arc length on the env's center line (metres) to the race time (seconds) at which a
reference run (a replay's ghost, e.g. the world record) got there. Built by projecting the ghost's
trajectory onto the line (tmnf_rl.tools.build_ghost_times), saved as .npz: `s` (metres, increasing),
`t` (seconds) and a JSON `meta`.

The env uses it as a potential (Ng, Harada & Russell 1999): phi = k x (ghost time at the car's progress
- the car's race time), the car's lead over the ghost in seconds. Each step pays gamma x phi' - phi, i.e.
k x the time gained on the ghost in that step, and the potential of a terminal state is 0. Over an
episode these rewards add up to -phi(start), the same for every policy, so the best policy is unchanged:
the shaping only says earlier which steps gained or lost time.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .centerline import Centerline


class GhostTimes:
    def __init__(self, s: np.ndarray, t: np.ndarray, meta: dict | None = None):
        s, t = np.asarray(s, dtype=np.float64), np.asarray(t, dtype=np.float64)
        if s.ndim != 1 or s.shape != t.shape or len(s) < 2:
            raise ValueError(f"expected two 1-D arrays of the same length >= 2, got {s.shape} and {t.shape}")
        if np.any(np.diff(s) <= 0) or np.any(np.diff(t) < 0):
            raise ValueError("s must increase and t must not decrease")
        self.s, self.t = s, t
        self.meta = dict(meta or {})
        # Past the last point: at the ghost's mean speed over the last 20 m
        tail = max(0, int(np.searchsorted(s, s[-1] - 20.0)) - 1)
        dt = t[-1] - t[tail]
        self._end_speed = (s[-1] - s[tail]) / dt if dt > 0 else 100.0

    def time_at(self, s: float) -> float:
        """The ghost's race time (s) at arc length s; 0 before the line, extrapolated past its end."""
        if s > self.s[-1]:
            return float(self.t[-1] + (s - self.s[-1]) / self._end_speed)
        return float(np.interp(s, self.s, self.t))

    @classmethod
    def load(cls, path: str | Path) -> GhostTimes:
        with np.load(path) as data:
            meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
            return cls(data["s"], data["t"], meta)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, s=self.s, t=self.t, meta=json.dumps(self.meta))

    @classmethod
    def from_trajectory(cls, line: Centerline, positions: np.ndarray, step_ms: int, meta: dict | None = None,
                        spacing_m: float = 0.5) -> GhostTimes:
        """Projects positions sampled every step_ms from race time 0 onto `line` (each search near the
        previous one) and returns the first time the ghost reached every `spacing_m` of the line. Progress
        that goes back (a projection jitter) does not count until it is passed again."""
        s_prev, reached = 0.0, []
        for p in np.asarray(positions, dtype=np.float64):
            s_prev = line.project(p, hint_s=s_prev).s
            reached.append(s_prev)
        best = np.maximum.accumulate(np.array(reached))
        times = np.arange(len(best)) * step_ms / 1000
        grid = np.arange(best[0], best[-1], spacing_m)
        grid = np.append(grid, best[-1]) if best[-1] > grid[-1] else grid
        # The first sample at or past each grid point, interpolated with the sample before it
        k = np.clip(np.searchsorted(best, grid, side="left"), 1, len(best) - 1)
        lo, hi = best[k - 1], best[k]
        frac = np.where(hi > lo, (grid - lo) / np.where(hi > lo, hi - lo, 1.0), 1.0)
        t = times[k - 1] + np.clip(frac, 0.0, 1.0) * (times[k] - times[k - 1])
        t[0] = 0.0 if grid[0] <= best[0] else t[0]
        t = np.maximum.accumulate(t)
        return cls(grid, t, meta)
