"""Track center line: resampling, projection and lookahead.

A center line is an (N, 3) array of world positions spaced evenly along the
track, stored as .npy with an optional .json sidecar (map name/uid, spacing).
Progress is the arc length of the car's projection onto the line, searched in
a window around the previous projection so the car cannot jump to a part of
the track that merely passes nearby.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import left_of, normalize, xz


@dataclass(frozen=True)
class Projection:
    s: float  # arc length of the projection, metres from the start of the line
    index: int  # segment index
    point: np.ndarray  # (3,) closest point on the line
    distance: float  # 3D distance from the car to that point
    lateral: float  # signed horizontal offset, positive = left of the line
    tangent: np.ndarray  # (2,) unit (x, z) track direction


class Centerline:
    def __init__(self, points: np.ndarray, meta: dict | None = None):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
            raise ValueError(f"expected an (N, 3) array with N >= 2, got {points.shape}")
        self.points = points
        self.meta = dict(meta or {})
        self._seg = np.diff(points, axis=0)
        self._seg_len = np.linalg.norm(self._seg, axis=1)
        if np.any(self._seg_len <= 0):
            raise ValueError("center line has repeated points; build it with from_trajectory()")
        self.s = np.concatenate([[0.0], np.cumsum(self._seg_len)])
        self._tangent_2d = normalize(xz(self._seg))

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def sha(self) -> str:
        """Short fingerprint of the points as saved (float32), to tie derived files to this line."""
        return hashlib.sha256(np.ascontiguousarray(self.points, dtype=np.float32).tobytes()).hexdigest()[:16]

    # ------------------------------------------------------------------ building

    @classmethod
    def from_trajectory(
        cls, positions: np.ndarray, spacing: float = 0.5, smooth_m: float = 0.0, meta: dict | None = None
    ) -> Centerline:
        """Resamples a recorded trajectory to points `spacing` metres apart.

        smooth_m > 0 applies a moving average over that many metres first, to
        remove wobble from a hand-driven lap.
        """
        p = np.asarray(positions, dtype=np.float64)
        step = np.linalg.norm(np.diff(p, axis=0), axis=1)
        p = p[np.concatenate([[True], step > 1e-3])]  # drop standing still
        if len(p) < 2:
            raise ValueError("trajectory does not move")

        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        n = max(2, int(s[-1] // spacing) + 1)
        grid = np.linspace(0.0, s[-1], n)
        out = np.stack([np.interp(grid, s, p[:, k]) for k in range(3)], axis=1)

        if smooth_m > 0:
            w = max(1, int(round(smooth_m / (grid[1] - grid[0]))))
            if w > 1:
                kernel = np.ones(w) / w
                pad = w // 2
                padded = np.concatenate([np.repeat(out[:1], pad, 0), out, np.repeat(out[-1:], w - 1 - pad, 0)])
                out = np.stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(3)], axis=1)
                # Smoothing shrinks the arc length slightly; resample once more.
                return cls.from_trajectory(out, spacing=spacing, smooth_m=0.0, meta=meta)

        meta = dict(meta or {})
        meta.setdefault("spacing_m", float(grid[1] - grid[0]))
        return cls(out, meta)

    @classmethod
    def from_replay(cls, path: str | Path, spacing: float = 0.5, smooth_m: float = 0.0) -> Centerline:
        """Center line along the ghost of a .Replay.Gbx, from the start to the finish."""
        from .replay import read_replay

        replay = read_replay(path)
        meta = {
            "map_name": replay.map_name,
            "map_uid": replay.map_uid,
            "source": f"replay {Path(path).name}",
            "replay_player": replay.player,
            "recorded_finish_ms": replay.race_time_ms,
            "checkpoint_times_ms": list(replay.checkpoint_times_ms),
            "medal_times_ms": replay.medal_times_ms,
        }
        return cls.from_trajectory(replay.trajectory(), spacing=spacing, smooth_m=smooth_m, meta=meta)

    # ------------------------------------------------------------------ io

    @classmethod
    def load(cls, path: str | Path) -> Centerline:
        path = Path(path)
        sidecar = path.with_suffix(".json")
        meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        return cls(np.load(path), meta)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.points.astype(np.float32))
        meta = {**self.meta, "length_m": self.length, "n_points": len(self.points)}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    # ------------------------------------------------------------------ queries

    def point_at(self, s: np.ndarray | float) -> np.ndarray:
        """Positions at arc lengths s, extrapolated straight beyond both ends."""
        s = np.asarray(s, dtype=np.float64)
        flat = np.atleast_1d(s)
        out = np.stack([np.interp(flat, self.s, self.points[:, k]) for k in range(3)], axis=-1)
        before, after = flat < 0, flat > self.length
        if before.any():
            d0 = self._seg[0] / self._seg_len[0]
            out[before] = self.points[0] + flat[before, None] * d0
        if after.any():
            d1 = self._seg[-1] / self._seg_len[-1]
            out[after] = self.points[-1] + (flat[after, None] - self.length) * d1
        return out.reshape(s.shape + (3,))

    def tangent_at(self, s: float) -> np.ndarray:
        i = int(np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self._seg) - 1))
        return self._tangent_2d[i]

    def project(
        self, position: np.ndarray, hint_s: float | None = None, behind_m: float = 20.0, ahead_m: float = 60.0
    ) -> Projection:
        """Closest point on the line to `position`.

        With hint_s, only segments within [hint_s - behind_m, hint_s + ahead_m]
        are considered.
        """
        if hint_s is None:
            lo, hi = 0, len(self._seg)
        else:
            n = len(self._seg)
            lo = int(np.clip(np.searchsorted(self.s, hint_s - behind_m, side="right") - 1, 0, n - 1))
            hi = min(n, int(np.searchsorted(self.s, hint_s + ahead_m, side="left")) + 1)
            hi = max(hi, lo + 1)

        a = self.points[lo:hi]
        seg = self._seg[lo:hi]
        seg_len2 = self._seg_len[lo:hi] ** 2
        t = np.clip(np.einsum("ij,ij->i", position - a, seg) / seg_len2, 0.0, 1.0)
        closest = a + t[:, None] * seg
        dist = np.linalg.norm(position - closest, axis=1)
        k = int(np.argmin(dist))
        i = lo + k

        tangent = self._tangent_2d[i]
        lateral = float((xz(position) - xz(closest[k])) @ left_of(tangent))
        return Projection(
            s=float(self.s[i] + t[k] * self._seg_len[i]),
            index=i,
            point=closest[k],
            distance=float(dist[k]),
            lateral=lateral,
            tangent=tangent,
        )
