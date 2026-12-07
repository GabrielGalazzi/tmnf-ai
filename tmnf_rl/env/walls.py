"""Drivable floor of a circuit-platform track, rebuilt from its blocks, and rays against its walls.

TMInterface's plugin API has no raycast and exposes no block shapes, so the
floor is modeled in 2D (x, z) as a raster, from the block list:

- Floor cells: StadiumCircuit base and slope blocks, the road and platform
  pieces they connect to, StadiumRamp, and the checkpoint ring (so rays see
  through the jump), as full 32 m cells.
- Border pieces (StadiumCircuitBorder*) are walls, except for a strip of
  border_floor_m along the floor they adjoin. Rounded border pieces add
  floor by distance from one corner of the piece (which corner depends on
  the direction; the straight walls meet them exactly with this table):
  StadiumCircuitBorderGTCurve2Out (2x2) within 32 m, GTCurve2In (2x2)
  beyond 64 m, CornerIn (1x1) beyond 32 m, each then plus the strip.
  GTCurve4Out (4x4) within 96 m and GTCurve4In (4x4) beyond 128 m follow
  the same rule (Out: 32 m x (size - 1), In: 32 m x size); on "TAS
  Training - SpeedSlide" they meet the straight walls before and after the
  curve exactly. Their footprints overlap by 2x2 cells, where the floor
  needs both pieces' rule. CornerOut gets the strip only (no evidence
  either way).
- Only blocks connected to the cells the center line passes through count;
  heights are ignored, so route sections must not overlap in (x, z).

Calibrated on A01's WR ghost: its center goes at most 3.1-3.2 m into a
straight border cell (three places in the start area), and with a 4.5 m
strip its closest approaches to the walls are 1.0-1.1 m (0.7 m at one
inner curve), a car's half width: it touches and never crosses. Walls are
close on straights and curves (to about the 0.5 m raster); the start and
finish road pieces are approximate (modeled as full cells). Rays march
across the raster.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

from .blocks import BLOCK_SIZE_M, Block
from .centerline import Centerline
from .geometry import left_of, normalize, xz

FLOOR_PREFIXES = ("StadiumCircuit", "StadiumRoadMain", "StadiumPlatform", "StadiumCheckpointRing", "StadiumRamp")
BORDER_PREFIX = "StadiumCircuitBorder"
# Arc center of a rounded piece, as a corner of its footprint (0 or 1 footprint widths), by direction
_OUT_CORNER = {0: (0, 1), 1: (0, 0), 2: (1, 0), 3: (1, 1)}
_IN_CORNER = {d: _OUT_CORNER[(d + 1) % 4] for d in range(4)}
# Rounded border pieces: footprint (blocks), floor radius before the border strip, floor inside it?
ARC_PIECES = {
    "StadiumCircuitBorderGTCurve2Out": (2, 32.0, True, _OUT_CORNER),
    "StadiumCircuitBorderGTCurve2In": (2, 64.0, False, _IN_CORNER),
    "StadiumCircuitBorderCornerIn": (1, 32.0, False, _IN_CORNER),
    "StadiumCircuitBorderGTCurve4Out": (4, 96.0, True, _OUT_CORNER),
    "StadiumCircuitBorderGTCurve4In": (4, 128.0, False, _IN_CORNER),
}

# Approximate wheel positions of the Stadium car, (forward, left) metres from its position,
# in tmnf_rl.env.state.WHEEL_NAMES order, and the rays: 45 degrees outward from each wheel.
WHEEL_OFFSETS = np.array([[1.5, 0.9], [1.5, -0.9], [-1.3, 0.9], [-1.3, -0.9]])
RAY_DIRECTIONS = normalize(np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]]))  # (forward, left)


class WallMap:
    """Floor raster: floor[i, j] is the square x in origin[0] + [i, i+1) * resolution, z likewise with j."""

    def __init__(self, floor: np.ndarray, origin: tuple[float, float], resolution: float, meta: dict | None = None):
        self.floor = np.asarray(floor, dtype=bool)
        self.origin = np.asarray(origin, dtype=np.float64)
        self.resolution = float(resolution)
        self.meta = dict(meta or {})

    # ------------------------------------------------------------------ building

    @classmethod
    def from_blocks(
        cls,
        blocks: tuple[Block, ...] | list[Block],
        line: Centerline,
        border_floor_m: float = 4.5,
        resolution: float = 0.5,
        meta: dict | None = None,
    ) -> WallMap:
        from scipy.ndimage import distance_transform_edt

        cells: dict[tuple[int, int], list[Block]] = {}
        for b in blocks:
            if b.name.startswith(FLOOR_PREFIXES):
                size = _size(b)
                for i in range(size):
                    for j in range(size):
                        cells.setdefault((b.x + i, b.z + j), []).append(b)
        line_cells = {(int(x // BLOCK_SIZE_M), int(z // BLOCK_SIZE_M)) for x, z in xz(line.points)}
        unmodeled = _unmodeled(blocks, line_cells - cells.keys())
        route = _connected(cells, line_cells & cells.keys())
        route_blocks = {b for c in route for b in cells[c]}

        lo = np.array([min(c[0] for c in route), min(c[1] for c in route)]) - 1
        hi = np.array([max(c[0] for c in route), max(c[1] for c in route)]) + 2
        origin = lo * BLOCK_SIZE_M
        shape = tuple(((hi - lo) * BLOCK_SIZE_M / resolution).astype(int))
        px = origin[0] + (np.arange(shape[0]) + 0.5) * resolution  # pixel centers
        pz = origin[1] + (np.arange(shape[1]) + 0.5) * resolution
        floor = np.zeros(shape, dtype=bool)
        border = np.zeros(shape, dtype=bool)
        arc = np.ones(shape, dtype=bool)  # rounded pieces' floor; where pieces overlap, every one's rule holds
        arc_cover = np.zeros(shape, dtype=bool)

        def footprint(b: Block, size: int) -> tuple[slice, slice]:
            x0, z0 = b.x * BLOCK_SIZE_M, b.z * BLOCK_SIZE_M
            i = np.searchsorted(px, [x0, x0 + size * BLOCK_SIZE_M])
            j = np.searchsorted(pz, [z0, z0 + size * BLOCK_SIZE_M])
            return slice(*i), slice(*j)

        for b in route_blocks:
            size = _size(b)
            fi, fj = footprint(b, size)
            if b.name.startswith(BORDER_PREFIX):
                border[fi, fj] = True
            if b.name in ARC_PIECES:
                _, radius, inside, corners = ARC_PIECES[b.name]
                ox, oz = corners[b.dir]
                cx, cz = (b.x + ox * size) * BLOCK_SIZE_M, (b.z + oz * size) * BLOCK_SIZE_M
                d = np.hypot(px[fi, None] - cx, pz[None, fj] - cz)
                arc[fi, fj] &= d <= radius if inside else d >= radius
                arc_cover[fi, fj] = True
            elif not b.name.startswith(BORDER_PREFIX):
                floor[fi, fj] = True
        floor |= arc & arc_cover

        near = distance_transform_edt(~floor) * resolution <= border_floor_m
        floor |= near & border

        wall_map = cls(floor, (float(origin[0]), float(origin[1])), resolution)
        on_floor = wall_map.is_floor(xz(line.points))
        off = line.s[~on_floor]
        wall_map.meta = {
            **(meta or {}),
            "route_cells": len(route),
            "border_floor_m": border_floor_m,
            "line_points_off_floor": int((~on_floor).sum()),
            "line_off_floor_m": [round(float(off.min()), 1), round(float(off.max()), 1)] if len(off) else None,
            # Blocks under the line that the model does not know (no floor there), by name: line cells
            "unmodeled_blocks": unmodeled,
        }
        return wall_map

    # ------------------------------------------------------------------ io

    @classmethod
    def load(cls, path: str | Path) -> WallMap:
        with np.load(path) as data:
            shape = tuple(data["shape"])
            floor = np.unpackbits(data["floor"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
            return cls(floor, tuple(data["origin"]), float(data["resolution"]), json.loads(str(data["meta"])))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            floor=np.packbits(self.floor.ravel()),
            shape=np.array(self.floor.shape),
            origin=self.origin,
            resolution=np.float64(self.resolution),
            meta=json.dumps(self.meta),
        )

    # ------------------------------------------------------------------ queries

    def is_floor(self, points: np.ndarray) -> np.ndarray:
        """Whether (x, z) points lie on the floor (outside the raster: no)."""
        ij = np.floor((np.asarray(points, dtype=np.float64) - self.origin) / self.resolution).astype(np.int64)
        inside = np.all((ij >= 0) & (ij < self.floor.shape), axis=-1)
        out = np.zeros(ij.shape[:-1], dtype=bool)
        out[inside] = self.floor[ij[inside][:, 0], ij[inside][:, 1]]
        return out

    def cast(self, origins: np.ndarray, directions: np.ndarray, max_m: float) -> np.ndarray:
        """Distance along each ray to the first wall, to within the resolution, capped at max_m.

        origins, directions: (R, 2) (x, z), directions of unit length. A ray that starts off the floor reads 0.
        """
        o, d = np.atleast_2d(origins), np.atleast_2d(directions)
        t = np.arange(0.0, max_m + self.resolution, self.resolution)
        hits = ~self.is_floor(o[:, None, :] + t[None, :, None] * d[:, None, :])  # (R, K)
        first = np.where(hits.any(axis=1), hits.argmax(axis=1), len(t))
        return np.minimum(np.concatenate([t, [np.inf]])[first], max_m)

    def wheel_rays(self, position: np.ndarray, heading: np.ndarray, max_m: float) -> np.ndarray:
        """(4,) distances from each wheel, 45 degrees outward, for a car at `position` (3D) facing `heading` (x, z)."""
        left = left_of(heading)
        origins = xz(position) + WHEEL_OFFSETS[:, :1] * heading + WHEEL_OFFSETS[:, 1:] * left
        directions = RAY_DIRECTIONS[:, :1] * heading + RAY_DIRECTIONS[:, 1:] * left
        return self.cast(origins, directions, max_m)

    def clearance(self) -> np.ndarray:
        """Distance in metres from every floor pixel to the nearest wall (0 off the floor)."""
        from scipy.ndimage import distance_transform_edt

        return distance_transform_edt(self.floor) * self.resolution


def _size(b: Block) -> int:
    return ARC_PIECES[b.name][0] if b.name in ARC_PIECES else 1


def _unmodeled(blocks, cells: set[tuple[int, int]]) -> dict[str, int]:
    """Names of the blocks (border pieces aside) in cells the line crosses without a modeled floor, with the
    number of such cells each covers. Empty cells (the line in the air over a gap) are not listed."""
    found: dict[str, set] = {}
    for b in blocks:
        if b.name.startswith(BORDER_PREFIX):
            continue
        size = _size(b)
        for i in range(size):
            for j in range(size):
                if (b.x + i, b.z + j) in cells:
                    found.setdefault(b.name, set()).add((b.x + i, b.z + j))
    return {name: len(c) for name, c in sorted(found.items())}


def _connected(cells, seeds) -> set[tuple[int, int]]:
    seen, todo = set(seeds), deque(seeds)
    while todo:
        x, z = todo.popleft()
        for n in ((x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)):
            if n in cells and n not in seen:
                seen.add(n)
                todo.append(n)
    return seen
