"""Builds the wall map of a circuit-platform track for the env's rays, no game needed.

Reads the blocks of a .Challenge.Gbx, or of the map stored in a .Replay.Gbx,
and models the floor and walls (see tmnf_rl/env/walls.py). Then checks the
center line against them: every point should be on the floor, and a racing
line from a good replay comes within about a metre of the walls at apexes.

    python -m tmnf_rl.tools.build_walls Example_replay.gbx --centerline maps/A01-Race-ground.npy --plot maps/A01-Race-walls.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from tmnf_rl.env.blocks import read_blocks
from tmnf_rl.env.centerline import Centerline
from tmnf_rl.env.geometry import xz
from tmnf_rl.env.walls import WallMap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help=".Challenge.Gbx, or a .Replay.Gbx (its embedded map)")
    parser.add_argument("--centerline", type=Path, required=True, help="the env's center line (.npy)")
    parser.add_argument("--out", type=Path, help="output .npz (default: next to the center line, <name>-walls.npz)")
    parser.add_argument("--border-floor-m", type=float, default=4.5, help="drivable strip along border pieces")
    parser.add_argument("--plot", type=Path, help="also draw the floor, walls and line to this PNG")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="backslashreplace")

    line = Centerline.load(args.centerline)
    blocks = read_blocks(args.source)
    print(f"map '{blocks.name}' (uid {blocks.uid}): {len(blocks.blocks)} blocks")
    if line.meta.get("map_uid") and line.meta["map_uid"] != blocks.uid:
        print(f"WARNING: the center line is for map uid {line.meta['map_uid']}")

    meta = {"map_uid": blocks.uid, "map_name": blocks.name, "source": args.source.name,
            "centerline": args.centerline.name}
    walls = WallMap.from_blocks(blocks.blocks, line, border_floor_m=args.border_floor_m, meta=meta)
    print(f"{walls.meta['route_cells']} route cells, raster {walls.floor.shape} at {walls.resolution} m")

    unknown = walls.meta.get("unmodeled_blocks") or {}
    if unknown:
        print("WARNING: the line crosses blocks the wall model does not know (walls.py models StadiumCircuit*, "
              "StadiumRoadMain*, StadiumPlatform*, StadiumCheckpointRing* floors and StadiumCircuitBorder* walls):")
        for name, n in unknown.items():
            print(f"  {name}: {n} cell(s) on the line")
    _report(walls, line)

    out = args.out or args.centerline.with_name(f"{args.centerline.stem.removesuffix('-ground')}-walls.npz")
    walls.save(out)
    print(f"saved {out}")
    if args.plot:
        _plot(walls, line, args.plot)
        print(f"drawn to {args.plot}")


def _report(walls: WallMap, line: Centerline) -> None:
    off = walls.meta["line_points_off_floor"]
    if off:
        lo, hi = walls.meta["line_off_floor_m"]
        print(f"WARNING: {off} center-line points are off the modeled floor, between {lo} and {hi} m")
    else:
        print("every center-line point is on the floor")
    ij = np.floor((xz(line.points) - walls.origin) / walls.resolution).astype(int)
    clearance = walls.clearance()[ij[:, 0], ij[:, 1]]
    print("closest approaches of the line to a wall, per 200 m:")
    edges = np.append(np.arange(0, line.length - 100, 200), np.inf)  # a short remainder joins the last stretch
    for s0, s1 in zip(edges[:-1], edges[1:]):
        k = np.flatnonzero((line.s >= s0) & (line.s < s1))
        k = k[np.argmin(clearance[k])]
        print(f"  {s0:5.0f}-{min(s1, line.length):5.0f} m: {clearance[k]:5.1f} m at {line.s[k]:6.1f} m")


def _plot(walls: WallMap, line: Centerline, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # As the game's top view: x up, z to the right.
    x0, z0 = walls.origin
    x1, z1 = walls.origin + np.array(walls.floor.shape) * walls.resolution
    fig, ax = plt.subplots(figsize=(10, 10 * (x1 - x0) / (z1 - z0) + 0.5))
    ax.imshow(walls.floor, origin="lower", extent=(z0, z1, x0, x1), cmap="Greys_r", vmin=-0.6, vmax=1.2)
    p = line.points
    ax.plot(p[:, 2], p[:, 0], color="tab:red", lw=1.2, label="center line")
    ax.plot(p[0, 2], p[0, 0], "o", color="tab:green", label="start")
    ax.plot(p[-1, 2], p[-1, 0], "s", color="tab:red", label="finish")
    for s in np.arange(250, line.length, 250):
        q = line.point_at(s)
        ax.annotate(f"{s:.0f} m", (q[2], q[0]), fontsize=7, color="tab:red", xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("world z (m)")
    ax.set_ylabel("world x (m)")
    ax.set_title(f"{walls.meta.get('map_name', '')}: floor (light) and walls (dark)")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
