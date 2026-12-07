"""Builds the wall map from a top-view screenshot of the track, no game needed.

For maps whose block list does not describe the floor (Level 3: a half-block-wide
platform made of overlapping pieces, which build_walls models as whole cells).
The screenshot must show the whole track from straight above, on grass; any
orientation works. It is registered to world coordinates with the center line
and any other replays of the map (more driven lines pin it better), then every
non-grass pixel connected to them is floor (see tmnf_rl/env/topview.py).

    python -m tmnf_rl.tools.walls_from_image maps/Level3-topview.png --centerline maps/Level3.npy --replay "...\\Galazzi_Level 3.Replay.gbx" --plot maps/Level3-walls.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from tmnf_rl.env.centerline import Centerline
from tmnf_rl.env.geometry import xz
from tmnf_rl.env.replay import read_replay
from tmnf_rl.env.topview import wall_map_from_image
from tmnf_rl.tools.build_walls import _plot, _report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, help="top-view screenshot (PNG)")
    parser.add_argument("--centerline", type=Path, required=True, help="the env's center line (.npy)")
    parser.add_argument("--replay", type=Path, nargs="*", default=[], help="other replays of the map, to register by")
    parser.add_argument("--out", type=Path, help="output .npz (default: next to the center line, <name>-walls.npz)")
    parser.add_argument("--plot", type=Path, help="also draw the floor, walls and line to this PNG")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="backslashreplace")

    line = Centerline.load(args.centerline)
    extra = []
    for path in args.replay:
        replay = read_replay(path)
        if line.meta.get("map_uid") and replay.map_uid != line.meta["map_uid"]:
            raise SystemExit(f"{path} is a replay of map uid {replay.map_uid}, the center line's is {line.meta['map_uid']}")
        n = int(replay.race_time_ms // replay.sample_period_ms) + 1  # the ghost records on past the finish
        extra.append(xz(np.asarray(replay.positions)[:n]))
        print(f"replay by {replay.player}: {replay.race_time_ms / 1000:.2f} s")

    meta = {"map_uid": line.meta.get("map_uid"), "map_name": line.meta.get("map_name"),
            "centerline": args.centerline.name, "replays": [p.name for p in args.replay]}
    walls = wall_map_from_image(args.image, line, extra, meta=meta)
    reg = walls.meta["registration"]
    print(f"registered: {reg['pixels_per_m']} px/m, rotated {reg['angle_deg']} deg, orientation "
          f"{reg['orientation']}; the lines lie {reg['score_m']} m deep in the platform on average "
          f"(capped at 3), {100 * reg['lines_inside']:.1f}% of their points on it")
    if reg["lines_inside"] < 0.95:
        print("WARNING: under 95% of the driven lines lie on the light pixels: check the plot")
    print(f"raster {walls.floor.shape} at {walls.resolution} m, {walls.floor.sum() * walls.resolution**2:.0f} m^2 of floor")
    _report(walls, line)

    out = args.out or args.centerline.with_name(f"{args.centerline.stem.removesuffix('-ground')}-walls.npz")
    walls.save(out)
    print(f"saved {out}")
    if args.plot:
        _plot(walls, line, args.plot)
        print(f"drawn to {args.plot}")


if __name__ == "__main__":
    main()
