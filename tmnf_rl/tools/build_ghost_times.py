"""Builds a reference ghost's race time along a center line, for the ghost-time shaping reward.

    python -m tmnf_rl.tools.build_ghost_times Example_replay.gbx --centerline maps/A01-Race-ground.npy

The replay's ghost (a run without respawns, ideally the one the line was built from) is projected onto
the env's center line every 10 ms; the result (.npz, default <line>-ghost.npz) gives the race time at
which the ghost first reached each 0.5 m of the line. Set it as `ghost_times` in an env config, with
`ghost_reward_per_s` (see tmnf_rl.env.ghost). No game needed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from tmnf_rl.env.centerline import Centerline
from tmnf_rl.env.ghost import GhostTimes
from tmnf_rl.env.replay import read_replay

STEP_MS = 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--centerline", type=Path, required=True, help="the env's center line (.npy)")
    parser.add_argument("--out", type=Path, help="output .npz (default: <centerline stem>-ghost.npz next to it)")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="backslashreplace")

    replay = read_replay(args.replay)
    line = Centerline.load(args.centerline)
    if line.meta.get("map_uid") not in (None, replay.map_uid):
        raise SystemExit(f"{args.replay} is on map {replay.map_uid}, {args.centerline} on {line.meta['map_uid']}")
    positions = replay.trajectory(step_ms=STEP_MS)
    meta = {
        "replay": args.replay.name, "player": replay.player, "race_time_ms": replay.race_time_ms,
        "map_uid": replay.map_uid, "centerline": args.centerline.as_posix(), "centerline_sha": line.sha(),
    }
    ghost = GhostTimes.from_trajectory(line, positions, STEP_MS, meta)

    distances = [line.project(p).distance for p in positions[:: 100 // STEP_MS]]
    print(f"ghost by {replay.player}: {replay.race_time_ms / 1000:.2f} s; line {line.length:.1f} m")
    print(f"reached {ghost.s[-1]:.1f} m of the line at {ghost.t[-1]:.2f} s; distance to the line: median "
          f"{np.median(distances):.1f} m, max {np.max(distances):.1f} m")
    for mark in np.arange(0, line.length, 250.0):
        print(f"  {mark:6.0f} m  {ghost.time_at(mark):6.2f} s")
    out = args.out or args.centerline.with_name(args.centerline.stem + "-ghost.npz")
    ghost.save(out)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
