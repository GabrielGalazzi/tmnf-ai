"""Builds a center line from a replay (.Replay.Gbx), no game needed.

The line follows the replay's ghost from the start to the finish. Replays
are in Documents/TrackMania/Tracks/Replays. A replay with respawns is
rejected, since the ghost teleports.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from tmnf_rl.env.centerline import Centerline
from tmnf_rl.env.replay import read_replay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--out", type=Path, help="output .npy (default: maps/<map name>.npy)")
    parser.add_argument("--spacing", type=float, default=0.5, help="metres between saved points")
    parser.add_argument("--smooth", type=float, default=0.0, help="moving-average window in metres")
    args = parser.parse_args()
    # Nicknames may hold characters a redirected cp1252 stdout cannot encode.
    sys.stdout.reconfigure(errors="backslashreplace")

    replay = read_replay(args.replay)
    medals = ", ".join(f"{k} {v / 1000:.2f}" for k, v in replay.medal_times_ms.items())
    print(f"map '{replay.map_name}' (uid {replay.map_uid}), {replay.environment}")
    print(f"ghost by {replay.player}: {replay.race_time_ms / 1000:.2f} s, checkpoints "
          f"{[t / 1000 for t in replay.checkpoint_times_ms]}, respawns {replay.respawns}, "
          f"{len(replay.positions)} samples every {replay.sample_period_ms} ms")
    if medals:
        print(f"medals: {medals}")

    out = args.out or Path("maps") / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', replay.map_name or replay.map_uid)}.npy"
    line = Centerline.from_replay(args.replay, spacing=args.spacing, smooth_m=args.smooth)
    line.save(out)
    print(f"{len(line.points)} points, {line.length:.1f} m, saved to {out}")


if __name__ == "__main__":
    main()
