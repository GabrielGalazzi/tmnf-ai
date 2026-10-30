"""Records a center line by driving the map yourself.

The race is restarted, then every car position is logged until you cross the
finish. Restarting the race clears the recording, so you can retry as often
as you like. The positions are resampled to evenly spaced points and saved as
.npy, with a .json sidecar holding the map name and uid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tmnf_rl.env.centerline import Centerline
from tmnf_rl.env.client import TMIClient
from tmnf_rl.env.protocol import DEFAULT_PORT

from . import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="output .npy, e.g. maps/toy90.npy")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--map", help='map to load, e.g. "My Challenges/Toy90.Challenge.Gbx"')
    parser.add_argument("--spacing", type=float, default=0.5, help="metres between saved points")
    parser.add_argument("--smooth", type=float, default=0.0, help="moving-average window in metres")
    args = parser.parse_args()
    setup_logging()

    client = TMIClient(port=args.port, timeout_s=600)
    client.connect()
    client.set_plugin_timeout(600_000)
    client.set_step_period(10)  # every physics tick
    client.set_speed(1.0)
    if args.map:
        client.execute(f'map "{args.map.strip(chr(34))}"')

    print("waiting for a race ...")
    state = client.wait_for_race_start(restart=True, timeout_s=600)
    map_info = client.get_map()
    print(f"recording on '{map_info.name}'. Drive to the finish; restart the race to start over.")

    positions: list[np.ndarray] = []
    last_time = state.race_time
    try:
        while not state.finished:
            if state.race_time < last_time:
                if positions:
                    print("race restarted, recording cleared")
                positions.clear()
            last_time = state.race_time
            if state.race_time >= 0:
                positions.append(state.position.copy())
            client.continue_()
            state = client.wait_step()
    except KeyboardInterrupt:
        print("\ninterrupted, nothing saved")
        client.close()
        return
    positions.append(state.position.copy())
    finish_ms = state.finish_time
    client.continue_()
    client.close()

    line = Centerline.from_trajectory(
        np.array(positions),
        spacing=args.spacing,
        smooth_m=args.smooth,
        meta={"map_name": map_info.name, "map_uid": map_info.uid, "recorded_finish_ms": finish_ms},
    )
    line.save(args.out)
    print(f"finish {finish_ms / 1000:.2f} s, {len(positions)} samples -> {len(line.points)} points, "
          f"{line.length:.1f} m, saved to {args.out}")


if __name__ == "__main__":
    main()
