# Center lines

One `.npy` per map, made with `python -m tmnf_rl.tools.record_centerline`
or `centerline_from_replay`: an `(N, 3)` float32 array of world positions
spaced evenly along the track (y is up). The `.json` next to it records the
map name and uid; the environment warns if the loaded map does not match.

- `A01-Race.npy`: from `Example_replay.gbx`, so it follows that run's racing line.
  `A01_center_line.gbx` is the same file byte for byte and gives the same line.
  The run flies the last 453 m (from the checkpoint ring to just before the
  finish, up to 39 m above the platform), so a car on the road there is more
  than `max_center_distance_m` from the line.
- `A01-Race-ground.npy` (used by `configs/a01.yaml`, 2200.0 m): `A01-Race.npy`
  with the height after the ring following the road instead of the flight. The
  horizontal path is unchanged. Built by a one-off script from the map's blocks
  on row z=5, driving -x: ramp (SlopeStraight) at x=18, 17, 16; gap with
  `StadiumCheckpointRingV` at x=15; ramp again at x=14; SlopeEnd at x=13;
  platform (StadiumCircuitBase, y=13) at x=12..2; PlatformToRoadMain at x=1;
  finish at x=0. The car height on the ramp comes from a fit to the ghost on
  blocks 16-18 (26.3 degrees, residual 0.16 m), shifted for x=14 (two blocks
  on, 24 m up); straight across the gap; a cubic from the ramp's slope to level
  over x=13; 112.05 m on the platform (8 * 13 + 8.05, as measured at y=2);
  113.36 m on the finish road. The model meets the platform within 0.12 m. The
  block behind the ring, (16, 7, 5), starts at 1669.5 m: `final_jump_from_m`.
- `A01-Race-walls.npz` (used by `configs/a01.yaml` for the wheel rays): the
  floor and walls modeled from A01's blocks, a 0.5 m raster, by
  `python -m tmnf_rl.tools.build_walls Example_replay.gbx --centerline maps/A01-Race-ground.npy --plot maps/A01-Race-walls.png`.
  `A01-Race-walls.png` draws it like the game's top view (x up, z right). The
  rules and their calibration are in `tmnf_rl/env/walls.py`.
- `toy90.npy`: from the author run of `90 degree test track`
  (`Autosaves/Galazzi_Unnamed.Replay.gbx`), so also a racing line.
