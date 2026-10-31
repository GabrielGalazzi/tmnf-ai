# Center lines

One `.npy` per map, made with `python -m tmnf_rl.tools.record_centerline`
or `centerline_from_replay`: an `(N, 3)` float32 array of world positions
spaced evenly along the track (y is up). The `.json` next to it records the
map name and uid; the environment warns if the loaded map does not match.

- `A01-Race.npy`: from `Example_replay.gbx`, so it follows that run's racing line.
- `toy90.npy`: from the author run of `90 degree test track`
  (`Autosaves/Galazzi_Unnamed.Replay.gbx`), so also a racing line.
