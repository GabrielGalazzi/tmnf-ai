# Center lines

One `.npy` per map, made with `python -m tmnf_rl.tools.record_centerline`:
an `(N, 3)` float32 array of world positions spaced evenly along the track
(y is up). The `.json` next to it records the map name and uid; the
environment warns if the loaded map does not match.
