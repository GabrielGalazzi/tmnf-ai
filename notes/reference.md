# Code reference (moved from CLAUDE.md on 2026-12-06)

The detailed architecture, the hard-won facts about TMInterface, the replay and map formats, and the
test suite, word for word as they stood in CLAUDE.md. CLAUDE.md keeps a short map; keep this file in
sync when the code changes.

## Architecture

TMInterface 2.x is incompatible with the old `tminterface` Python package
(which talks to TMI 1.x via shared memory). The bridge is our own AngelScript
plugin plus a socket client, modeled on Linesight's `Python_Link.as`.

- `plugin/TMRLBridge.as`: listens on 127.0.0.1:`tmrl_port` (default 8478; set
  per instance with `/configstring="set tmrl_port N"`, read via a queued
  custom command so the configstring is applied first).
- **Lockstep:** in `OnRunStep`, every `stepPeriod` ms of race time (and every
  tick after the race ends), the plugin sends `S_STEP` + a state block and
  busy-waits for commands until `C_CONTINUE`. Game time per decision is exact
  at any game speed. On connect it sends `S_HELLO` from `Render()` (deferred
  while in StartUp) and also waits for `C_CONTINUE`. Outside a step, queued
  commands are served from `Render()`.
- Every plugin→Python message starts with an int32 tag (`S_HELLO`, `S_STEP`,
  `S_RESPONSE`). Requests sent while the game runs are answered on the next
  tick, so `TMIClient._request` queues an `S_STEP` that arrives first.
- `TMIClient.pending` is true while the game is paused waiting for us.
  `act()` = set inputs + continue in one packet. `wait_step()` refuses to run
  while pending (that would deadlock).
- **Disconnect only while paused** (`TMIClient.close()` reads an in-flight
  `S_STEP` first; `TMNFEnv.close()` no longer continues before closing).
  Closing a socket with unread data makes Windows send a reset (10054), and
  the reset discards the plugin's unread `C_DISCONNECT`. The plugin then sat
  in `ServeUntilContinue` for `plugin_timeout_ms` (60 s) with the game paused
  and its window "Not Responding". Seen after every multi-instance benchmark
  at 30x (the worker exits right after close); fixed 2026-10-30, regression
  test `test_close_disconnects_while_paused`.
- `DropClient()` in the plugin releases the inputs and sets the speed back to
  1x, however the client goes (disconnect, timeout, crash). Before that, a
  game left at 10-30x after a run kept racing unattended and stayed "Not
  Responding".
- On finish (`OnCheckpointCountChanged` with current == target) the plugin
  records `finishTime` and calls `PreventSimulationFinish()` so the env can
  rewind instead of hitting the finish screen.
- Episodes: the env captures a savestate at race time 0 (giving up a race in
  progress if needed) and every `reset()` rewinds to it, so episodes replay
  exactly. `reset(options={"start_state": bytes})` starts elsewhere, but per
  the user (2026-10-31) a car rewound to a mid-race savestate does not start
  with its speed, so no savestate curriculum (the plan's Phase 3 idea was
  never built, and was ruled out for ES in Phase 4). Phase 5:
  `tools/check_savestate` tests it (bytes vs in-game slots); per-map
  `start_states` + `start_state_prob` apply only with
  `reset(options={"random_start": True})`, which only training rollouts
  pass; evaluations always start at the race start.

### Files that must stay in sync

| What | Where |
|---|---|
| Message tags, protocol version (2 since 2026-11-01: `CSaveSlot`/`CRewindSlot`; the client also accepts 1) | `plugin/TMRLBridge.as` (`TmrlMsg`) ↔ `tmnf_rl/env/protocol.py` |
| State block: 20 int32 then 30 float32 (`<20i30f`, 200 bytes) | `WriteState()` in the plugin ↔ `tmnf_rl/env/state.py` |
| Fake game for tests | `tests/fake_game.py` implements the same protocol; update it with any protocol change |

### Environment (`tmnf_rl/env/`)

- `tmnf_env.py`: `TMNFEnv` (Gymnasium), `make_env`, `make_vec_env`
  (AsyncVectorEnv, one game instance per port).
- Actions: `Discrete(9)` = {left, straight, right} × {accelerate, coast, brake}
  (`actions.py`; `NO_OP` = straight+coast). With `analog_steer_step` (None =
  keys) `EnvConfig.actions` / `env.actions` is an `ActionSet` of steering
  fractions -1 (full left, TMI's sign) ... +1 in that step × throttles,
  index = level × 3 + throttle (`index(steer, throttle)` takes a name or a
  fraction, nearest level; `steer_units`, `inputs`, `names`, `no_op`,
  `features`). Every step then sends `act(False, False, gas, brake,
  steer=units)`. The module constants (`ACTIONS`, `N_ACTIONS`, `NO_OP`,
  `action_index`) stay the binary set. Trainers size the network from
  `env.action_space.n`; `random_actions`, `tmi_input_script` (`<t> steer
  <units>` lines; now also writes the first-step noise offset, for both
  modes) and `PursuitController` (via `builder.actions`, full lock) take the
  set. With `first_steer_noise`, the
  first step of an episode steers through the analog input instead (binary
  left/right released): 0 or full lock ±65536, plus an integer offset drawn
  at reset from `env.np_random` in ±floor(noise × 65536), pointing inward at
  full lock; the second step sends analog 0 *before* the binary inputs.
  Unverified live: how TMNF combines analog and binary steering (the order
  is chosen to work if the last input changed wins), and whether ±5 units
  for 50 ms from a standstill changes the run at all
  (`check_determinism --noise` tells). `env.first_steer_offset` holds the
  draw; `reset(seed=...)` reproduces it. With analog steering the offset is
  added to the first step's level (inward past full lock) and later steps
  just send their level. `DropClient()` in `plugin/TMRLBridge.as` now also
  zeroes the analog steer (2026-10-31; not installed until `install_plugin`
  runs, see the status above); before that, a lost client left it set.
- Observation (`observation.py`, 45 dims by default): wheel contact ×4, wheel
  sliding ×4, sin/cos of heading vs. track, local velocity (fwd, left, up)/100,
  yaw rate/π, signed center offset, 10 lookahead points (fwd, left)/max
  distance, previous action one-hot (with analog steering: its steering
  fraction and a throttle one-hot, 4 values), progress fraction (Phase 1 only:
  `include_progress`). Clipped to ±5. This is `observation: legacy` (the
  default); `schema.py` holds both schemas, with each input's kind
  (continuous/binary/one-hot; the legacy analog `prev_action` is mixed, via
  `Feature.entry_kinds`) and group.
- `observation: road` (needs `walls`, forbids `include_progress`): car block
  (speed, velocity fwd/left/up, `accel_forward` = Δ forward speed / step s
  / 20, yaw rate, track angle, center offset, tilt always, car dynamics
  with the flag, wheel flags, rays, the last `action_history` (4) actions
  newest first: steer fractions + throttle one-hots, or 9-one-hots), then
  `road` = `road_points` (32) × 8, point-major: offset fwd/left/up in the
  full 3D car frame / (points × `road_spacing_m`), sin/cos of the line's
  heading minus the car's (+ = left), curvature (+ = left, rad/m averaged
  over `curvature_window_m`, × 10), wall left/right of the line / ray_max_m
  (precomputed per line point at load, interpolated per step; 0.26 ms per
  observation on A01). Privileged last: `progress`, `map` one-hot
  (`max_maps` 8, slot `EnvConfig.map_slot`). `env.actor_size` = everything
  before them; policies read obs[:spec.obs_size], so ES/MLP checks compare
  against `actor_size`. `env.map_key` = center line's map_name (or stem).
  `compat.py` skips road-only fields when both configs are legacy (and
  `lookahead_m` when both are road); `map_slot` is a runtime field.
- With `include_car_dynamics` (default off) 8 more after `yaw_rate`: `tilt`
  = world up in the car frame (fwd, left, up), i.e. sin pitch, roll, and
  (0, 0, 1) when level; `angular_velocity` = `angular_speed` in the car frame
  (fwd, left, up)/π (its up component duplicates `yaw_rate` on level ground);
  `gear` = `CarEngine.Gear`/5; `turning_rate` = `SceneVehicleCar.TurningRate`
  as sent. Both frame conversions rely on `ROTATION_COLUMNS_ARE_AXES`.
  Unverified live: the gear range (reverse, standstill) and TurningRate's
  range and sign.
- Reward: 0.1/m of center-line progress, −0.01/step, finish bonus 10 +
  0.5/s left before `max_episode_ms`; optionally −`center_distance_penalty`
  × min(1, distance / `center_distance_full_m`) per step (None =
  `max_center_distance_m`; distance 3D, or |lateral| with
  `center_distance_horizontal`; `center_distance_zones_m` replaces the
  coefficient by stretch), and with
  `refund_stall_penalties` a no_progress ending adds back the per-step
  penalties since the last best-progress update, if there was one (a car
  that never progressed keeps them: -0.41). Both default off in
  `EnvConfig` (old run dirs resume unchanged), on in the configs. Under
  centered ranks only the order of returns matters, so constant shifts
  (e.g. a crash penalty) change nothing; a per-step wall-contact penalty was
  rejected because it would also punish turning into the wall and stopping.
  Sliding is not penalized (plan decision).
- Drift reward (user's request, 2026-11-01; `drift_reward_per_s`, 0 = off):
  per second, `drift_reward_per_s` × a share of |slip| (0 up to
  `drift_min_slip_deg` 5, linear to 1 at `drift_full_slip_deg` 15, 0 past
  `drift_max_slip_deg` 45: a spin), only at `drift_min_speed_kmh` (100, the
  user's rule) or faster, with a wheel on the ground, inside `drift_zones_m`
  (none = the whole line). Pays for holding the slip, not for speed gained.
  `info["drift_reward"]`, `["drift_reward_total"]`, `EpisodeResult.drift_reward`,
  `drift_reward_mean` in log.csv and map_log.csv.
- Fall check (user's request, 2026-11-01; `fall_drop_m`, None = off): a car
  more than `fall_drop_m` below the lowest center-line point within
  `fall_window_m` (30) of its progress has fallen: terminated, reason
  "fell", reward -`fall_penalty`. Height only (no wall model needed); the
  window keeps a line that drops (a jump down) from counting.
- Wall-contact penalty (user's request, 2026-11-03; `wall_contact_penalty`,
  0 = off): subtracted on every step with `CarState.lateral_contact`
  (the plugin's `HasAnyLateralContact`, already in the state block; in the
  air too) while progress is inside `wall_contact_zones_m` (none = the whole
  line). Kept out of `_stall_penalty`, so `refund_stall_penalties` never
  gives it back. Every contact onset is recorded anywhere on the line,
  penalty or not: `info["wall_hits_m"]` (progress, 0.1 m),
  `["wall_penalty"]`, `["wall_penalty_total"]`; `EpisodeResult.wall_hits_m`
  / `.wall_penalty`; `wall_hits_mean` and `wall_penalty_mean` in log.csv and
  map_log.csv; `walls H hits (penalty P)` on the console; `evaluate` prints
  `wall contact at ... m`. With `wall_contact_ends` such a contact (zones
  only; none = anywhere) also ends the episode, terminated, reason "wall"
  (`ends_wall` in log.csv, `wall_ends` in map_log.csv); with
  `wall_contact_refund_penalties` (needs it) that ending adds back
  `_episode_penalties`, every per-step penalty (time + center distance) of
  the episode, this step's included.
- Airborne = no wheel with ground contact (`info["airborne"]`). Final jump
  (user's design, 2026-10-30): from `final_jump_from_m` (A01: 1669.5, the
  start of ramp block (16,7,5), behind the ring, at the user's request) an
  airborne car gets `final_jump_reward_per_m` × (velocity · unit vector to
  the line's last point) × step seconds (signed) and no center-distance
  penalty; elsewhere airborne steps keep the penalty. `landing_bonus` (A01:
  50) on finishing ≤ `landing_window_ms` (A01: 100) after the first ground tick
  ending a flight of ≥ `landing_min_air_ms` (1000; added against a hop just
  before the line) that took off at ≥ `final_jump_from_m`, or while still in
  such a flight; `info["landing_bonus"]`, `EpisodeResult.landing_bonus`.
- Air-time finish bonus (user's request, 2026-11-03, "to try longer jumps
  directly to the finish"; `finish_air_bonus_per_s`, 0 = off, needs
  `final_jump_from_m`): on finishing, rate × the longest flight (s) that
  took off at ≥ `final_jump_from_m`, measured up to the finish if still in
  the air (control-tick resolution; the longest, so repeated hops do not
  add up). `info["final_air_ms"]` (every step), `info["air_bonus"]`,
  `EpisodeResult.final_air_ms`, `final_air_s` (mean over finished training
  episodes) in log.csv and map_log.csv, `final flight` on the console. The
  WR ghost's final free fall lasts 3.89 s (19.60 -> 23.48 s, scratch script
  on the replay's 10 ms trajectory, |vertical accel| 19-31 m/s²).
  Unmeasured: how long the current policies fly there.
- Slide zones (user's request, 2026-10-31, from a screenshot with the two
  long left-hand corners circled; the screenshot is the game's top view with
  x up and z right, so plots with z up are mirrored): `slide_zones_m` (A01: [680, 950] and
  [1090, 1500], where the line's heading turns +7 → -90 and -89 → -185
  degrees; the WR ghost goes 385 → 430 and 453 → 520 km/h there). Per step,
  if any `wheel_sliding`: `slide_reward_per_kmh` (0.1) × km/h above the
  fastest speed reached in that zone this episode (the first zone step is
  measured from the step before; re-entering keeps the best). The ratchet
  was added so braking and sliding back up cannot farm it. The
  center-distance penalty is unchanged there (user's request).
  `info["sliding"]`, `info["slide_reward"]`. Unverified live: what TMNF's
  IsSliding reports during a speedslide.
- Slip mode (`slide_full_slip_deg`, A01: 3.0; None = the wheel-flag mode
  above, unchanged): the zone reward is `slide_reward_per_kmh` × km/h above
  the **episode's** top speed so far (closes braking before a zone and
  regaining in it, which the per-zone ratchet still pays) × min(1, |slip| /
  `slide_full_slip_deg`); no wheel flag. Slip = `geometry.slip_angle_deg`,
  atan2(left, forward) of the velocity in the car frame (+ = moving toward
  the car's left). Measured on the WR ghost (2026-10-31, scratch script;
  replay.py does not decode orientation): steady 2.4-3.2° through both
  zones while accelerating, <0.4° (median 0.08°) on the straights, 1-3.4°
  at the descent's crest turn; in the air it drifts to 16° (meaningless).
  Ghost rotation decode that fits: half-angle a = u16/65535·π, heading
  h = i16/32767·π, pitch p = i16/32767·π/2, axis = (sin p, cos p sin h,
  cos p cos h) (world x, y, z), q = (axis sin a, cos a), forward = q·(0,0,1).
  Unknown: what slip the trained policy has (now logged). Possible hack:
  weaving makes slip of alternating sign; watch replays.
  `info["slip_deg"]`, `info["slide_reward_total"]`, `info["zone_slip_deg"]`
  (mean |slip| over zone steps, None before any), copied into
  `EpisodeResult.slide_reward` / `.zone_slip_deg`.
- Slide zones as areas (user's request, 2026-11-04: the progress zones "were
  inconsistent and didn't allow for creativity"; drawn in green on the
  build_walls plot): `slide_zones_xz`, polygons of world [x, z] vertices
  (not together with `slide_zones_m`); zone k = the car's position inside
  polygon k (`geometry.in_polygon`, even-odd), whatever line it takes.
  Used by the slide reward (same per-zone index), `zone_slip_deg` and the
  speedslide reward. a01_road.yaml now has them (18 and 20 vertices; the
  line crosses them at 717-982 and 1107-1492 m; plot
  `maps/A01-Race-slide-zones.png`). Traced by a scratch script from the
  user's image: pixel -> world fitted from the plot's axes (the image's red
  line lies within median 1.6 m of the center line), loops filled,
  contours simplified to 2 m. a01.yaml / a01_x20.yaml (legacy) keep
  `slide_zones_m`.
- Speedslide reward (user's request, 2026-11-04, from TM-AlgoCrack and the
  Speed Drift Trainer plugin; `speedslide_reward_per_m`, 0 = off): per
  metre of progress (max(0, Δs)), × closeness of |slip| to the perfect
  angle for the forward speed: 1 - ||slip| - θ*| / (`speedslide_tolerance`
  (1.0) × θ*), clipped at 0. Only at `speedslide_min_kmh` (400, the user's
  number) or faster (total speed), with a wheel on the ground and forward
  speed > 0, inside the slide zones (none = the whole line). Per metre,
  not per second (Claude's choice): with a per-second reward a longer way
  through a zone would pay. `env/speedslide.py`, after TM-AlgoCrack
  (`cracks/sd_quality.as`, `speedslide_crack.py`, reverse-engineered from
  TMNF): perfect |lateral speed| = max side friction / 10 m/s, max side
  friction = interp over forward km/h {0: 80, 100: 80, 200: 75, 300: 67,
  400: 60, 500: 55} (flat past both ends) × surface multiplier (Grass 2:
  0.15, Dirt 6: 0.25, every other material 1; mean over wheels touching the
  ground); θ* = atan(that / forward speed): 3.08° at 400 km/h, 2.27° at 500.
  AlgoCrack's quality (20 |v_lat| / max - 1, plus a yaw-rate term in the .as
  version) is not used. The Speed Drift Trainer plugin
  (SilasDo/MagpieAI) is an Openplanet plugin for Trackmania 2020 with
  hand-fitted constants, so not used. Checked on the A01 WR ghost (scratch
  script, ghost rotation decode below, velocity by central differences):
  in the zones at >= 400 km/h (4.7 s, 598 m of progress) |slip| / θ* has
  median 1.04 (10-90%: 0.60-1.09); closeness-weighted 514 m, so 0.4/m pays
  ~206. `info["speedslide_reward"]`, `["speedslide_reward_total"]`,
  `["perfect_slip_deg"]` (None where it does not apply),
  `["speedslide_ratio"]` (mean |slip| / θ* over those steps);
  `EpisodeResult.speedslide_reward` / `.speedslide_ratio`;
  `speedslide_reward_mean` and `speedslide_ratio` in log.csv and
  map_log.csv; `speedslide R (slip/perfect X)` on the console.
- Ends: finished, not in race, fell (checked before off track), wall (with
  `wall_contact_ends`, checked after fell), off track
  (3D distance to line > `max_center_distance_m`; with
  `off_track_while_airborne: false` only once a wheel is down), no progress
  ≥1 m for `no_progress_ms`; time limit → truncated. `END_REASONS` in
  ppo/trainer.py gives the `ends_*` columns.
- Input lock: when accelerate has been sent for `INPUT_WAKE_STEPS` (10)
  steps in a row and the game's InputGas stays 0, `_check_inputs` calls
  `_wake()` (close the client, `launcher.wake_inputs`, `WAKE_WAIT_S` 1 s,
  start state cleared) and raises `TMIError`, so the collectors start a new
  episode. Again before any input got through: `InputsIgnoredError` (not a
  TMIError: not retried). After a `map` command, `_ensure_ready` wakes and
  reconnects before capturing the start state. The fake game's
  `ignore_inputs` emulates the lock.
- `info` must stay deterministic (Gymnasium `check_env` compares infos), so
  wall-clock timing lives in attributes: `env.last_step_real_ms`,
  `env.timing_anomalies`.
- Wall rays (user's request, 2026-10-31, "it's crashing a lot with them"):
  with `walls` (a `.npz` from `build_walls`) the observation gains `rays`
  (4, after `lookahead`; 45 → 49 dims): from each wheel (approximate offsets
  `WHEEL_OFFSETS`, (fwd, left) = (±1.5/-1.3, ±0.9) m) 45° outward (FL
  fwd-left, FR fwd-right, BL back-left, BR back-right), distance to the
  first non-floor pixel / `ray_max_m` (50). A wheel inside a modeled wall
  reads 0. ~0.1 ms per step. Without `walls` the observation is unchanged.
- `blocks.py`: `read_blocks` (.Challenge.Gbx or the map inside a replay):
  chunk 0x0304301F found by id; lookback names resolved by scanning the body
  for new-string entries (0x40000000/0x80000000 + length + printable text);
  an unresolved name raises. Verified on A01 (397 blocks) and toy90 (7).
- `walls.py`: `WallMap`, a 0.5 m floor raster in (x, z) built from blocks
  connected to the line's cells (heights ignored): circuit base/slope/road/
  platform/ring cells are floor; `StadiumCircuitBorder*` pieces are wall
  except a `border_floor_m` (4.5) strip along adjacent floor; rounded pieces
  by distance from a footprint corner (`_OUT_CORNER` by dir; In pieces use
  dir+1): GTCurve2Out (2x2) within 32 m, GTCurve2In (2x2) beyond 64 m,
  CornerIn (1x1) beyond 32 m, then the strip. GTCurve4Out/In (4x4): within
  96 m / beyond 128 m (2026-11-01, fits SpeedSlide's straight walls
  exactly); where rounded pieces overlap (the 4x4 pair shares 2x2 cells)
  every piece's rule must hold (A01 has no overlaps: its map is unchanged).
  `StadiumRamp` is floor. Derived 2026-10-31 from A01:
  border cells' barrier ~4 m in (ghost center max 3.1-3.24 m into
  BorderStraight cells), straight walls meet the arcs exactly (36 m, 60 m),
  the S-bend's CornerIn arcs explained the ghost's path; with 4.5 m the
  ghost's closest approaches are 1.0-1.1 m (0.7 at one inner curve) and it
  never crosses. Unverified live; CornerOut and the start/finish road pieces
  are rough. Rays march the raster (`cast`).
- `centerline.py`: (N,3) points 0.5 m apart, `.npy` + `.json` sidecar
  (map_uid/map_name; env warns on mismatch). Projection searches a window
  around the previous progress so nearby track sections are not confused.
  `point_at` extrapolates straight past both ends.
- `geometry.py`: world y is up, 2D vectors are (x, z). Two **unverified**
  constants, both checked by the probe: `ROTATION_COLUMNS_ARE_AXES` (columns
  of the row-stacked mat3 are car left/up/forward, as in Linesight) and
  `WORLD_IS_RIGHT_HANDED` (left = up × forward). The env also logs an error
  once if the rotation disagrees with the game's `CurrentLocalSpeed`.
- `baseline.py`: `PursuitController` uses only the observation (Phase 0 exit test).
- `launcher.py`: starts instances via
  `TMLoader.exe run TmForever "RF Profile" /configstring="set tmrl_port N"`.
  `game_pid(port)` (psutil: who listens on the port) and `wake_inputs(port)`
  (posts WM_ACTIVATE + a left click to that game's window, pywin32; no
  cursor or focus change; only works while no client holds the game).
- `replay.py`: reads `.Replay.Gbx` for `Centerline.from_replay` (see below).

### Evolution strategies (`tmnf_rl/es/`, Phase 1)

- `policy.py`: `MLPSpec` + `MLPPolicy`, numpy MLP (default 45→64→64→9 tanh,
  7689 params), flat float64 vector (per layer: W (fan_in, fan_out) row-major,
  then b), **argmax** action. Normc init, output layer ×0.01. Saved as `.npz`
  with `params`, `spec` and `meta` (JSON strings); PPO should export to the
  same format so `evaluate` works on it.
- `openai_es.py`: `OpenAIES` (mirrored pairs: first half +ε, second half −ε),
  `centered_ranks` (ties share their average rank, so identical stalls give
  no gradient), `Adam`. `cmaes.py`: `SepCMAES` (diagonal; full CMA-ES at 7.7k
  dims is ~0.5 GB and an O(n³) eigendecomposition per generation). Both use
  ask()/tell(fitness), maximize, and expose `.center`.
- `pool.py`: `SerialEvaluator` (in-process, one port) and `ParallelEvaluator`
  (spawned worker per port, jobs handed to whichever is free, workers ignore
  SIGINT, errors come back as tracebacks). `score()` retries an episode twice
  after a `TMIError` (the env reconnects on reset).
- `trainer.py`: `start_run` / `load_run` / `train`. Generation g evaluates the
  candidates plus the pre-update center in one batch, all with the env seed
  `episode_seed(cfg, g)` (SeedSequence([seed, g]); no state, so resume stays
  exact): common random numbers, every candidate gets the same steering
  offset, each generation a new one. `same_actions_fraction` (share of
  candidates playing the most common action sequence) is logged as
  `same_actions`; for openai_es with `sigma_max` > 0, `adapt_sigma` sets
  `opt.sigma` after `tell()`: ×`sigma_growth` (cap `sigma_max`) when
  `same_actions` ≥ `stall_fraction`, else ÷ (floor `sigma`). OpenAIES stats
  now include `sigma` (the value used that generation). `_append_csv` keeps
  an existing log's header, so resuming an older run drops new columns. Run dir: `es_config.yaml`,
  `env_config.yaml` (resolved; resume uses it), `log.csv`, `best.npz`,
  `center.npz`, `center_gNNNN.npz`, `state.pkl` (pickled `TrainState`
  including optimizer and RNG, written atomically after the CSV row).
  Resuming is exact (tested). With >1 instance it first checks that all
  instances score the initial policy identically (same seed on all).
- Evaluator jobs carry an optional seed (`evaluate(params, seeds)`,
  `evaluate_on_all(params, seed)`); `EpisodeResult.seed` records it, and
  `evaluate` replays the clean run with the recorded seed.
- `config.py`: `ESConfig`, YAML with `env:` (path to an EnvConfig YAML) and
  optional `env_overrides`; unknown keys raise.
- `tmnf_rl/eval/`: `run_episode` → `EpisodeResult` (wall-clock fields
  `compare=False`, so `==` means same episode), `random_actions` (also used by
  check_determinism), `tmi_input_script`. Unverified: whether plugin race time t
  matches TMI script time t (`--offset-ms`).

### PPO (`tmnf_rl/ppo/`, Phase 2)

- **torch stays out of the worker processes**: `tmnf_rl/ppo/__init__.py`
  exports only the torch-free `config` and `collector`; `agent.py` and
  `trainer.py` import torch and are imported explicitly, and `train_ppo`
  imports them inside `main()` because spawn re-imports the main module as
  `__mp_main__` in every worker (torch takes ~6.5 s to import here).
- `collector.py`: `RolloutWorker` owns a `TMNFEnv`, samples actions from
  softmax(logits) of a numpy `MLPPolicy` (`sample_action`, worker-side rng),
  and returns a `Segment` of n_steps (obs, actions, rewards, next_obs,
  terminated, truncated, finished `EpisodeResult`s). The episode in progress
  carries over to the next rollout (next policy). `evaluate()` plays one
  greedy episode via `es.pool.score` and abandons the training episode. A
  `TMIError` mid-rollout marks the last step truncated (bootstrap) and starts
  a new episode, up to `retries` (2) per job. `SerialCollector` (in-process,
  instances one after another) and `ParallelCollector` (spawned worker per
  port, **fixed assignment**: one rollout per instance per iteration, so runs
  are reproducible; no load balancing, an iteration waits for the slowest
  instance).
- `agent.py`: `ActorCritic`, separate actor (= `MLPSpec`) and critic (same
  hidden, 1 output), float32. Converts to/from the flat MLPPolicy vector.
  `initial(spec, seed)` uses `MLPSpec.init_params` with
  `SeedSequence(seed).spawn(3)[0]` for the actor, i.e. **the ES run's initial
  center for the same seed**, `[2]` for the critic (output scale 1).
- `trainer.py`: per iteration: collect (rollout seeds `SeedSequence([seed, 1,
  it, k])`), `make_batch` (values, old log-probs recomputed by the learner in
  torch, GAE per segment via `compute_gae`, advantages normalized over the
  batch), `ppo_update` (clipped surrogate, 0.5 MSE value loss, entropy bonus,
  grad-norm clip **per network**, optional `target_kl` early stop; shuffles
  from `SeedSequence([seed, 3, it])`), then every `eval_every` iterations and
  after the last one a greedy episode per instance with seeds `[seed, 2, it,
  k]` (different per instance). `env_steps` counts training + greedy steps
  (as ES counts its center). Run dir: `ppo_config.yaml`, `env_config.yaml`,
  `log.csv`, `policy.npz` (meta: source ppo, iteration, train_steps, result
  of instance 0's greedy episode or None), `policy_iNNNN.npz`, `best.npz`
  (best greedy episode, replayable by `evaluate`), `state.pt` (torch.save:
  spec, state dicts, counters; loaded with weights_only=True). Resume is not
  step-identical: training episodes in progress restart. Two fresh runs are
  identical (tested). `train_ppo` sets `torch.set_num_threads(cfg.torch_threads)`
  (default 1) after loading the config: an update of 2048 samples × 10
  epochs takes ~0.25 s at 64x64 whatever the thread count; at 256x256,
  0.77 s on 1 thread and 0.51 s on 4; (256,)*3 1.20/0.75 s; 512x512
  2.00/0.92 s (measured 2026-10-31, 49 inputs). The games stay paused
  (busy-waiting) during the update, so its time adds to every iteration.
  `log.csv` also counts how training episodes ended (`ends_off_track`,
  `ends_no_progress`, `ends_left_race`, `ends_time_limit`, `ends_fell`, `ends_wall`; finishes are
  `finished`), `end_progress_mean`, `landing_bonuses` (training + greedy),
  `final_air_s`, `slide_reward_mean`, `zone_slip_deg`, `drift_reward_mean`,
  `wall_hits_mean` and `wall_penalty_mean` (training episodes);
  the console line shows the non-finish reasons in brackets and
  `slide R (slip S deg)` once an episode reached a slide zone.
- `config.py`: `PPOConfig` (same YAML conventions as ESConfig);
  `entropy_coef(train_steps)` anneals linearly from `ent_coef` to
  `ent_coef_final` over `ent_anneal_steps` (0 = constant).
- Initial steering prior (user's request, 2026-11-04: "from uniform to a
  curve ... a beta such that the actions on each extremity become
  increasingly more likely"; `init_steer_beta`, None = uniform):
  `initial_agent` sets the actor's output bias to log of
  `ActionSet.steer_prior(beta)` (centered; `ActorCritic.set_action_prior`):
  symmetric Beta(beta, beta), level k = the mass of the k-th of n equal
  slices of [0, 1] (equal slices keep it monotone toward full lock for
  every beta < 1; nearest-level bins would not above beta ~0.63), throttles
  equal. The head's gain-0.01 weights leave logits within ~4% (relative)
  of the prior in every state (checked on A01's simba actor, torch and the
  workers' numpy copy). 0.5 with 21 levels: 14.0% each full lock (uniform
  4.8%), 3.0% straight, entropy 3.99 vs ln 63 = 4.14 nats. Fresh networks
  only (raises with init_from or seed_checkpoint). Greedy (argmax)
  episodes of the fresh actor therefore steer full lock.
- Observation normalization (Stage 1; `obs_norm`, `obs_norm_clip` 5,
  `obs_norm_share_road` (road points pool one stat per road feature),
  `freeze_obs_norm`): `ActorCritic(spec, critic_obs_size, norm_slots,
  norm_clip)` keeps `norm_count/mean/var` per slot (float64) and the
  per-input `obs_mean/obs_std` as buffers (so state.pt and rollback
  snapshots carry them); slot -1 = binary/one-hot, untouched. The actor
  reads `obs[:spec.obs_size]`, the critic all. Order per iteration: collect
  with (params, `agent.policy_norm()`), make_batch + update with the same
  stats, then `update_obs_norm(batch.obs)`; workers get the new stats next
  iteration (reproducible). Not updated in the Phase 4 warm-up; merged from
  the distillation data before distilling. state.pt now also has
  `agent_config` (`ActorCritic.from_saved`; absent = Phase 2-4 file) and the
  state fields `map_slots` / `obs_schema`, which every policy file's meta
  also records. `MLPPolicy(norm=ObsNorm)` saves `norm_mean/std/clip` in the
  .npz and applies them; `score`, the collectors, `make_evaluator` and
  `check_instances_agree` take `norm`; `frozen_policy` wraps slice + norm.
  `check_fits` (eval/compare.py) checks size and the recorded schema.

- Networks (Phase 5, Stage 2): `PPOConfig.network` "mlp" (as before) or
  "simba" (`width`, `blocks`, `expansion`, `road_channels`; needs the road
  observation). `trainer.policy_spec(cfg, env)` builds the actor's spec
  (MLPSpec or `nets.simba.SimbaSpec`; the critic's is `spec.critic(obs
  size)`: privileged inputs join its car encoder). Flat vector in
  `SimbaSpec.param_shapes()` order, torch layouts; `policy_params()` is
  float32 for simba (float64 for the MLP). `nets/policies.py`:
  `make_policy`, `load_policy`, `spec_to_dict` (adds "kind"; files without
  it are MLPs), `describe_spec`; it imports the MLP lazily (tmnf_rl.es
  imports it). state.pt "spec" now has the kind. `device` (cpu / cuda /
  auto, `resolve_device`): agent.logits/value move inputs to the agent's
  device, make_batch builds tensors there, state files load with
  map_location cpu then move. ParallelCollector starts workers with
  OPENBLAS/MKL/OMP_NUM_THREADS=1.

### ES-seeded PPO (`tmnf_rl/ppo/seed.py`, `seeded.py`, Phase 4)

- `Phase4Config` (in `ppo/config.py`) subclasses `PPOConfig`: redeclared
  defaults (lr 1e-4, clip 0.1, entropy 0.001 constant, hidden (256, 256),
  torch_threads 4, `total_steps` counts distillation data + warm-up + PPO)
  plus `group`, `match_total_budget`, seed, distillation, warm-up, KL anchor
  and guard fields. No `seed_checkpoint` = a control: `distill_steps`,
  `critic_warmup_steps` and `kl_anchor_coef` must then be 0 (else raise); a
  seeded run needs `distill_steps` and may not `match_total_budget`.
  `kl_anchor_coef_at(ppo_steps)`: linear, or exponential
  `(e^(-5f) - e^-5) / (1 - e^-5)` (exactly 0 at f = 1);
  `rollback_scale(k)` = `rollback_factor ** k`.
- `env/compat.py`: `observation_differences(a, b)` = every `EnvConfig` field
  except `REWARD_AND_TERMINATION_FIELDS` and `RUNTIME_FIELDS`, with
  `centerline`/`walls` compared by file content (a new EnvConfig field is
  compared strictly unless listed); `other_differences` for the logged
  reward/termination ones. There is no learned observation normalization.
- `seed.py` (torch-free): `load_seed(path, env_cfg, seed_env_config=None)`
  raises `SeedMismatchError` unless the checkpoint's obs size and action
  count are the env's and its env config (next to it) has no observation
  differences; the seed's hidden layers are irrelevant. `es_run_budget(seed)`
  reads the ES run's log.csv (whole run's `env_steps`, `env_steps_to_seed`,
  wall time). `label_smoothing_for_entropy(n, nats)` solves torch's
  smoothing (label 1 - s + s/n, others s/n) by bisection.
- `seeded.py`: `SeededState(TrainState)` adds phase (distill/warmup/ppo),
  ppo/distill/warm-up counters, `distillation` report, `seed_baseline`,
  `baseline` (distilled actor), `guard_baseline`, `window`, `rollbacks` (all
  in `state.pt`). `start_run` returns `(cfg, state)` (cfg with the budget
  resolved from group.json under `match_total_budget`); `train(cfg, run_dir,
  state, collector)` loads the seed (`seed.npz`) and the anchor itself.
  Order: `check_instances_agree`; distill rounds (`collector.collect(seed
  params, n_steps, seeds key 6, spec=seed.spec, epsilon=...)`: the collector
  now takes another network's spec and plays epsilon-greedy; labels = seed
  argmax recomputed in the learner; `distill_data.npz` saved every round and
  truncated to `state.distill_steps` on resume); `distill_actor` (actor-only
  Adam, `F.cross_entropy(label_smoothing=...)`, split seed key 7, grads
  cleared after; report with val/train accuracy, val entropy, losses, label
  shares) → `distilled.npz`; baselines (seed via `evaluate(..., spec=)` and
  distilled actor, same seeds key 5); warm-up (actor frozen, critic-only
  Adam, EV on the fresh batch); `_arm_guard` (warm-up completion, else
  greedy; `last_good.pt`; warns if sampled completion < half greedy:
  distill_target_entropy too high); PPO. The KL anchor is the frozen
  distilled actor (`agent.frozen_policy`): shared `Batch.anchor_log_probs` +
  `ppo_update(..., kl_coef)`; without it Phase 2/3 updates are unchanged.
  Every PPO iteration sets lr = learning_rate × scale and passes clip_coef ×
  scale (logged as `learning_rate`, `clip_coef`); a rollback restores agent
  + optimizer from `last_good.pt` and increments `rollbacks`. Guard:
  `CompletionGuard` over `state.window`, fed in every run (no baseline = no
  limit); a good window saves the pre-update snapshot as `last_good.pt`.
  `eval_every`, `checkpoint_every`, `policy_iNNNN` count PPO iterations;
  `iteration` counts all. Every log row has the same columns (`phase`,
  PPO's, `ppo_iteration`, `ppo_steps`, `distill_steps`, `warmup_steps`,
  `completion_rate`, `completion_window`, `collapse`, `rollbacks`, stats incl.
  `learning_rate`, `clip_coef`, `distill_accuracy`, blanks where n/a). The
  seeded run writes `runs/<group>/group.json` (`es`, `seeded_run`,
  `seeded_total_steps`, `total_budget` = ES env_steps + total_steps).
- `eval/compare.py`: `summarize` → `EvalSummary` (completion, best/mean lap,
  mean return/progress), `evaluate_policy` (env seeds 0..n-1 over the
  instances), `load_for_eval`, `resolve_checkpoint` (run dir → policy.npz or
  center.npz), `checkpoint_label`, `format_table`. It imports `es.pool`
  inside the function: `tmnf_rl.es` imports `tmnf_rl.eval`.

### Several maps, transfer (`tmnf_rl/ppo/maps.py`, `seeded.py`, Phase 5 Stage 3)

- Phase4Config: `maps` (label -> env YAML; instead of `env`, which is now
  optional in PPOConfig), `map_weights`, `reward_scaling`, `init_from`,
  `reset_optimizer`, `reset_obs_norm`, `freeze_encoders_steps`;
  `critic_warmup_steps` is allowed with `init_from` too. `map_configs()`;
  `env_config()` = the primary (first) map's.
- `build_plan(map_configs, weights, n_instances, slots)` -> `MapPlan`
  (maps with slot-resolved configs, label per instance; `configs(ports)`
  sets `strict_map` when there are several maps), schema equality checked.
  `allocate` = largest remainder, >= 1 each, in maps order.
  `assign_slots` keeps known keys (TMNFEnv.map_key = center line map_name).
  `make_plan(cfg, run_dir, state, n)` reads `env_<label>.yaml` (or
  env_config.yaml) from the run dir. `train(cfg, run_dir, state, collector,
  plan=None)`. Collectors take one env config per port.
- `EnvConfig.strict_map`: `_check_map` raises `MapMismatchError` (not a
  TMIError, so not retried) on a uid mismatch.
- `RewardScaler(gamma, state.reward_stats)`: per instance running
  discounted return (reset at `Segment.starts` and episode ends), merged per
  map key, rewards x 1/sqrt(var + 1e-8) before make_batch (warm-up and PPO).
- SeededState adds `warmup_until`, `reward_stats`, `map_best_lap_ms`,
  `map_best_return`, `transferred_from`, `ppo_optimizer_state` (saved as
  state.pt "ppo_optimizer", not in counters). `load_transfer` checks the
  network (spec dict equality with policy_spec of the new config), schema,
  obs_norm; known maps keep slots; reward stats of known keys carried.
  `start_warmup` keeps PPO's optimizer state aside and restores it after the
  warm-up. `_set_encoders_frozen` toggles requires_grad of
  `agent.encoder_parameters()` (road_*/car_* of both nets) while
  ppo_steps < freeze_encoders_steps (the warm-up trains the whole critic).
- Logs: `map_log.csv` (one row per map per iteration), `best_<label>.npz`
  (meta env_config `env_<label>.yaml`); log.csv laps and best.npz from the
  primary map and race-start episodes only (`EpisodeResult.start_index`).

### A3C and TD3 (`tmnf_rl/asyncrl/`)

- Torch-free (workers import them): `config.py` (`AsyncConfig` = PPO's env,
  network, obs_norm, reward_scaling, device fields under the same names;
  bookkeeping in iterations of `iteration_steps` (4096) training steps, so
  `eval_every` / `checkpoint_every` mean PPO's; `A3CConfig`, `TD3Config`),
  `shared.py` (`SharedWeights`: actor params + actor norm + version in
  `multiprocessing.shared_memory`, a spawn-context lock; workers copy them at
  job start, so 8 MB is not pickled per job), `collector.py`
  (`AsyncCollector`: one process per port, `submit(k, kind, **kwargs)` /
  `poll(timeout)` / `busy`, close() drains running jobs first;
  `InlineCollector`: in process, submit runs the job; modes "discrete" =
  PPO's `RolloutWorker.rollout`, "continuous" =
  `ContinuousRolloutWorker.explore` (actor + N(0, noise) clipped, or random
  actions with Beta steering; Segment.actions (T, 2) float32, episodes
  record env indices)), `replay.py` (`ReplayBuffer`, raw obs and rewards,
  save/load oldest first).
- `nets/continuous.py`: `ContinuousSpec(net, steer_levels)` (net has 2
  outputs; `n_actions` = the env's levels x 3, `to_index`: nearest level,
  throttle > 1/3 accelerate, < -1/3 brake), `ContinuousPolicy` (tanh;
  `action`, `__call__` -> index, `.save`); kind "continuous" in
  `nets/policies.py` (spec dict holds "net" and "steer_levels"), so
  `load_policy`, `score`, `evaluate`, `compare_policies` play it.
  `check_fits` also compares the steering levels.
- `loop.py` (torch): `AsyncLearner` loop: publish weights (if changed) ->
  hand out jobs (eval round first, then rollouts while `may_dispatch`) ->
  `poll` -> `on_segment` -> `learn` -> a log.csv row per iteration (PPO's
  `_log_row` columns + `updates`, `learner_busy` + the algorithm's
  `stat_columns`; blanks where n/a), policy.npz (no result), checkpoints,
  state.pt. Greedy rounds: weights snapshot passed in the jobs, instances
  join as they finish, seeds `eval_seed(cfg, round, k)`; best.npz saved
  with the snapshot. At the end: in-flight jobs trained on, then a final
  round. `AsyncState` counters (iteration, train_steps, updates, jobs (each
  job's seed = SeedSequence([seed, 1, job])), evaluations, eval_due, ...).
  Reward scaling: one `RewardScaler` per instance sharing `reward_stats`.
  Several instances: not reproducible; one (inline): reproducible (tested).
- `a3c.py`: `A3CLearner` on PPO's `ActorCritic` (`initial_agent`, same
  state.pt layout + optimizer); `a3c_update` one step: GAE via
  `compute_gae` (lambda 1 = n-step), -logp*A, entropy, 0.5 MSE value, grad
  clip per network; up to `max_segments_per_update` queued segments per
  step; an instance gets its next job only after its segment was trained
  on; `policy_lag` = updates since the segment's weights.
- `td3.py`: `TD3Agent(ActorCritic)` with critic_obs_size = obs + 2 (the
  simba critic spec then reads privileged + action through its car
  encoder; norm slots -1 for the action), `critic2`, three target copies;
  `td3_update` (min of target Qs, smoothing noise from a torch Generator,
  actor every `policy_delay`, critics frozen during its step, Polyak `tau`
  on actor steps; the actor's loss adds the `preact_penalty` hinge on
  `TD3Agent.preact`, the outputs before tanh); exploration state
  (`ContinuousRolloutWorker._noise`, `._held`) lives in the worker and
  restarts with each episode; n-step targets (`n_step`) are built per
  arriving segment (`replay.n_step_segment`), so windows never cross
  segments (other instances are interleaved in the buffer);
  `TD3Learner`: buffer filled on arrival, obs norm and
  reward stats updated on arrival, applied at sampling; updates start at
  max(learning_starts, batch_size); `owed()` = ratio x steps - updates,
  instances wait above one round of segments; `updates_per_step: null` =
  free-running; replay.npz on stop/Ctrl+C (`on_stop`) and every
  `replay_save_every` iterations, loaded by load_run.
- `cli.py` is both tools' main (torch imported inside); compare_runs
  recognizes `a3c_config.yaml` / `td3_config.yaml` (kind "a3c"/"td3", PPO's
  row parser), so `--group` and `plot_group` include them.

### Tools (`python -m tmnf_rl.tools.<name>`)

`install_plugin`, `probe`, `record_centerline` (drive a lap yourself),
`centerline_from_replay`, `check_determinism` (forces first_steer_noise off;
`--noise` keeps it with seed k for run k and passes if different offsets
diverge and equal ones match), `drive_baseline`, `benchmark`
(`--ports` for parallel instances), `launch`, `train_es` (`--config` or
`--resume`), `evaluate` (clean run, `--perturbed N`, `--export-inputs`; works
on ES and PPO `.npz`), `train_ppo` (`--config` or `--resume`,
`--total-steps`), `compare_runs` (ES and PPO run dirs: steps and wall time to
the first finish and the first deployed finish, i.e. ES center / all PPO
greedy episodes; best and last laps; `--plot` 2×2 PNG via matplotlib;
`--group DIR` adds every run dir with a log.csv in DIR; Phase 4 runs show as
`ppo seeded` / `ppo scratch`; with a Phase 4 run, a budget table at (a) the
seeded run's PPO-phase steps and (b) its total incl. ES, flagging runs that
ended earlier), `train_seeded` (Phase 4, `--config` or `--resume`,
`--seed-checkpoint`, `--total-steps`, `--init-from` (transfer, new runs),
`--critic-warmup N` (resume); prints the schema, the network, the device,
and with several maps the ports per map; default run dir
`runs/<group>/<config stem>-<date>-<time>`), `compare_policies`
(deterministic table of any .npz or run dirs, `--episodes`, `--ports`),
`plot_group` (overlay of a group's runs: rolling completion and best lap vs
training steps, `--es-offset`; reuses compare_runs' loader and palette),
`check_savestate` (Phase 5: drives, saves mid-race, rewinds by bytes and by
in-game slot, compares speed and trajectory; exit 0 when the bytes path
passes),
`throughput` (time-based, one process per port, `--counts 6 8`,
`--seconds`, `--policy`: aggregate and per-instance steps/s, tick-interval
and wall-time stats; the older `benchmark` steps all instances in lockstep),
`train_es` also takes `--max-hours` (ESConfig `max_wall_hours`),
`build_walls` (wall map for the rays from a map or replay plus the env's
center line; reports line points off the floor and closest approaches per
200 m; `--plot` draws it as the game's top view, x up and z right),
`walls_from_image` (the same from a top-view screenshot, for maps whose
blocks do not describe the floor; `env/topview.py`: grass vs. track by
colour, a similarity fit of the center line and `--replay` lines into the
light pixels over all 8 axis orientations and the 3 largest light regions,
then every non-grass pixel connected to the lines; synthetic test in
`test_walls.py`), `train_a3c` / `train_td3` (`--config` or `--resume`,
`--run-dir`, `--ports`, `--total-steps`, `--seed`, `--env`, `--device`
(new runs and `--resume`); default run
dir `runs/<group>/<config stem>-<date>-<time>`; Ctrl+C saves TD3's
replay buffer).

## Facts learned the hard way

### TMInterface 2 AngelScript API
- Reference: https://donadigo.com/tminterface/plugins/api/all (single page).
  Linesight's bridge for comparison:
  https://github.com/Linesight-RL/linesight/blob/main/trackmania_rl/tmi_interaction/Python_Link.as
- Per-wheel data exists: `sim.Wheels.FrontLeft.RTState.HasGroundContact /
  IsSliding / DamperAbsorbVal / ContactMaterialId`.
- Savestates (2.2.1, checked 2026-11-01): `SimulationState@ SaveState()`,
  `RewindToState(const SimulationState&in, bool resetCamera = true)` (no
  `fast` parameter, unlike 2.1), `SimulationState(array<uint8>)` and
  `ToArray()`, a `Mode` (ContextMode Simulation = 0 / Run = 1), and
  `SimulationStateFile` (Load, Save, CaptureCurrentState, ToState). The
  reference has signatures only, nothing on whether velocities survive.
- **No raycast and no collision geometry** (checked 2026-10-31): the API has
  no ray/trace or wall-distance query and exposes no block shapes. It does
  give `GetCurrentChallenge().Blocks` (Name, Coord, Dir, WayPointType),
  `Graphics::CaptureScreenshot`, and `SceneVehicleCar.HasAnyLateralContact`.
  Hence the block-based wall model (walls.py).
- There is no sleep function and `Net::Socket` has no `Close()`: waits are
  busy loops on `Available`, and dropping a socket means nulling the handle.
- `map <path>` resolves relative to `Tracks/Challenges` (verified
  2026-10-30: `map "My Challenges/90 degree test track.Challenge.Gbx"` from
  the main menu loads the map; the env then reaches race time 0 in ~1.4 s).
  The console autocompletes track names. Whether `map` reaches campaign maps
  inside the game's packs is unverified. From the menus TMI answers "The map
  was successfully queued" even when the game cannot load it yet.
- **"Stay offline" notice:** at every start-up TMInterface shows a dialog
  ("You are currently running the game with TMInterface... click 'Stay
  offline'"; text hard-coded in TMInterface.dll, no variable turns it off).
  Until it is clicked, a queued `map` never loads and the trainer hangs.
  The `autologin` variable (https://donadigo.com/tminterface/variables: the
  account login, or a 1-based index into the profile list) skips it: verified
  2026-10-30, a fresh instance went straight to the main menu. TMI reads it
  at start-up from `builtin.txt`, so it applies from the next launch.
  Linesight relies on the same variable.
- `tmrl_port`: every instance prints a red "Unknown variable: tmrl_port" at
  start-up, yet launched instances listen on the port from their
  `/configstring` (checked on 5 instances). TMI also saves `tmrl_port` in
  `builtin.txt` (last value set); what a game started by hand, without a
  configstring, ends up with is unverified (8478 default or the saved value).
- Screenshots of game windows for debugging: PrintWindow with flag 2
  (PW_RENDERFULLCONTENT) after SetProcessDPIAware works on TMNF windows, even
  covered ones; the TMI console (` key) shows the bridge's log lines.
- Plugins in `Documents/TMInterface/Plugins` load automatically (recursively).
- The env sends `set unfocused_fps_limit false`, `set skip_map_load_screens
  true`, `set autorewind false`. TMI persists settings in `builtin.txt`.

### Replay (.Replay.Gbx) format, as decoded in `replay.py`
- Header class 0x03093000 (some tools write 0x2407E000, a later numbering:
  `CLASS_ALIASES`; seen on "TAS Training - SpeedSlide.Replay.Gbx", exever
  2.11.26, otherwise a normal TMNF replay); header chunk 0x03093000 =
  version, lookback strings (uid, environment, author), time, nickname, login.
- Body is LZO1X (pure-Python decompressor in `replay.py`; no python-lzo).
  Body chunk 0x03093002 = embedded map Gbx whose XML header has the name and
  medal times.
- The ghost's sample chunk 0x0303F005 (0x0303F006 has an extra u32) is found
  by scanning for its id and validating: zlib-inflates to the declared size and
  starts with 0x0A02B000 (CSceneVehicleCar). Record layout: 6×u32 header
  (class, 1, 0, period=100 ms, 9, data size), sample data, then u32 count,
  first offset, sample size (61 bytes).
- Sample: `<3f` position, u16 angle, i16 axis heading, i16 axis pitch, i16
  speed (m/s = exp(s/1000); −32768 = 0; verified to 0.05% against finite
  differences), then i8 velocity heading/pitch, which are **not** world-frame
  (unused).
- Sample i is taken to be race time i × 100 ms (kinematics of the first
  samples support it). The ghost keeps recording ~3 s past the finish, so the
  trajectory is cut at the finish time.
- Skippable chunks (id, "PIKS", size, payload): 0x03092005 race time,
  0x03092008 respawns, 0x0309200B checkpoints (count, then (time, ?) pairs).
- Inputs: chunk 0x03092019 (not decoded by `replay.py`): u32 duration
  (= race time), u32 0, u32 name count, names as new lookback strings
  (0x40000000, length, text), u32 event count, u32 0, then per event
  i32 time (race time + 100000 ms), u8 name index, u32 data. Example_replay's
  names: `_FakeFinishLine`, `Steer` (analog: low 24 bits sign-extended,
  -65536..65536; positive in left turns), `Brake`, `Accelerate` (data 1/0),
  `_FakeIsRaceRunning`. 815 events, 804 of them Steer; `_FakeFinishLine`
  at 23770 confirms the offset. The event stream is followed by a string
  `TmForeverCompPatch.2.11.26(1.6)`.
- The path between samples is a cubic Hermite spline with speed-scaled
  tangents; its arc length matches integrated speed within 0.02% on the example.
- `Example_replay.gbx` (repo root, untracked): A01-Race, uid
  `BeySZdnfuSh4nHY5xztiXLmlrXe`, 23.77 s, no respawns. Medals: bronze 38.03,
  silver 29.19, gold 25.87, author 24.54 s. Line: 2210 m, 4421 points.

### Map (.Challenge.Gbx) format and block coordinates (checked 2026-10-30)
- Class 0x03043000. A TMNF map holds **no ghost or author run**, only the
  author time (CGameCtnChallengeParameters chunk 0x0305B004). The validation
  run is saved separately: `Tracks/Replays/Autosaves/<login>_<map>.Replay.gbx`.
- Body chunks in order: 0x0304300D (vehicle ident), 0x03043011 (node
  CGameCtnCollectorList 0x0301B000 = block stock, node
  CGameCtnChallengeParameters 0x0305B000, u32 kind), skippables 017/018/019/01C,
  then **0x0304301F = block list**: ident (uid, env, author), map name,
  decoration ident, size (3 u32), need_unlock, version, block count, then per
  block lookback name, u8 dir, u8 x, y, z, u32 flags. As in GBX.NET, unseen
  in our two maps: flags 0xFFFFFFFF = entry not counted; 0x8000 = an author
  string and skin node follow; 0x100000 = a waypoint node follows.
- The lookback string table is shared across the whole body, nested nodes
  included (block names are first defined in the block stock, then referenced
  by index in 0x0304301F); the lookback version (3) is read once, in 0x0304300D.
- Block (x, y, z) covers world x in [32x, 32x+32], z in [32z, 32z+32], base
  height 8y; multi-block pieces use the minimum corner. Driving direction of
  a road block: dir 0 = +z, 1 = -x, 2 = -z, 3 = +x (A01 ghost and toy90 run).
- Car height (`sim` position y) above the block base: ~1.36 m on ground-level
  road (y=1, flag 0x1000; ~1.0 m on the grass beside it), ~2.0 m on A01's
  elevated road, ~8.0 m on StadiumCircuit/Platform blocks.
- The car spawns 11.2 m into the StartLine block, on its center; the finish
  triggers when the car's position is ~9 m into the FinishLine block (both
  on A01 and toy90).
- A01's end, row z=5, driving -x (read 2026-10-30 from the map embedded in
  the replay by a scratch script; no block parser in the repo): ramp
  StadiumCircuitSlopeStraight x=18 (y3), 17 (y5), 16 (y7), gap with
  StadiumCheckpointRingV at (15,10,5) (2nd checkpoint, on a StadiumTubeV8
  pillar), ramp x=14 (y10), SlopeEnd x=13 (y12), StadiumCircuitBase platform
  x=12..2 (y13, 3 blocks wide), PlatformToRoadMain x=1, RoadMainFinishLine
  (0,14,5). The ramp is 26.3° measured; the second ramp is 8 m higher than a
  continuous one. Car height: 8 × y + 8.05 on StadiumCircuitBase.
  The new-string lookback table can be rebuilt by scanning the body for
  0x40000000 + length + printable text (good enough for block names).

## Testing

`python -m pytest`: 204 tests, ~60-115 s, no game needed (`test_asyncrl.py`: the
continuous policy and its files, shared weights across processes, the
replay buffer (n-step windows, horizons saved and loaded, gamma^horizon
bootstrap), exploring (also correlated noise, held random actions, the
restart per episode), the pre-tanh penalty on a saturated actor, the async collector, both tools with resume and
evaluate, reproducible inline runs, simba variants, A3C's one step per
segment, TD3's delayed actor and Polyak targets, the TD3 learner on the GPU
and `--device` (skipped without CUDA), the A01 configs matching
PPO's; slow: both learn the fake track, ~25 s and ~2 min; `test_curriculum.py`:
the three curriculum maps build the same inputs, map uids, the chain of
training configs, the A01-only runs' overrides; `test_env.py` also covers the drift reward, the fall check,
the wall-contact penalty and ending, the input-lock wake, polygon slide zones and the speedslide reward; `test_network.py`:
road-and-car network sizes, shapes, numpy vs torch, files, training,
steering levels round trip, GPU learner (skipped without CUDA);
`test_multimap.py`: allocation, slots, schema check, map refusal, reward
scaling, two-map training, transfer, warm-up, frozen encoders, start
states, sections, zone penalties, check_savestate, unmodeled blocks; the
fake game has a second track, `FakeGame(track="R")`, and `protocol=1` for an
old plugin; `test_observation.py`:
road schema, observation values on the fake track, normalization stats and
their round trip through state.pt and .npz, privileged critic inputs, tools
end to end; `tests/fake_game.py` has `walls_around(line)` for a wall map;
`test_ppo.py`,
`test_ppo_training.py` and `test_phase4.py` import torch; the last covers
seed checks, label smoothing, distillation, epsilon-greedy rollouts of
another network, actor freezing, the KL anchor and schedules, the collapse
guard and rollback with lr/clip halving, the ES wall-clock cap, throughput,
and the seeded run plus both controls, budgets, compare_runs, plot_group and
compare_policies end to end on the fake game); `python -m pytest -m slow` adds an ES
run and a PPO run that must learn to finish the fake track (~25 s and ~13 s).
With the new reward, noise and boost all on, the ES run's center finishes from
generation 12 (the boost never fires there: same_actions stays below 30%).
The fake game applies `C_SET_STEER` when neither binary key is held (its
own rule) and records the values in `steer_commands`. Tests set
`game.airborne = True` between steps to report no wheel contact (the car
keeps driving on the track), `game.sliding = True` for sliding wheels, `game.height` (the line is
at 0) for a fall, `game.wall_contact = True` for wall contact, and `game.ignore_inputs = True` for the input lock (its `map` command restores the
track's uid, as a real load would). Its savestates include
the yaw rate (added 2026-10-30): before, the first observation after a
rewind kept the previous episode's yaw rate.
`tests/fake_game.py` is
a threaded fake plugin with a kinematic car on an L-shaped track (150 m
straight, 90° left turn of radius 40 m, 150 m straight) that follows
geometry.py's conventions. `tests/test_replay.py` builds synthetic replays
byte by byte (with literal-only LZO streams). One test reads
`Example_replay.gbx` and is skipped if the file is absent.


## Added 2026-12-06

- Ghost-time shaping (`tmnf_rl/env/ghost.py`, EnvConfig `ghost_times`, `ghost_reward_per_s`,
  `ghost_gamma`): `GhostTimes` maps line arc length to a reference ghost's race time (.npz: `s`, `t`,
  JSON `meta` with `centerline_sha` = `Centerline.sha()`, checked at load with a warning).
  `from_trajectory` projects positions sampled every step_ms (search near the previous projection),
  keeps the running maximum of progress, and records the first time each 0.5 m was reached; past the
  end it extrapolates at the mean speed of the last 20 m. Potential phi = ghost_reward_per_s x (ghost
  time at the car's progress - race time / 1000); each step adds ghost_gamma x phi' - phi, with phi' = 0
  on a terminated step (not on truncation). info: `ghost_reward`, `ghost_reward_total`, `ghost_lead_s`
  (None without a ghost); `EpisodeResult.ghost_reward` / `.ghost_lead_s`; `ghost_reward_mean` and
  `ghost_lead_s` (mean lead where training episodes ended) in log.csv and map_log.csv, `ghost R (lead
  +X s)` on the console (PPO, seeded, A3C/TD3), and a line in `evaluate`. Tool: `build_ghost_times <replay> --centerline <line.npy>
  [--out]` (default `<line stem>-ghost.npz`).
- Reverse penalty (EnvConfig `reverse_penalty_per_m`, `reverse_penalty_until_m`; both reward fields in
  compat.py): each step subtracts reverse_penalty_per_m x max(0, -(horizontal velocity . line tangent)) x
  step_ms / 1000 while progress < reverse_penalty_until_m (None = everywhere). From the velocity because
  `Centerline.project` clamps to the first segment, so behind the line's start progress stays 0. Not
  in the stall refund. info `reverse_penalty`, `reverse_penalty_total`. Test: `test_reverse_penalty`.
- `launcher.WINDOW_SLOTS` (8 top-left corners, physical pixels) and `arrange_windows(pids, slots)`
  (SetWindowPos without size/z-order change, waits for the windows, re-places after 3 s);
  `launch_instances(..., slots=WINDOW_SLOTS)`; tool flags `--arrange`, `--no-arrange`.
- Race-end screens: EnvConfig `race_end_attempts` (5; runtime field). `TMNFEnv._configure` pings first;
  on `GameState.LOCAL_RACE_END_DIALOG` (1024) `_leave_race_end` closes the client, calls
  `launcher.leave_race_end(port)` (foreground via an Alt press, real clicks at RACE_END_OK (0.5, 0.52)
  and RACE_END_IMPROVE (0.5, 0.917) of the client area, then restores cursor and foreground), waits
  `RACE_END_WAIT_S` (2 s), reconnects, and repeats until the state changes; then raises TMIError.
  `TMNFEnv.close()` rewinds to the start state first when paused on a step.
- Plugin: `DropClient` calls `sim.GiveUp()` when in a race; `Render` accepts a new connection even with a
  client set and drops the old one (a client lost outside a race no longer blocks the port).
- Tests: `tests/test_ghost_race_end.py`; the fake game's `race_end` flag reports state 1024.
