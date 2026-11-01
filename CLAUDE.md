# CLAUDE.md

RL agent for Trackmania Nations Forever (TMNF), driven from low-dimensional car
state. The roadmap is in [tmnf-rl-plan.md](tmnf-rl-plan.md) (ES, then PPO, then
both combined, from toy maps up to A01). User-facing setup and commands are in
[README.md](README.md).

## Status (2026-10-30)

- **Phase 0 (infrastructure) is written and tested offline only.** Nothing has
  run against the real game yet. The first live step is
  `python -m tmnf_rl.tools.probe` with the game in a race on a map that starts
  with a straight (A01 works).
- **Phase 1 (ES) is written and tested offline only** (`tmnf_rl/es/`,
  `tmnf_rl/eval/`, tools `train_es` and `evaluate`). On the fake track,
  OpenAI-ES (pop 32) gets a finishing center policy by generation ~15 and
  sep-CMA-ES by ~8; the learned policy also finished 6/6 perturbed starts.
  Not yet run on the real game.
  [how-to-run-phase-1.md](how-to-run-phase-1.md) is the user's step-by-step
  tutorial (Phase 0 live checks, then training, evaluation, CMA-ES
  comparison); keep it in sync with the tools' flags and output.
- **Phase 1 succeeded live** (user, 2026-10-30): `runs/es_toy90-20261030-185734`
  (OpenAI-ES with the reward fixes and sigma boost, 500 generations): 3.40 M
  env steps in 1h10m (~800 steps/s); first finishing candidate in generation
  0; center first finished in generation 52 (226,588 steps, 4m46s, 6.82 s);
  best lap 6.72 s, center best 6.73 s, last 6.75 s. This is the baseline for
  Phase 2.
- **Phase 2 (PPO) is written and tested offline only** (2026-10-30;
  `tmnf_rl/ppo/`, tools `train_ppo` and `compare_runs`, `configs/ppo_toy90.yaml`).
  On the fake track (2 instances, defaults) training episodes first finished
  after ~14k steps and the greedy policy after ~16k (ES center: ~75k there).
  Not yet run on the real game. [how-to-run-phase-2.md](how-to-run-phase-2.md)
  is the user's tutorial (training, evaluation, comparison with the ES run;
  section 6 covers A01); keep it in sync with the tools' flags and output.
- `configs/ppo_a01.yaml` (2026-10-30, at the user's request to train PPO on
  A01): ppo_toy90's settings with env `configs/a01.yaml`, 10 M steps, entropy
  annealed over 3 M. `a01.yaml` now sets `autologin: "1"` but still has
  `map: null` (each instance must be put on A01 by hand). The user's
  `A01_center_line.gbx` ("A01 world record ghost") is byte-identical to
  `Example_replay.gbx`; rebuilding gives `maps/A01-Race.npy` exactly.
- **First live PPO run on A01** (`runs/ppo_a01-20261030-231417`, killed by
  the user at ~iteration 116, ~240k steps): greedy reached 86% (1906 m) by
  iteration 35 (72k steps), then stuck. Every greedy episode, and ~72% of the
  training ones, ended `off_track` at 1860-1906 m; the other ~28% at ~450-500 m
  (the descent; cause unlogged, likely crashes). Cause of the first: the WR
  ghost flies the last 453 m (from the ring to ~30 m before the finish, peak
  151 m, free fall at ~-25 m/s^2), so the line was up to 39 m above the
  platform; a car in the air or on the platform passed 25 m. Its first flight
  (360-457 m, off the crest of the descent) stays within ~24 m of the road.
  "Random" restarts the user saw: the greedy evaluation every 5 iterations
  abandons all training episodes at once (~18% of wall time).
- **Fixes (2026-10-30, at the user's design; offline tests only, not yet
  run live):** `maps/A01-Race-ground.npy` (line lowered onto the road after
  the ring, 2200.0 m, see maps/README.md), `off_track_while_airborne: false`,
  final-jump reward and `landing_bonus: 50` (see Reward below),
  `eval_every: 25` in ppo_a01.yaml, end reasons in the PPO log.
- 2026-10-31, also offline only: slide zones, wall rays
  (`maps/A01-Race-walls.npz`) and a larger network in ppo_a01.yaml (hidden
  [256, 256], `torch_threads: 4`; 49 observations). The user runs other
  Claude sessions on this repo at the same time: re-read files before
  editing.
- 2026-10-31, offline only: car dynamics in the observation
  (`include_car_dynamics`, on in toy90.yaml and a01.yaml; toy90 45 → 53,
  A01 49 → 57). The user asked for every value of a screenshot of another
  project's observation panel (velocity, rotation, angular velocity xyz,
  gear, turning rate, wheel contact/sliding) not yet observed; all were
  already in the state block, so no protocol change. Absolute yaw was left
  out (heading vs. track already covers it, and a world heading invites map
  memorization). Old run dirs keep 45/49 via their saved env_config.yaml.
- **Second live PPO run on A01** (`runs/ppo_a01-20261031-101008`, 49
  inputs, still running at 3.45 M steps when checked 2026-10-31 11:05):
  first training finish at 58k steps; from ~1.8 M steps every episode
  finishes, lap 24.5-24.6 s (author 24.54, WR 23.77), return ~283, entropy
  ~0.4 of ln 9 = 2.2; 6 landing bonuses in total. The user saw it never
  drift. In response (2026-10-31, offline tests only): `landing_window_ms`
  200 → 100 (user's request) and the slip-angle slide mode
  (`slide_full_slip_deg: 3.0`, see Slide zones).
- **Third live PPO run on A01** (`runs/ppo_a01-20261031-113056`, 57 inputs,
  slip mode, started 11:30): the user saw the car "going backwards non
  stop". From iteration 11 (~34k steps) every training and greedy episode
  returned exactly 0.0000, `no_progress` at progress 0; the earlier A01
  runs were already driving by iteration 6-8. Cause: the line has nothing
  behind the start (projection clamps at s = 0), so reversing out of the
  start lost no progress, and `refund_stall_penalties` refunded the whole
  episode, so never moving scored exactly 0 while creeping forward scored
  slightly below (time penalty, break-even at 2 m/s). Not caused by the slip
  mode (no zone reached) or the new inputs as such (they only changed the
  initial weights; the trap existed before). Fix (2026-10-31): no refund
  unless the episode made progress at least once, so never moving scores
  -0.41 and random creeping (~-0.03) beats it. Needs a fresh run.
- **Fourth live PPO run on A01** (`runs/ppo_a01-20261031-114029`, 6
  instances, ~900 steps/s, the fix above): at 1.32 M steps (13%), all
  training episodes finish, but laps have been flat at 24.6-24.9 s since
  ~300 k steps (best greedy 24.59 s at 537 k), zone slip 0.22-0.23 deg
  (WR 2.4-3.2), slide reward ~0.8 per episode (a WR-like slide pays ~11:
  0.1 x 111 km/h), entropy 0.58 and falling. No speedslide. Likely cause:
  the WR drives with **analog steering** (decoded from its inputs,
  2026-10-31, scratch script): in zone 1, full lock for ~1 s, then a steady
  0.81-0.89; in zone 2, full lock for 0.15 s, then 0.68-0.75 for 2.5 s;
  never 0 in either zone. Our actions are only 0 or full lock per 50 ms.
  It holds Accelerate the whole lap except 7.78-7.88 s, and brakes three
  times (12.34 s for 10 ms, 15.21 s for 10 ms, 19.61 s for 80 ms); our
  shortest press is 50 ms. Sign: across the lap, positive replay steer goes
  with turning left in geometry.py's frame (84.6% of |steer| > 0.3 samples),
  while the env assumes TMI steer +65536 = right (first_steer_noise). So
  either the replay stores steer negated or one convention is wrong. Check
  it live before using analog steering actions (probe check 5, below).
- **Analog steering** (user's request, 2026-10-31, "from 0 to 100 in
  increments of 10%"; offline tests only): `analog_steer_step: 0.1`, on in
  a01.yaml: 21 levels from -1 to +1 × 3 throttles = `Discrete(63)`,
  A01 57 → 52 inputs (the previous action becomes steering + throttle
  one-hot), actor 52→256→256→63 (95,551 parameters). Needs a fresh run.
  On the fake track PPO (2 instances, defaults) finished stably after 41k
  steps vs 20k with keys, best lap 8.41 vs 8.69 s. Before the first live run:
  `install_plugin` (DropClient now zeroes the analog steer) **while no
  training runs** (auto-reload), then `probe`, whose new step 5 steers
  +32768 with keys released and checks the car turns right (and prints the
  game's InputSteer for the Left key and for +32768). Training does not
  depend on the sign (symmetric levels); the baseline, exported scripts and
  noise direction do.
- The toy map exists: `My Challenges/90 degree test track.Challenge.Gbx`
  (`configs/toy90.yaml` points at it), uid `9XFJxMqIoqfG8uevts0xceXHJS6`,
  author Galazzi. Medals: author 5.95 s, gold 7.00, silver 8.00, bronze 9.00.
  Blocks: StartLine (11,1,15) dir 0, road (11,1,16..17), GTCurve2 dir 1 at
  (10,1,18), road (9..8,1,19) dir 1, FinishLine (7,1,19). No checkpoints.
  `maps/toy90.npy` is now the **author run's racing line** (217.4 m): the user
  chose it over the road center, running centerline_from_replay on
  `Tracks/Replays/Autosaves/Galazzi_Unnamed.Replay.gbx` (5.95 s, recorded
  before the map was named, so its uid is `9n9x...`; the blocks are identical).
  Its sidecar's map_name/map_uid were then patched by hand to the real map:
  a wrong uid makes `_configure` reload the map on every (re)connect. That run
  cuts up to 11.3 m inside the road center. The road-center alternative
  (233.3 m: straight at x=368 (+z), GTCurve2 as a 48 m quarter circle about
  (320, 576), straight at z=624 (-x), y=9.36) was built by a one-off script,
  not a tool.
- The first three live ES runs (2026-10-30, `runs/es_toy90-20261030-17*`)
  hung before generation 0, for two reasons. Extra instances sat on
  TMInterface's "Stay offline" notice, so the queued map never loaded (fixed
  with `autologin`, see below). And three of four instances ran **full
  screen**, which minimizes on alt-tab; a minimized TMNF stops its game loop
  (0% CPU), so the plugin goes silent. Instances must run windowed (TmForeverLauncher: untick Fullscreen,
  small Windowed Resolution) and never be minimized; covered/unfocused is fine.
  Also seen: the plugin notices a vanished Python client only inside a race
  tick (60 s `plugin_timeout_ms`), so a game in the menus keeps a dead client
  and leaves new connections hanging (SynSent).
- The fourth run (`runs/es_toy90-20261030-180832`, ports 8478-8481, games
  launched 17:44) ran, but on instances 3 and 4 (8480/8481) the car ignored
  every input: race clock running, "Go!" shown, speed 0, HUD odometer 0 m,
  every episode ended on no_progress at 2.05 s (return -0.4008). Half the
  episodes and most center evaluations were wasted until generation 351, when
  the user **clicked each game window** and both cars drove at once, rewinding
  to the same start savestates. So the lock lives in the game instance, not in
  the savestate. Trigger not identified: on a spare instance, 34 start-state
  captures (give-up restarts and fresh map loads) and finish-then-rewind runs
  all drove normally. `check_instances_agree` only logs an error, so the run
  carried on. Also found: after an unattended normal finish (no client, so no
  PreventSimulationFinish) the game stays on the podium, a new client's `map`
  is queued but ignored, and `wait_for_race_start` times out.
  `maps/A01-Race.npy` + `configs/a01.yaml` exist, built from `Example_replay.gbx`
  (a racing line, not the road center).
- The fifth run (`runs/es_toy90-20261030-183207`, 14 generations) collapsed
  onto "full throttle straight": from generation 5 at least half the
  candidates drove the identical 84 steps (return 10.0584, off_track at 109 m
  of 217 m), although generations 1-4 had 1-3 finishers (best 6.55 s, return
  42.1). Two causes, both addressed 2026-10-30 (offline tests only; not yet
  run live):
  - Reward: going straight on past the turn earned ~24 m of progress while
    leaving the line, and off_track ended at once while a crash-and-stop paid
    2 s of stall penalties (-0.4). Added `center_distance_penalty` (0.05 per
    step at max_center_distance_m, linear) and `refund_stall_penalties` (a
    no_progress ending gives back the per-step penalties since the last
    progress), both on in toy90.yaml and a01.yaml. A car that never moves
    scored 0.00, not -0.41, until 2026-10-31 (see the third A01 PPO run).
  - Exploration: OpenAI-ES mutates every weight of every candidate
    (Gaussian, sigma 0.02), but Adam (lr 0.01 = half a sigma per weight per
    generation) grew the logit margins until no sigma = 0.02 perturbation
    changed any decision on the straight (measured offline on the saved
    generation-13 center: 0% at 0.02, 33% of candidates at 0.05, 81% at 0.1).
    Added a stall-triggered boost (ESConfig `sigma_max`, `stall_fraction`,
    `sigma_growth`; on in es_toy90.yaml: 0.2, 0.5, 1.5).
  - Also added at the user's request: `first_steer_noise` (0.00009 =
    +-0.009% of full lock = +-5 steering units on the first step), see the
    environment section.
- Phase 1 time budget, re-estimated for this map (unmeasured until
  `benchmark` runs): the plan assumed 30 s episodes (5 h for 500 generations);
  episodes here last ~2-4 s early (crash, no progress) and ~6-9 s once it
  finishes, so at 10x with 4 instances, ~8-10 s per generation and ~1-1.5 h
  for 500. Scale by the speed-up the benchmark shows actually holds.
- **Phase 4 (ES-seeded PPO, plan Option B; PBT out of scope) is written and
  tested offline only** (2026-10-31, at the user's request once Phase 3
  worked: `runs/ppo_a01-20261031-123105`, analog steering, 6 instances,
  10 M steps, best lap 24.47 s). No ES run on A01 existed (only toy90: 45
  inputs, 9 actions), so the pipeline starts with `configs/es_a01.yaml`
  (52 -> 64 -> 64 -> 63, 11,647 parameters, capped at 1000 generations / 4 h)
  into `runs/phase4/es_a01`. Commands are in tmnf-rl-plan.md, Phase 4;
  [train_control.md](train_control.md) is the user's step-by-step runbook
  (tests to comparison, fixed run dirs, `$ports`): keep it in sync with the
  tools' flags and output.
  First version (same day) copied the ES weights into a 64x64 actor with
  the logits divided by a temperature; on the fake track that seed was
  near-uniform at T = 1 (finished 0/17 sampled episodes) and only finished
  at T <= 0.02 (ES logits are small). After the user's review it was
  replaced by **distillation** (no temperature, actor at T = 1, 256x256 by
  default), two controls (same settings + same total_steps; Phase 3
  settings + budget (b) incl. the ES steps via `runs/<group>/group.json`),
  ES caps, rollback that halves lr and clip, the `throughput` and
  `plot_group` tools, and budget (a)/(b) reporting in `compare_runs`. The
  user also ruled out a savestate curriculum for ES (see Facts). Fake-track
  smoke run of the distillation pipeline (scratch script, 2 instances, 60k
  steps each): 10k labelled states with epsilon 0.05 (the seed still
  finished 49/64 of those episodes), held-out agreement 98.7%, entropy 0.17
  nats vs target 0.11; seed and distilled actor both 16/16 greedy at 8.37 s;
  the sampled distilled policy finished 8/8 warm-up episodes; warm-up ended
  early at EV 0.96 (lr 1e-3; at 3e-4 a new critic needed ~3x the steps).
- **Phase 4 live results** (runs/phase4, 8 instances, 30 M PPO steps each,
  2026-10-31 to 11-01; PPO at `configs/a01_x20.yaml`, ~2,100-2,300
  steps/s; ES at x30, which is not deterministic): ES stopped at generation
  84 (2.02 M steps, 9 min, 10 center finishes in a row) with a slow seed
  (44-46 s laps; the replay at x30 gave 45.08 s vs 46.27 s recorded).
  Distillation 97.7% held-out agreement; seed 14/16, distilled 15/16. All
  three runs reached the same plateau: best lap 24.42 (both scratch) /
  24.43 s (seeded), greedy 24.46-24.48 s, ~99.8% training completion, zone
  slip 0.23 deg (no speedslide), landing bonus 0-5 times per run, little
  gain after ~5 M steps (24.50 → 24.43 s). The seed slowed the fast line:
  first training lap < 25 s at 1.69 M PPO steps vs 0.77 M (scratch) and
  0.45 M (Phase 3 settings), and greedy laps stayed at 37-44 s until ~0.8 M.
  No rollbacks or collapse warnings.
- Phase 0 (1734006), Phase 1 (352384c) and the Phase 3 results (7f902d0) are
  committed; Phase 4 is not. Do not commit unless asked.
- Offered, not done: extract the map embedded in a replay (body chunk
  0x03093002 holds a full .Challenge.Gbx) into the Tracks folder so TMI's
  `map` command can load it.

## Machine setup (verified)

- Hardware (checked 2026-10-30): Alienware m16 R2 laptop. Intel Core Ultra 9
  185H: 16 cores / 22 threads = 6 P-cores (with HT) + 8 E-cores + 2 low-power
  E-cores, 2.3 GHz base (what WMI reports as "max"), up to 5.1 GHz turbo.
  32 GB DDR5-5600 (2 x 16 GB). GPUs: NVIDIA RTX 4070 Laptop (8 GB) and Intel
  Arc iGPU, hybrid graphics; the internal 2560x1600 240 Hz panel runs on the
  Arc. Two NVMe SSDs (SK hynix 1 TB with C:, WD SN750 SE 500 GB); C: had
  148 GB free. Windows power plan "Equilibrado" (Balanced); on AC power.
- What that means for training: each TMNF instance is essentially one
  thread, and the plugin busy-waits while Python thinks, so every instance
  keeps one core at 100%. About 6 instances fit on the P-cores; more spill
  onto E-cores and run slower (the ES pool hands jobs to whichever worker is
  free, so a slow instance just takes fewer). On hybrid CPUs Windows may push
  unfocused windows onto E-cores (power throttling); if the benchmark shows
  unfocused instances lagging, try `powercfg /powerthrottling disable /path
  "<...>\TmForever.exe"` or the Best performance power mode. A laptop under
  hours of all-core load throttles thermally: plug in, use the vendor's
  performance mode. The GPU does not matter for ES (numpy on CPU).
- Windows 11, locale pt-BR (system error messages are in Portuguese).
  PowerShell 5.1 is the main shell; Git Bash also available.
- Python 3.11.9, Microsoft Store build. Packages live in the **user**
  site-packages, so `python -I` hides numpy and friends; use `python -P` when
  isolation is wanted. Installed: numpy 2.1, gymnasium 1.2, torch 2.9.0+cu130,
  scipy, psutil, pytest, pyyaml, pywin32, matplotlib, pandas. No `cma`, no
  `python-lzo`.
- torch works with CUDA on the RTX 4070 (verified 2026-10-30 by a real
  import and a matmul on cuda:0). It was broken before that: one of its
  11,591 files, `torch/_vendor/packaging/version.py`, was empty. It was
  restored from PyTorch v2.9.0's source converted to CRLF, which matches the
  sha256 in the wheel's RECORD exactly. If torch breaks again, compare the
  files against RECORD sizes first. `importlib.util.find_spec` reported torch
  as present while it was broken: check packages with a real import.
  The package is **not** pip-installed; run everything from the repo root
  with `python -m ...`.
- TMNF (Steam): `C:\Program Files (x86)\Steam\steamapps\common\TrackMania Nations Forever`.
- TMInterface **2.2.1** (2.1.0 also downloaded) via TMLoader
  (`%LOCALAPPDATA%\TMLoader\TMLoader.exe`), profile **"RF Profile"** (the only
  profile; enables the TMInterface mod).
- TMInterface user folder: `Documents\TMInterface` (`Plugins\`, `builtin.txt`
  with the user's settings; `auto_reload_plugins` is true, so plugins reload
  when the file changes).
- The bridge plugin is installed at `Documents\TMInterface\Plugins\TMRLBridge.as`.
  **After editing `plugin/TMRLBridge.as`, rerun `python -m tmnf_rl.tools.install_plugin`.**
- TMNF player profile file: `Documents\TrackMania\Profiles\Galazzi.Profile.Gbx`
  (the only profile; login `Galazzi`). `builtin.txt` has `autologin "1"`
  (set 2026-10-30; it was `""` before), and `configs/toy90.yaml` sets
  `autologin: "1"`, so every connection sets it again.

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
  never built, and was ruled out for ES in Phase 4).

### Files that must stay in sync

| What | Where |
|---|---|
| Message tags, protocol version | `plugin/TMRLBridge.as` (`TmrlMsg`) ↔ `tmnf_rl/env/protocol.py` |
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
  `include_progress`). Clipped to ±5.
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
  × min(1, distance / `max_center_distance_m`) per step, and with
  `refund_stall_penalties` a no_progress ending adds back the per-step
  penalties since the last best-progress update, if there was one (a car
  that never progressed keeps them: -0.41). Both default off in
  `EnvConfig` (old run dirs resume unchanged), on in the configs. Under
  centered ranks only the order of returns matters, so constant shifts
  (e.g. a crash penalty) change nothing; a per-step wall-contact penalty was
  rejected because it would also punish turning into the wall and stopping.
  Sliding is not penalized (plan decision).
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
- Ends: finished, off track (3D distance to line > `max_center_distance_m`;
  with `off_track_while_airborne: false` only once a wheel is down), no
  progress ≥1 m for `no_progress_ms`, not in race; time limit → truncated.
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
  CornerIn (1x1) beyond 32 m, then the strip. Derived 2026-10-31 from A01:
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
  `ends_no_progress`, `ends_left_race`, `ends_time_limit`; finishes are
  `finished`), `end_progress_mean`, `landing_bonuses` (training + greedy),
  `slide_reward_mean` and `zone_slip_deg` (training episodes);
  the console line shows the non-finish reasons in brackets and
  `slide R (slip S deg)` once an episode reached a slide zone.
- `config.py`: `PPOConfig` (same YAML conventions as ESConfig);
  `entropy_coef(train_steps)` anneals linearly from `ent_coef` to
  `ent_coef_final` over `ent_anneal_steps` (0 = constant).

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
`--seed-checkpoint`, `--total-steps`; default run dir
`runs/<group>/<config stem>-<date>-<time>`), `compare_policies`
(deterministic table of any .npz or run dirs, `--episodes`, `--ports`),
`plot_group` (overlay of a group's runs: rolling completion and best lap vs
training steps, `--es-offset`; reuses compare_runs' loader and palette),
`throughput` (time-based, one process per port, `--counts 6 8`,
`--seconds`, `--policy`: aggregate and per-instance steps/s, tick-interval
and wall-time stats; the older `benchmark` steps all instances in lockstep),
`train_es` also takes `--max-hours` (ESConfig `max_wall_hours`),
`build_walls` (wall map for the rays from a map or replay plus the env's
center line; reports line points off the floor and closest approaches per
200 m; `--plot` draws it as the game's top view, x up and z right).

## Facts learned the hard way

### TMInterface 2 AngelScript API
- Reference: https://donadigo.com/tminterface/plugins/api/all (single page).
  Linesight's bridge for comparison:
  https://github.com/Linesight-RL/linesight/blob/main/trackmania_rl/tmi_interaction/Python_Link.as
- Per-wheel data exists: `sim.Wheels.FrontLeft.RTState.HasGroundContact /
  IsSliding / DamperAbsorbVal / ContactMaterialId`.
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
- Header class 0x03093000; header chunk 0x03093000 = version, lookback
  strings (uid, environment, author), time, nickname, login.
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

`python -m pytest`: 117 tests, ~25-30 s, no game needed (`test_ppo.py`,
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
keeps driving on the track), and `game.sliding = True` for sliding wheels. Its savestates include
the yaw rate (added 2026-10-30): before, the first observation after a
rewind kept the previous episode's yaw rate.
`tests/fake_game.py` is
a threaded fake plugin with a kinematic car on an L-shaped track (150 m
straight, 90° left turn of radius 40 m, 150 m straight) that follows
geometry.py's conventions. `tests/test_replay.py` builds synthetic replays
byte by byte (with literal-only LZO streams). One test reads
`Example_replay.gbx` and is skipped if the file is absent.

## Conventions

- Match the surrounding code: type hints, `from __future__ import
  annotations`, frozen dataclasses (`EnvConfig`, `CarState`), `logging` in
  library code, `print` only in tools.
- Configs are YAML whose keys are exactly `EnvConfig` (or `ESConfig`) fields;
  unknown keys raise. Relative paths are resolved against the working
  directory (repo root).
- Plan constraints: Windows only (no Wine/HPC); throughput is bounded by the
  game and CPU, not the GPU; watch replays for reward hacking.
