# CLAUDE.md

RL agent for Trackmania Nations Forever (TMNF), driven from low-dimensional car
state through TMInterface. Roadmap: [tmnf-rl-plan.md](tmnf-rl-plan.md). User
setup and commands: [README.md](README.md). User tutorials (keep in sync with
the tools' flags and output): [how-to-run-phase-1.md](how-to-run-phase-1.md),
[how-to-run-phase-2.md](how-to-run-phase-2.md),
[train_control.md](train_control.md) (curriculum).

Detail moved out of this file on 2026-12-06 (word for word, nothing dropped):
- [notes/history.md](notes/history.md): every phase and live run up to then,
  with numbers. Add new run results there.
- [notes/reference.md](notes/reference.md): full architecture, every reward
  and observation term, the TMInterface API facts, replay/map formats, the
  test suite. Read the relevant part before changing a module.

## Status (2026-12-06)

- Phases 0-4 and Phase 5 stages 1-3 are built: bridge plugin + env, ES, PPO,
  ES-seeded PPO, road observation + simba network, multi-map/transfer, A3C and
  TD3. Everything up to the ghost run is committed (2026-12-06, at the user's
  request, without a Claude co-author line). **Do not commit unless asked.** The user runs other Claude sessions on this repo at
  the same time: re-read files before editing.
- Best A01 laps so far: Phase 4 (legacy MLP, x20) 24.42 s best training lap;
  the fresh road/simba runs (`runs/a01_fresh`: PPO, A3C, TD3, several reward
  shapings) all plateaued at ~24.6 s training / ~24.9-25.1 s greedy. Author
  24.54 s, WR 23.77 s. No run speedslides usefully; paid slip came with equal
  or slower laps.
- **x20 was not deterministic** (found 2026-12-06). With 8 instances running,
  one replay gave 8 different laps (25.08-25.59 s, different again each
  round); at x2-x12 all 8 matched exactly (25.13 s); x14 diverged on 1 of 8,
  x16+ on nearly all. One instance alone is exact at any speed. So every
  earlier run trained in a slightly noisy game, its "best lap" records are
  partly lucky draws (treat lap comparisons under ~0.5 s as unreliable), and
  saved best/policy episodes do not replay (this was the cause; the
  first-step steer offset is reproduced correctly by `evaluate`).
  **Game speed is now 10** in `a01_road.yaml`, `level3.yaml`,
  `speedslide.yaml` (resumed runs keep their saved env_config.yaml). At x10 8
  instances run 1,567-1,587 steps/s (game-bound), vs ~1,400 in the x20
  training runs (policy-bound).
- **"New personal record" lock** (2026-12-06, reproduced and fixed live): a
  car left mid-race (client gone) coasts over the line, the game finishes
  for real, and a lap faster than the session's best opens a dialog (game
  state 1024, LOCAL_RACE_END_DIALOG), then the end menu; the bridge cannot
  restart from there and the next connection hung. Posted clicks/keys and a
  real Enter are ignored; real clicks on Ok then Improve work. Fixes:
  plugin `DropClient` now calls `sim.GiveUp()` (car waits at the start;
  verified live), `TMNFEnv.close()` rewinds to the start state first, the
  plugin lets a new connection replace a dead client (unverified live), and
  `_configure` detects state 1024 and runs `launcher.leave_race_end` (real
  clicks, ~1 s of mouse movement; `race_end_attempts`, default 5; verified
  live: out in 2 tries, 10.5 s). Plugin installed 2026-12-06 19:15.
- **Ghost run** (`configs/ppo_a01_fresh_ghost.yaml` -> `runs/a01_fresh/ghost`,
  stopped at 4.6 M steps): progress + time + finish + ghost shaping (10/s) +
  `reverse_penalty_per_m` 2 in the first 32 m (it reversed out of the start
  without it). Same plateau: best 24.58 s, greedy 24.62-24.91 s. Lap analysis
  vs the WR (notes/history.md): ~0.7 of the 0.87 s is lost landing after the
  first crest (AI flies 360-517 m, -21 km/h at 550 m, carried all lap), not
  in the slide zones. `best.npz` is chosen by return and the ghost term's
  terminal payback made it a stall; x10 drifted under training load
  (replays diverge from recorded evaluations after ~5.5 s).
- **Next (user's request, 2026-12-06): a teacher from the WR replay**: decode
  its inputs, replay them through our action set, build a demonstration
  dataset (with perturbations), pre-train the actor, then PPO with a
  decaying KL to it. Also: choose best by lap time; drop the ghost payback.
- Open ideas discussed with the user: lap-time-fitness ES/GA fine-tuning from
  the best PPO policy (viable now that x10 is exact); demonstrations from the
  WR's decoded inputs; decaying discovery bonuses. NEAT judged not worth it.

## Machine setup (verified)

- Alienware m16 R2: Core Ultra 9 185H (6 P-cores with HT + 8 E + 2 LP-E),
  32 GB, RTX 4070 Laptop 8 GB + Intel Arc iGPU, Windows 11 (pt-BR locale:
  system errors are in Portuguese). PowerShell 5.1 is the main shell; Git
  Bash also available.
- Each TMNF instance keeps one core at 100% (the plugin busy-waits while
  Python thinks); ~6 fit on the P-cores. Instances must run **windowed and
  never minimized** (a minimized TMNF stops its game loop); covered or
  unfocused is fine.
- Python 3.11.9 (Microsoft Store). Packages are in the **user**
  site-packages: `python -I` hides them, use `-P` for isolation. numpy 2.1,
  gymnasium 1.2, torch 2.9.0+cu130 (CUDA works on the 4070), scipy, psutil,
  pytest, pyyaml, pywin32, matplotlib, pandas. No `cma`, no `python-lzo`.
  torch was once broken by an empty vendored file: check packages with a real
  import, and compare files against the wheel's RECORD first. The package is
  not pip-installed: run from the repo root with `python -m ...`. Python's
  default encoding is cp1252: scripted file edits need explicit UTF-8.
- TMNF (Steam) in `C:\Program Files (x86)\Steam\steamapps\common\TrackMania
  Nations Forever`. TMInterface 2.2.x via TMLoader
  (`%LOCALAPPDATA%\TMLoader\TMLoader.exe`), profile "RF Profile". Instances
  launched 2026-12-06 report TMI 2.2.2 (one older instance 2.2.1).
- TMI user folder `Documents\TMInterface` (`Plugins\`, `builtin.txt`;
  `auto_reload_plugins` is on). **After editing `plugin/TMRLBridge.as`, run
  `python -m tmnf_rl.tools.install_plugin`, while no training runs.**
- TMNF profile `Galazzi` (the only one); `builtin.txt` has `autologin "1"`,
  which skips TMI's "Stay offline" notice (the configs set it too).

## Architecture (short map; details in notes/reference.md)

- `plugin/TMRLBridge.as`: AngelScript bridge on 127.0.0.1:`tmrl_port`
  (8478+, set per instance by `/configstring`). **Lockstep**: every
  `stepPeriod` ms of race time it sends `S_STEP` + a state block and
  busy-waits for `C_CONTINUE`, so decisions land on exact ticks. On finish
  it calls `PreventSimulationFinish()` so the env can rewind. `DropClient()`
  releases inputs (and the analog steer), restarts a race in progress, and
  resets speed to 1x.
- Must stay in sync: message tags and protocol version (2) in the plugin ↔
  `tmnf_rl/env/protocol.py`; the state block (`<20i30f`, 200 bytes)
  `WriteState()` ↔ `tmnf_rl/env/state.py`; `tests/fake_game.py` implements
  the same protocol.
- `tmnf_rl/env/`: `TMNFEnv` (Gymnasium). Savestate at race time 0, every
  `reset()` rewinds to it. **Disconnect only while paused** (`TMIClient.close`
  reads an in-flight step first; otherwise Windows resets the socket and the
  game hangs 60 s). Actions: 9 binary or analog levels × 3 throttles
  (`analog_steer_step`/`steer_levels`). Observations: `legacy` or `road`
  (`schema.py`). Rewards: progress, time, finish bonus, plus optional terms
  (center distance, stall refund, final jump, landing/air-time bonus, slide,
  speedslide, drift, fall, wall contact, ghost-time shaping), each off by
  default in `EnvConfig` so old run dirs resume unchanged. Every new
  `EnvConfig` field must be listed in `compat.py` unless it changes the
  observation. Other modules: `centerline.py`, `walls.py` (block-based wall
  raster for rays), `road.py`, `blocks.py`, `replay.py` (pure-Python LZO),
  `ghost.py`, `launcher.py` (launch, `wake_inputs` posted click for the
  input lock after a `map` command, `leave_race_end` real clicks).
- `tmnf_rl/es/` (OpenAI-ES, sep-CMA-ES, numpy MLP policies, parallel pool),
  `tmnf_rl/ppo/` (torch stays out of worker processes: import `agent`/
  `trainer` explicitly), `tmnf_rl/ppo/seeded.py` (the trainer behind
  `train_seeded`: Phase 4 seeding, multi-map, transfer), `tmnf_rl/asyncrl/`
  (A3C, TD3), `tmnf_rl/nets/` (simba, normalization, policy files),
  `tmnf_rl/eval/`.
- Tools: `python -m tmnf_rl.tools.<name>`; list and flags in
  notes/reference.md ("Tools"). New 2026-12-06: `build_ghost_times`.

## Facts learned the hard way (essentials; more in notes/reference.md)

- TMI 2 API: no raycast or collision geometry; no sleep and no socket close
  (busy loops, null the handle). Savestates via `SaveState()`/
  `RewindToState()`; a car rewound mid-race may not keep its speed (user,
  2026-10-31), so no savestate curriculum.
- `map <path>` resolves under `Tracks/Challenges`; after a `map` command the
  race ignores inputs until the window is clicked (the env handles it).
  A01 is not loaded by command: put each instance on it by hand.
- Determinism: exact per instance at any speed; with 8 instances only up to
  ~x12 (see Status). `first_steer_noise` (±5 units on step 1) changes a lap by
  metres, and the same offset replays exactly.
- Outside a race the plugin cannot tell that a client vanished; the env must
  never leave a car unattended mid-race (see Status, record lock).
- Replay: header class 0x03093000 (alias 0x2407E000); ghost samples every
  100 ms (position, rotation, speed = exp(s/1000)); inputs chunk 0x03092019
  (decoded by scratch scripts only). Map blocks: chunk 0x0304301F; block
  (x, y, z) spans world [32x, 32x+32] × [32z, 32z+32], base height 8y.
- Screenshots of game windows: PrintWindow (flag 2 or 3, after
  SetProcessDPIAware) works on covered windows, but blocks while the game is
  paused in lockstep.

## Testing

`python -m pytest`: 216 tests, ~2 min, no game needed (`tests/fake_game.py`
is a threaded fake plugin with a kinematic car; test flags such as
`airborne`, `sliding`, `wall_contact`, `ignore_inputs`, `race_end`).
`python -m pytest -m slow` adds runs that must learn the fake track.

## Conventions

- Match the surrounding code: type hints, `from __future__ import
  annotations`, frozen dataclasses (`EnvConfig`, `CarState`), `logging` in
  library code, `print` only in tools.
- Configs are YAML whose keys are exactly the dataclass fields; unknown keys
  raise. Relative paths resolve against the repo root.
- Windows only; throughput is bounded by the game and CPU; watch replays for
  reward hacking. Back up a run's weights and logs before launching or
  resuming anything.
