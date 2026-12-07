# Project history (moved from CLAUDE.md on 2026-12-06)

The detailed status log of every phase and live run up to 2026-12-06, word for word as it stood in
CLAUDE.md. CLAUDE.md keeps a short summary; add new run results here, newest last.

## Status (2026-11-01)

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
  the savestate. Trigger found 2026-11-01: TMInterface's `map` command (the
  launched instances got their map that way; see the curriculum bullet below,
  and `launcher.wake_inputs`). Before that, on a spare instance, 34 start-state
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
  into `runs/phase4/es_a01`. Commands are in tmnf-rl-plan.md, Phase 4 (the
  Phase 4 runbook is train_control.md as of commit 23f5109).
  [train_control.md](train_control.md) is now (2026-11-01) the user's
  tutorial for the three-map curriculum (Level 3 -> TAS Training -
  SpeedSlide -> A01, one network throughout): prepared files and how to
  rebuild them, every session (tests, plugin, launch, the input lock), the
  savestate check, one section per map (command, rewards, what to watch,
  when to move on), logs, resuming, preparing another map, the stage A/Bs.
  Keep it in sync with the tools' flags and output.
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
- **Phase 5 groundwork, Stages 1-3** (2026-11-01, user's spec: new
  observations, networks, actions, multi-map; a short A01 A/B against
  Phase 4's 24.42 s after each stage). The user first asked to stop after
  each stage, then (same day) to finish all three: all written, tested
  offline only (160 tests + 2 slow), not yet trained live. Stage 1 =
  observations and normalization on the current MLP; the observation was also
  checked live on A01 with the hand-written controller (8478, ~600 steps:
  curvature + = left through both slide zones, ~140 m radius; walls and
  up offsets sensible). Not yet trained live. New: `env/schema.py` (the one
  definition of both observations), `env/road.py` (road tensor),
  `nets/normalization.py` (`ObsNorm`), `configs/a01_road.yaml` +
  `configs/ppo_a01_road.yaml` (= runs/phase4/scratch's config with the road
  observation and `obs_norm`, 5 M steps, group `stage1`). On the fake track
  legacy, road and road+norm PPO all finish at 18-31k steps (too easy to
  tell apart). ES seeding showed no benefit: its code stays, new runs train
  from scratch.
  Stage 2 = the road-and-car network (`network: simba`, `nets/simba.py`
  numpy + `ppo/simba.py` torch; A01: 2,048,447 actor / 2,034,817 critic
  parameters; numpy matches torch to 2.3e-6), learner `device` (cpu
  default, cuda in the new configs), steering by `steer_levels` /
  `steer_values`. Measured: numpy actor 0.44-0.49 ms per observation in a
  torch-free process (0.73 ms with torch loaded and busy: measure without),
  2.0 ms per batch of 8; PPO update of 8 x 512 x 10 epochs 1.0 s on the RTX
  4070, 12.1 s on 4 CPU threads, 6.2 s on 16. Configs `ppo_a01_simba.yaml`,
  `ppo_a01_simba_steer13.yaml` (group stage2).
  Stage 3 = several maps per run (`maps`, `map_weights`, strict map uid
  check), per-map reward scaling, `map_log.csv`, transfer (`init_from`,
  `reset_optimizer`, `reset_obs_norm`), critic warm-up on transfer or
  `--critic-warmup N` on resume, `freeze_encoders_steps`, per-map
  `start_states`, `center_distance_zones_m`, `section_marks_m`;
  `build_walls` names unmodeled blocks under the line.
  **Savestate investigation open:** the instances were closed before a live
  test; `check_savestate` (needs plugin protocol 2: `install_plugin`) is the
  user's test. Turn-entry start states are not built until its "A (bytes)"
  passes (user's rule).
- **The curriculum** (2026-11-01, user's final order): **Level 3** ->
  **TAS Training - SpeedSlide** -> **A01**, one network, each map
  transferring to the next. [train_control.md](train_control.md) is the
  tutorial. Configs: env `level3.yaml`, `speedslide.yaml`, `a01_road.yaml`;
  training `ppo_curriculum_{level3,speedslide,a01}.yaml` (runs
  `runs/curriculum/1_level3`, `2_speedslide`, `3_a01`);
  `tests/test_curriculum.py` checks that the three build the same inputs.
  Maps (both in `My Challenges`, loaded by the configs' `map`):
  - Level 3 (uid bhsf57IDnCYuydt8QxFfPAMzXGj): raised platforms without
    barriers over grass (y=1) and water (y=0); the car rides at 25.3 m.
    Line from sigN|Miki.hm's 41.06 s replay (`Replays/Downloaded/Level
    3.Replay.gbx`, also at the repo root; 1906.0 m; author 41.93 s); drift
    reward (10 zones where Miki slides > 8 deg) and fall check on. **Not
    exix's 40.42 s run** (user: "it uses a short cut we wont in training"):
    it jumps a 15 m grass gap near 300 m and skips a U section. The map
    stacks overlapping `StadiumCircuitBase` pieces (up to 3 per cell,
    several dirs, y=2 and y=3; names verified, defined inline in the block
    list), so the blocks cannot give the platform's edges: the wall map is
    traced from the user's top-view screenshot (`maps/Level3-topview.png`,
    `walls_from_image`); the platform is an 18.5-20 m strip.
  - TAS Training - SpeedSlide (uid oDzBJpqT6CJlfPgsT0JhpmYmQ8d): turbos, a
    speedslide in a 4x4 GT curve, then a jump that reaches the finish road
    (y=12) only at speedslide speed (replay: 514 km/h off the ramp). Line
    from a 13.79 s replay whose class id is 0x2407E000 (now an accepted
    alias of the replay class); slide reward in the curve, fall check on.
  Added the same day (user's requests; offline tests + live checks on one
  instance, no training):
  - drift reward, only at 100 km/h or faster;
  - fall check with a penalty;
  - 4x4 GT curves and `StadiumRamp` in the wall model.
  Live findings (8478 on Level 3, 8479 on A01):
  - the hand-written controller falls off Level 3 at 44-53 m, 2.9-4.3 m from
    the (then exix) line, where the block model showed a full cell: the
    platform is narrower than its cells (hence the screenshot walls);
  - **TMInterface's `map` command leaves the race ignoring every input**
    (InputGas 0 with accelerate held) until the game window is clicked, and a
    click posted while the plugin holds the game in lockstep does nothing.
    The env now disconnects, posts the click (`launcher.wake_inputs`) and
    reconnects after every map load, and handles a lock found mid-run (see
    Ends below).
- **Curriculum live results, maps 1-2** (8 instances, x20, analyzed
  2026-11-03 from the logs; no replays watched):
  - `runs/curriculum/1_level3`: 20 M steps in 3h47m (resumed at 10 M and
    15 M; `drift_reward_per_s` 2 -> 4 from 15 M). The first finish came at
    ~8 M steps; before that, stalls at ~20% of the lap, then falls at ~54%.
    From 10 M, 85-90% of training episodes finish and greedy 83-95%.
    Best lap 43.67 s (at ~14.7 M; gold 45.00, author 41.93, Miki 41.06),
    mean lap ~45.3 s, flat from 12 M. Every quarter is ~1.0-1.1 s slower
    than Miki's (his splits 12.93/12.02/8.88/7.23 s at the marks
    475/950/1430 m), so no single section stands out. Drift reward per lap
    ~3 at 2/s and 8-9 at 4/s; Miki's own lap would score 10.4 / 20.7
    (5.2 full-share seconds; scratch script with the ghost decode above).
    Doubling the reward raised drift and left laps unchanged or slightly
    slower. `best.npz` = greedy 44.30 s (best return, 215.8).
  - `runs/curriculum/2_speedslide` (from 1_level3): stopped at 10.35 M of
    13 M (backup at 3 M and at 10.35 M in `runs/curriculum/backups`).
    Every episode reaches the jump. Zone slip 2.5-2.6 deg and slide reward
    ~3.5 per lap; the reference replay scores 2.90 deg / 3.16. Best
    training lap 13.77 s (reference 13.79, author 13.92); finishing laps
    13.8-14.1 s. But only 15-25% of training episodes finish, and greedy
    only 13 of 808 (10 of 72 after 9.3 M). The other episodes fall at
    1255-1294 m, just short of the landing at ~1290 m; that point moved
    later during training. Training entropy rose 0.77 -> 1.7 (now 1.2) as
    finishes appeared. Completion fell below 1% at 8.2-8.8 M and recovered.
    Throughput fell from ~1430 to ~260-400 steps/s over the last ~30 min
    (cause unknown).
  - Both runs: clipfrac 0.25-0.39 and approx_kl 0.03-0.07 per update
    (clip 0.1, 10 epochs, lr 1e-4, `target_kl` null), large for PPO.
- **Curriculum map 3, mixed** (`runs/curriculum/3_a01`, from 2_speedslide,
  6 instances on A01 + 1 SpeedSlide + 1 Level 3, 10.00 M steps in ~2 h of
  training, ~1,400 steps/s; backups at 3.32 M and 10.00 M): A01 ~99%
  completion, best lap 26.45 s (greedy best 26.74 s), mean lap 29.2 -> 27.0 s,
  best flat from ~5 M; zone slip 0.18-0.21 deg, slide reward ~0.7 per lap.
  Level 3: 0 of 12,433 episodes finished, ending at ~9% of the lap (it was
  forgotten during map 2, which trained on SpeedSlide alone). SpeedSlide:
  120 of 4,594 finished (best 13.86 s, slip ~3 deg). clipfrac ~0.32,
  approx_kl ~0.05, EV 0.99.
- **Next (user's decision, 2026-11-03; configured, offline checks only):**
  `configs/ppo_curriculum_a01_slide.yaml`, run dir
  `runs/curriculum/3_a01_slide`: from 2_speedslide's final state, all 8
  instances on A01, `env_overrides` slide_reward_per_kmh 0.1 -> 0.5 (the
  user asked for a larger A01 drift reward and gave no value),
  landing_bonus 50 -> 0 and finish_air_bonus_per_s 12.5 (user's request:
  the final reward based on the time in the air; 12.5 makes the WR's 3.89 s
  flight pay ~49, about the old landing bonus) and
  strict_map true (a single-map run only warns on a wrong map). A dry
  start_run gave A01 critic slot 2 (Level 3 0, SpeedSlide 1), optimizer
  loaded, 50k warm-up. Instances 8484/8485 must first be moved to A01 by hand.
- **`runs/curriculum/3_a01_slide`** (started 14:13, at 9.5 M of 10 M steps
  when checked 16:13): every training episode finishes, laps 26.4-26.8 s,
  best 26.44 s at 2.0 M, 26.43 s at 8.5 M; zone slip ~0.20 deg, slide
  reward ~4 per lap, final flight ~3.2-3.3 s. The user saw it hit a wall
  on the descent (marked on the wall plot: 406-604 m of
  A01-Race-ground.npy, where the line drops from 83 m to 24 m high and
  passes 2.5-3 m from the left wall at 470-545 m, per the wall model).
- **Wall-contact penalty** (user's request, 2026-11-03; offline tests and a
  dry transfer check only): `configs/ppo_curriculum_a01_walls.yaml`, run dir
  `runs/curriculum/3_a01_walls` = ppo_curriculum_a01_slide.yaml (from
  2_speedslide, the user's choice: "start fresh from the speed sliding
  checkpoint", not from 3_a01_slide) + `wall_contact_penalty` 5.0 per step
  in `wall_contact_zones_m` [405, 605] (first 0.5, then the user's "-5 at
  least": a short section needs a large penalty to matter). Unverified
  live: whether HasAnyLateralContact also fires on a hard landing on the
  descent (watch `wall_hits_mean` and `evaluate`'s contact positions).
  **Live** (started 16:32, checked 16:50 at 1.43 M steps): the flag fires,
  ~1.5 contacts and 10-15 of penalty (2-3 contact steps on the descent) per
  episode, flat from the first iterations; every episode finishes, laps
  26.7-27.0 s, best 26.53 s. The user: "didn't work".
- **Wall ending** (user's design, 2026-11-03, after the above; offline tests
  and a dry transfer check only): `configs/ppo_curriculum_a01_wall_end.yaml`,
  run dir `runs/curriculum/3_a01_wall_end` = ppo_curriculum_a01_walls.yaml
  (from 2_speedslide) + `wall_contact_ends` (a contact on the descent ends
  the episode, terminated, reason "wall") + `wall_contact_refund_penalties`
  (that ending refunds the episode's per-step penalties). The user asked to
  "give the reward, end the episodes, refund the steps and back propagate
  the reward"; "refund the steps" was read as the per-step penalties (the
  refund_stall_penalties sense), and the back-propagation is GAE through
  the terminated step (nothing extra built). The collapse guard cannot fire
  (warm-up completion on A01 is 0). 3_a01_walls was still running when this
  was written.
  **Live** (stopped 2026-11-03 18:09 at 5.64 M steps, read from log.csv on
  11-04; backup `runs/curriculum/backups/3_a01_wall_end-5.64M-20261104-123855`):
  best training lap 24.57 s (3_a01_slide: 26.43 s), greedy best 24.88 s; last
  50 iterations laps 24.6-24.9 s, ~0.1 wall endings per iteration, zone slip
  ~0.23 deg, slide reward ~4 per lap, final flight ~3.6 s.
- **Fresh A01 run, larger slide reward** (user's request, 2026-11-04,
  "increase the drifting reward aggressively", a fresh network on A01 alone;
  offline test and a dry start only): `configs/ppo_a01_fresh_slide.yaml`, run
  dir `runs/a01_fresh/slide2` = ppo_curriculum_a01_wall_end.yaml's rewards
  with `slide_reward_per_kmh` 0.5 -> 2.0 (value chosen by Claude: a WR-like
  lap then pays ~225, about the lap's progress reward), no `init_from`, no
  critic warm-up (simba, obs_norm, reward_scaling as in the curriculum).
  Risk to watch: the slide reward counts from the episode's top speed, so
  arriving slower at the first zone pays more.
  **Live** (started by the user 12:42, 8 instances, ~1,360 steps/s; at
  3.22 M steps when checked 13:17): 97% of training episodes finish, best
  lap 24.66 s, zone slip ~0.24 deg (no speedslide), slide reward ~17 per
  episode. Its env_config.yaml keeps the old `slide_zones_m`.
- **Fresh A01 run, perfect-angle speedslide reward** (user's request,
  2026-11-04; offline tests and a dry start only):
  `configs/ppo_a01_fresh_speedslide.yaml`, run dir
  `runs/a01_fresh/speedslide` = ppo_a01_fresh_slide.yaml with the
  speedslide reward (see Environment: 0.4 per metre, 400 km/h, tolerance
  1.0; the rate is Claude's choice, the same "aggressive" scale as above:
  a WR-like lap ~206 vs the lap's 220 of progress) and
  `slide_reward_per_kmh` 0 (it pays for arriving slower at a zone), with
  a01_road.yaml's new polygon zones (the user's drawing). Also
  `init_steer_beta: 0.5` (user's request, the value Claude's choice: the
  standard U-shaped Beta).
- **A3C and TD3** (user's request, 2026-11-04: "two new model options ...
  networks should match ppo configurations in size, observation space and
  other similar things"; offline tests only, not yet run live):
  `tmnf_rl/asyncrl/`, tools `train_a3c` / `train_td3`, configs
  `configs/a3c_a01_fresh_speedslide.yaml` and `td3_a01_fresh_speedslide.yaml`
  (= ppo_a01_fresh_speedslide.yaml's env, env_overrides, reward scaling,
  simba 256/3/4/64, obs norm, seed, lr, budget, group a01_fresh; a test keeps
  them equal). Both asynchronous: the games keep playing while the learner
  trains. TD3's action is continuous (steering, throttle) mapped onto the
  env's 21 x 3 discrete actions, so env and observation are PPO's (Claude's
  design: no continuous action path in the env). On the fake track (2
  instances in process, 64x64 MLP): A3C (lr 7e-4) greedy finish at 18k
  steps, 3 rounds in a row at 20k; TD3 (lr 1e-3, batch 128, 0.25 updates
  per step) at 31k / 39k (PPO: ~16k). Measured 2026-11-04 with the 8 games
  idling in races (rendering on the RTX 4070, 92% busy, 0.5 TFLOPS left):
  A01-size update on the GPU A3C (batch 32-128) ~60 ms, TD3 (batch 256)
  ~130 ms; on 4 CPU threads 11 ms / 37 ms. Hence `device: cpu` in both
  configs (PPO's games are paused during its update, so PPO keeps cuda).
  TD3's `updates_per_step: 0.04` (x 256 = ~10 uses per transition, like
  PPO's 10 epochs) then caps 8 instances at ~700 steps/s; values are
  Claude's choices.
- **First live TD3 run** (`runs/a01_fresh/td3`, 8 instances, CPU learner,
  started 2026-11-05 07:29, stopped 07:36 at 77.8k steps, iteration 19,
  replay.npz saved): 2,800
  steps/s during the 25k random steps, then 250 -> 136 steps/s once the
  updates started: 132-181 ms per update (learner busy 99%, 2.8 of its 4
  threads; each paused game busy-waits on a core), not 37 ms. From ~29k
  steps every training episode was the same: full left lock + full
  throttle, a wall at ~10 m, `no_progress` (return ~0.57). policy.npz at
  1,591 updates outputs steer -0.999 / throttle +0.999 for any input
  (pre-tanh ~3.85: tanh saturated), and exploration_noise 0.1, added after
  tanh and clipped, only reaches levels -1 to -0.8. Not fixed yet (offered:
  a pre-tanh penalty in the actor loss, noise ~0.3, fewer instances).
  Then (user's request, 2026-11-05) the TD3 config's learner moved to
  `device: cuda`, and both tools got `--device` (new runs and `--resume`).
  Measured the same day, games idling in races and rendering on the 4070
  (93% busy): TD3 update 277 ms on cuda vs 174 ms on 4 CPU threads. Not
  yet run live on cuda. Moving the games' rendering to the Arc iGPU (Windows
  per-app GPU preference; none set for TmForever.exe) is untried.
- **runs/a01_fresh results** (analyzed 2026-11-05 from the logs; same env and
  rewards as ppo_a01_fresh_speedslide.yaml except slide2): all four hit the
  same ceiling, ~24.6-24.7 s best training lap, ~25.0 greedy (Phase 4:
  24.42 / 24.46-24.48 with the legacy MLP), so the algorithm is not the
  limit. `slide2` (PPO, 5.36 M, 1h07m): best until 3.33 M (24.63 s, mean lap
  25.05); at 3.45 M zone slip 0.24 -> 1.35 deg, slide reward 17 -> ~90, mean
  lap +0.25 s, no records after (pre-shift policy: policy_i0800.npz).
  `speedslide` (PPO, 10 M): learned the speedslide reward (130-139 per lap,
  slip/perfect 0.84-0.88) but the slowest laps (greedy 25.2-25.4); collapse
  at 8.7-9.0 M (completion 96% -> 31%, approx_kl 0.08), recovered by 9.3 M.
  `a3c` (10 M, 1,130 steps/s): first finish at 66k steps, best greedy lap
  24.75 s (1.13 M, once), never settled (completion 60-93%, entropy 2.0 ->
  2.5 nats, EV 0.4-0.9); speedslid at 2-5.5 M then dropped it, laps
  unchanged. `td3_cuda` (10 M, 3h58m, ~725 steps/s): slow start (first
  finish 480k; ~1,300 descent-wall endings at 0.5-0.9 M; no_progress on the
  final platform at 1.3-1.8 M), then 99-100% completion, the only run still
  improving at 10 M (greedy 25.21 -> 24.94, training best 24.63), never
  speedslid. In all runs paid slip came with equal or slower laps.
  `best.npz` is the best-return greedy episode, not the best lap (slide2's
  is 28.72 s). The user saw the policy not take the first descent's
  diagonal jump.
- **Tight line following** (user's request, 2026-11-05: remove the wall
  ending, "follow the line tighter so it learns the diagonal jump
  reliably"; offline tests only): new EnvConfig fields
  `center_distance_full_m` and `center_distance_horizontal`;
  `configs/ppo_a01_fresh_line.yaml` (run dir `runs/a01_fresh/line`) and
  `configs/td3_a01_fresh_line.yaml` (`runs/a01_fresh/td3_line`, a test keeps
  them equal) = the speedslide configs with `wall_contact_ends` and its
  refund off (the -5 contact penalty on 405-605 m stays), and the penalty
  0.1 x min(1, |lateral| / 5 m) per step, 0.3 on [340, 620] (values
  Claude's choice). Before: 0.05 x 3D distance / 25 m. The line crosses
  ~30 m sideways on the descent (z 705 -> 670, airborne ~360-460 m, several
  metres above the slope blocks) and then runs 2.5-3 m from the left wall.
  The observation is unchanged.
- **TD3 stuck on the start wall** (user, 2026-11-05: "steering towards a
  wall and staying there"; read from the logs): `runs/a01_fresh/td3_line`
  (1.07 M steps, stopped; its replay save was cut off, only
  `replay.npz.tmp.npz` with obs/actions/rewards) and `td3_line2` (started
  14:00, still running when checked at iteration 47): from the first
  updates (~30k steps) every episode was the same, full lock + full
  throttle, a wall at ~10 m (progress 0.0047), `no_progress`, return ~-0.4
  (the line's center penalty makes it score like never moving, so even
  td3_cuda's lucky escape at ~225k steps, from a +0.57 trap, gets no
  gradient here). td3_line then switched to not moving at all (from
  ~450k). Measured (scratch script on the saved policies and buffer):
  outputs before tanh up to +-12 (mean |u| ~3-4, tanh slope ~0.01); 97.8%
  of the stored steering beyond +-0.8. Causes: the random warm-up drew a
  new action every 50 ms (throttle 1/3 brake), so it drove ~0.7 m and the
  critic never saw the car go on; Adam on a 2 M-parameter actor with one
  gradient sign saturated tanh within ~1k updates; N(0, 0.1) per step on
  full lock only reaches -1 to -0.8 and averages out. Fix (offline tests
  only): TD3Config `exploration_noise_corr` (AR(1) noise, same std; random
  warm-up actions held with that probability; both restart per episode)
  and `preact_penalty` / `preact_limit` (hinge on |u| past the limit in the
  actor's loss); log columns `actor_preact` (mean |u|), `actor_saturated`
  (share of |u| > 3), `preact_penalty`; the console shows the saturated
  share. Defaults off (old runs resume unchanged); td3_a01_fresh_line.yaml
  now 0.3 / 0.95 / 1.0 / 2.0 (Claude's choices). Fake track (2 instances,
  the slow test's settings): old first training / greedy finish at 28.7k /
  30.7k steps, stable at 38.9k, 33-49% of actor outputs saturated; new
  14.3k / 22.5k, stable at 24.6k, 0% saturated; best lap 8.42 vs 8.43 s.
  **Live:** `runs/a01_fresh/td3_line3` (those settings, stopped by the user
  at 90k steps: "still got stuck"): 0% saturated (mean |u| ~1.8-2.0, at
  the limit), but every episode again crashed at ~11 m (steer -0.96,
  throttle +0.97 at the start). The warm-up now drove (20% of its steps
  past 20 m, max 123 m; straight + accelerate paid +0.015 per step, full
  lock -0.023), yet the critic at the start line was flat in the action
  (min Q -1.093 full left ... -1.128 straight, 0.12 across throttle): one
  50 ms action barely matters when the policy takes over after it. Added
  (offline tests only) TD3Config `n_step` (n-step targets, cut at episode
  or segment ends, `replay.n_step_segment`; the buffer stores each
  transition's `horizon`, files without it load as 1; target uses
  gamma^horizon), and in td3_a01_fresh_line.yaml `n_step: 20`, `n_steps:
  256` (fewer cut windows), `learning_starts: 100000` (values Claude's
  choices). Offline evidence: fake track stable at 14.3k steps (vs 24.6k);
  td3_line3's critic trained 3,000 more updates on its own buffer (actor
  fixed, scratch script): 20-step targets ranked both full locks worst and
  near-straight best (-0.637 / -0.616 / -0.619 / -0.634 / -0.669 for steer
  -1 / -0.5 / 0 / 0.5 / 1), 1-step stayed flatter with left lock near the
  top (-0.275 / -0.265 / -0.267 / -0.282 / -0.304); the gap is small with a
  buffer 70% from the lock policy, hence the longer warm-up.
- **Line runs, results** (analyzed 2026-11-05 from the logs; identical
  env_config.yaml in both; no replays watched): `runs/a01_fresh/line` (PPO,
  10 M, 2h02m of training, ~1,400 steps/s, resumed at 3 M with the budget
  raised to 10 M; backup `runs/a01_fresh/backups/line-3M-20261105-182951`)
  and `td3_line4` (TD3 with n_step 20 etc., 10 M, 3h46m, ~760 steps/s).
  TD3's n-step fix worked live: no start-wall trap; it drove right after
  learning_starts, stalled at ~280 m (12.7%, before the descent) for ~0.8 M
  steps, first finish at 1.08 M (PPO: 0.27 M). Best training lap PPO 24.59 s
  (at 1.31 M, 14 min; no record after), TD3 24.63 s (3.55 M, 77 min); best
  greedy 24.91 vs 24.92 s. From 2 M: PPO ~95% training completion, median
  per-iteration best lap ~24.81 s, greedy median 25.06-25.09 s; TD3 (training
  with its noise) 85-88%, ~25.7-26.1 s, greedy 99-100% but median 25.28 ->
  25.50 s, getting slower from ~4.5 M while its speedslide ratio rose
  0.06 -> 0.28 (reward 5 -> 17 per lap) and greedy return rose 310 -> ~390.
  Non-finishers end at ~83-90% of the line (PPO; the final jump) vs ~65%
  (TD3, ~1,430 m, end of slide zone 2). vs the earlier runs with the same
  rewards but the old line penalty and the wall ending: PPO improved
  (speedslide: 24.71 / greedy 25.08, late greedy 25.35), TD3 did not
  (td3_cuda: 24.63 / 24.94, late greedy 25.02). PPO line pays speedslide
  ~125 per lap at ratio ~0.69 (speedslide run 0.8-0.86, slower laps).
  Descent wall penalty ~0.5 per episode in both (~0.1 contact steps). PPO
  approx_kl 0.055-0.064, clipfrac ~0.29, entropy 0.5 nats. Still above
  Phase 4's legacy-MLP 24.42 s.
- **Saved greedy episodes do not replay** (found 2026-11-05 20:30-20:45 on the
  one instance then running, port 8480, launched 20:28; scratch scripts):
  every saved policy with a recorded episode (line best/policy/i0100/i0300,
  speedslide best, td3_cuda best, td3_line4 best) plays the recorded actions
  for exactly 101 steps, then differs from index 101 (the action decided at
  race time 5.05 s), at 124-170 m depending on the run. The recorded
  actions played open-loop no longer reproduce the lap (line best.npz: return
  -640, no finish; recorded 452, 25.37 s), so the game responds differently
  from ~5 s on; the policy's top-2 logit gap there is 1.4 (no near-tie). Now
  deterministic: repeated runs, new start captures, rewinds after a
  mid-race abandon, single-threaded BLAS, 150 runs over 68 game-minutes, all
  identical. Replays now: line best 27.17 s (wall at 522 m), policy 24.83
  (recorded 25.15), i0300 24.69 (25.00), speedslide best 24.98 (25.33),
  td3_line4 best 25.13 (25.36), td3_cuda best 25.74 (26.09). No code,
  config, map file or plugin changed since the runs. Cause unknown; not
  tested: instances launched and placed on A01 exactly as for training, or
  several instances at once. The 24.91 s greedy lap (iteration 325) has no
  saved weights (checkpoints every 100 iterations; best.npz = best return).
  2026-12-06 (one fresh instance, 8478, x20): the first-step steer offset is
  ruled out. `evaluate` on td3_line4/best.npz reused the recorded seed
  (offset -2) and still gave 25.13 s / 503 steps / return 410.74 vs recorded
  409.67 / 508 steps, the same lap as on 11-05. `check_determinism` passes;
  with `--noise`, a 1-unit offset difference moves the car up to 4.6 m within
  600 steps (2-4 units: 23-26 m), equal offsets replay exactly. Pattern in
  the 11-05 replays: all split at race time 5.05 s, and the five finishing
  ones are 0.23-0.35 s faster than recorded. Also ruled out the same day:
  game speed (x1, x5, x20 all give 25.13 s); irregular control ticks (every
  recorded episode's `timing_anomalies` = 1 is the finish tick, 30 ms, and
  today's replay has the same one); changed code or map files (env/nets code
  last changed 11-05 12:50, before td3_line4's start at 14:32; line and walls
  files from 10-30/31); the start state (today's reset observation equals
  1,852 rows of td3_line4's replay.npz exactly, and the observation after
  step 1 equals 450). Replayed with the recorded seed, the TD3 policy matches
  the recorded actions for steps 0-100, then picks 42 instead of 39 at step
  101 (steering levels 14 vs 13, the same throttle: a near-boundary choice).
  The recorded actions played open-loop with offset -2 crash (222 steps,
  return 6.43). Training episodes in the buffer used other actions, so they
  cannot show where the game states first parted.
  **Found 2026-12-06: under load the game is not deterministic.** The same
  replay (td3_line4/best.npz, recorded seed, x20) run on 8 instances at once
  (8478-8485, all placed on A01 by hand) gave 8 different laps: 25.08-25.59 s,
  return 393.0-415.9, 502-512 steps (8478, which gave 25.13 s three times
  alone, gave 25.20 s). So one policy's lap varies by ~0.5 s with 8 instances
  running, more than the gains chased since ~2 M steps, and "best lap"
  records are partly lucky draws. Cause: **game speed under load**. A second
  x20 round gave other laps per port (8478 25.20 -> 25.10 s; 25.09-25.42
  overall), so it is timing, not the instance; at `--speed 1` all 8 at once
  gave exactly 25.13 s / 410.74 / 503 steps (the lone-instance result). The
  plugin syncs on exact race-time ticks (OnRunStep), so something in the game
  or TMI depends on frames at high speed (unknown what; analog/keyboard steer
  processing per rendered frame is a guess). Speed ladder, 8 instances at
  once, same replay: x2, x5, x10 (2 rounds each) and x12 (3 rounds) exact;
  x14: in each of 3 rounds 1 of 8 differed (25.14-25.15 s); x16 and x18: 7-8
  distinct laps per round (25.03-25.50 s). Evaluate-only load: a training
  learner adds CPU load, so train at x10-x12 and check under real load.
  `a01_road.yaml` (and the run configs built on it) still say x20.
- Phase 0 (1734006), Phase 1 (352384c) and the Phase 3 results (7f902d0) are
  committed; Phase 4 is not. Do not commit unless asked.
- Offered, not done: extract the map embedded in a replay (body chunk
  0x03093002 holds a full .Challenge.Gbx) into the Tracks folder so TMI's
  `map` command can load it.


## 2026-12-06: record-dialog lock, x10, ghost-time reward

- Throughput with `runs/a01_fresh/line/policy.npz` driving, 8 instances: x10 1,587 steps/s (9.9x
  simulated, 0.2% tick anomalies = the finish ticks); the x12 and x20 runs that followed failed at
  start-up (timeouts on every port).
- Cause: when the x10 run ended, workers disconnected mid-race; cars in the final jump coasted over the
  line on their own, the game finished for real (8478/8479 best 24.88 s, autosaved
  `Tracks/Replays/Autosaves/Galazzi_A01-Race.Replay.gbx` at 18:52) and showed "You set a new personal
  record!" (game state 1024). Reproduced on 8480 by saving a state at race time 24.5 s of a 24.83 s lap
  and disconnecting. A finish the plugin holds (PreventSimulationFinish) records nothing, and a
  reconnect that gives up such a race records nothing either. On the dialog: posted WM_KEYDOWN Enter,
  posted clicks and a real (keybd_event) Enter did nothing; a real mouse click on Ok worked; the end
  replay then shows a menu (Improve / Save the Replay / Challenge other players / Quit), and Improve
  restarts the race. The ping and hello still work in state 1024; `wait_for_race_start` does not.
- Fixes, see CLAUDE.md Status. Live checks: the env's recovery took 2 tries, 10.5 s; with the new plugin
  a car dropped 0.3 s before the line was restarted (no dialog, best unchanged).
- Game speed 20 -> 10 in a01_road.yaml, level3.yaml, speedslide.yaml.
- `configs/ppo_a01_fresh_ghost.yaml`, `maps/A01-Race-ground-ghost.npz` (built from Example_replay.gbx: the
  ghost reaches 2200.0 m at 23.77 s; 250 m 6.35 s, 500 m 9.70 s, 1000 m 14.31 s, 1500 m 18.08 s, 2000 m
  21.96 s; distance to the line median 0.0 m, max 39.3 m in the final flight). Not yet run live.


## 2026-12-06 (evening): ghost run, stalled instances, reverse penalty, lap analysis

- First ghost run (`ppo_a01_fresh_ghost.yaml`) ran at 170-330 steps/s instead of ~1,100. Per-worker socket
  traffic showed 8478/8479/8483/8485 finishing their 512 steps in ~2 s while 8480/8481/8482/8484 stepped in
  bursts with multi-second gaps; the slow four showed no GPU activity at all, the fast four rendered on
  both adapters. Closing an Edge video (82% of the iGPU 3D engine) did not help. Cause unknown; a fresh
  launch of all 8 fixed it (throughput tool: 1,569 steps/s, 195-197 per instance). Power throttling,
  priority, affinity, minimized windows ruled out. `launch` now arranges the windows
  (`launcher.WINDOW_SLOTS`, `--arrange`, `--no-arrange`).
- Ctrl+C sent with GenerateConsoleCtrlEvent did not stop a trainer started from Claude's background
  shell (twice); runs were ended with `taskkill /T /F`. After that all 8 games stepped normally (cars were
  at the start or mid-lap; DropClient's GiveUp handled it).
- Second try: from iteration ~30 every episode reversed out of the start until no_progress (return 3.69
  each, ghost +4.10). Behind the line's first point progress is clamped to 0, so reversing cost nothing
  more than standing still; the ghost term's terminal payback (+~20 when ending 2 s behind) made ending
  early attractive. New `reverse_penalty_per_m` / `reverse_penalty_until_m` (2 per m, first 32 m) fixed
  it: forward driving from iteration ~30 (backup of the reversing run:
  `runs/a01_fresh/backups/ghost-reversing-20261206`).
- Third try, `runs/a01_fresh/ghost`, stopped at 4.61 M steps (iteration 1125; backup
  `runs/a01_fresh/backups/ghost-4.6M-20261206-212132`): best training lap 24.58 s, greedy evaluations
  24.62-24.91 s, 24.65 s already at 1 M steps, flat after 1.5 M. Entropy 3.99 -> 0.71, KL per update
  0.03-0.05 with clip fraction 0.33-0.40 late. ~1,100-1,240 steps/s at x10.
- `best.npz` is selected by return, and the ghost payback made a stall the best: iteration 250, return 466,
  no_progress, unfinished (a finished lap returns ~256).
- Replays of `best.npz` and `policy.npz` matched their recorded training evaluations for 107 / 117 steps
  (183 / 208 m, on the ground), then diverged; replays alone were identical across instances. So x10 is
  not exact under full training load either (the 2026-12-06 x10 check was replay-only).
- Lap analysis (`runs/a01_fresh/ghost/analysis/`, final policy, clean 24.64 s, -0.87 s to the 23.77 s
  WR on the same line): speeds identical to the WR up to 300 m; the AI is +11 km/h at the crest (360 m),
  flies 360-517 m, and is -16 km/h at 500 m, -21 at 550, -23 at 717. That deficit, carried for the rest
  of the lap, explains ~0.7 s. Slide zone 1: AI gains as much speed as the WR (+51 vs +45 km/h); zone 2
  widens the gap by ~9 km/h (~0.1 s); final jump and landing ~0.1 s. Full throttle on all 493 steps;
  steering changes sign 150 times.
