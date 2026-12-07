# TMNF RL Project Plan: Evolution Strategies + PPO, Toy Maps → A01

## Overview

Train an agent to drive in Trackmania Nations Forever from low-dimensional car state. Start with simple custom maps and work up to the official A-series.

The project combines two families of methods:

- **PPO:** gradient-based policy optimization.
- **Evolution strategies (ES):** gradient-free. Perturb the network weights, score each variant, keep the best.

These are distinct approaches. The plan learns ES on its own first, then runs PPO on the same problem, then combines the two.

**Key tooling:** TMInterface 2.x for TMNF, loaded through TMLoader/ModLoader (installed: 2.2.1). It provides game speed-up, savestates, input injection and access to the simulation state. The old `tminterface` Python package only works with TMInterface 1.x, so Python talks to the game through a small AngelScript plugin over a local socket (`plugin/TMRLBridge.as`).

**Reference projects:**
- Linesight / trackmania_rl (TMNF): https://github.com/ausstein/trackmania_rl_public
- TMRL (mainly TM2020): https://github.com/trackmania-rl/tmrl

---

## 1. Observation Vector

### Original inputs (with refinements)

| Input | Dims | Notes |
|---|---|---|
| Tire contact | 4 | One flag per wheel |
| Car angle | 1–2 | Relative to the **track direction**, not world axes, so the policy carries over to other track sections. Encode as sin/cos. |
| Speed | 2–3 | Velocity in the car's local frame (forward and sideways), not only the magnitude |
| Progress | — | Use for the **reward only**. As an input it lets the policy memorize the map. Leave it out after Phase 1. |
| Center-line distance | 1 | Signed, so the policy knows which side it is on |
| Sliding | 4 | One flag per wheel |

### Additional inputs

| Input | Dims | Notes |
|---|---|---|
| **Track lookahead** | 10–20 | **Essential.** The next 5–10 center-line points (x, y) in the car's local frame. Without it the car only reacts after a turn has begun. |
| Yaw rate | 1 | How fast the car is rotating |
| Previous action | n_actions (one-hot) | Makes control smoother |
| Wall-distance rays (optional) | 5–9 | Distance to the nearest wall at a few angles (a simple "lidar") |

**Normalization:** scale every input to roughly [−1, 1].

**Since Phase 5, Stage 1:** a second observation, the *road observation* (`observation: road`), with a road tensor instead of the lookahead points, privileged critic inputs and running normalization. See Phase 5 below; `tmnf_rl/env/schema.py` defines both observations.

**Checked:** TMInterface 2.x exposes per-wheel `HasGroundContact`, `IsSliding`, contact material and damper state, and the bridge sends all four wheels.

---

## 2. Action Space

Start with **about 9 discrete actions**: {steer left, straight, steer right} × {accelerate, coast, brake}.

- Discrete actions are easier for both ES and PPO.
- Analog steering (TMInterface accepts analog steer values) can come later.

---

## 3. Reward and Termination

**Reward per step:**
- \+ the change in progress along the center line (the main signal)
- − a small penalty per tick for time
- \+ a bonus for finishing (optionally scaled by finish time)

**Do not penalize sliding.** Drifting is sometimes the fastest line through a turn, and the agent should find that out for itself.

**End the episode when:**
- there has been no progress for about 2 seconds
- the car leaves the track or falls
- the car finishes
- a hard time limit is reached

**Expect reward hacking.** Watch for wall-grinding, respawn exploits and stalling at the start. Progress measured along the center line (as in Linesight's zone-based approach) is the standard fix.

---

## 4. Phased Plan

### Phase 0: Infrastructure (weeks 1–2)

- [ ] Python client for TMInterface
- [ ] Gymnasium environment wrapper
  - [ ] Game speed-up
  - [ ] Reset by savestate
  - [ ] Fixed control frequency (10–20 Hz)
- [ ] Center-line extraction: drive the map yourself (or take the ghost from a replay), record positions, resample into evenly spaced points, save as `.npy`
- [ ] **Determinism check:** replay the same inputs twice and confirm the trajectories are identical (TMNF physics is deterministic, which helps ES: a policy's score has no noise)
- [ ] Run several game instances in parallel
- [ ] Measure **steps per second**; this sets the whole compute budget
- [ ] **Log the actual tick interval:** at high speed-up, Python may not keep pace and control timing becomes irregular without warning

**Done when:** a hand-written controller (steering toward the center line) drives a lap in a stable environment.

---

### Phase 1: Evolution strategies on a toy map (weeks 3–4)

- **Map:** a straight plus one 90° turn, built in the editor
- **Policy:** a small MLP, 2 × 64 hidden units, about 5k–10k parameters (ES works best at this size)
- **Algorithm: OpenAI-ES**
  - Perturb the weights with Gaussian noise in mirrored pairs (+ε and −ε)
  - Turn the scores into ranks
  - Population 32–64, one episode per member (scores are noise-free because the game is deterministic)
  - Update the weights with Adam on the ES gradient estimate
- **Then:** try CMA-ES for comparison

**Rough budget** (adjust once real throughput is measured):
- A 30 s episode at about 10× speed takes about 3 s of real time
- A population of 48 over 4 instances takes about 36 s per generation
- 500 generations take about 5 hours

**Done when:** the car reliably finishes the toy map.

---

### Phase 2: PPO on the same map (week 5)

- Same observations, actions and network, so the comparison is fair
- 4–8 environments in parallel
- Advantage normalization
- Keep the entropy coefficient high early on so the policy keeps exploring

**Compare against ES:**
- Sample efficiency (environment steps needed to reach a finish)
- Real time taken
- Final lap time

This head-to-head comparison is the first result worth publishing.

---

### Phase 3: Build up to A01 (weeks 6–8)

- **Curriculum by savestate:** start near the finish, then move the start point back step by step
- Run ES and PPO side by side, and keep whichever is winning as the main line

**Targets, in order:**
1. [ ] Finish A01
2. [ ] Bronze medal
3. [ ] Silver medal
4. [ ] Gold medal
5. [ ] Beat your personal best
6. [ ] Beat the author time

---

### Phase 4: Combine evolution and PPO (weeks 9–10)

**Chosen: Option B, ES-seeded PPO.** Option A (PBT) is out of scope.

Why:
- **Hardware:** the laptop runs one learner well, but not a meaningful PBT population. Every game instance keeps a core busy and about 6–8 fit, so 4–8 PPO agents would get one or two instances each: too little experience per agent to tell good hyperparameters from lucky ones.
- **Division of labor:** ES handles exploration (finding a policy that finishes; it only ranks whole episodes, so it does not need a critic or dense credit assignment), and PPO handles fine-tuning (lap time, from per-step advantages).
- **A clean comparison:** PPO started from scratch, with the same step budget, is the control. Two controls separate the effect of the seed from the effect of the settings, and the comparison is reported both at equal PPO-phase steps and at equal total steps, the ES run included.

Option A, kept for reference (not implemented):
- Run 4–8 PPO agents
- Periodically, the worst agents copy the weights of the best and perturb their own hyperparameters
- The evolution happens across the population while PPO does the learning

**Option B: ES-seeded PPO**
- Use ES to find a policy that finishes the map (global exploration)
- Refine it with PPO for lap time (precise fine-tuning)

#### The handoff (code: `tmnf_rl/ppo/seed.py`, `tmnf_rl/ppo/seeded.py`)

1. **ES finds the seed.** OpenAI-ES on A01 (`configs/es_a01.yaml`), 52 → 64 → 64 → 63 (11,647 parameters, the size ES handles well). It stops once the center policy has finished 10 generations in a row, each from a different first-step steering offset, or at a cap: 1000 generations or 4 hours of training wall time (`generations`, `max_wall_hours`, `--max-hours`). Its `center.npz` is the seed. (A savestate curriculum for ES was considered and dropped: a car rewound to a mid-race savestate does not start with its speed.)
2. **The seed must share the observation, not the network.** The seed's checkpoint must give the same observation size and number of actions, and the `env_config.yaml` saved next to it must build the same observation: there is no learned observation normalization, the inputs are scaled by fixed constants and by `EnvConfig` fields and built from the center-line and wall files. So the two env configs must agree on every field except reward, termination and connection settings, with byte-identical files; otherwise the run stops with the differences (`tmnf_rl/env/compat.py`).
3. **Distillation data.** The seed plays its argmax action, or with probability 0.05 a random one, for 50,000 steps across the instances. Every visited state is labelled with the seed's argmax action, including the states after a random step, so the actor also learns how the seed recovers from slightly-off states. These steps count in the budget. On the fake track, an ES seed with ε = 0.05 still finished 77% of its episodes.
4. **Distillation.** A new 256 × 256 actor (Phase 3's size; set by `hidden`, independent of the ES network) learns the labels by cross-entropy with label smoothing. The smoothing is solved for so that the target distribution's entropy is `distill_target_entropy` × ln 63 (default 5%: 0.21 nats, a smoothing of 0.024). There are 20 epochs, with 10% of the states held out. The actor then runs at temperature 1, like any PPO actor. The report gives held-out agreement with the seed's argmax, entropy against the target, loss per epoch and the label distribution (`metadata.json`, console, the baseline row's `distill_accuracy`). On the fake track: 98.7% agreement on 10k states, entropy 0.17 nats against a target of 0.11.
5. **Baselines, before PPO.** 16 greedy episodes each of the seed and of the distilled actor, with the same env seeds, give completion rates and lap times. If the distilled actor finishes less often than the seed, distillation lost something. On the fake track both finished 16/16, at the same 8.37 s.
6. **Critic warm-up.** With the actor frozen (no gradients, and an optimizer over the critic alone), the distilled policy collects rollouts and only the new critic learns. Warm-up lasts 75,000 steps, or ends early once a fresh batch's explained variance reaches 0.9. Value loss and explained variance are logged.
7. **Gentle PPO.** Learning rate 1e-4, clip 0.1, entropy 0.001. The loss adds a KL anchor toward the frozen distilled actor, 0.1 × KL(distilled ‖ policy) per state, decaying linearly to 0 over the first 1 M PPO steps (exponential also available); the KL is logged every iteration.
8. **Collapse guard.** For the first 100 PPO iterations, the guard tracks the completion rate of the training episodes over the last 5 iterations. Below half the rate the distilled policy reached in its warm-up rollouts, it logs a warning. With `collapse_rollback: true` (off by default) it also restores the last networks that were above that line, and halves the learning rate and the clip range each time, at most 3 times (`rollback_factor`, `max_rollbacks`). The rolling rate is logged in every run, controls included.

#### Budgets and controls

- The seeded run trains on `total_steps` = 5 M: distillation data + warm-up + PPO. At its start it records the ES run's environment steps (its `log.csv`) in its `metadata.json` and in the group's shared `runs/phase4/group.json`, together with budget (b) = ES steps + 5 M.
- **Control 1** (`phase4_scratch.yaml`): the seeded run's PPO settings and 256 × 256 networks, from scratch, `total_steps` = 5 M. It tests what the seed adds under identical settings.
- **Control 2** (`phase4_scratch_phase3.yaml`): Phase 3's settings (`ppo_a01.yaml`: lr 3e-4, clip 0.2, entropy 0.02 → 0.002 over 3 M) at 256 × 256, from scratch, with budget (b) read from `group.json` (`match_total_budget`). It tests whether ES + distillation + PPO beats simply spending the same total steps on PPO.
- `compare_runs --group` reports the PPO runs at **(a) equal PPO-phase steps** (the seeded run's PPO phase) and at **(b) equal total steps** (the seeded run's whole budget, ES included). For each run it gives whether the run reached the budget, the last greedy evaluation, the best greedy lap, the best lap of any episode and the rolling training completion rate. `plot_group` overlays every run's completion rate and best lap against steps, and `--es-offset` starts the seeded run where its ES run's steps end.
- `throughput --counts 6 8` measures the aggregate steps/s, the per-instance spread and the tick intervals of 6 against 8 instances, to settle the instance count before the long runs.

All runs write to `runs/phase4/`: one experiment group (the repo logs to CSV; it uses neither W&B nor TensorBoard). A seeded run directory holds `phase4_config.yaml`, `env_config.yaml`, `metadata.json` (budget; seed path, sha256, ES run's steps and meta; distillation report; both baselines; the config), `seed.npz`, `distill_data.npz`, `distilled.npz`, `log.csv` (column `phase`: distill, baseline, warmup, ppo), `policy*.npz`, `best.npz`, `last_good.pt` and `state.pt`.

#### Commands

The runs share the same instances, one after the other. Before every step: the instances launched windowed, never minimized, each in a race on A01 (`a01.yaml` has no `map`).

```
python -m tmnf_rl.tools.launch --n 8 --base-port 8478

# 0. Instance count: 6 against 8 (60 s each; better with a policy that drives, e.g. Phase 3's)
python -m tmnf_rl.tools.throughput --config configs/a01.yaml --ports 8478 8479 8480 8481 8482 8483 8484 8485 --counts 6 8 --policy runs/ppo_a01-20261031-123105/best.npz

# 1. ES seed (ports in the config); caps: 1000 generations or 4 h
python -m tmnf_rl.tools.train_es --config configs/es_a01.yaml --run-dir runs/phase4/es_a01
python -m tmnf_rl.tools.train_es --resume runs/phase4/es_a01 --generations 2000 --max-hours 8   # if it has not finished yet
python -m tmnf_rl.tools.evaluate runs/phase4/es_a01/center.npz --perturbed 10

# 2. Seeded PPO (distillation, baselines, warm-up, PPO): records the ES steps in runs/phase4/group.json
python -m tmnf_rl.tools.train_seeded --config configs/phase4_seeded.yaml

# 3. Control 1 (same settings, same 5 M), then 4. control 2 (Phase 3 settings, budget (b) from group.json)
python -m tmnf_rl.tools.train_seeded --config configs/phase4_scratch.yaml
python -m tmnf_rl.tools.train_seeded --config configs/phase4_scratch_phase3.yaml
#    any run continues with: python -m tmnf_rl.tools.train_seeded --resume runs/phase4/<run>

# 5. Compare: budgets (a) and (b), curves, then a deterministic table of the policies
python -m tmnf_rl.tools.compare_runs --group runs/phase4 --plot runs/phase4/curves.png
python -m tmnf_rl.tools.plot_group runs/phase4
python -m tmnf_rl.tools.plot_group runs/phase4 --es-offset
python -m tmnf_rl.tools.compare_policies runs/phase4/es_a01/center.npz runs/phase4/phase4_seeded-<date>-<time>/distilled.npz runs/phase4/phase4_seeded-<date>-<time> runs/phase4/phase4_scratch-<date>-<time> runs/phase4/phase4_scratch_phase3-<date>-<time> --episodes 16 --ports 8478 8479 8480 8481 8482 8483 8484 8485
```

With 6 instances, pass `--ports 8478 8479 8480 8481 8482 8483` to every command, or change `ports` in the four configs.

**Done when:** all three PPO runs have finished their budgets, and the tables and curves show whether the seed bought sample efficiency (steps to a reliable finish), a better lap, or neither, at equal PPO-phase steps and at equal total steps.

---

### Phase 5: More maps (week 11 onward)

The groundwork comes in three stages. After each one, a short A/B on A01 against the Phase 4 baseline (`runs/phase4/scratch`, best lap 24.42 s) decides whether the change stays. Every new feature is behind a config option, and the Phase 3/4 configs train exactly as before. ES seeding showed no benefit in Phase 4, so these runs train from scratch (a Phase 4 config without `seed_checkpoint`, through `train_seeded`).

#### Stage 1: observations and normalization (current MLP)

Status: written and tested offline (fake game); the observation was also checked live on A01 with the hand-written controller. Not yet trained live.

**The schema, in one place.** `tmnf_rl/env/schema.py`: `schema_for(env_config)` is the only definition of the observation vector: every input's name, order, size, kind (continuous, binary, one-hot) and group (car, road, privileged). It reads EnvConfig fields only, never the map, so every map gives the same schema. The observation builder fills it by name, the networks split it by group, normalization reads the kinds, and the trainers print it at the start of a run and record it in every policy file (`evaluate` and `compare_policies` refuse a policy trained on another schema).

**The road observation** (`observation: road`; the legacy vector stays the default). Everything is in the car frame, and nothing is map-specific: no progress, no absolute position, no map id for the actor. A01 with analog steering and car dynamics: 301 actor inputs, 310 in all.

| Group | Feature | Size | Kind | Content |
|---|---|---|---|---|
| car | speed | 1 | cont. | \|velocity\| / 100 m/s |
| car | velocity | 3 | cont. | forward, left, up in the car frame / 100 m/s (lateral velocity = left) |
| car | accel_forward | 1 | cont. | change of forward velocity since the last step, m/s² / 20 |
| car | yaw_rate | 1 | cont. | rad/s / π, + = turning left |
| car | track_angle | 2 | cont. | sin, cos of the car's heading relative to the center line |
| car | center_offset | 1 | cont. | signed distance to the line (+ = left) / max_center_distance_m |
| car | tilt | 3 | cont. | world up in the car frame (forward, left, up): pitch and roll |
| car | angular_velocity, gear, turning_rate | 3 + 1 + 1 | cont. | with `include_car_dynamics` |
| car | wheel_contact, wheel_sliding | 4 + 4 | binary | FL, FR, BL, BR |
| car | rays | 4 | cont. | wall distance 45° out from each wheel / ray_max_m |
| car | action_steer, action_throttle | k + 3k | cont., one-hot | the last k actions (`action_history`, default 4), newest first; binary steering: a one-hot of 9 per action |
| road | road | 32 × 8 | cont. | the road tensor (below) |
| privileged | progress | 1 | cont. | fraction of the line done (critic only) |
| privileged | map | `max_maps` (8) | one-hot | the map's slot (critic only) |

The **road tensor** (`tmnf_rl/env/road.py`) replaces the lookahead points: `road_points` (32) center-line points every `road_spacing_m` (7 m) ahead, 224 m in all (the old 100 m was under 1 s at 120 m/s). Per point, in the car frame (world y is up, so the axes are named): (1-3) the offset to the point, forward, left and up, over the road's extent; (4-5) sin and cos of the line's heading at the point relative to the car's; (6) the line's signed curvature (+ = left), averaged over `curvature_window_m` (5 m) because the racing line is sampled every 0.5 m and its raw curvature is noise; (7-8) the perpendicular distance from the point to the wall on the line's left and right, from the wall map, at most `ray_max_m`. Heading, curvature and wall distances depend only on the line, so they are computed once per line point when the env loads; a step interpolates them at the 32 arc lengths (0.26 ms per observation on A01). There is no distance-along-track feature (constant per index with even spacing), and the overlay's d1-d3 / c1-c3 are covered by the tensor.

**The critic's privileged inputs** come last, so the actor reads a prefix of the observation (`env.actor_size`) and the critic all of it. The map one-hot's slot comes from the run's map table (map name, from the center line's sidecar, → slot), kept in `state.pt` and in every policy file; `EnvConfig.map_slot` carries it to the env.

**Normalization** (`obs_norm` in the PPO config). Running mean and variance of the continuous inputs only (binary and one-hot inputs pass unchanged), applied to both networks as (obs − mean) / std clipped to ±`obs_norm_clip` (5). With `obs_norm_share_road` (default) the road tensor's 32 points share one statistic per road feature, as the Stage 2 convolution shares its weights along the points. The learner merges every batch into the statistics after the update that used it, so the old log-probabilities match what the workers played; the workers receive the statistics with the weights every iteration, which keeps rollouts reproducible. They live in the agent's buffers, hence in `state.pt` and the rollback snapshots, and every exported `.npz` carries them (`norm_mean`, `norm_std`, `norm_clip`), so collectors, `evaluate`, `compare_policies` and `throughput` all apply them. `freeze_obs_norm` stops the updates. The statistics stay fixed during a Phase 4 critic warm-up (frozen actor); a seeded run merges its distillation data before distilling.

**Commands** (8 instances on A01, as in Phase 4):

```
python -m tmnf_rl.tools.train_seeded --config configs/ppo_a01_road.yaml     # runs/stage1/ppo_a01_road-<date>-<time>
python -m tmnf_rl.tools.compare_runs runs/phase4/scratch runs/stage1/ppo_a01_road-<date>-<time> --plot runs/stage1/curves.png
python -m tmnf_rl.tools.compare_policies runs/phase4/scratch runs/stage1/ppo_a01_road-<date>-<time> --episodes 16 --ports 8478 8479 8480 8481 8482 8483 8484 8485
```

`configs/ppo_a01_road.yaml` is `runs/phase4/scratch`'s config (a01_x20, lr 1e-4, clip 0.1, entropy 0.001, 256 × 256) with `env: configs/a01_road.yaml` and `obs_norm: true`, for 5 M steps; `a01_road.yaml` is `a01_x20.yaml` with `observation: road` and `include_progress: false`. To separate the two effects, run it once more with `obs_norm: false`.

#### Stage 2: network and actions

Status: written and tested offline (fake game, 9 tests); timings measured on this laptop. Not yet trained live.

**The road-and-car network** (`network: simba`; `network: mlp` keeps the old one). Separate actor and critic, each with its own copy of:

- road encoder: Conv1D(8 → 64, k3) → ReLU → Conv1D(64 → 64, k3, stride 2) → ReLU → flatten (64 × 14) → Linear 256 → ReLU
- car encoder: Linear(car → 256) → ReLU → Linear(256 → 256) → ReLU; the critic's also reads the privileged inputs (progress, map one-hot)
- concat (512) → LayerNorm → Linear 256
- SimBa trunk: `blocks` (3) pre-LayerNorm residual blocks, x + Linear(1024 → 256)(ReLU(Linear(256 → 1024)(LayerNorm(x)))), then a final LayerNorm
- head: Linear(256 → actions) for the actor, Linear(256 → 1) for the critic

`width` (256), `blocks` (3), `expansion` (4) and `road_channels` (64) are configurable. Initialization: orthogonal (gain √2 before a ReLU, 1 into the residual stream, 0.01 for the actor's head, 1 for the critic's), seeded. On A01 (45 car inputs, 32 × 8 road, 63 actions): **2,048,447 actor and 2,034,817 critic parameters**.

**Two copies of the same weights.** The learner's is torch (`tmnf_rl/ppo/simba.py`), the rollout workers' numpy (`tmnf_rl/nets/simba.py`, torch-free): Conv1D as a matmul over gathered windows, LayerNorm, residual blocks, all float32. Both use one flat parameter vector in a fixed order and torch's layouts, and agree to 2.3e-6 (the test requires 1e-5). Policy files hold the actor as float32 (8 MB) with its spec (`"kind": "simba"`) and normalization; `tmnf_rl.nets.policies.load_policy` / `make_policy` open either network everywhere (collectors, `evaluate`, `compare_policies`, `throughput`). Parallel workers run their BLAS on one thread.

**Measured (2026-11-01):**

| What | Time |
|---|---|
| numpy actor in a worker (no torch loaded), one observation, normalization included | 0.44-0.49 ms |
| the same, a batch of 8 | 2.0 ms |
| one PPO update, 8 × 512 samples, 10 epochs × 4 minibatches, both networks, on the RTX 4070 | 1.0 s |
| the same on the CPU, 4 / 16 threads | 12.1 / 6.2 s |
| the same with the 256 × 256 MLP on the CPU (for comparison) | 1.0 s |

The 1 ms gate per observation is met at the full size, so it stays the default. The games wait during the update (about 1 s per iteration on the GPU, against about 2 s of rollouts at 512 steps per instance), so `device: cuda` (with a CPU fallback and a warning) is set in the Stage 2 configs; `device` defaults to `cpu`, so Phase 2-4 configs are unchanged. The learner moves batches to the device; exports come back to the CPU.

**Actions.** The steering levels are set by `analog_steer_step` (as before), `steer_levels` (an odd count of evenly spaced levels: 21 = step 0.1, 13 = 39 actions) or `steer_values` (an explicit list that includes 0), at most one of them. `compat` compares the resulting action sets, so 0.1 steps and 21 levels count as the same. Level counts are symmetric, so nothing depends on the unverified steering sign.

**Commands** (A/B against runs/phase4/scratch and runs/stage1/road):

```
python -m tmnf_rl.tools.train_seeded --config configs/ppo_a01_simba.yaml --run-dir runs/stage2/simba
python -m tmnf_rl.tools.train_seeded --config configs/ppo_a01_simba_steer13.yaml --run-dir runs/stage2/simba_steer13
python -m tmnf_rl.tools.compare_runs runs/phase4/scratch runs/stage1/road runs/stage2/simba runs/stage2/simba_steer13 --plot runs/stage2/curves.png
```

#### Stage 3: multi-map training and transfer

Status: written and tested offline (fake game with a second track, 12 tests). The savestate check still has to be run live. Not yet trained live.

Intended use (user, 2026-11-01): three different maps in sequence, not variants of A01, in this order (user's final choice): **Level 3** (raised platforms without barriers; drift reward, fall penalty), **TAS Training - SpeedSlide** (slide reward in a 4x4 GT curve, then a jump that only reaches the finish at speedslide speed), then **A01** with the slide reward only in its two speedslide corners. Each stage loads the previous one's checkpoint (transfer). ("A/B" elsewhere in this section means a comparison of two runs, not two maps.) The step-by-step runbook is [train_control.md](train_control.md).

**Savestates mid-race (investigated first).** The plugin saves with `SimulationManager.SaveState().ToArray()` and restores with `RewindToState(SimulationState(bytes))`; TMInterface 2.2.1's API reference lists only the signatures (`RewindToState(state, resetCamera = true)`, `SimulationState.Mode` Simulation or Run) and nothing about velocities. Every rewind so far went to race time 0, where the car is at rest, so a state that loses its velocities would never have shown there. The game instances were closed before a live test could run, so the cause is open. Three candidates: (1) the byte round trip loses part of the dynamic state; (2) the rewind restores it but the game keeps something outside the SimulationState (inputs, engine) that resets on the next tick; (3) the earlier observation came from elsewhere. `python -m tmnf_rl.tools.check_savestate` tells them apart: it drives along the line, saves at speed, drives on as a reference, then rewinds and replays the same inputs two ways, (A) through bytes as training does and (B) through a state kept inside the game (plugin protocol 2: `CSaveSlot` / `CRewindSlot`, never serialized), and compares the speed right after the rewind and the trajectory over the replay. Fixes by outcome: (1) A fails, B passes: keep start states inside the game or use TMInterface's own state files; (2) both drift: restore the missing part (likely the inputs) after the rewind; (3) both pass: nothing to fix. **Turn-entry savestates are not built until A passes.** The plugin change needs `install_plugin`; older plugins still connect (protocol 1 accepted, without slots).

**Per-map settings** (all in the map's env config):

- center line and wall map (required by the road observation); `build_walls` now names the blocks under the line it cannot model, with the number of line cells each covers
- reward zones: `slide_zones_m` (as before) and `center_distance_zones_m` ([from_m, to_m, coef] stretches where coef replaces `center_distance_penalty`)
- the final jump (`final_jump_from_m`, `landing_bonus`, ...), as before
- `start_states` (savestate files) and `start_state_prob`: training rollouts start from one of them with that probability; greedy evaluations always start at the race start, and an episode that started elsewhere never counts as a lap (`EpisodeResult.start_index`)
- `section_marks_m`: the race time at which each mark is first passed (`EpisodeResult.section_times_ms`), for section times in the logs

**Several maps in one run** (`tmnf_rl/ppo/maps.py`, the Phase 4 trainer). The config gives `maps` (label → env config) instead of `env`, and `map_weights` (e.g. `{A01: 6, drift: 2}`; default equal): the ports are handed out in proportion, in the order of `maps` (largest remainder, at least one instance per map). One PPO learner trains on the mixed batch. At the start every map must give the same observation schema (else the run stops; other observation-setting differences only warn). Maps are put on the instances by hand, so every instance of a multi-map run is strict: at connect it compares the game's map uid with its map config's center line and raises `MapMismatchError` on a mismatch, which stops the run naming the instance. The initial agreement check compares the instances of each map among themselves. The critic's map slot comes from the run's table (map key = the center line's map name → slot), saved in `state.pt`.

**Per-map reward scaling** (`reward_scaling`). Each map's rewards are divided by a running estimate of the std of its discounted returns (per instance, the running return restarts with every episode; the statistics, per map key, are merged from every batch before scaling and saved in `state.pt`), so a map with larger rewards does not dominate the batch. Episode returns in the logs stay unscaled.

**Per-map logging.** `map_log.csv`: one row per map per iteration: episodes, completion rate, laps from the race start (best, mean, best so far), section times (mean and best, `;`-separated), return and progress, slide reward and zone slip, greedy episodes and their laps, the reward scale. `best_<label>.npz` per map, with `env_<label>.yaml` next to it so `evaluate` plays it on its map. `log.csv`'s laps and `best.npz` are the first (primary) map's.

**Transfer** (`init_from`: a run directory or its `state.pt`, also `train_seeded --init-from`). A new run starts from the source's weights, normalization statistics, reward scales, map slots (known maps keep their slots, new ones take the lowest free) and PPO optimizer state, as one bundle. The network settings and the observation schema must match (else it stops). `reset_optimizer` and `reset_obs_norm` start those afresh. **Critic warm-up** (`critic_warmup_steps`, `critic_warmup_lr`, `critic_warmup_ev`; Phase 4's warm-up code): the actor frozen, the critic alone trains on the new maps, then PPO resumes with the transferred optimizer state (kept aside during the warm-up). `train_seeded --resume <run> --critic-warmup N` adds one to an existing run. **Frozen encoders** (`freeze_encoders_steps`, road-and-car network): the road and car encoders of both networks take no updates for the first N PPO steps of the run (the warm-up still trains the whole critic).

**Commands** (the curriculum; the tutorial is train_control.md):

```
python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_level3.yaml --run-dir runs/curriculum/1_level3
python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_speedslide.yaml --run-dir runs/curriculum/2_speedslide
python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_a01.yaml --run-dir runs/curriculum/3_a01
```

#### The curriculum's maps, rewards and the input lock (2026-11-01)

Status: written, tested offline (161 tests), and checked live on one instance without training (map loading, the fall check, the wake). Not yet trained.

**The maps.** Center lines from replays the user downloaded: `maps/Level3.npy` (sigN|Miki.hm, 41.06 s, author 41.93 s, 1906.0 m; not exix's faster 40.42 s run, which jumps a 15 m grass gap and skips a U section, a shortcut the user ruled out) and `maps/SpeedSlide.npy` (13.79 s, author 13.92 s, 1346.0 m; the replay's header carries class id 0x2407E000, a later numbering of the replay class, now accepted as an alias). Wall maps from the blocks. SpeedSlide needed the 4x4 GT curve: `GTCurve4Out` floor within 96 m of its corner, `GTCurve4In` beyond 128 m (the 2x2 rule scaled: Out 32 m × (size − 1), In 32 m × size), which meets the straight walls before and after the curve exactly; the two pieces overlap by 2x2 cells, where the floor now needs both pieces' rule (A01 has no overlaps: its wall map is unchanged). `StadiumRamp` counts as floor. Level 3's blocks cannot give its edges: its route cells stack overlapping `StadiumCircuitBase` pieces at y=2 and y=3 in several directions per cell (the car rides at 25.3 m, neither piece's top), and live the car fell off 2.9-4.3 m from the line inside a cell the block model counted as floor. So its wall map is traced from the user's top-view screenshot (`walls_from_image`, `tmnf_rl/env/topview.py`): the image is registered to world coordinates by a similarity fit (8 axis orientations, the 3 largest light regions) that puts the center line and another replay inside the platform's light pixels (1.3226 px/m, 98% of the lines on it), and every non-grass pixel connected to the lines is floor. The platform is an 18.5-20 m strip.

**Drift reward** (`drift_reward_per_s`, `drift_zones_m`, `drift_min_speed_kmh` (100, the user's rule), `drift_min_slip_deg`, `drift_full_slip_deg`, `drift_max_slip_deg`): per second, `drift_reward_per_s` × a share of |slip| that is 0 up to 5°, rises linearly to 1 at 15° and is 0 past 45° (a spin); only at 100 km/h or faster, with a wheel on the ground, inside the zones (none = the whole line). It pays for holding the slip, not for speed gained (a drift loses speed). Level 3: 2 per second, ten zones around the stretches where Miki's replay slides more than 8° (peaks 11-22° at 101-256 km/h, so the speed rule excludes none; the user's own 65 s replay never exceeds 4.1°). Logged as `drift_reward_mean` (log.csv, map_log.csv) and `drift D` on the console.

**Fall check** (`fall_drop_m`, `fall_window_m`, `fall_penalty`; user's request): a car more than `fall_drop_m` below the lowest center-line point within `fall_window_m` of its progress has fallen: the episode ends ("fell", counted as `ends_fell`) with `-fall_penalty`. Height only, so it needs no wall model; the window keeps a line that drops from raising false alarms. Level 3 and SpeedSlide: 5 m, 30 m, 10 (the finish bonus). Live: the hand-written controller fell off Level 3 at 44-53 m and the episode ended "fell" with reward -9.9; on SpeedSlide a jump short of the finish ended the same way (-9.7).

**Wall-contact penalty** (`wall_contact_penalty`, `wall_contact_zones_m`; user's request, 2026-11-03): every step on which the game reports the car touching a wall (`HasAnyLateralContact`, already in the state block; in the air too) inside the zones (none = the whole line) costs `wall_contact_penalty`; the stall refund never gives it back. Each contact onset is logged anywhere on the line (`wall_hits_mean`, `wall_penalty_mean`, `evaluate`'s `wall contact at ... m`). A01 (`configs/ppo_curriculum_a01_walls.yaml`, from map 2's network): 5 per step (the user's value) on the descent, 405-605 m, where `runs/curriculum/3_a01_slide` kept hitting the left wall (the line passes 2.5-3 m from it at 470-545 m). Unverified live: whether a hard landing also reports lateral contact. Live (`runs/curriculum/3_a01_walls`, 1.4 M steps): ~1.5 contacts and 10-15 of penalty per episode throughout, no change. Next, the user's design (`configs/ppo_curriculum_a01_wall_end.yaml`): `wall_contact_ends` (a contact in a zone ends the episode, terminated, reason "wall", `ends_wall`; GAE carries the penalty and the lost rest of the lap back to the steps before it) and `wall_contact_refund_penalties` (that ending gives back the episode's per-step time and center-distance penalties).

**The input lock after TMInterface's `map` command** (found live, 2026-11-01). After the env loaded SpeedSlide by command, the car ignored every input (the game's InputGas stayed 0 with accelerate held); Level 3, loaded by command afterwards, did the same, while the other instance (A01, loaded by hand) drove. This is the lock seen on launched instances in the fourth ES run (they get their map by command). A click on the game window ends it, but only while the game runs on its own: posted while the plugin holds the game in lockstep, it has no effect. So `launcher.wake_inputs(port)` finds the game listening on the port (psutil), posts an activate and a click message to its window (no cursor movement, no focus change), and `TMNFEnv` uses it twice: after a map load it disconnects, wakes, waits 1 s and reconnects; and when accelerate has been sent for 10 steps in a row with InputGas 0, it wakes and raises a `TMIError` (the collectors start a new episode); if that happens again before any input got through, `InputsIgnoredError` stops the run (`train_seeded` says to click the window and resume).

#### Beyond

- A02–A05, then the B series
- Test on maps **held out from training** to see whether the policy generalizes
- This is where the track lookahead (instead of a progress input) pays for itself
- **Possible extension:** a privileged teacher distilled into a vision-only student

---

## 5. Repository Layout

```
tmnf-ai/
├── plugin/         # TMInterface 2 AngelScript bridge (TMRLBridge.as)
├── tmnf_rl/
│   ├── env/        # bridge client, gym wrapper, centerline tools, baseline controller
│   ├── tools/      # probe, record_centerline, check_determinism, benchmark, launch
│   ├── es/         # OpenAI-ES, CMA-ES, worker pool          (Phase 1)
│   ├── ppo/        # PPO, ES-seeded PPO                       (Phase 2, 4)
│   ├── nets/       # numpy policies (MLP, road-and-car network), normalization  (Phase 5)
│   └── eval/       # deterministic lap-time eval, replay export
├── maps/           # centerline .npy files
├── configs/
└── tests/          # offline tests against a fake game
```

---

## 6. Constraints and Pitfalls

- **Windows only:** TMNF and TMInterface are Windows software, so training happens on the laptop. Running it on an HPC cluster would mean fighting Wine; not worth it.
- **CPU and game throughput are the bottleneck**, not the GPU. The networks are small.
- **Speed-up vs. control rate:** log the actual tick interval from day one.
- **Reward hacking:** expect it, and watch replays regularly.
- **Map memorization:** remove progress from the observations once you move past single-map training.

---

## 7. Metrics to Track

- Lap time (deterministic evaluation)
- Completion rate
- Environment steps and real time needed to reach the first finish
- ES vs. PPO sample efficiency curves
- Performance on held-out maps (Phase 5)
