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
