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

Pick one:

**Option A: Population-based training (PBT)**
- Run 4–8 PPO agents
- Periodically, the worst agents copy the weights of the best and perturb their own hyperparameters
- The evolution happens across the population while PPO does the learning

**Option B: ES-seeded PPO**
- Use ES to find a policy that finishes the map (global exploration)
- Refine it with PPO for lap time (precise fine-tuning)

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
│   ├── ppo/        # PPO + PBT controller                     (Phase 2, 4)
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
