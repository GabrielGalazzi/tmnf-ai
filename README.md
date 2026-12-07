# tmnf-ai

An attempt to train an AI to beat simple maps in Trackmania Nations Forever.
The full roadmap is in [tmnf-rl-plan.md](tmnf-rl-plan.md). This repository
currently covers **Phase 0 (infrastructure)**, **Phase 1 (evolution
strategies on a toy map)**, **Phase 2 (PPO on the same map, compared with
ES)**, PPO on A01 (Phase 3) and **Phase 4 (PPO seeded with an ES policy,
against PPO from scratch)**.

## How it talks to the game

TMInterface 2.x (loaded through TMLoader/ModLoader) no longer works with the
old `tminterface` Python package. Instead, a small AngelScript plugin,
[plugin/TMRLBridge.as](plugin/TMRLBridge.as), opens a local TCP socket and
Python connects to it.

The link is **lockstep**: on every control tick (default every 50 ms of race
time) the plugin pauses the game, sends the car state and waits until Python
answers with the next inputs. Control timing is therefore exact in game time
at any speed-up; a slow Python step only lowers throughput. Episodes start by
rewinding to a savestate taken at race time 0, so runs replay exactly.

```
tmnf_rl/env/     bridge client, Gymnasium env, center line, observation, baseline controller
tmnf_rl/es/      MLP policy, OpenAI-ES, sep-CMA-ES, worker pool, training loop (Phase 1)
tmnf_rl/ppo/     PPO: rollout workers, actor-critic (torch), training loop (Phase 2); ES-seeded PPO (Phase 4)
tmnf_rl/eval/    episode rollout, input-script export, side-by-side deterministic evaluation
tmnf_rl/nets/    numpy policies for the rollout workers (road-and-car network), input normalization
tmnf_rl/tools/   command-line tools (below)
plugin/          TMInterface plugin
configs/         environment configs (YAML, fields of EnvConfig)
maps/            recorded center lines (.npy + .json)
tests/           offline tests against a fake game speaking the same protocol
```

## Setup

Requirements: Windows, TMNF with TMInterface 2.x via TMLoader, Python 3.10+.

```powershell
python -m pip install -e ".[dev,ppo]"  # numpy, gymnasium, psutil, pyyaml, pytest; torch, matplotlib
python -m pytest                        # offline tests, no game needed
python -m pytest -m slow                # ES and PPO learning to drive the fake track (about 40 s)
python -m tmnf_rl.tools.install_plugin  # copies the plugin to Documents\TMInterface\Plugins
```

Start the game through TMLoader with TMInterface enabled. The TMInterface
console should print `TMRL Bridge: listening on 127.0.0.1:8478`.

## Phase 0 checklist

Run everything from the repository root.

1. **Probe the game.** Load any map that starts with a straight, then:

   ```powershell
   python -m tmnf_rl.tools.probe
   ```

   It restarts the race, drives for a few seconds and checks the frame
   conventions, rewinding and replay determinism. If a convention check
   fails, it names the constant to flip in `tmnf_rl/env/geometry.py`.

2. **Build the toy map** in the editor (a straight plus one 90° turn). It is
   saved as `My Challenges/90 degree test track`, the name `configs/toy90.yaml`
   expects.

3. **Make its center line**, either by driving one lap yourself:

   ```powershell
   python -m tmnf_rl.tools.record_centerline --out maps/toy90.npy --map "Challenges/My Challenges/90 degree test track.Challenge.Gbx"
   ```

   (restarting the race clears the recording; add `--smooth 5` if the line
   looks wobbly), or from a replay of a finished run, with no game needed:

   ```powershell
   python -m tmnf_rl.tools.centerline_from_replay "path\to\Run.Replay.Gbx" --out maps/toy90.npy
   ```

   The replay's ghost is sampled every 100 ms; the line follows it from the
   start to the finish through a spline fitted to the recorded speed. Replays
   with respawns are rejected. `maps/A01-Race.npy` was made this way from
   `Example_replay.gbx` (a 23.77 s run). `configs/a01.yaml` uses
   `maps/A01-Race-ground.npy`, the same line with the final jump lowered onto
   the road (see `maps/README.md`).

4. **Check determinism:**

   ```powershell
   python -m tmnf_rl.tools.check_determinism --config configs/toy90.yaml
   ```

   With `--noise` it checks instead that the first-step steering offset
   (`first_steer_noise`, see Phase 1) changes the run.

5. **Drive a lap with the hand-written controller** (the Phase 0 exit test):

   ```powershell
   python -m tmnf_rl.tools.drive_baseline --config configs/toy90.yaml --speed 1
   ```

   Tune `--corner-speed` and `--max-speed` if it crashes or is too timid.

6. **Measure throughput.** This sets the compute budget for Phase 1:

   ```powershell
   python -m tmnf_rl.tools.benchmark --config configs/toy90.yaml --speeds 1 10 50 100
   ```

   `steps/s` is environment steps per second, `sim x` the achieved speed-up,
   and `anomalies` the number of control ticks whose race-time spacing was
   not exactly `step_ms` (it should be 0).

7. **Parallel instances:**

   ```powershell
   python -m tmnf_rl.tools.launch --n 4 --base-port 8478
   python -m tmnf_rl.tools.benchmark --config configs/toy90.yaml --ports 8478 8479 8480 8481
   ```

   `launch` moves each window into a fixed layout (`launcher.WINDOW_SLOTS`, set for a
   2560x1600 screen at 150% scaling): `--no-arrange` leaves them where the game opens them, and
   `--arrange` (with `--n`/`--base-port`) only arranges games that already run.

   Run the game windowed (a minimized game stops), and set `autologin` in the
   config (`"1"` = first profile in the list). Without it every new instance
   stops at TMInterface's "Stay offline" notice and never loads the map.
   TMInterface reads `autologin` at start-up from `builtin.txt`, so it takes
   effect from the launch after the trainer first sets it.

## Phase 1: evolution strategies

Step-by-step tutorial for the toy map, from a fresh game start to a finished
policy: [how-to-run-phase-1.md](how-to-run-phase-1.md).

Finish the Phase 0 checklist on the toy map first: its center line
(`maps/toy90.npy`), the determinism check and the benchmark, which tells you
how fast a generation will be.

The policy is a small MLP (53 → 64 → 64 → 9, 8201 weights, tanh) in numpy.
It takes the argmax of its outputs, so a policy plays the same way every time,
and since the game is deterministic too, one episode per candidate gives an
exact score. The score is the episode return. To keep the episodes from all
replaying one path, the env adds a random offset of up to ±0.009 % of full
lock to the first step's steering (`first_steer_noise`). All candidates of a
generation share one offset, so their scores stay comparable, and every
generation draws a new one.

The reward is 0.1 per metre of progress along the center line, −0.01 per
step, −0.05 per step at 20 m from the line (scaled down closer to it), and a
finish bonus. If the car stops making progress, the penalties of the stall
are given back when the episode ends. Without these two, driving straight off
the track at the turn earned progress for distance covered while leaving the
line, and it cost less than turning or braking and then stopping.

1. **Train with OpenAI-ES** (mirrored Gaussian perturbations, centered ranks,
   Adam; population 48):

   ```powershell
   python -m tmnf_rl.tools.train_es --config configs/es_toy90.yaml
   python -m tmnf_rl.tools.train_es --config configs/es_toy90.yaml --ports 8478 8479 8480 8481
   ```

   With several ports each game instance gets a worker process, and before the
   first generation the trainer checks that all instances play the same policy
   identically. Every generation prints one line, e.g. this one from the fake
   track used by the tests:

   ```
   gen 14/60 | return max 54.41 mean 37.78 | finished 20/32 | same actions 3% | sigma 0.02 | center 54.22 (finished in 8.52 s) | best lap 8.34 s | 2.7 s, 1799 steps/s, eta 1m37s
   ```

   `center` is the unperturbed policy, the one ES actually converges to;
   "finished" counts the population members that finished. `same actions` is
   the share of candidates that drove exactly alike. When it reaches 50 %, the
   mutations no longer change what the car does, and `sigma` (the mutation
   strength) grows 1.5× per generation up to `sigma_max`, then shrinks back
   once the candidates differ again.

2. **Stop and resume at will.** The state is saved after every generation:

   ```powershell
   python -m tmnf_rl.tools.train_es --resume runs/es_toy90-20261030-101500
   python -m tmnf_rl.tools.train_es --resume runs/es_toy90-20261030-101500 --generations 800   # extend
   ```

   A resumed run continues exactly where it stopped: the same candidates and
   the same scores as an uninterrupted run.

3. **Watch and evaluate a policy.** Watch replays for reward hacking:

   ```powershell
   python -m tmnf_rl.tools.evaluate runs/<run>/best.npz --speed 1
   python -m tmnf_rl.tools.evaluate runs/<run>/center.npz --perturbed 20
   ```

   The clean run should be identical to the episode recorded in training.
   `--perturbed N` opens N runs with up to 20 random actions before the
   policy takes over. Training always starts from the same state, so this is
   the real test of "reliably finishes" (the Phase 1 exit criterion).
   `--export-inputs run.txt` writes the run as a TMInterface input script.

4. **Compare with CMA-ES:**

   ```powershell
   python -m tmnf_rl.tools.train_es --config configs/cmaes_toy90.yaml --ports 8478 8479 8480 8481
   ```

   This is *separable* CMA-ES (diagonal covariance). Full CMA-ES would need
   a 7689 × 7689 covariance matrix and its eigendecomposition every
   generation, which is too slow at this size.

Each run directory under `runs/` holds `log.csv` (one row per generation:
returns, finishes, lap times, env steps, wall time, optimizer statistics),
`best.npz` (the best episode so far, with its actions), `center.npz` (the
latest unperturbed policy) plus a copy every 25 generations, the configs as
used, and `state.pkl` for resuming. To train on another map, pass
`--env configs/a01.yaml`. ES settings are the fields of
[tmnf_rl/es/config.py](tmnf_rl/es/config.py).

## Phase 2: PPO

Step-by-step tutorial, including the comparison with your ES run:
[how-to-run-phase-2.md](how-to-run-phase-2.md).

Same env config, observations, actions, reward and network as Phase 1, so
the comparison is fair: the actor is the 53 → 64 → 64 → 9 MLP, and with the
same seed it starts from the same weights as an ES run. A critic with the
same hidden layers estimates values. Each iteration every game instance plays
512 steps of the stochastic policy (actions sampled from the softmax), the
learner computes GAE advantages (normalized over the batch) and makes 10
passes of clipped PPO updates. The entropy bonus starts at 0.02 and fades to
0.002 over the first million steps, so the policy keeps exploring early on.
Every 5 iterations each instance plays one greedy episode (argmax actions,
the policy as deployed), the counterpart of the ES center.

1. **Train** (torch on the CPU; the rollout workers run the actor in numpy):

   ```powershell
   python -m tmnf_rl.tools.train_ppo --config configs/ppo_toy90.yaml --ports 8478 8479 8480 8481
   python -m tmnf_rl.tools.train_ppo --resume runs/ppo_toy90-20261031-101500            # continue
   python -m tmnf_rl.tools.train_ppo --resume runs/ppo_toy90-20261031-101500 --total-steps 5000000
   ```

   The run directory holds `log.csv` (one row per iteration), `best.npz` (the
   best greedy episode), `policy.npz` plus a copy every 25 iterations, the
   configs and `state.pt`. The policies use the ES `.npz` format, so
   `evaluate` works on them unchanged. A resumed run keeps its weights,
   optimizer and seeds, but the training episodes in progress start over.

2. **Compare with ES** (sample efficiency, wall time, lap times; `--plot`
   draws the curves):

   ```powershell
   python -m tmnf_rl.tools.compare_runs runs/es_toy90-20261030-185734 runs/ppo_toy90-20261031-101500 --plot runs/es_vs_ppo.png
   ```

PPO settings are the fields of [tmnf_rl/ppo/config.py](tmnf_rl/ppo/config.py).

## Phase 5: new observation, network, several maps

The road observation (`configs/a01_road.yaml`), the road-and-car network
with its learner on the GPU (`network: simba`, `device: cuda`), steering by
level count (`steer_levels`), training on several maps at once (`maps`,
`map_weights`), per-map reward scaling, and transfer of a trained network to
other maps (`init_from`). Design and measurements: [tmnf-rl-plan.md](tmnf-rl-plan.md),
Phase 5. Step by step, the three-map curriculum (Level 3 with a drift
reward and a fall penalty, TAS Training - SpeedSlide with the slide reward,
then A01): [train_control.md](train_control.md).

```
python -m tmnf_rl.tools.check_savestate --config configs/a01_road.yaml --port 8478   # once, before start states
python -m tmnf_rl.tools.train_seeded --config configs/ppo_a01_simba.yaml --run-dir runs/stage2/simba
python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_level3.yaml --run-dir runs/curriculum/1_level3
python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_speedslide.yaml --run-dir runs/curriculum/2_speedslide
python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_a01.yaml --run-dir runs/curriculum/3_a01
```

## A3C and TD3

Two more learners on PPO's environment, observation and networks
([tmnf_rl/asyncrl/](tmnf_rl/asyncrl/__init__.py)). Both are asynchronous:
every game instance plays on its own in a worker process while one learner
trains on what arrives, so no instance waits for the slowest one, and the
games keep running during the updates.

- **A3C** (`train_a3c`): each instance plays the stochastic policy for
  `n_steps` (32) steps and sends the segment; the learner makes one
  advantage actor-critic step on it at once (n-step returns, or GAE with
  `gae_lambda` < 1; RMSprop by default) and that instance plays the new
  weights next. The actor and critic are PPO's, and so are the policy files
  and `state.pt`.
- **TD3** (`train_td3`): a deterministic actor with two outputs, steering and
  throttle in [-1, 1], mapped onto the env's discrete actions (the nearest
  steering level; accelerate above +1/3, brake below -1/3, coast between),
  so the env and the observation stay PPO's. Twin Q critics (PPO's critic
  network, with the action as extra inputs), target networks, delayed actor
  updates, target policy smoothing and a replay buffer (saved to
  `replay.npz` when the run stops). `updates_per_step` keeps the learner and
  the instances in step.

The A01 configs copy `configs/ppo_a01_fresh_speedslide.yaml` (env, rewards,
reward scaling, road-and-car network, normalization, seed, budget) and put
the runs in its group, so `compare_runs --group runs/a01_fresh` and
`plot_group` show the three side by side. `evaluate` and `compare_policies`
play the policies like any other. The A3C config's learner runs on the
CPU and the TD3 config's on the GPU (`device: cuda`). The games render on
the same GPU while these learners train, so the GPU is not always the
faster one: with 8 games idling in races, a TD3 update took 277 ms on the
RTX 4070 and 174 ms on 4 CPU threads. `--device cpu` or `--device cuda`
overrides the config, also with `--resume`. With several instances a run
is not reproducible (segments arrive in the games' order).

```powershell
python -m tmnf_rl.tools.train_a3c --config configs/a3c_a01_fresh_speedslide.yaml --run-dir runs/a01_fresh/a3c
python -m tmnf_rl.tools.train_td3 --config configs/td3_a01_fresh_speedslide.yaml --run-dir runs/a01_fresh/td3
python -m tmnf_rl.tools.train_td3 --resume runs/a01_fresh/td3 --total-steps 20000000
python -m tmnf_rl.tools.train_td3 --resume runs/a01_fresh/td3 --device cuda
python -m tmnf_rl.tools.compare_runs --group runs/a01_fresh --plot runs/a01_fresh/curves.png
```

Settings are the fields of `A3CConfig` and `TD3Config` in
[tmnf_rl/asyncrl/config.py](tmnf_rl/asyncrl/config.py).

## Phase 4: ES-seeded PPO

The design, the handoff steps and the exact commands are in
[tmnf-rl-plan.md](tmnf-rl-plan.md) (Phase 4). In short: ES on A01
(`configs/es_a01.yaml`, capped by generations and wall time) finds a policy
that finishes. The seed plays with a little epsilon noise, and every state it
visits is labelled with its action (the loader refuses a seed whose
observation differs). A new 256 × 256 actor learns those labels by
label-smoothed cross-entropy, at a configurable target entropy. A new critic
is then warmed up with the actor frozen, and PPO runs with small steps and a
decaying KL pull toward the distilled actor, while a guard watches the
completion rate. Two controls run from scratch: the same PPO with the same
step budget, and Phase 3's PPO with the seeded run's whole budget, ES
included. `compare_runs` reports the runs at equal PPO-phase steps and at
equal total steps.

```powershell
python -m tmnf_rl.tools.throughput --config configs/a01.yaml --ports 8478 8479 8480 8481 8482 8483 8484 8485 --counts 6 8
python -m tmnf_rl.tools.train_es --config configs/es_a01.yaml --run-dir runs/phase4/es_a01
python -m tmnf_rl.tools.train_seeded --config configs/phase4_seeded.yaml
python -m tmnf_rl.tools.train_seeded --config configs/phase4_scratch.yaml
python -m tmnf_rl.tools.train_seeded --config configs/phase4_scratch_phase3.yaml
python -m tmnf_rl.tools.compare_runs --group runs/phase4 --plot runs/phase4/curves.png
python -m tmnf_rl.tools.plot_group runs/phase4 --es-offset
python -m tmnf_rl.tools.compare_policies runs/phase4/es_a01/center.npz runs/phase4/phase4_seeded-<date>-<time> runs/phase4/phase4_scratch-<date>-<time> --ports 8478 8479 8480 8481 8482 8483 8484 8485
```

Settings are the fields of `Phase4Config` in
[tmnf_rl/ppo/config.py](tmnf_rl/ppo/config.py).

## Using the environment

```python
from tmnf_rl.env import TMNFEnv, PursuitController

env = TMNFEnv("configs/toy90.yaml")
obs, info = env.reset()
policy = PursuitController(env.obs_builder)
while True:
    obs, reward, terminated, truncated, info = env.step(policy(obs))
    if terminated or truncated:
        break
print(info["reason"], info["finish_time_ms"])
```

- Actions: `Discrete(9)`, {left, straight, right} × {accelerate, coast, brake}.
  With `analog_steer_step` (e.g. 0.1, on in `configs/a01.yaml`) the steering
  goes through the analog input instead, from full left to full right in that
  step: 21 levels × 3 = `Discrete(63)` (`env.actions` describes the set).
- Observation: see the table in [tmnf_rl/env/observation.py](tmnf_rl/env/observation.py)
  (45 values with the default 10 lookahead points; `include_car_dynamics` adds
  8: tilt, angular velocity, gear, turning rate; `walls` adds 4 rays; analog
  steering replaces the 9-value previous-action one-hot with 4 values).
  `observation: road` (needs `walls`; `configs/a01_road.yaml`) switches to
  the road observation instead: car features in the car frame, the last 4
  actions, a road tensor of 32 center-line points every 7 m ahead with 8
  features each, and the critic's progress and map one-hot last
  ([tmnf_rl/env/schema.py](tmnf_rl/env/schema.py) defines both; the
  trainers print the schema at the start of a run). PPO's `obs_norm`
  normalizes the continuous inputs by running statistics.
- Reward: `0.1` per metre of center-line progress, `-0.01` per step, a finish
  bonus that grows with time to spare. Sliding is not penalized.
- Episodes end on finish, off track (more than 20 m from the line), no
  progress for 2 s, or the time limit (truncation).
- `reset(options={"start_state": env.save_state()})` starts from any
  savestate. A car rewound to a mid-race savestate does not start with its
  speed, though, so this does not give a savestate curriculum.
- `make_vec_env(config, ports)` gives a Gymnasium `AsyncVectorEnv` over
  several game instances.
