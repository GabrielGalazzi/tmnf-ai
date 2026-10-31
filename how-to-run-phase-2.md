# How to run Phase 2 on the toy map

This walks you through training the same policy with PPO on the toy map, then
comparing it with your Phase 1 ES run.

- **Map:** `90 degree test track`, as in Phase 1.
- **Fair comparison:** PPO uses the same env config (`configs/toy90.yaml`), so
  the same observations, actions, reward and steering noise. It also uses the
  same network (53 → 64 → 64 → 9, tanh), starting from the same initial
  weights as an ES run with the same seed. ES runs made before 2026-10-31
  (such as `runs/es_toy90-20261030-185734`) had 45 inputs, without the car
  dynamics (tilt, angular velocity, gear, turning rate). For a strict
  comparison with one of those, add `include_car_dynamics: false` under
  `env_overrides` in `configs/ppo_toy90.yaml`.
- **Goal:** a PPO policy that reliably finishes, plus the head-to-head numbers:
  environment steps to the first finish, wall time, and lap time.
- **Prerequisite:** Phase 1 done: game instances that launch windowed with
  `autologin`, and a finished ES run to compare against (for example
  `runs/es_toy90-20261030-185734`).

Run every command from the repository root in PowerShell:

```powershell
cd C:\Users\gabri\Documents\TMNF_AI\tmnf-ai
```

Time estimate:

| Steps | Time |
|---|---|
| 1, start the games | about 5 minutes |
| 2, PPO training | about 1–1.5 hours for 3 M steps on 4 instances at 10× speed (the ES run managed about 800 steps/s; the trainer prints a real ETA every iteration) |
| 4–5, evaluate and compare | about 10 minutes |

---

## How PPO differs from ES here

ES scores whole episodes of slightly perturbed copies of the policy and moves
toward the better ones. PPO learns from every single step instead:

- The policy is **stochastic during training**: it samples each action from
  the probabilities its outputs give (softmax), so it explores by itself
  instead of through weight noise.
- A second network, the **critic**, learns to predict how much reward is
  still to come from each state. Comparing what actually happened with that
  prediction tells PPO which actions were better than expected (the
  "advantage"). The advantages are normalized over each batch.
- Each **iteration**, every game instance plays 512 steps (25.6 s of race
  time). An episode that is still running when the iteration ends carries on
  in the next one. The 2048 steps (with 4 instances) then serve for 10 passes
  of small, clipped updates.
- An **entropy bonus** rewards the policy for keeping its options open. It
  starts high (0.02) and fades to 0.002 over the first million steps, as the
  plan asks.
- The policy you deploy is **greedy**: it always takes its most likely action,
  exactly like the ES policy. Every 5 iterations each instance plays one
  greedy episode, which is the PPO counterpart of the ES center evaluation.
  Each instance gets its own steering offset, so 4/4 greedy finishes means it
  finished from 4 different starts.

The trained actor is saved in the same `.npz` format as ES policies, so
`evaluate` works on it unchanged.

## 1. Start the game instances

Same as Phase 1, step 8: one instance per port, **windowed and never
minimized**, each in the main menu or already on the toy map.

```powershell
python -m tmnf_rl.tools.launch --n 4
```

Use the same number of instances and the same `game_speed` as your ES run, or
the wall-time comparison will not be fair. Make sure no other tool (an ES run,
`evaluate`) is connected: each instance serves one connection at a time.

## 2. Train with PPO

```powershell
python -m tmnf_rl.tools.train_ppo --config configs/ppo_toy90.yaml --ports 8478 8479 8480 8481
```

It creates a run directory such as `runs/ppo_toy90-20261031-101500` and prints
the setup:

```
ppo, 512 steps x 4 instance(s) = 2048 per iteration, 8201 policy parameters (53 -> 64 -> 64 -> 9), port(s) 8478 8479 8480 8481
```

As in Phase 1, it first checks that all instances play the initial policy
identically (`all 4 game instances agree ...`). If they **disagree**, stop
with Ctrl+C and make the instances identical.

Then you get one line per iteration, about every 3 seconds:

```
iter 120 | steps 245760/3000000 | 17 episodes: return mean 31.40 max 41.02, finished 9 (off_track 6, no_progress 2) | greedy 40.85 (4/4 finished, 6.91 s) | entropy 1.21 (coef 0.0156) | kl 0.0081 clip 0.09 ev 0.88 | best lap 6.88 s | 2.9 s, 712 steps/s, eta 1h04m
```

(That line is made up to show the format; your numbers will differ.) The parts are:

- `steps`: training steps so far, out of `total_steps`.
- `17 episodes: ...`: the training episodes that ended during this
  iteration, with their return, how many finished, and in brackets how the
  others ended: `off_track` (too far from the line), `no_progress` (less than
  1 m in 2 s, e.g. after a crash), `time_limit`, `left_race`. The policy
  samples its actions here, so these are noisier than the greedy ones.
- `greedy`: shown every 5th iteration. The mean return of the greedy
  episodes, how many of the 4 finished, and the fastest lap. **This is the
  policy that matters**, the counterpart of the ES `center`.
- `entropy`: how spread out the action probabilities are. 2.20 means all 9
  actions are equally likely (the start), 0 means the policy always picks the
  same action. It falls as the policy becomes sure of itself. `coef` is the
  current weight of the entropy bonus.
- `kl`: how far one update moved the policy. 0.005–0.03 is typical.
- `clip`: the share of samples where the update hit PPO's clipping limit.
  0.05–0.2 is typical.
- `ev`: explained variance, how well the critic predicts the returns: 1 is
  perfect, 0 is no better than guessing the average. Negative values in the
  first iterations are normal.
- `best lap`: the fastest finish of any episode so far, training or greedy.

The scores mean the same as in Phase 1 (same reward): a car that never moves
scores -0.41, straight off the track at the turn about 9, a finish about 40.
A run whose training episodes all score -0.41 with `no_progress` has learned
to stay at the start (reversing, say): stop it and report it.

**What to expect:**
1. At first the policy picks its actions almost at random, so it accelerates
   only a third of the time. Most episodes end with no progress, scoring
   about 0.
2. Within some tens of iterations it learns to accelerate, and episodes end
   at the turn instead (returns around 9–10).
3. Training episodes start to finish, then the greedy ones do.
4. After that the lap time keeps improving, helped by the entropy bonus
   fading.

On the offline fake track, training episodes first finished after about
14,000 steps and the greedy policy after about 16,000. ES needed about
75,000 there. The fake track is far easier than the real game, so treat that
as a sign that PPO works, not as a prediction.

**Stopping early.** To stop once the greedy policy reliably finishes, set this
in `configs/ppo_toy90.yaml`:

```yaml
stop_after_finishes: 10   # stop after 10 evaluations in a row where every greedy episode finished
```

For the comparison, it is better to run both algorithms on the same budget:
the default 3 M steps is close to the 3.4 M of the 500-generation ES run.

Do not type into the game windows while training runs.

## 3. Stop, resume, extend

- **Stop:** press Ctrl+C once. The workers finish their current rollout (a few
  seconds), and the trainer prints
  `interrupted during iteration N; continue with --resume runs/...`.
- **Resume:** everything is saved after every iteration:

  ```powershell
  python -m tmnf_rl.tools.train_ppo --resume runs/ppo_toy90-20261031-101500 --ports 8478 8479 8480 8481
  ```

  It continues with the same networks, optimizer state and seeds. Unlike ES,
  the training episodes that were in progress start over. So a resumed run is
  not step-for-step identical to an uninterrupted one, but it is just as
  valid.
- **Extend** a finished run:

  ```powershell
  python -m tmnf_rl.tools.train_ppo --resume runs/ppo_toy90-20261031-101500 --total-steps 5000000 --ports 8478 8479 8480 8481
  ```

- **If a game instance crashes:** the worker logs
  `lost the game on port N (...); starting a new episode` and carries on with a
  new episode, up to two times per iteration. If the instance is really gone,
  training stops with an error naming the port. Restart that instance, then
  resume.

What each run directory holds:

| File | Content |
|---|---|
| `log.csv` | One row per iteration: training episodes (with `ends_off_track`, `ends_no_progress`, ... and `end_progress_mean`, the average share of the line reached), greedy results, lap times, env steps, wall time, entropy, KL, losses. Opens in Excel. |
| `best.npz` | The policy of the best greedy episode so far, with that episode's result and actions. |
| `policy.npz` | The latest policy. |
| `policy_i0025.npz`, ... | A copy every 25 iterations. |
| `ppo_config.yaml`, `env_config.yaml` | The configs as used. |
| `state.pt` | Actor, critic, optimizer and counters, for `--resume`. |

## 4. Watch and evaluate the result

The same tool as in Phase 1, on a free instance (or after training):

```powershell
python -m tmnf_rl.tools.evaluate runs/ppo_toy90-20261031-101500/best.npz --speed 1
python -m tmnf_rl.tools.evaluate runs/ppo_toy90-20261031-101500/policy.npz --perturbed 20
```

The first should print `identical to the episode recorded in training`: it
replays the greedy episode with its steering offset. Watch it for reward
hacking, as in Phase 1. The second is the reliability test: 20 runs that each
open with up to 1 s of random driving. PPO trained on a stochastic policy, so
it has seen more varied states than ES and may do better here. That is worth
noting in the comparison.

## 5. Compare with ES

```powershell
python -m tmnf_rl.tools.compare_runs runs/es_toy90-20261030-185734 runs/ppo_toy90-20261031-101500 --plot runs/es_vs_ppo.png
```

It prints one column per run:

```
run                     es_toy90-20261030-185734   ppo_toy90-20261031-101500
algorithm               openai_es                  ppo
env steps               3,395,425                  ...
wall time               1h10m                      ...
steps/s                 798                        ...
first finish            3,001 steps, 0m04s         ...
first deployed finish   226,588 steps, 4m46s       ...
  its lap               6.82 s                     ...
best lap, any episode   6.72 s                     ...
best lap, deployed      6.73 s                     ...
last lap, deployed      6.75 s                     ...
```

(The ES column is your real run; the PPO column fills in once it has run.)

- **env steps** counts every step the game simulated: training plus the
  evaluations of the deployed policy (the ES center, the PPO greedy episodes).
- **first finish:** the first episode of any kind that finished. For ES that
  can be a lucky random candidate (yours finished in generation 0).
- **first deployed finish:** the first evaluation in which the deployed policy
  finished: for ES the center's episode, for PPO all 4 greedy episodes. This
  is the sample-efficiency number from the plan. The PPO definition is the
  stricter of the two (4 starts instead of 1), so any lead PPO shows here is
  real.
- **best lap / last lap, deployed:** the final lap time, the third number the
  plan asks for. For PPO it is the fastest of the greedy episodes.

`--plot` writes four charts: the deployed policy's return (top) and its
fastest lap so far (bottom), against environment steps (left) and wall time
(right).

Before drawing conclusions, check that both run directories have the same
`env_config.yaml` (apart from `port`). If you changed `configs/toy90.yaml`
after the ES run, the two did not train on the same problem.

## 6. The same on A01

`configs/ppo_a01.yaml` uses the same PPO settings on A01-Race with a larger
network, and the env config `configs/a01.yaml`. Its center line,
`maps/A01-Race-ground.npy` (2200 m), is the racing line of a 23.77 s run
(`Example_replay.gbx`; the `A01_center_line.gbx` ghost is the same file).
That run flies from the checkpoint ring to the finish, so after the ring the
line's height was lowered onto the ramp and the platform; see
`maps/README.md`. What changes:

- **Load the map by hand.** `a01.yaml` has no `map`, so the env uses whatever
  map is loaded. Start each instance as in step 1, then in every window start
  A01-Race from the campaign menu and leave it in the race. An instance on
  another map or in the menus makes the trainer wait and time out.
- **Train:**

  ```powershell
  python -m tmnf_rl.tools.train_ppo --config configs/ppo_a01.yaml --ports 8478 8479 8480 8481
  ```

  The run directory is `runs/ppo_a01-<date>-<time>`; stop, resume and
  evaluate it as in steps 3 and 4.
- **Budget:** 10 M steps, about 3.5 hours at 800 steps/s, with the entropy
  bonus fading over the first 3 M. Extend with `--resume ... --total-steps`.
- **Larger network:** 256 × 256 hidden units for the actor and the critic
  (96,000 actor parameters with analog steering, about twelve times the toy
  network). The update after each
  iteration then takes about 0.5 s on 4 learner threads (`torch_threads`)
  instead of 0.25 s, so expect about 10% fewer steps per second.
- **Wall rays:** four more observations, one ray from each wheel at 45°
  outward (front wheels forward-left and forward-right, rear wheels
  back-left and back-right), giving the distance to the nearest wall up to
  50 m (`walls`, `ray_max_m`). TMInterface cannot raycast, so the walls come
  from a model built from the map's blocks: `maps/A01-Race-walls.npz`, drawn
  in `maps/A01-Race-walls.png` (oriented like the game's top view). Compare
  that picture with the game before a long run. It was calibrated so that
  the world-record ghost touches the modeled walls at the apexes but never
  crosses them. To rebuild it:

  ```powershell
  python -m tmnf_rl.tools.build_walls Example_replay.gbx --centerline maps/A01-Race-ground.npy --plot maps/A01-Race-walls.png
  ```

- **Car dynamics:** eight more observations the game already reports:
  tilt (pitch and roll, as the world's up direction seen from the car),
  rotation rate about the car's three axes, gear, and the game's turning
  rate (the steering as the game applies it). On A01 they
  tell the policy how the car sits on the ramps and in the air
  (`include_car_dynamics`, also on in `configs/toy90.yaml`).
- **Analog steering:** 63 actions instead of 9. The steering goes from full
  left to full right in steps of 10% of full lock (21 levels, `analog_steer_step:
  0.1`), each with accelerate, coast or brake, sent through the game's analog
  steering input with the left/right keys released. The world-record ghost
  steers this way (its inputs are stored in the replay): a steady 81–89% of
  full lock through the first slide zone and 68–75% through the second,
  which the keys (0 or 100% for each 50 ms step) cannot hold. Instead of a
  one-hot of the previous action, the observation gets its steering (−1 full
  left to +1 full right) and a one-hot of its throttle: 52 observations in all.
  Before the first run, check the analog input once with the probe (step 3 of
  [how-to-run-phase-1.md](how-to-run-phase-1.md)): its last check,
  `a positive analog steer turns the car right`, must pass. The plugin also
  changed (it now releases the analog steering when Python disconnects), so
  run `python -m tmnf_rl.tools.install_plugin` first, while no training is
  running: the games reload it at once.
- Policies trained with different inputs do not mix: 52 observations and 63
  actions with analog steering, 57 observations with rays and car dynamics
  (`runs/ppo_a01-20261031-114029`), 49 with rays only
  (`runs/ppo_a01-20261031-101008`), 45 with neither (the earlier runs).
  `evaluate` refuses a policy whose size does not match the env config, and
  by default reads the config saved in the policy's run directory, so older
  runs still evaluate as they were.
- **Fewer evaluations:** a greedy episode every 25 iterations instead of 5.
  Each one restarts every instance in the middle of its training episode
  (that is the restart with no visible cause), and every 5 iterations cost
  about 18% of the wall time here.
- `max_episode_ms` is 60 s (bronze is 38.03 s), and the car may stray up to
  25 m from the line before the episode ends as off track.
- **Airborne cars are judged when they land.** While no wheel touches the
  ground, the off-track check waits; the distance penalty still counts. A car
  that flies off the side ends as soon as it lands away from the line.
- **The final jump** starts at the ramp block behind the checkpoint ring
  (1669.5 m along the line). From there on, while the car is in the air, it
  earns 0.1 per metre it moves toward the finish in each step, on top of the
  progress reward, and the distance penalty is off. Flying fast and straight at
  the finish pays the most.
- **Landing bonus: +50** for crossing the finish line at most 0.1 s after
  touching down from a flight of at least 1 s that took off in the final jump,
  or while still in the air. That is the world-record way: it lands about
  0.1 s before the line. The 1 s minimum keeps a small hop just before the
  line from counting. Touchdown is seen at the next 50 ms control tick, so the
  window is effectively 0.10–0.15 s. Change the numbers in `configs/a01.yaml`
  (`landing_bonus`, `landing_window_ms`, `landing_min_air_ms`).
- **Slide zones:** the two long left-hand corners after the descent, at
  680–950 m and 1090–1500 m along the line (`slide_zones_m`). There, every
  km/h the car gains above the fastest it has been in the episode earns 0.1
  (`slide_reward_per_kmh`), times how much it slides: its slip angle (between
  the nose and the direction of travel) divided by 3° (`slide_full_slip_deg`),
  at most 1. So a car at 1° of slip earns a third, and one holding 3° or more
  earns it all. The world-record ghost holds a steady 2.4–3.2° through both
  corners (under 0.4° on the straights) while gaining 45 and 67 km/h, worth
  about 4.5 and 6.7 here. Because the baseline is the episode's top speed,
  braking before or in a corner and speeding back up earns nothing. The
  distance penalty still applies.

  The first version paid only while the game's per-wheel sliding flag was on.
  The run `ppo_a01-20261031-101008` went 3.45 M steps without learning to
  drift that way: it was never paid, so it had nothing to learn from. The slip
  angle pays a little from the first corner on and more for every degree
  closer to the world record's. The console shows `slide 2.30 (slip 1.4 deg)`
  (mean slide reward and mean slip in the zones over the iteration's training
  episodes), and `log.csv` has `slide_reward_mean` and `zone_slip_deg`. If
  `zone_slip_deg` climbs toward 3 while lap times hold or improve, it is
  learning the speedslide. Watch a replay for weaving, which also makes slip.
- **Scores** are larger, since the track is ten times longer: 0.1 per metre
  makes about 220 for the whole line, and a finish scores roughly 230–245
  depending on the lap time. At 300 km/h a car flies about 60 m through the
  ring (about +6); a world-record flight of about 470 m adds about 47, plus
  the 50 bonus and up to about 11 from the slide zones, so about 350 in all.
  A return of 50 means the car got about
  500 m. The console shows `landing bonus N` and `log.csv` has a
  `landing_bonuses` column once one is earned.

Start a new run for these rules: a run directory keeps the env config it
started with, so resuming an earlier A01 run would keep its old line, rules
and inputs.

The plan reaches A01 through harder toy maps first (Phase 3), so training
straight on A01 may stall at the first section it cannot drive. If the
training returns stop rising for several hundred iterations, that section is
the place to look: watch `best.npz` with `evaluate --speed 1`.

---

## Troubleshooting

Problems with the game itself (connections, frozen or minimized windows,
instances that disagree) are the same as in Phase 1: see the troubleshooting
table in [how-to-run-phase-1.md](how-to-run-phase-1.md).

| Symptom | Cause and fix |
|---|---|
| Training episodes keep scoring about 0 for 50+ iterations | Nothing learns to accelerate. Check that `drive_baseline` still works. If it does, start a new run with `ent_coef: 0.01`. |
| `entropy` falls below about 0.5 within the first 100,000 steps and the returns stop improving | The policy became certain too early and stopped exploring. Start a new run with `ent_coef: 0.05`. |
| `entropy` stays near its maximum (2.2 with 9 actions, 4.1 with 63) for hundreds of iterations | The entropy bonus outweighs the reward. Start a new run with `ent_coef: 0.01`. |
| `kl` often above 0.05, and returns rise then collapse | Updates are too large. Start a new run with `learning_rate: 0.0001`, or set `target_kl: 0.02`. |
| `ev` stays near 0 or negative after the first 100 iterations | The critic is not learning. Check that `return mean` varies at all; if every episode scores the same, there is nothing to learn yet. |
| Training episodes finish, the greedy ones never do | The greedy policy always takes the most likely action, and the sampled one occasionally does something else that matters. Usually this resolves as the entropy fades; give it more steps. |
| The greedy result swings between finishing and crashing from one evaluation to the next | Normal in moderation: the policy still changes at every update. Use `best.npz` (the best greedy episode) for evaluation. |
| `lost the game on port N` warnings | An instance dropped the connection. Occasional warnings are harmless; if they repeat, that game is frozen or minimized (see Phase 1). |
