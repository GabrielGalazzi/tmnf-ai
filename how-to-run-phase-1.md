# How to run Phase 1 on the toy map

This walks you through training a policy with evolution strategies (ES) on the
toy map, from a freshly started game to a policy that reliably finishes.

- **Map:** `90 degree test track`: a straight plus one 90° turn. Author
  time 5.95 s, gold 7.00 s, bronze 9.00 s.
- **Goal (Phase 1 exit criterion):** the car reliably finishes the toy map.
- **Prerequisite:** the Phase 0 checks in steps 1–7 below. None of them have
  been run against the real game yet. Each one catches a problem that would
  otherwise waste hours of training, so do them in order.

Run every command from the repository root in PowerShell:

```powershell
cd C:\Users\gabri\Documents\TMNF_AI\tmnf-ai
```

Time estimate:

| Steps | Time |
|---|---|
| 1–8 (setup) | about 30–45 minutes |
| 9, OpenAI-ES training | about 1–1.5 hours for 500 generations at 10× speed on 4 game instances (an estimate; the trainer prints a real ETA after the first generation) |
| 12, sep-CMA-ES comparison (optional) | about the same again |

---

## 1. Start the game with the bridge plugin

1. Make sure the plugin is installed (it is, but rerun this after any change
   to `plugin/TMRLBridge.as`):

   ```powershell
   python -m tmnf_rl.tools.install_plugin
   ```

2. Start TMNF through TMLoader with the **RF Profile** (the one that enables
   TMInterface).
3. Open the TMInterface console. It should say:

   ```
   TMRL Bridge: listening on 127.0.0.1:8478
   ```

   If it does not, the plugin did not load: check that
   `Documents\TMInterface\Plugins\TMRLBridge.as` exists.

## 2. Confirm the map path for TMInterface

The trainer can load the map by itself in extra game instances, using `map`
in [configs/toy90.yaml](configs/toy90.yaml). TMInterface resolves that path
relative to `Documents\TrackMania\Tracks`, so the config says:

```yaml
map: "Challenges/My Challenges/90 degree test track.Challenge.Gbx"
```

Check it in the TMInterface console, which autocompletes track names. Type
`map Challenges/My Challenges/90` and press **Tab**: it should complete the
rest of the name. If nothing completes, try `map My Challenges/90` and Tab.
Then press Enter on the completed command and see whether the map loads.

- If the completed path differs from the config, copy the completed path into
  `configs/toy90.yaml`.
- If the map loads, you are now in a race on the toy map, which is what the
  next step needs.
- If the map does not load at all, load it from the game's menus instead. The
  main instance will then work, but extra instances (step 8) will need you to
  load the map in each one by hand.

## 3. Probe the game

With the toy map loaded and a race running:

```powershell
python -m tmnf_rl.tools.probe
```

The probe restarts the race and does four things: drives straight for 2 s,
steers left for 0.5 s, rewinds to the start, and replays the straight. Every
check should print `[PASS]`, ending with `all checks passed`.

| If this check fails | Do this |
|---|---|
| `rotation convention matches CurrentLocalSpeed` | Flip `ROTATION_COLUMNS_ARE_AXES` in [tmnf_rl/env/geometry.py](tmnf_rl/env/geometry.py) and rerun the probe. |
| `the Left key turns the car toward geometry's 'left'` | Flip `WORLD_IS_RIGHT_HANDED` in the same file and rerun the probe. |
| `the replay is bit-identical` | Stop here: ES assumes the game is deterministic. Note what the probe printed before going on. |

## 4. Record the center line

The center line is the reference for progress (the reward), the lookahead
points the policy sees, and the off-track check. Record it by driving one lap
yourself, **down the middle of the road at a moderate speed**. You want the
middle of the road, not a racing line.

```powershell
python -m tmnf_rl.tools.record_centerline --out maps/toy90.npy
```

- Drive to the finish. If you mess up, restart the race: that clears the
  recording and you can try again.
- When you cross the finish it prints something like
  `finish 9.84 s, 984 samples -> 431 points, 215.3 m, saved to maps/toy90.npy`.
  Check that the length looks right for your track.
- If your line was wobbly, record again with `--smooth 5`.

Alternatively, if you have a replay of a clean run on the map, build the line
from it with no game needed. Replays are usually under
`Documents\TrackMania\Tracks\Replays`:

```powershell
python -m tmnf_rl.tools.centerline_from_replay "path\to\Run.Replay.Gbx" --out maps/toy90.npy
```

A replay follows a racing line, which cuts the corner. If you use one,
remember that progress and the 20 m off-track limit are then measured from
that line, not from the middle of the road.

## 5. Check determinism

```powershell
python -m tmnf_rl.tools.check_determinism --config configs/toy90.yaml
```

It plays the same random inputs three times from the start state and compares
the trajectories. Expect `identical` for every run and `deterministic` at the
end. ES relies on this: one episode per candidate is only an exact score if
the game replays exactly.

## 6. Drive a lap with the hand-written controller

This checks that the observation carries enough information to drive:

```powershell
python -m tmnf_rl.tools.drive_baseline --config configs/toy90.yaml --speed 1
```

Watch it drive. Expect `3/3 laps finished`. If it crashes in the turn, lower
`--corner-speed` (default 22 m/s, e.g. `--corner-speed 15`). If it is too
timid, raise `--max-speed`. This controller is only a sanity check; its lap
time does not matter.

## 7. Measure throughput and pick a game speed

```powershell
python -m tmnf_rl.tools.benchmark --config configs/toy90.yaml --speeds 1 10 20 50 100
```

For each speed it prints `steps/s`, `sim x` (the speed-up actually achieved)
and `anomalies` (control ticks with the wrong spacing; should be 0). Look for
the speed where `sim x` stops increasing. Pushing the setting beyond that
point gains nothing.

The game speed does not change results: control is lockstep, so every
decision happens at exactly the same race time at any speed. Confirm this at
the speed you picked, for example 30:

```powershell
python -m tmnf_rl.tools.check_determinism --config configs/toy90.yaml --speed 30
```

Then set that speed for training in [configs/es_toy90.yaml](configs/es_toy90.yaml)
by uncommenting and editing:

```yaml
env_overrides:
  game_speed: 30.0
```

## 8. Start more game instances

Keep your first game (port 8478) running and start three more on ports 8479,
8480 and 8481:

```powershell
python -m tmnf_rl.tools.launch --n 3 --base-port 8479
```

In each new window:

1. Pick your profile if it stops at the profile screen.
2. Leave it in the menus: the trainer loads the map through the path from
   step 2. If step 2 did not work, load the toy map by hand.

Then check all four together:

```powershell
python -m tmnf_rl.tools.benchmark --config configs/toy90.yaml --ports 8478 8479 8480 8481 --speeds 30
```

**How many instances?** Your CPU has 6 performance cores. Each game instance
keeps one core fully busy, because the plugin waits on Python in a tight loop.
Four is a safe start; six may be faster. Compare the total `steps/s` from the
benchmark with 4 and with 6 ports.

**Laptop settings for long runs:**
- Keep it plugged in and use Alienware's performance mode, or it will throttle
  under hours of load.
- If background game windows run much slower than the focused one, Windows is
  moving them to the slower efficiency cores. Disable that for the game:

  ```powershell
  powercfg /powerthrottling disable /path "C:\Program Files (x86)\Steam\steamapps\common\TrackMania Nations Forever\TmForever.exe"
  ```

## 9. Train with OpenAI-ES

```powershell
python -m tmnf_rl.tools.train_es --config configs/es_toy90.yaml --ports 8478 8479 8480 8481
```

To avoid typing the ports every time, set `ports: [8478, 8479, 8480, 8481]`
in `configs/es_toy90.yaml`.

It creates a run directory such as `runs/es_toy90-20261030-201500` and prints
the setup:

```
openai_es, population 48, 7689 parameters (45 -> 64 -> 64 -> 9), 4 game instance(s) on port(s) 8478 8479 8480 8481
```

Before the first generation it checks that every instance plays the same
policy identically:

```
all 4 game instances agree on the initial policy (...)
```

If it reports that the instances **disagree**, stop with Ctrl+C. One instance
has a different map or settings, and its scores would not be comparable with
the others.

Then you get one line per generation:

```
gen 15/500 | return max 41.23 mean 21.30 | finished 9/48 | center 41.01 (finished in 7.84 s) | best lap 7.52 s | 9.1 s, 760 steps/s, eta 1h13m
```

(That line is made up to show the format; your numbers will differ.) The parts are:

- `return max / mean`: scores of this generation's 48 candidates. A score is
  the episode's total reward.
- `finished 9/48`: how many candidates reached the finish.
- `center`: the unperturbed policy. This is the one ES converges to and the
  one that matters.
- `best lap`: the fastest finish of any episode so far.

**Reading the scores:**
- A car that never moves scores −0.41: 2 s with no progress at −0.01 per step.
- A finish scores about `0.1 × line length + 10 + 0.5 × (30 − lap time) − 0.01 × steps`.
  For example, a 215 m line and a 7.8 s lap give 21.5 + 10 + 11.1 − 1.6 ≈ 41.
- A big jump in `return max` usually means the first candidate reached the
  finish.

**What to expect:**
1. In the first generations most candidates crash or stall.
2. Then `return max` climbs as cars get further down the straight and into
   the turn.
3. Some candidates start to finish, and later the center policy finishes too.
4. After that, training keeps improving the lap time.

On the offline fake track, the center first finished around generation 15.
The real game will differ, so judge by the trend, not by that number.

**Stopping early.** To stop automatically once the policy reliably finishes,
instead of running all 500 generations, set this in `configs/es_toy90.yaml`:

```yaml
stop_after_finishes: 25   # stop after the center has finished 25 generations in a row
```

Do not type into the game windows while training runs: your keys could
interfere with the inputs the policy sends.

## 10. Stop, resume, extend

- **Stop:** press Ctrl+C once. The workers finish their current episode (a few
  seconds), and the trainer prints
  `interrupted during generation N; continue with --resume runs/...`.
- **Resume:** everything is saved after every generation, so nothing is lost
  except the generation in progress:

  ```powershell
  python -m tmnf_rl.tools.train_es --resume runs/es_toy90-20261030-201500 --ports 8478 8479 8480 8481
  ```

  A resumed run continues exactly as if it had never stopped. It uses the
  configs saved in the run directory, so later edits to `configs/` do not
  affect it.
- **Extend** a finished run to more generations:

  ```powershell
  python -m tmnf_rl.tools.train_es --resume runs/es_toy90-20261030-201500 --generations 800 --ports 8478 8479 8480 8481
  ```

- **If a game instance crashes:** its worker retries the episode twice. If
  the instance is really gone, training stops with an error naming the port.
  Restart that instance (for example `python -m tmnf_rl.tools.launch --n 1 --base-port 8480`),
  pick the profile, then resume.

What each run directory holds:

| File | Content |
|---|---|
| `log.csv` | One row per generation: returns, finishes, lap times, env steps, wall time, optimizer statistics. Opens in Excel. |
| `best.npz` | The best episode so far: its policy, result and actions. |
| `center.npz` | The latest unperturbed policy. |
| `center_g0025.npz`, ... | A copy of the center every 25 generations. |
| `es_config.yaml`, `env_config.yaml` | The configs as used. |
| `state.pkl` | The optimizer state, for `--resume`. |

## 11. Watch and evaluate the result

Run this after training has finished. Each game instance serves one
connection at a time, so evaluating on an instance the trainer is using would
just wait and then time out. If training is still running, pass `--port` with
a free instance.

**Watch the best episode at normal speed**, and look for reward hacking:

```powershell
python -m tmnf_rl.tools.evaluate runs/es_toy90-20261030-201500/best.npz --speed 1
```

It should print `identical to the episode recorded in training`. Things to
look out for:
- **Cutting across the inside of the turn off the road:** the off-track limit
  is 20 m from the center line, which may allow it. If that happens, lower
  `max_center_distance_m` in `configs/toy90.yaml` (e.g. to 10) and start a
  new run.
- **Riding along a wall.**
- **Anything else a human would call cheating.**

**Check that it reliably finishes** (the Phase 1 exit test):

```powershell
python -m tmnf_rl.tools.evaluate runs/es_toy90-20261030-201500/center.npz --perturbed 20
```

Training always starts from the identical state, so a clean finish alone does
not show reliability. `--perturbed 20` runs 20 more episodes that each open
with up to 20 random actions (up to 1 s of random driving) before the policy
takes over. It ends with a line like
`perturbed starts: 19/20 finished, lap mean 7.91 s (min 7.62, max 8.40)`.

**Phase 1 is done** when the center policy finishes the clean run and nearly
all perturbed starts. If it finishes the clean run but fails many perturbed
starts, it memorized a single trajectory; train longer, or note it as a
finding for the PPO comparison.

**Optional: export the inputs** as a TMInterface script, for example to save
a real replay:

```powershell
python -m tmnf_rl.tools.evaluate runs/es_toy90-20261030-201500/best.npz --export-inputs best_inputs.txt
```

Copy the file to `Documents\TMInterface\Scripts` and run `load best_inputs.txt`
in the TMInterface console. The timing alignment is unverified: if the loaded
run does not finish in the same time as reported, export again with
`--offset-ms -10` or `--offset-ms 10`.

## 12. Compare with CMA-ES (optional)

Same network, same population, same map, different optimizer (separable
CMA-ES):

```powershell
python -m tmnf_rl.tools.train_es --config configs/cmaes_toy90.yaml --ports 8478 8479 8480 8481
```

If you changed `game_speed` or `stop_after_finishes` in `es_toy90.yaml`, make
the same change in `cmaes_toy90.yaml` so the comparison is fair. Its log has a
`sigma` column, the step size CMA-ES adapts by itself.

Compare the two runs (replace the run names with yours):

```powershell
python -c "import pandas as pd; [print(run, pd.read_csv(run + '/log.csv').query('center_finished == 1').head(1)[['generation', 'env_steps', 'wall_s', 'center_lap_ms']].to_string(index=False)) for run in ['runs/es_toy90-20261030-201500', 'runs/cmaes_toy90-20261030-230000']]"
```

This prints, for each run, when the center policy first finished: the
generation, environment steps and wall time it took, and its lap time. The
last row of each `log.csv` (`best_lap_ms`) gives the final lap times. These
numbers are also the baseline for the Phase 2 comparison with PPO.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `could not connect to the TMRL Bridge on 127.0.0.1:8478` | The game is not running, the plugin is not loaded, or it is on another port. Check the console message from step 1. |
| `could not listen on port 8478 (already in use?)` in a game console | Two instances want the same port. Close the extra one and launch with another `--base-port`. |
| Warning: `center line ... was recorded on 'X' but the game is on 'Y'` | The wrong map is loaded. Load the toy map, or record the center line again. |
| A tool waits forever on an extra instance | It is at the profile screen or in the menus without the map. Pick the profile and load the map by hand. |
| `the game instances disagree on the same policy` | One instance has a different map or settings. Make all of them identical, then start a new run. |
| Every candidate scores −0.41 for many generations | Nothing moves: no candidate accelerates. Check that `drive_baseline` (step 6) works. If it does, start a new run with a larger `sigma` (e.g. 0.05) in `configs/es_toy90.yaml`. |
| Scores rise and then collapse | Updates are too large. Try `learning_rate: 0.005` in a new run. |
| `anomalies` above 0 in the benchmark or in `log.csv` (`timing_anomalies`) | Control ticks were not evenly spaced. Lockstep control should rule this out, so treat it as a bug in the bridge: lower the game speed to keep training, and investigate the plugin. |
| `evaluate` says the episode DIFFERS from training | Another map, a changed config, or a determinism problem. Rerun step 5. |
