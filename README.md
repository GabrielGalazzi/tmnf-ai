# tmnf-ai

An attempt to train an AI to beat simple maps in Trackmania Nations Forever.
The full roadmap is in [tmnf-rl-plan.md](tmnf-rl-plan.md). This repository
currently covers **Phase 0 (infrastructure)**.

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
tmnf_rl/tools/   command-line tools (below)
plugin/          TMInterface plugin
configs/         environment configs (YAML, fields of EnvConfig)
maps/            recorded center lines (.npy + .json)
tests/           offline tests against a fake game speaking the same protocol
```

## Setup

Requirements: Windows, TMNF with TMInterface 2.x via TMLoader, Python 3.10+.

```powershell
python -m pip install -e ".[dev]"      # numpy, gymnasium, psutil, pyyaml, pytest
python -m pytest                        # offline tests, no game needed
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

2. **Build the toy map** in the editor (a straight plus one 90° turn) and save
   it as `My Challenges/Toy90`.

3. **Make its center line**, either by driving one lap yourself:

   ```powershell
   python -m tmnf_rl.tools.record_centerline --out maps/toy90.npy --map "My Challenges/Toy90.Challenge.Gbx"
   ```

   (restarting the race clears the recording; add `--smooth 5` if the line
   looks wobbly), or from a replay of a finished run, with no game needed:

   ```powershell
   python -m tmnf_rl.tools.centerline_from_replay "path\to\Run.Replay.Gbx" --out maps/toy90.npy
   ```

   The replay's ghost is sampled every 100 ms; the line follows it from the
   start to the finish through a spline fitted to the recorded speed. Replays
   with respawns are rejected. `maps/A01-Race.npy` was made this way from
   `Example_replay.gbx` (a 23.77 s run) and is used by `configs/a01.yaml`.

4. **Check determinism:**

   ```powershell
   python -m tmnf_rl.tools.check_determinism --config configs/toy90.yaml
   ```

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

   Extra instances need `autologin` in the config (or `set autologin <profile>`
   in their consoles) to get past the profile screen unattended.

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
- Observation: see the table in [tmnf_rl/env/observation.py](tmnf_rl/env/observation.py)
  (45 values with the default 10 lookahead points).
- Reward: `0.1` per metre of center-line progress, `-0.01` per step, a finish
  bonus that grows with time to spare. Sliding is not penalized.
- Episodes end on finish, off track (more than 20 m from the line), no
  progress for 2 s, or the time limit (truncation).
- `reset(options={"start_state": env.save_state()})` starts from any
  savestate, for the Phase 3 curriculum.
- `make_vec_env(config, ports)` gives a Gymnasium `AsyncVectorEnv` over
  several game instances.
