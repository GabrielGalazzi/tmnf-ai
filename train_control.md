# Training tutorial: the three-map curriculum

One network trained on three maps in turn. Each map starts from the network
the previous map ended with:

| # | Map | What it teaches | Rewards on top of progress | Env config | Run directory |
|---|---|---|---|---|---|
| 1 | Level 3 | drifting; staying on platforms without barriers | **drift reward** (10 zones, at 100 km/h or faster); **falling off: -10** and the episode ends | `configs/level3.yaml` | `runs/curriculum/1_level3` |
| 2 | TAS Training - SpeedSlide | speedsliding | **slide reward** in the GT curve; falling off (or short of the finish after the jump): -10 | `configs/speedslide.yaml` | `runs/curriculum/2_speedslide` |
| 3 | A01 | the target | slide reward in A01's two long corners; final-jump reward and landing bonus | `configs/a01_road.yaml` | `runs/curriculum/3_a01` |

Everything every map pays: 0.1 per metre of progress along the center line,
-0.01 per step, 10 + 0.5 per second left for finishing, and a small penalty
for distance from the line. The design is in [tmnf-rl-plan.md](tmnf-rl-plan.md),
Phase 5.

**Status (2026-11-01).** Every file below exists, and the code is covered by
the offline tests. Tried live on one instance, without training: the Level 3
and SpeedSlide configs (maps loaded by command), the fall check (falling off
Level 3's platform near 45 m; falling short after SpeedSlide's jump), and the
automatic click that wakes a map loaded by command (section 1). Level 3's
center line and wall map were rebuilt afterwards (Miki's replay, the
screenshot), offline. Nothing has been trained on these maps yet.

Run every command from the repository root in PowerShell:

```powershell
cd C:\Users\gabri\Documents\TMNF_AI\tmnf-ai
```

## 0. What is already prepared

| File | What it is | Made with |
|---|---|---|
| `maps/Level3.npy` (+ `.json`) | Level 3's center line: sigN\|Miki.hm's 41.06 s replay (author 41.93 s), 1906.0 m | `centerline_from_replay` (below) |
| `maps/Level3-walls.npz` (+ `.png`) | Level 3's platform edges, traced from a top-view screenshot | `walls_from_image` (below) |
| `maps/Level3-topview.png` | that screenshot (the user's) | |
| `maps/SpeedSlide.npy` (+ `.json`) | SpeedSlide's center line: a 13.79 s replay (author 13.92 s), 1346.0 m, flying the last ~350 m to the finish | `centerline_from_replay` |
| `maps/SpeedSlide-walls.npz` (+ `.png`) | SpeedSlide's floor and borders (the 4x4 GT curve included) | `build_walls` |
| `maps/A01-Race-ground.npy`, `maps/A01-Race-walls.npz` | A01's, as in Phase 3-4 | |
| `configs/level3.yaml`, `configs/speedslide.yaml`, `configs/a01_road.yaml` | one env config per map | |
| `configs/ppo_curriculum_level3.yaml`, `..._speedslide.yaml`, `..._a01.yaml` | one training config per map | |

To rebuild the center lines and wall maps (for example after re-saving a
map, or from a better replay):

```powershell
$replays = "C:\Users\gabri\Documents\TrackMania\Tracks\Replays\Downloaded"
$autosaves = "C:\Users\gabri\Documents\TrackMania\Tracks\Replays\Autosaves"
python -m tmnf_rl.tools.centerline_from_replay "$replays\Level 3.Replay.gbx" --out maps/Level3.npy
python -m tmnf_rl.tools.walls_from_image maps/Level3-topview.png --centerline maps/Level3.npy --replay "$autosaves\Galazzi_Level 3.Replay.gbx" --plot maps/Level3-walls.png
python -m tmnf_rl.tools.centerline_from_replay "$replays\TAS Training - SpeedSlide.Replay.Gbx" --out maps/SpeedSlide.npy
python -m tmnf_rl.tools.build_walls "$replays\TAS Training - SpeedSlide.Replay.Gbx" --centerline maps/SpeedSlide.npy --plot maps/SpeedSlide-walls.png
```

- **Use a replay that drives the way you want.** The center line is the line
  the progress reward is measured along, and the road tensor shows the car
  that line ahead of it.
- **Level 3's line is Miki's, not the faster exix run (40.42 s).** Exix
  jumps a 15 m grass gap at about 300 m and skips a U-shaped section
  (145 m shorter); the user ruled that shortcut out. Miki stays on the
  platform all lap.
- **Level 3's wall map comes from a screenshot**, not from its blocks: the
  map stacks overlapping `StadiumCircuitBase` pieces (up to three per
  cell, in several directions, at two heights), which the normal editor
  cannot place, so `build_walls` would model whole 32 m cells. The platform
  is an 18.5-20 m strip. `walls_from_image` registers the screenshot to
  world coordinates with the center line and the extra replay (1.3226
  pixels per metre; 98% of both lines on the platform), then takes every
  non-grass pixel connected to them. Miki's car overhangs the edge at
  366 m and 1648-1652 m (10 line points off the floor).
- **SpeedSlide's wall map** leaves only the jump without floor (943-1241 m):
  the car is in the air there.

**The three env configs must build the same inputs**, or the network cannot
carry over. They differ only in the map files: `python -m pytest
tests/test_curriculum.py` checks it, along with the map uids and the chain
of training configs. A map's `max_center_distance_m` also scales an input,
so it is 25 on all three.

## 1. Every session

### Offline tests (no game needed)

```powershell
python -m pytest
python -m pytest -m slow
```

Expect 161 passed (one test needs the GPU), then 2 passed.

### Plugin

Reinstall once after 2026-11-01 (protocol 2: the savestate check in section
2 needs it), and only while nothing is training: the games reload the
plugin at once.

```powershell
python -m tmnf_rl.tools.install_plugin
```

### Launch the games

```powershell
python -m tmnf_rl.tools.launch --n 8 --base-port 8478
$ports = 8478..8485        # set again in every new PowerShell window
```

- Keep every window windowed and never minimized (covered is fine).
- `launch` arranges the windows (8 slots: two columns of three on the right half, two
  along the bottom left); `--arrange` puts games already running back in place,
  `--no-arrange` skips it.
- **Maps 1 and 2 load themselves.** Each config's `map` names the map file,
  and every instance loads it by TMInterface's `map` command when it is on
  another map, from the main menu too.
- **A map loaded that way ignores every input** until its window is clicked
  (found 2026-11-01: the car stood still with accelerate held). The env
  handles it: after loading a map it disconnects, posts a click to that
  game's window (no real mouse movement, no focus change), and reconnects
  1 s later. A click posted while the env holds the game in lockstep does
  nothing, hence the disconnect.
- **If a game still ignores the inputs** (in a race, the car not moving),
  the env clicks once more and starts a new episode. If that fails too, the
  run stops with `stopped: an instance ignores the inputs`. Click that game's
  window yourself, then resume (section 7).
- **A01 does not load itself** (it is a campaign map): for map 3, put every
  instance in a race on A01 from the campaign menu.

## 2. Once: the savestate check

A car rewound to a mid-race savestate was seen once not to keep its speed
(2026-10-31). Nothing in this tutorial depends on it. Only start states (and
the turn-entry states not built yet) do, so run it before using them. Use
one instance in a race on A01, after installing the plugin:

```powershell
python -m tmnf_rl.tools.check_savestate --config configs/a01_road.yaml --port 8478
```

Keep the output: "A (bytes): PASS" clears the way for turn-entry start
states.

## 3. Map 1: Level 3, from scratch

```powershell
python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_level3.yaml --run-dir runs/curriculum/1_level3 --ports $ports
```

**At the start**, the run prints:

- the observation schema (310 inputs: 301 for the actor, plus progress and
  the 8-slot map one-hot for the critic);
- the network (2,048,447 actor and 2,034,817 critic parameters) and the
  learner's device (`cuda:0`).

**The network is fixed from here on.** Maps 2 and 3 load these weights, so
the network and normalization keys must stay the same in all three training
configs (the test above checks it). To try the 256 × 256 MLP instead, set
`network: mlp` in all three before this step. Weights do not carry over
between the two networks.

**What Level 3 pays, besides progress:**

- **Falling off: -10, and the episode ends** ("fell"). A car more than 5 m
  below the center line has left the platform: its top is at 24 m, the
  grass and water 15 m and more below. The line's height there is its
  lowest point within 30 m, so a line that drops is not taken for a fall.
- **The drift reward: 2 per second at full drift.** The share is 0 up to 5°
  of slip (the angle between the car's nose and its direction of travel),
  rising to the full 2 per second at 15°, and 0 past 45° (a spin). It pays
  only:
  - at **100 km/h or faster**;
  - with a wheel on the ground;
  - where Miki's replay slides more than 8° (peaks 11-22° at 101-256
    km/h), each stretch with 25 m either side: 71-184, 223-297, 308-390,
    623-734, 736-804, 918-995, 1080-1151, 1257-1326, 1467-1550 and
    1762-1831 m.

  Miki slides about 5.4 s per lap. A full drift through every zone would
  pay about 33 per lap; progress pays 191.
  It pays for holding the slip, not for gaining speed (a drift loses speed).
  The tunables are the `drift_*` keys in `configs/level3.yaml`.
  `drift_zones_m: []` pays on the whole lap.

**Watch the console line:**

| Field | Where in the logs | What to look for |
|---|---|---|
| `finished N (fell F, ...)` | `log.csv`: `finished`, `ends_fell` and the other `ends_*` | falls dropping as the policy learns the edges |
| `drift D` | `log.csv` `drift_reward_mean` | the mean drift reward per training episode, rising once it drifts |
| `best lap` | `log.csv` `best_lap_ms` | Miki: 41.06 s; author: 41.93 s; gold: 45 s |

`map_log.csv` also has quarter-lap times (`section_mean_ms`, marks at 475,
950 and 1430 m) and the number of falls per iteration (`fell`).

```powershell
python -m tmnf_rl.tools.evaluate runs/curriculum/1_level3/best.npz --port 8478 --speed 1                       # watch it
python -m tmnf_rl.tools.train_seeded --resume runs/curriculum/1_level3 --total-steps 10000000 --ports $ports   # train longer
```

**When to move on:** when most training episodes finish and the drift reward
has stopped rising. Watch a few replays first: weaving to make slip of
alternating sign inside the zones would be a reward hack.

## 4. Map 2: TAS Training - SpeedSlide, on map 1's network

```powershell
python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_speedslide.yaml --run-dir runs/curriculum/2_speedslide --ports $ports
```

It loads `runs/curriculum/1_level3` as one bundle (`init_from`):

- the network;
- the normalization statistics;
- the reward scales;
- the map slots;
- the optimizer.

The run prints "transferred from ...". The critic then trains alone on the
new map (the actor frozen) for 50,000 steps, or until a fresh batch's
explained variance reaches 0.8. Then PPO continues. Options in the config:

- `reset_optimizer`: a fresh optimizer state;
- `reset_obs_norm`: fresh normalization statistics;
- `freeze_encoders_steps`: the road and car encoders take no updates for
  the first N PPO steps.

**The map.** Down the start slope, five turbo blocks, then the speedslide
through a 4x4 GT curve. Next comes a road without barriers, then a ramp
whose jump reaches the finish road (96 m up, about 320 m on) only at
speedslide speed: the replay leaves the ramp at 514 km/h. Expect few
finishes for a long time. The progress made in the air still pays more for
a faster jump.

**What it pays, besides progress:**

- **The slide reward in the curve (320-620 m):** 0.1 × the km/h above the
  fastest the car has been this episode, × min(1, |slip| / 3°). So it pays
  for gaining speed while slipping, at a new top speed. The replay slides
  at 2.3-4° there, 472 → 506 km/h.
- **Falling off: -10**, as on Level 3. Off the road before the ramp, or
  short of the finish road after the jump.

Watch `slide R (slip S deg)` in the console (`slide_reward_mean` and
`zone_slip_deg` in the logs). On A01 the Phase 4 policies held 0.23°, the
world record 2.4-3.2°.

**To keep drifting while it learns to speedslide**, train on both maps at
once:

- replace `env` with the commented `maps` and `map_weights` lines in the
  config: 6 instances here, 2 on Level 3;
- the ports are handed out in the order of `maps`, and every instance loads
  its own map;
- an instance found on the wrong map stops the run at once, naming it.

## 5. Map 3: A01, on map 2's network

Put every instance in a race on A01 from the campaign menu, then:

```powershell
python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_a01.yaml --run-dir runs/curriculum/3_a01 --ports $ports
python -m tmnf_rl.tools.compare_policies runs/phase4/scratch runs/curriculum/3_a01 --episodes 16 --ports $ports
```

- **Rewards:** `configs/a01_road.yaml` pays the slide reward only in A01's
  two long left-handers, where the world record speedslides. The zones are
  areas drawn on the top view (`slide_zones_xz`, polygons of world [x, z]
  vertices; `maps/A01-Race-slide-zones.png` shows them), so any line through
  a corner counts. The center line crosses them at 717-982 m and
  1107-1492 m. Before 2026-11-04 they were stretches of the line
  (`slide_zones_m`, 680-950 m and 1090-1500 m); runs started earlier keep
  those. It has no drift reward and no fall check (the platform has
  barriers).
- **To drop a zone:** delete its polygon from `slide_zones_xz`;
  `slide_zones_xz: []` turns the slide reward off everywhere.
- **The baseline to beat:** Phase 4's `runs/phase4/scratch`, best lap
  24.42 s (author 24.54 s, world record 23.77 s).
- **The mixed variant:** the config also shows it, 6 instances on A01 and 1
  each on the earlier maps. The A01 instances must be on A01 by hand; the
  other two load their maps.

**The A01-only variant with a larger slide reward and an air-time bonus.**
In the mixed run `runs/curriculum/3_a01`, Level 3 (already forgotten during
map 2) never finished again, SpeedSlide finished 0-4% of its episodes, and
A01 stopped at 26.46 s with 0.18° of slip in the zones.
`configs/ppo_curriculum_a01_slide.yaml` also starts from map 2's network,
but puts every instance on A01 and changes two rewards (`env_overrides`
entries; `a01_road.yaml` is unchanged):

- **The slide reward:** 0.5 per km/h instead of 0.1.
- **The finish:** instead of the landing bonus (50, only for landing within
  0.1 s of the line), finishing pays 12.5 per second of the longest flight
  that took off on the final ramps (from 1669.5 m), counted up to the finish
  if the car crosses the line in the air. A longer jump toward the finish
  pays more. The world record flies 3.89 s there, which would pay about 49.

It stops with an error if an instance is on another map, so first move the
instances that ran SpeedSlide and Level 3 (8484, 8485) to A01 by hand.

```powershell
python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_a01_slide.yaml --run-dir runs/curriculum/3_a01_slide --ports $ports
```

- **Watch:** `zone_slip_deg` (the world record holds 2.4-3.2°), the slide
  reward and the laps. The reward pays for km/h gained above the episode's
  top speed, so a policy could also earn it by holding back before a zone:
  if laps get slower while the slide reward rises, lower
  `slide_reward_per_kmh` in the config.
- **Watch the final flight:** `final flight X s (max Y)` on the console,
  `final_air_s` in the logs (the world record: 3.89 s). Air time also grows
  with a higher jump, not only a longer one: if it rises while laps get
  slower, watch a replay of the ending, and lower `finish_air_bonus_per_s`
  if the car is climbing rather than flying toward the line.

**The A01-only variant with a wall penalty on the descent.**
`runs/curriculum/3_a01_slide` kept hitting a wall on the descent (406-604 m).
There the line drops from 83 m to 24 m high and runs 2.5-3 m from the left
wall at 470-545 m. `configs/ppo_curriculum_a01_walls.yaml` is
`ppo_curriculum_a01_slide.yaml` with one more reward, and it also starts
from map 2's network (`runs/curriculum/2_speedslide`):

- **The wall penalty:** every 50 ms step on which the game reports the car
  touching a wall between 405 and 605 m costs 5. That is 100 per second of
  contact, or 50 m of progress per step. Elsewhere, contacts are only
  counted. A no_progress ending does not refund it.

```powershell
python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_a01_walls.yaml --run-dir runs/curriculum/3_a01_walls --ports $ports
```

- **Watch:**
  - `walls H hits (penalty P)` on the console; `wall_hits_mean` (contacts per
    episode, anywhere on the lap) and `wall_penalty_mean` (the penalty paid
    on the descent) in the logs.
  - `evaluate` prints where each contact began:
    `wall contact at 482, 1210 m (penalty 15.00)`.
- **If the car brakes on the descent** and laps get slower than
  3_a01_slide's (best 26.43 s), lower `wall_contact_penalty`.
- **If the penalty appears without any wall nearby** (e.g. right after a
  landing), the game may count a hard landing as contact: watch a replay,
  then narrow `wall_contact_zones_m`.

**The A01-only variant that ends the episode at the wall.** In
`runs/curriculum/3_a01_walls` the penalty alone did not change anything:
episodes still had ~1.5 wall contacts and 10-15 of penalty each, from the
first iterations to 1.4 M steps. `configs/ppo_curriculum_a01_wall_end.yaml`
is `ppo_curriculum_a01_walls.yaml` (also from map 2's network) with two
more settings:

- **The wall ends the episode:** a contact between 405 and 605 m costs 5
  and ends the episode there, so that episode also loses the rest of the
  lap. The training (GAE) carries that loss back to the steps that led into
  the wall.
- **The step penalties are refunded:** that ending gives back the episode's
  per-step penalties (time and center distance). It then costs the wall
  penalty and the lost lap, nothing for the time spent before it.

```powershell
python -m tmnf_rl.tools.train_seeded --config configs/ppo_curriculum_a01_wall_end.yaml --run-dir runs/curriculum/3_a01_wall_end --ports $ports
```

- **Watch:**
  - `wall N` among the endings on the console and `ends_wall` in `log.csv`:
    high at first, then falling as it learns to stay off the wall.
  - Laps only count episodes that got past the descent without touching.
  - `end_progress_mean` near 0.18-0.27 (the descent is at 405-605 m of 2200 m)
    means most episodes still end there.
- **If nearly every episode ends there for a long time** and no replay shows
  a wall nearby, the game may be counting the landing as contact: narrow
  `wall_contact_zones_m` to the stretch where the car really hits.

**Fresh networks on A01 alone.** These two configs keep
`ppo_curriculum_a01_wall_end.yaml`'s rewards, but train a new network from
scratch, with no transfer and no critic warm-up:

- `configs/ppo_a01_fresh_slide.yaml`: the km/h-gained slide reward at 2.0
  per km/h (four times the curriculum's 0.5).
- `configs/ppo_a01_fresh_speedslide.yaml`: no km/h-gained reward. Instead it
  pays for holding the perfect speedslide angle for the car's speed
  (`tmnf_rl/env/speedslide.py`, after TM-AlgoCrack). The perfect angle is
  3.08° at 400 km/h and 2.27° at 500 km/h.
  It also starts with a U-shaped steering distribution instead of a
  uniform one (`init_steer_beta: 0.5`, a Beta(0.5, 0.5) over the 21
  levels): the closer to full lock, the likelier. Each full lock is 14% of
  the first steps (4.8% if uniform) and straight 3%. Smaller values are more
  extreme (0.3: 22% each full lock) and 1 is uniform. This only affects a
  new run's starting network.
  - **What pays:** every metre of progress inside a slide zone, at 400 km/h
    or more with a wheel on the ground, earns 0.4 (`speedslide_reward_per_m`)
    times how close |slip| is to that angle. That is 1 at the angle, falling
    linearly to 0 with no slip and at twice the angle
    (`speedslide_tolerance` 1.0).
  - **Why per metre:** a slower or longer way through a zone earns no more.
  - **Scale:** the world record (median |slip| 1.04 times the perfect angle)
    would earn about 206, close to the lap's whole progress reward (220).

```powershell
python -m tmnf_rl.tools.train_seeded --config configs/ppo_a01_fresh_slide.yaml --run-dir runs/a01_fresh/slide2 --ports $ports
python -m tmnf_rl.tools.train_seeded --config configs/ppo_a01_fresh_speedslide.yaml --run-dir runs/a01_fresh/speedslide --ports $ports
```

- **Watch (speedslide run):**
  - The console shows `speedslide R (slip/perfect X)`: R is the reward per
    episode and X is |slip| divided by the perfect angle where the reward
    applied. 1 is perfect, below 1 slides too little, above 1 too much.
  - In the logs these are `speedslide_reward_mean` and `speedslide_ratio`.
    The world record's ratio is 1.04.
  - If the ratio stays near 0, the car never reaches 400 km/h in a zone or
    does not slide there. Check `zone_slip_deg` and the laps.

## 6. Logs of a run

| File | What it holds |
|---|---|
| `log.csv` | one row per iteration: steps, returns, finishes, how episodes ended (`ends_fell`, `ends_wall`, `ends_off_track`, `ends_no_progress`, ...), slide and drift reward, the speedslide reward and its slip / perfect angle (`speedslide_reward_mean`, `speedslide_ratio`), the final flight (`final_air_s`), wall contacts (`wall_hits_mean`, `wall_penalty_mean`), the greedy episodes, PPO statistics. Its laps and `best.npz` are the first map's. |
| `map_log.csv` | one row per map per iteration: episodes, completion rate, falls, laps from the race start, section times (`;`-separated), slide, drift and speedslide reward, zone slip, `speedslide_ratio`, wall contacts and wall endings (`wall_ends`), greedy episodes, the map's reward scale |
| `best_<label>.npz` | with several maps: the best greedy episode on each map, with `env_<label>.yaml` next to it, so `evaluate` plays it on its own map |

## 7. If a run is interrupted (Ctrl+C, a game crash, an instance ignoring inputs)

```powershell
python -m tmnf_rl.tools.train_seeded --resume runs/curriculum/1_level3 --ports $ports                          # any run directory
python -m tmnf_rl.tools.train_seeded --resume runs/curriculum/2_speedslide --critic-warmup 50000 --ports $ports  # warm up the critic first
```

The training episodes in progress start over; everything else continues.

## Appendix A: preparing another map

1. **Save and validate** the map under `Tracks\Challenges\My Challenges`.
2. **Make a center line** from a replay that drives the line you want
   (`centerline_from_replay`, as in section 0). Or drive it yourself:
   `python -m tmnf_rl.tools.record_centerline --out maps/<name>.npy --port 8478 --map "My Challenges/<Name>.Challenge.Gbx"`
   (`--smooth 3` evens out a hand-driven line).
3. **Build the wall map** (`build_walls`, as in section 0), then check:
   - **"the line crosses blocks the wall model does not know"**: those
     blocks are not modeled. The model knows `StadiumCircuit*`,
     `StadiumRoadMain*`, `StadiumPlatform*`, `StadiumCheckpointRing*` and
     `StadiumRamp` floors, and `StadiumCircuitBorder*` walls (GT curves 2
     and 4 and CornerIn modeled closely, CornerOut roughly).
   - **Line points off the floor**: fine where the line flies, a sign of
     unknown blocks elsewhere.
   - **The PNG**: the game's top view, x up and z right.
   - **The closest approaches**: about 1 m at apexes is a racing line
     brushing the walls.
   - **Platforms narrower than their cells** (Level 3) are not caught by any
     of these. Take a top-view screenshot of the whole track instead (any
     orientation, on grass) and run `walls_from_image`, as in section 0;
     pass every replay you have with `--replay`. Check the plot and that
     about 95% or more of the lines lie on the platform.
4. **Find the corners.** This prints how much the line turns per 10 m (+ =
   left). A corner is a run of rows with the same sign:
   ```powershell
   python -c "import numpy as np; from tmnf_rl.env.centerline import Centerline; from tmnf_rl.env.geometry import xz; from tmnf_rl.env.road import heading_angle; l = Centerline.load('maps/<name>.npy'); h = np.degrees(np.unwrap(heading_angle(np.diff(xz(l.points), axis=0)))); [print(f'{l.s[i]:7.1f} m  turn over the next 10 m {h[min(i + 20, len(h) - 1)] - h[i]:+6.1f} deg') for i in range(0, len(h), 20)]"
   ```
5. **Write the env config.** Copy `configs/level3.yaml` and change the map
   keys: `centerline`, `walls`, `map`, and `max_episode_ms` (about twice a
   good lap). Then set the rewards:
   - `slide_zones_m` / `drift_zones_m` with their `*_reward_*` keys;
   - `fall_drop_m` / `fall_penalty`, if the car can fall off;
   - optionally `center_distance_zones_m`, `section_marks_m`.

   Keep every key that shapes the observation as it is. That means
   `observation`, `road_*`, `curvature_window_m`, `action_history`,
   `max_maps`, `analog_steer_step`, `include_car_dynamics`, `ray_max_m`,
   `max_center_distance_m` and `step_ms`. Check that this prints only
   `centerline` and `walls`:
   ```powershell
   python -c "from tmnf_rl.env import EnvConfig; from tmnf_rl.env.compat import observation_differences; print(observation_differences(EnvConfig.from_yaml('configs/level3.yaml'), EnvConfig.from_yaml('configs/<name>.yaml')))"
   ```
6. **Try it** with the hand-written controller:
   `python -m tmnf_rl.tools.drive_baseline --config configs/<name>.yaml --port 8478 --episodes 1 --speed 1`.
   It need not finish: it fell off Level 3 near 45 m (on the earlier line),
   where the line hugs an edge. An immediate `off_track` means a wrong line
   or map.

## Appendix B: the stage A/Bs on A01

Each implementation stage against the Phase 4 baseline, on A01 (two runs on
the same map, not two maps):

```powershell
python -m tmnf_rl.tools.train_seeded --config configs/ppo_a01_road.yaml --run-dir runs/stage1/road --ports $ports
python -m tmnf_rl.tools.train_seeded --config configs/ppo_a01_simba.yaml --run-dir runs/stage2/simba --ports $ports
python -m tmnf_rl.tools.train_seeded --config configs/ppo_a01_simba_steer13.yaml --run-dir runs/stage2/simba_steer13 --ports $ports
python -m tmnf_rl.tools.compare_runs runs/phase4/scratch runs/stage1/road runs/stage2/simba runs/stage2/simba_steer13 --plot runs/stage2/curves.png
python -m tmnf_rl.tools.compare_policies runs/phase4/scratch runs/stage1/road runs/stage2/simba runs/stage2/simba_steer13 --episodes 16 --ports $ports
```
