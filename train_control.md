# Phase 4 runbook: from tests to the final comparison

The full command sequence for Phase 4 (ES-seeded PPO on A01, with its two
control runs). The design is in [tmnf-rl-plan.md](tmnf-rl-plan.md), Phase 4.

Run every command from the repository root in PowerShell:

```powershell
cd C:\Users\gabri\Documents\TMNF_AI\tmnf-ai
```

Every run gets a fixed directory under `runs/phase4/`, so the later commands
can be pasted as they are.

## 1. Offline tests (no game needed)

```powershell
python -m pytest
python -m pytest -m slow
```

Expect 117 passed, then 2 passed.

## 2. Plugin

Only if it has not been reinstalled since 2026-10-31. Repeating it is
harmless, but only while nothing is training (the plugin reloads
automatically).

```powershell
python -m tmnf_rl.tools.install_plugin
```

## 3. Launch 8 game instances

```powershell
python -m tmnf_rl.tools.launch --n 8 --base-port 8478
```

- Note the PID printed for each port.
- Put every instance in a race on A01 from the campaign menu (`configs/a01.yaml`
  does not load a map itself).
- Keep all windows windowed and never minimized.

## 4. Choose 6 or 8 instances

```powershell
python -m tmnf_rl.tools.throughput --config configs/a01.yaml --ports 8478 8479 8480 8481 8482 8483 8484 8485 --counts 6 8 --seconds 120 --policy runs/ppo_a01-20261031-123105/best.npz
```

- Compare the rows `steps/s, all` and `slowest / mean` between the two
  columns. PPO waits for the slowest instance every iteration, so 8 only pays
  off if the total rises without the slowest instance falling far behind.
- During the 6-instance pass, instances 7 and 8 sit idle but still use some
  CPU. For the cleanest comparison, measure `--counts 6` with only 6 games
  open, then `--counts 8` with all 8.

Then set the ports once for the rest of the session, with one of these two
lines:

```powershell
$ports = 8478..8485        # 8 instances
$ports = 8478..8483        # 6 instances: then close the last two games (Stop-Process -Id <pid of 8484>, <pid of 8485>)
```

`$ports` only lasts for the current PowerShell window: set it again in a new
one.

## 5. ES on A01: the seed

```powershell
python -m tmnf_rl.tools.train_es --config configs/es_a01.yaml --run-dir runs/phase4/es_a01 --ports $ports
```

It stops on its own when one of these happens:

- the log says "the center policy finished 10 evaluations in a row: stopping";
- it reaches 1000 generations;
- it reaches 4 hours of training.

If it hits a cap without that message, extend it:

```powershell
python -m tmnf_rl.tools.train_es --resume runs/phase4/es_a01 --ports $ports --generations 2000 --max-hours 8
```

Check that the seed drives, including from perturbed starts:

```powershell
python -m tmnf_rl.tools.evaluate runs/phase4/es_a01/center.npz --port 8478 --perturbed 10
python -m tmnf_rl.tools.evaluate runs/phase4/es_a01/center.npz --port 8478 --speed 1      # watch it
```

Go on only if the clean run finishes.

## 6. Seeded PPO (distillation, baselines, critic warm-up, PPO)

```powershell
python -m tmnf_rl.tools.train_seeded --config configs/phase4_seeded.yaml --run-dir runs/phase4/seeded --ports $ports
```

In the first minutes, check these log lines:

- **`distilled ... held-out agreement`**: should be high, roughly 95% or more.
- **`seed, 16 greedy episodes`** against **`distilled actor, the same
  episodes`**: the distilled actor should finish about as often as the seed.
- **The warm-up warning, if it appears**: "its entropy is probably too high".
  If so, stop with Ctrl+C, lower `distill_target_entropy` in
  `configs/phase4_seeded.yaml`, delete `runs/phase4/seeded`, and run this
  step again.

## 7. Control 1: the same PPO from scratch, same 5 M steps

```powershell
python -m tmnf_rl.tools.train_seeded --config configs/phase4_scratch.yaml --run-dir runs/phase4/scratch --ports $ports
```

## 8. Control 2: Phase 3 settings, with the seeded run's whole budget including ES

Run it after step 6: it reads its budget from `runs/phase4/group.json`, which
step 6 writes.

```powershell
python -m tmnf_rl.tools.train_seeded --config configs/phase4_scratch_phase3.yaml --run-dir runs/phase4/scratch_phase3 --ports $ports
```

## If a run is interrupted (Ctrl+C or a game crash)

```powershell
python -m tmnf_rl.tools.train_seeded --resume runs/phase4/seeded --ports $ports            # or scratch / scratch_phase3
python -m tmnf_rl.tools.train_es --resume runs/phase4/es_a01 --ports $ports
```

## 9. Compare

```powershell
python -m tmnf_rl.tools.compare_runs --group runs/phase4 --plot runs/phase4/curves.png
python -m tmnf_rl.tools.plot_group runs/phase4
python -m tmnf_rl.tools.plot_group runs/phase4 --es-offset
python -m tmnf_rl.tools.compare_policies runs/phase4/es_a01/center.npz runs/phase4/seeded/distilled.npz runs/phase4/seeded runs/phase4/scratch runs/phase4/scratch_phase3 --episodes 16 --ports $ports
```

- **`compare_runs`** prints the summary and the two budget tables: (a) equal
  PPO-phase steps and (b) equal total steps, ES included.
- **`plot_group`** writes `runs/phase4/overlay.png` and, with `--es-offset`,
  `runs/phase4/overlay_total.png`.
- **`compare_policies`** prints the deterministic table: completion rate, best
  and mean lap, return and progress for each policy.

## 10. Watch the best result

```powershell
python -m tmnf_rl.tools.evaluate runs/phase4/seeded/best.npz --port 8478 --speed 1
```

Steps 4 to 9 have only been run against the fake game so far (2026-10-31).
