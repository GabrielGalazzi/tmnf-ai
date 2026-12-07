"""Checks that a car rewound to a mid-race savestate keeps its speed (Phase 5, Stage 3).

    python -m tmnf_rl.tools.check_savestate --config configs/a01_road.yaml --port 8478

Seen once (2026-10-31): a car rewound to a mid-race savestate did not start
with its speed. Race-start rewinds cannot show such a fault (the car is at
rest there), so this drives the hand-written controller along the line for
--steps steps, saves the state at speed, drives --replay more steps as the
reference, then rewinds and replays the same actions, two ways:

A. bytes: CSaveState / CRewind, the path training uses (TMNFEnv.reset with
   options={"start_state": ...}); the state goes through ToArray() and the
   SimulationState(array) constructor.
B. slot: the state kept inside the game (plugin protocol 2, never
   serialized). Needs the current plugin: python -m tmnf_rl.tools.install_plugin.

For each, it compares the speed, velocity and position right after the
rewind with the saved ones, then the speed and position after every replayed
step with the reference run. What the outcome means:

- A and B pass: rewinding keeps the speed; turn-entry start states can be built.
- A fails right after the rewind, B passes: the byte round trip loses state
  (likely the velocities); start states must stay inside the game or use
  TMInterface's own state files.
- Both match right after the rewind but drift during the replay: the game
  keeps something outside the SimulationState (inputs, engine) that the
  rewind does not restore.
- Both fail right after the rewind: RewindToState does not restore the
  velocity in a race (Run mode) at all.

Exit code 0 when A passes.
"""

from __future__ import annotations

import argparse

import numpy as np

from tmnf_rl.env import EnvConfig, PursuitController, TMNFEnv

from . import setup_logging

SPEED_TOLERANCE_KMH = 0.5
VELOCITY_TOLERANCE = 0.1  # m/s, per component
POSITION_TOLERANCE = 0.01  # m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="env config of the map the game is on")
    parser.add_argument("--port", type=int)
    parser.add_argument("--steps", type=int, default=150, help="steps driven before saving (50 ms each)")
    parser.add_argument("--replay", type=int, default=20, help="steps replayed after the rewind")
    parser.add_argument("--speed", type=float, default=5.0, help="game speed")
    parser.add_argument("--max-speed", type=float, default=50.0, help="the controller's speed on straights, m/s")
    args = parser.parse_args()
    setup_logging()

    overrides = {"game_speed": args.speed, "first_steer_noise": 0.0, "start_states": (), "start_state_prob": 0.0,
                 "max_episode_ms": 600_000}  # only the physics matter here
    if args.port:
        overrides["port"] = args.port
    env = TMNFEnv(EnvConfig.from_yaml(args.config, **overrides))
    controller = PursuitController(env.obs_builder, max_speed_mps=args.max_speed)
    try:
        ok = run(env, controller, args.steps, args.replay)
    finally:
        env.close()
    raise SystemExit(0 if ok else 1)


def run(env: TMNFEnv, controller, steps: int, replay: int) -> bool:
    client = env.client
    obs, _ = env.reset()
    for t in range(steps):
        obs, _, terminated, truncated, info = env.step(controller(obs))
        if terminated or truncated:
            print(f"the controller's episode ended ({info['reason']}) after {t + 1} steps: try fewer --steps")
            return False
    saved_state = client.last_state
    saved = env.save_state()
    slots = client.plugin_version >= 2 and client.save_slot(0)
    print(f"saved at race time {saved_state.race_time} ms, {saved_state.speed * 3.6:.1f} km/h, "
          f"{len(saved)} bytes{', and in game slot 0' if slots else ' (plugin v1: no slot test)'}")

    reference = []
    for _ in range(replay):
        action = controller(obs)
        obs, _, terminated, truncated, info = env.step(action)
        reference.append((action, client.last_state))
        if terminated or truncated:
            break

    results = {"A (bytes)": _replay(env, reference, saved_state, lambda: env.reset(options={"start_state": saved}))}
    if slots:
        def rewind_slot():
            client.current_step()
            if not client.rewind_slot(0):
                raise RuntimeError("rewind to slot 0 failed")
            env._last_race_time = client.get_state().race_time  # keep the env's tick bookkeeping in step
        results["B (slot)"] = _replay(env, reference, saved_state, rewind_slot)

    print()
    for name, passed in results.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
    return results["A (bytes)"]


def _replay(env: TMNFEnv, reference, saved_state, rewind) -> bool:
    rewind()
    state = env.client.get_state()
    dv = np.abs(state.linear_speed - saved_state.linear_speed).max()
    dp = np.linalg.norm(state.position - saved_state.position)
    right_after = abs(state.speed - saved_state.speed) * 3.6 <= SPEED_TOLERANCE_KMH and dv <= VELOCITY_TOLERANCE
    print(f"\nright after the rewind: race time {state.race_time} ms (saved {saved_state.race_time}), "
          f"{state.speed * 3.6:.1f} km/h (saved {saved_state.speed * 3.6:.1f}), velocity error {dv:.3f} m/s, "
          f"position error {dp:.3f} m -> {'ok' if right_after else 'WRONG'}")
    worst = 0.0
    for k, (action, ref) in enumerate(reference):
        env.step(action)
        now = env.client.last_state
        error = float(np.linalg.norm(now.position - ref.position))
        worst = max(worst, error)
        if k < 5 or k == len(reference) - 1:
            print(f"  step {k + 1:>3}: {now.speed * 3.6:6.1f} km/h (reference {ref.speed * 3.6:6.1f}), "
                  f"position error {error:.3f} m")
    replayed = worst <= POSITION_TOLERANCE
    print(f"  replay of {len(reference)} steps: worst position error {worst:.3f} m -> "
          f"{'identical' if replayed else 'DIFFERENT'}")
    return right_after and replayed


if __name__ == "__main__":
    main()
