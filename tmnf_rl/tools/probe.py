"""First contact with the game: connection, state fields and frame conventions.

Run it with the game in a race on a map that starts with a straight (or pass
--map). It restarts the race, drives straight for 2 s, steers left briefly,
then rewinds and replays the straight to check determinism, and finally steers
right through the analog input (for analog_steer_step).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from tmnf_rl.env.actions import ACTIONS, action_index
from tmnf_rl.env.client import TMIClient
from tmnf_rl.env.geometry import heading_2d, left_of, rotation_check, world_to_local
from tmnf_rl.env.protocol import DEFAULT_PORT, STEER_FULL
from tmnf_rl.env.state import WHEEL_NAMES, CarState

from . import setup_logging

MATERIALS = (
    "Concrete Pavement Grass Ice Metal Sand Dirt Turbo DirtRoad Rubber SlidingRubber Test Rock Water Wood "
    "Danger Asphalt WetDirtRoad WetAsphalt WetPavement WetGrass Snow ResonantMetal GolfBall GolfWall "
    "GolfGround Turbo2 Bumper NotCollidable FreeWheeling TurboRoulette"
).split()

failures = 0


def check(name: str, ok: bool, detail: str = "", hint: str = "") -> None:
    global failures
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        failures += 1
        if hint:
            print(f"         -> {hint}")


def describe(state: CarState) -> None:
    print(f"  race time {state.race_time} ms, position {np.round(state.position, 2)}, "
          f"speed {state.speed * 3.6:.1f} km/h, gear {state.gear}, rpm {state.rpm:.0f}")
    print(f"  rotation rows {np.round(state.rotation, 3).tolist()}")
    print(f"  checkpoints {state.cp_count}, target {state.cp_target}, wall contact {state.lateral_contact}")
    for i, name in enumerate(WHEEL_NAMES):
        mat = state.wheel_material[i]
        mat_name = MATERIALS[mat] if 0 <= mat < len(MATERIALS) else str(mat)
        print(f"  {name:<12} contact={state.wheel_contact[i]!s:<5} sliding={state.wheel_sliding[i]!s:<5} "
              f"material={mat_name} damper={state.wheel_damper[i]:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--map", help='map to load, e.g. "My Challenges/Toy90.Challenge.Gbx"')
    parser.add_argument("--speed", type=float, default=1.0, help="game speed (1 = watchable)")
    parser.add_argument("--step-ms", type=int, default=50)
    args = parser.parse_args()
    setup_logging()

    client = TMIClient(port=args.port, timeout_s=60)
    game_state = client.connect()
    map_info = client.get_map()
    print(f"connected: game state {game_state}, map '{map_info.name}' (uid {map_info.uid or '-'})")
    client.set_plugin_timeout(60_000)
    client.set_step_period(args.step_ms)
    client.set_speed(args.speed)
    if args.map:
        client.execute(f'map "{args.map.strip(chr(34))}"')

    print("waiting for a race (load a map in the game if needed) ...")
    start = client.wait_for_race_start(restart=True, timeout_s=300)
    start_bytes = client.save_state()
    print(f"\nstart state ({len(start_bytes)} bytes):")
    describe(start)

    def drive(action: int, steps: int, steer: int | None = None) -> list[CarState]:
        states = []
        for _ in range(steps):
            client.act(*ACTIONS[action], steer=steer)
            states.append(client.wait_step())
        return states

    straight = action_index("straight", "accelerate")
    n = 2000 // args.step_ms

    print("\n1. accelerating straight for 2 s")
    t0 = time.perf_counter()
    run1 = drive(straight, n)
    real_ms = (time.perf_counter() - t0) * 1000 / n
    s = run1[-1]
    describe(s)
    times = np.array([start.race_time] + [x.race_time for x in run1])
    check("control ticks are evenly spaced", bool(np.all(np.diff(times) == args.step_ms)),
          f"spacing {sorted(set(np.diff(times).tolist()))} ms")
    check("the car is moving", s.speed > 5, f"{s.speed * 3.6:.1f} km/h",
          "did the car start on a straight, with nothing in the way?")
    active, other = rotation_check(s)
    check("rotation convention matches CurrentLocalSpeed", active < 0.05,
          f"error {active:.3f} (opposite convention {other:.3f})",
          "flip ROTATION_COLUMNS_ARE_AXES in tmnf_rl/env/geometry.py" if other < 0.05 else
          "neither convention matches; compare linear_speed and local_speed above")
    left, up, fwd = world_to_local(s.rotation, s.linear_speed)
    check("the car moves along its forward axis", fwd > 0.9 * s.speed,
          f"local velocity left={left:.2f} up={up:.2f} forward={fwd:.2f} m/s")
    check("all four wheels touch the ground", bool(s.wheel_contact.all()), str(s.wheel_contact.tolist()))

    print("\n2. steering left for 0.5 s")
    h0 = heading_2d(s.rotation)
    run2 = drive(action_index("left", "accelerate"), 500 // args.step_ms)
    turn = float(heading_2d(run2[-1].rotation) @ left_of(h0))
    check("the Left key turns the car toward geometry's 'left'", turn > 0, f"lateral heading change {turn:+.3f}",
          "flip WORLD_IS_RIGHT_HANDED in tmnf_rl/env/geometry.py")
    print(f"  the game's InputSteer with the Left key held: {run2[-1].input_steer:+.3f}")

    print("\n3. rewinding to the start")
    ok = client.rewind(start_bytes)
    back = client.get_state()
    check("rewind succeeds and restores the start", ok and back.race_time == start.race_time
          and np.array_equal(back.position, start.position),
          f"race time {back.race_time}, position {np.round(back.position, 3)}")

    print("\n4. replaying the 2 s straight")
    run3 = drive(straight, n)
    pos1 = np.array([x.position for x in run1])
    pos3 = np.array([x.position for x in run3])
    rot_equal = all(np.array_equal(a.rotation, b.rotation) for a, b in zip(run1, run3))
    check("the replay is bit-identical", np.array_equal(pos1, pos3) and rot_equal,
          f"max position difference {np.abs(pos1 - pos3).max():.2e} m")

    print(f"\n5. steering half right through the analog input (+{STEER_FULL // 2}) for 0.5 s, keys released")
    h0 = heading_2d(run3[-1].rotation)
    run5 = drive(straight, 500 // args.step_ms, steer=STEER_FULL // 2)
    client.set_steer(0)
    turn = float(heading_2d(run5[-1].rotation) @ left_of(h0))
    check("a positive analog steer turns the car right", turn < -0.01, f"lateral heading change {turn:+.3f}",
          "analog steering is ignored" if abs(turn) <= 0.01 else
          "TMInterface's analog steering is mirrored: negate ActionSet.steer_units in tmnf_rl/env/actions.py")
    print(f"  the game's InputSteer at +{STEER_FULL // 2}: {run5[-1].input_steer:+.3f}")

    print(f"\nreal time per {args.step_ms} ms control step at game speed {args.speed:g}: {real_ms:.2f} ms")
    print("all checks passed" if failures == 0 else f"{failures} check(s) failed")
    client.continue_()
    client.close()
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
