import dataclasses
import math

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from tmnf_rl.env import (
    ACTION_NAMES, ACTIONS, N_ACTIONS, NO_OP, EnvConfig, PursuitController, TMIClient, TMNFEnv, action_index,
)
from tmnf_rl.env.actions import ActionSet, Inputs
from tmnf_rl.env.state import STATE_STRUCT, CarState

from .fake_game import FakeGame, fake_centerline


@pytest.fixture
def centerline_path(tmp_path):
    path = tmp_path / "fake.npy"
    fake_centerline().save(path)
    return str(path)


def make(game: FakeGame, centerline_path: str, **overrides) -> TMNFEnv:
    cfg = EnvConfig(centerline=centerline_path, port=game.port, **overrides)
    return TMNFEnv(cfg, client=TMIClient(port=game.port, timeout_s=10))


def run(env: TMNFEnv, policy, max_steps: int = 2000):
    obs, info = env.reset()
    total = 0.0
    for _ in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        total += reward
        if terminated or truncated:
            break
    return total, info


def test_state_block_round_trip():
    ints = [1230, 1230, 1, 2, 3, -1, 3, 0] + [1, 0, 16, 1, 1, 16, 0, 0, 2, 1, 0, 16]
    floats = [float(i) / 7 for i in range(30)]
    data = STATE_STRUCT.pack(*ints, *floats)
    state = CarState.from_bytes(data)
    assert state.race_time == 1230 and state.in_race and not state.finished
    assert state.wheel_contact.tolist() == [True, True, False, True]
    assert state.wheel_sliding.tolist() == [False, True, False, False]
    assert state.wheel_material.tolist() == [16, 16, 2, 16]
    assert np.allclose(state.rotation.ravel(), floats[3:12], atol=1e-6)
    assert state.to_bytes() == data


def test_handshake_configures_the_plugin(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path, step_ms=100, game_speed=25.0, map='"My Challenges/Fake.Challenge.Gbx"')
        obs, info = env.reset()
        assert game.period == 100 and game.speed == 25.0
        assert "set unfocused_fps_limit false" in game.commands
        assert info["race_time_ms"] == 0
        assert env.observation_space.contains(obs)
        env.close()


def test_loads_the_map_from_the_menus(centerline_path, monkeypatch):
    from tmnf_rl.env import tmnf_env

    monkeypatch.setattr(tmnf_env, "WAKE_WAIT_S", 0.0)  # then wakes the window (test below)
    with FakeGame(in_race=False) as game:
        env = make(game, centerline_path, map="My Challenges/Fake.Challenge.Gbx")
        _, info = env.reset()
        assert [c for c in game.commands if c.startswith("map ")] == ['map "My Challenges/Fake.Challenge.Gbx"']
        assert info["race_time_ms"] == 0
        env.close()


def test_restarts_a_race_in_progress(centerline_path):
    with FakeGame(start_race_time=4000) as game:
        env = make(game, centerline_path)
        _, info = env.reset()
        assert info["race_time_ms"] == 0
        env.close()


def test_gymnasium_api(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path)
        check_env(env, skip_render_check=True)
        env.close()


def test_progress_reward_and_timing(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path)
        env.reset()
        rewards, times = [], []
        for _ in range(40):
            _, r, terminated, truncated, info = env.step(action_index("straight", "accelerate"))
            rewards.append(r)
            times.append(info["race_time_ms"])
            assert info["race_dt_ms"] == 50
        assert not (terminated or truncated)
        assert np.all(np.diff(times) == 50)
        assert rewards[-1] > rewards[0] > -0.02  # faster car, more progress per step
        assert info["progress_m"] > 10
        assert env.timing_anomalies == 0
        env.close()


def test_no_progress_terminates(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path, no_progress_ms=1000)
        _, info = run(env, lambda obs: action_index("straight", "coast"))
        assert info["reason"] == "no_progress"
        assert 1000 < info["race_time_ms"] <= 1100
        env.close()


def test_off_track_terminates(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path, max_center_distance_m=8.0)
        _, info = run(env, lambda obs: action_index("left", "accelerate"))
        assert info["reason"] == "off_track"
        env.close()


def test_off_track_waits_for_the_landing(centerline_path):
    left = action_index("left", "accelerate")
    with FakeGame() as game:
        env = make(game, centerline_path, max_center_distance_m=8.0, no_progress_ms=10_000,
                   off_track_while_airborne=False)
        env.reset()
        game.airborne = True
        for _ in range(200):
            _, _, terminated, _, info = env.step(left)
            assert not terminated and info["airborne"]
            if info["center_distance_m"] > 12.0:
                break
        else:
            pytest.fail("the car never left the line")
        game.airborne = False
        _, _, terminated, _, info = env.step(left)
        assert terminated and info["reason"] == "off_track" and not info["airborne"]
        env.close()


def test_final_jump_reward(centerline_path):
    straight, left = action_index("straight", "accelerate"), action_index("left", "accelerate")
    actions = [straight] * 5 + [left] * 3 + [straight] * 32  # a little off the line
    air = set(range(10, 15)) | set(range(25, 35))

    def episode(game, **overrides):
        env = make(game, centerline_path, center_distance_penalty=0.05, off_track_while_airborne=False, **overrides)
        env.reset()
        steps = []
        for k, a in enumerate(actions):
            game.airborne = k in air
            _, reward, terminated, _, info = env.step(a)
            assert not terminated
            state = env.client.last_state
            steps.append((reward, info, state.position.copy(), state.linear_speed.copy()))
        game.airborne = False
        env.close()
        return steps

    with FakeGame() as game:
        plain = episode(game)
        start = plain[20][1]["progress_m"]
        jump = episode(game, final_jump_from_m=start)
    finish = fake_centerline().points[-1]
    for k, ((r0, info, _, _), (r1, _, position, velocity)) in enumerate(zip(plain, jump)):
        if k in air and info["progress_m"] >= start:
            toward = (finish - position) / np.linalg.norm(finish - position)
            expected = 0.1 * float(velocity @ toward) * 0.05 + 0.05 * min(1.0, info["center_distance_m"] / 20.0)
            assert expected > 0 and info["center_distance_m"] > 0
            assert r1 - r0 == pytest.approx(expected)
        else:
            assert r1 == r0  # on the ground, or airborne before the final jump: proximity still counts


def test_landing_bonus(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path)
        controller = PursuitController(env.obs_builder)
        obs, _ = env.reset()
        actions, progress = [], []
        while True:
            actions.append(controller(obs))
            obs, reward, terminated, truncated, info = env.step(actions[-1])
            progress.append(info["progress_m"])
            if terminated or truncated:
                break
        assert info["reason"] == "finished" and not info["landing_bonus"]
        env.close()
        n = len(actions)  # the last step (index n - 1) finishes

        def episode(air: range, jump_from: int = n - 40) -> tuple[float, dict]:
            env = make(game, centerline_path, final_jump_from_m=progress[jump_from], landing_bonus=50.0)
            env.reset()
            for k, a in enumerate(actions):
                game.airborne = k in air
                _, reward, terminated, truncated, info = env.step(a)
            game.airborne = False
            env.close()
            assert info["reason"] == "finished"
            return reward, info

        last, info = episode(range(n - 30, n - 2))  # 1.4 s in the air, touches down one step before the finish
        assert info["landing_bonus"] and last == pytest.approx(reward + 50.0)
        assert episode(range(n - 30, n))[1]["landing_bonus"]  # crosses the line in the air
        assert not episode(range(n - 30, n - 9))[1]["landing_bonus"]  # lands 350-400 ms before the finish
        assert not episode(range(n - 12, n - 2))[1]["landing_bonus"]  # only 0.5 s in the air
        assert not episode(range(n - 30, n - 2), jump_from=n - 20)[1]["landing_bonus"]  # took off before the final jump

    with pytest.raises(ValueError, match="final_jump_from_m"):
        EnvConfig(centerline=centerline_path, landing_bonus=50.0)


def test_finish_air_bonus(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path)
        controller = PursuitController(env.obs_builder)
        obs, _ = env.reset()
        actions, progress = [], []
        while True:
            actions.append(controller(obs))
            obs, reward, terminated, truncated, info = env.step(actions[-1])
            progress.append(info["progress_m"])
            if terminated or truncated:
                break
        assert info["reason"] == "finished" and info["final_air_ms"] == 0 and info["air_bonus"] == 0.0
        env.close()
        n = len(actions)  # the last step (index n - 1) finishes

        def episode(*flights: range, jump_from: int = n - 40) -> tuple[float, dict]:
            env = make(game, centerline_path, final_jump_from_m=progress[jump_from], finish_air_bonus_per_s=10.0)
            env.reset()
            for k, a in enumerate(actions):
                game.airborne = any(k in f for f in flights)
                _, reward, terminated, truncated, info = env.step(a)
            game.airborne = False
            env.close()
            assert info["reason"] == "finished"
            return reward, info

        last, info = episode(range(n - 30, n - 2))  # 28 ticks in the air, touches down one step before the finish
        assert info["final_air_ms"] == 1400 and info["air_bonus"] == pytest.approx(14.0)
        assert last == pytest.approx(reward + 14.0)
        _, info = episode(range(n - 30, n))  # crosses the line in the air: measured up to the finish
        assert 1400 < info["final_air_ms"] <= 1450
        assert info["air_bonus"] == pytest.approx(info["final_air_ms"] / 100)
        _, info = episode(range(n - 30, n - 20), range(n - 15, n - 2))  # two flights: the longer one counts
        assert info["final_air_ms"] == 650
        _, info = episode(range(n - 30, n - 2), jump_from=n - 20)  # took off before the final jump
        assert info["final_air_ms"] == 0 and info["air_bonus"] == 0.0

    with pytest.raises(ValueError, match="final_jump_from_m"):
        EnvConfig(centerline=centerline_path, finish_air_bonus_per_s=10.0)


def test_slide_reward(centerline_path, tmp_path):
    accelerate, brake = action_index("straight", "accelerate"), action_index("straight", "brake")
    actions = [accelerate] * 20 + [brake] * 6 + [accelerate] * 20
    slide = set(range(3, 12)) | set(range(20, 46))  # before and in the zone, then braking and back up

    def episode(game, **overrides):
        env = make(game, centerline_path, **overrides)
        env.reset()
        steps = []
        for k, a in enumerate(actions):
            game.sliding = k in slide
            _, reward, terminated, _, info = env.step(a)
            assert not terminated and info["sliding"] == (k in slide)
            steps.append((reward, info))
        game.sliding = False
        env.close()
        return steps

    with FakeGame() as game:
        plain = episode(game)
        zone = (plain[8][1]["progress_m"], plain[40][1]["progress_m"])
        slid = episode(game, slide_zones_m=(zone,), slide_reward_per_kmh=0.1)
    speeds = [info["speed_kmh"] for _, info in plain]
    paid = [info["slide_reward"] for _, info in slid]
    assert all(r1 - r0 == pytest.approx(p) for (r0, _), (r1, _), p in zip(plain, slid, paid))
    assert paid[:8] == [0.0] * 8  # sliding before the zone
    assert paid[8] == pytest.approx(0.1 * (speeds[8] - speeds[7]))  # measured from the step before the zone
    assert all(p > 0 for p in paid[9:12])  # sliding and gaining speed in the zone
    assert paid[12:26] == [0.0] * 14  # gaining without sliding, then braking
    regained = [k for k in range(26, 40) if paid[k] > 0]
    best = max(speeds[7:26])
    assert regained and speeds[regained[0] - 1] <= best < speeds[regained[0]]  # back above the best only
    assert paid[regained[0]] == pytest.approx(0.1 * (speeds[regained[0]] - best))
    assert paid[40:] == [0.0] * 6  # past the zone

    path = tmp_path / "env.yaml"
    path.write_text(f"centerline: {centerline_path}\nslide_zones_m:\n  - [680, 950]\n  - [1090, 1500]\n")
    assert EnvConfig.from_yaml(path).slide_zones_m == ((680, 950), (1090, 1500))
    with pytest.raises(ValueError, match="slide_zones_m"):
        EnvConfig(centerline=centerline_path, slide_zones_m=((950, 680),))


def test_slide_reward_by_slip_angle(centerline_path):
    accelerate, brake = action_index("straight", "accelerate"), action_index("straight", "brake")
    actions = [accelerate] * 20 + [brake] * 6 + [accelerate] * 34

    def slip(k):
        return 1.5 if k < 45 else -6.0  # half of slide_full_slip_deg, then past it (to the right)

    def episode(game, **overrides):
        env = make(game, centerline_path, **overrides)
        env.reset()
        infos = []
        for k, a in enumerate(actions):
            game.slip_deg = slip(k)
            _, _, terminated, _, info = env.step(a)
            assert not terminated and info["slip_deg"] == pytest.approx(slip(k))
            infos.append(info)
        game.slip_deg = 0.0
        env.close()
        return infos

    with FakeGame() as game:
        plain = episode(game)
        zone = (plain[22]["progress_m"], plain[55]["progress_m"])  # entered while braking
        game.sliding = True
        flagged = episode(game, slide_zones_m=(zone,))
        game.sliding = False
        slipped = episode(game, slide_zones_m=(zone,), slide_full_slip_deg=3.0)
    speeds = [info["speed_kmh"] for info in plain]
    tops = [max([0.0, *speeds[:k]]) for k in range(len(speeds))]  # fastest before each step

    # wheel-flag mode: speed lost braking before the zone pays again when regained in it
    assert any(info["slide_reward"] > 0 and speeds[k] <= tops[26] for k, info in enumerate(flagged))
    # slip mode: only speed above the episode's top pays, times |slip| / 3 degrees (at most 1)
    paid = [info["slide_reward"] for info in slipped]
    in_zone = range(22, 55)
    expected = [0.1 * max(0.0, v - tops[k]) * min(1.0, abs(slip(k)) / 3.0) if k in in_zone else 0.0
                for k, v in enumerate(speeds)]
    assert paid == pytest.approx(expected)
    assert any(p > 0 for p in paid[:45]) and any(p > 0 for p in paid[45:])  # both slip factors used
    assert slipped[-1]["slide_reward_total"] == pytest.approx(sum(paid))
    assert slipped[-1]["zone_slip_deg"] == pytest.approx(np.mean([abs(slip(k)) for k in in_zone]))
    assert plain[-1]["zone_slip_deg"] is None and plain[-1]["slide_reward_total"] == 0.0

    with pytest.raises(ValueError, match="slide_full_slip_deg"):
        EnvConfig(centerline=centerline_path, slide_full_slip_deg=0.0)


def test_perfect_speedslide_angle():
    from tmnf_rl.env.speedslide import closeness, max_side_friction, perfect_slip_deg, surface_multiplier

    # TM-AlgoCrack: perfect |lateral speed| = max side friction / 10, the friction 60 at 400 km/h, 55 from 500 on
    assert perfect_slip_deg(400 / 3.6) == pytest.approx(math.degrees(math.atan(6.0 / (400 / 3.6))))
    assert perfect_slip_deg(700 / 3.6) == pytest.approx(math.degrees(math.atan(5.5 / (700 / 3.6))))
    assert max_side_friction(450) == pytest.approx(57.5) and max_side_friction(50) == 80
    assert 3.08 < perfect_slip_deg(400 / 3.6) < 3.1 and 2.2 < perfect_slip_deg(510 / 3.6) < 2.25
    # grass 0.15 and dirt 0.25 of the friction, every other surface 1; the wheels touching the ground only
    asphalt, grass, dirt = 16, 2, 6
    touching = np.array([1, 1, 0, 0], bool)
    assert surface_multiplier(touching, np.array([asphalt, grass, dirt, dirt])) == pytest.approx(0.575)
    assert surface_multiplier(np.ones(4, bool), np.array([dirt] * 4)) == pytest.approx(0.25)
    assert surface_multiplier(np.zeros(4, bool), np.zeros(4, int)) == 0.0
    v = 450 / 3.6
    assert perfect_slip_deg(v, 0.5) == pytest.approx(math.degrees(math.atan(57.5 * 0.5 / 10 / v)))
    # 1 at the angle (either side of the car), 0 with no slip and at twice the angle (tolerance 1)
    assert closeness(-3.0, 3.0, 1.0) == closeness(3.0, 3.0, 1.0) == 1.0
    assert closeness(1.5, 3.0, 1.0) == closeness(-4.5, 3.0, 1.0) == pytest.approx(0.5)
    assert closeness(0.0, 3.0, 1.0) == closeness(7.0, 3.0, 1.0) == 0.0
    assert closeness(2.25, 3.0, 0.5) == pytest.approx(0.5)


def test_in_polygon():
    from tmnf_rl.env.geometry import in_polygon

    l_shape = np.array([[0, 0], [0, 10], [5, 10], [5, 5], [10, 5], [10, 0]], float)  # (x, z)
    assert in_polygon(np.array([2.0, 8.0]), l_shape) and in_polygon(np.array([8.0, 2.0]), l_shape)
    assert not in_polygon(np.array([8.0, 8.0]), l_shape)  # the notch
    assert not in_polygon(np.array([-1.0, 5.0]), l_shape) and not in_polygon(np.array([5.0, 11.0]), l_shape)


def _box_around(centerline_path: str, s0: float, s1: float, half_width: float = 10.0) -> tuple:
    """A slide_zones_xz polygon around the line from s0 to s1 (on a straight): the same zone as [s0, s1]."""
    from tmnf_rl.env.centerline import Centerline

    line = Centerline.load(centerline_path)
    a, b = line.point_at(s0)[[0, 2]], line.point_at(s1)[[0, 2]]
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]]) * half_width
    return tuple(tuple(float(c) for c in v) for v in (a + n, b + n, b - n, a - n))


def test_slide_zones_as_polygons(centerline_path, tmp_path):
    accelerate = action_index("straight", "accelerate")

    def episode(game, **overrides):
        env = make(game, centerline_path, slide_full_slip_deg=3.0, **overrides)
        env.reset()
        infos = []
        for _ in range(50):
            game.slip_deg = 2.0
            infos.append(env.step(accelerate)[4])
        game.slip_deg = 0.0
        env.close()
        return infos

    with FakeGame() as game:
        plain = episode(game)
        zone = (plain[15]["progress_m"] + 0.01, plain[35]["progress_m"] + 0.01)
        assert zone[1] < 140  # on the first straight
        by_progress = episode(game, slide_zones_m=(zone,))
        by_position = episode(game, slide_zones_xz=(_box_around(centerline_path, *zone),))
    paid = [info["slide_reward"] for info in by_position]
    assert paid == pytest.approx([info["slide_reward"] for info in by_progress])
    assert sum(p > 0 for p in paid) >= 15 and paid[:16] == [0.0] * 16 and paid[36:] == [0.0] * 14
    assert by_position[-1]["zone_slip_deg"] == pytest.approx(2.0)

    polygon = _box_around(centerline_path, *zone)
    path = tmp_path / "zones.yaml"
    path.write_text(f"centerline: {centerline_path}\nslide_zones_xz:\n  - {[list(v) for v in polygon]}\n")
    assert EnvConfig.from_yaml(path).slide_zones_xz == (polygon,)
    with pytest.raises(ValueError, match="not both"):
        EnvConfig(centerline=centerline_path, slide_zones_m=(zone,), slide_zones_xz=(polygon,))
    with pytest.raises(ValueError, match="slide_zones_xz"):
        EnvConfig(centerline=centerline_path, slide_zones_xz=(((0, 0), (1, 1)),))


def test_speedslide_reward(centerline_path):
    from tmnf_rl.env.speedslide import perfect_slip_deg

    accelerate = action_index("straight", "accelerate")

    def slip(k):  # degrees: under, near the angle, over (to the right), near the angle, in the air
        return 1.0 if k < 30 else 2.5 if k < 45 else -9.0 if k < 50 else 2.5

    def episode(game, **overrides):
        env = make(game, centerline_path, **overrides)
        env.reset()
        infos, s = [], 0.0
        for k in range(60):
            game.slip_deg, game.airborne = slip(k), 55 <= k
            _, _, terminated, _, info = env.step(accelerate)
            assert not terminated
            info["progress_step"], s = info["progress_m"] - s, info["progress_m"]
            infos.append(info)
        game.slip_deg, game.airborne = 0.0, False
        env.close()
        return infos

    def expected(infos, rate, min_kmh, zone=None):
        paid = []
        for k, info in enumerate(infos):
            ok = info["speed_kmh"] >= min_kmh and not info["airborne"]
            if zone is not None:
                ok = ok and zone[0] <= info["progress_m"] < zone[1]
            perfect = perfect_slip_deg(info["speed_kmh"] / 3.6 * math.cos(math.radians(slip(k))))
            share = max(0.0, 1 - abs(abs(slip(k)) - perfect) / perfect)
            paid.append(rate * share * max(0.0, info["progress_step"]) if ok else 0.0)
        return paid

    with FakeGame() as game:
        off = episode(game)
        speeds = [info["speed_kmh"] for info in off]
        min_kmh = speeds[20]  # the reward starts at step 20
        everywhere = episode(game, speedslide_reward_per_m=0.4, speedslide_min_kmh=min_kmh)
        zone = (off[25]["progress_m"] + 0.01, off[47]["progress_m"] + 0.01)
        assert zone[1] < 140  # on the first straight
        zoned = episode(game, speedslide_reward_per_m=0.4, speedslide_min_kmh=min_kmh,
                        slide_zones_xz=(_box_around(centerline_path, *zone),))

    paid = [info["speedslide_reward"] for info in everywhere]
    assert paid == pytest.approx(expected(everywhere, 0.4, min_kmh))
    assert paid[:20] == [0.0] * 20 and all(p > 0 for p in paid[20:45]) and paid[55:] == [0.0] * 5
    assert max(paid[30:45]) > 2 * max(paid[20:30])  # closer to the angle pays more per metre
    assert everywhere[-1]["speedslide_reward_total"] == pytest.approx(sum(paid))
    perfect_25 = perfect_slip_deg(speeds[25] / 3.6 * math.cos(math.radians(1.0)))
    assert everywhere[25]["perfect_slip_deg"] == pytest.approx(perfect_25)
    assert everywhere[10]["perfect_slip_deg"] is None and everywhere[57]["perfect_slip_deg"] is None
    ratios = [abs(slip(k)) / info["perfect_slip_deg"] for k, info in enumerate(everywhere) if info["perfect_slip_deg"]]
    assert everywhere[-1]["speedslide_ratio"] == pytest.approx(np.mean(ratios))
    assert [info["speedslide_reward"] for info in zoned] == pytest.approx(expected(zoned, 0.4, min_kmh, zone))
    assert all(info["speedslide_reward"] == 0.0 for info in off) and off[-1]["speedslide_ratio"] is None

    with pytest.raises(ValueError, match="speedslide_tolerance"):
        EnvConfig(centerline=centerline_path, speedslide_tolerance=0.0)


def test_drift_reward(centerline_path, tmp_path):
    accelerate = action_index("straight", "accelerate")

    def slip(k):  # degrees: drift, then a spin, full drift, drift in the air, too little slip, drift to the right
        return 10.0 if k < 60 else 50.0 if k < 65 else 20.0 if k < 70 else 10.0 if k < 75 else 3.0 if k < 80 else -12.0

    def episode(game, **overrides):
        env = make(game, centerline_path, **overrides)
        env.reset()
        infos = []
        for k in range(100):
            game.slip_deg, game.airborne = slip(k), 70 <= k < 75
            _, _, terminated, _, info = env.step(accelerate)
            assert not terminated
            infos.append(info)
        game.slip_deg, game.airborne = 0.0, False
        env.close()
        return infos

    def expected(infos, zone=None):
        paid = []
        for k, info in enumerate(infos):
            ok = info["speed_kmh"] >= 100 and not info["airborne"] and abs(slip(k)) <= 45
            if zone is not None:
                ok = ok and zone[0] <= info["progress_m"] < zone[1]
            paid.append(2.0 * min(1.0, max(0.0, (abs(slip(k)) - 5) / 10)) * 0.05 if ok else 0.0)
        return paid

    with FakeGame() as game:
        everywhere = episode(game, drift_reward_per_s=2.0)
        zone = (everywhere[66]["progress_m"], everywhere[85]["progress_m"])
        zoned = episode(game, drift_reward_per_s=2.0, drift_zones_m=(zone,))
        off = episode(game)

    speeds = [info["speed_kmh"] for info in everywhere]
    assert min(speeds[:60]) < 100 <= max(speeds[:60])  # the first drift starts below 100 km/h
    paid = [info["drift_reward"] for info in everywhere]
    assert paid == pytest.approx(expected(everywhere))
    assert [p for k, p in enumerate(paid[:60]) if speeds[k] < 100] == pytest.approx([0.0] * sum(v < 100 for v in speeds[:60]))
    assert paid[67] == pytest.approx(0.1) and paid[90] == pytest.approx(0.07)  # full share; 12 degrees right
    assert everywhere[-1]["drift_reward_total"] == pytest.approx(sum(paid))
    assert [info["drift_reward"] for info in zoned] == pytest.approx(expected(zoned, zone))
    assert all(info["drift_reward"] == 0.0 for info in off)

    path = tmp_path / "drift.yaml"
    path.write_text(f"centerline: {centerline_path}\ndrift_reward_per_s: 2.0\ndrift_zones_m:\n  - [780, 830]\n")
    assert EnvConfig.from_yaml(path).drift_zones_m == ((780, 830),)
    with pytest.raises(ValueError, match="drift_min_slip_deg"):
        EnvConfig(centerline=centerline_path, drift_min_slip_deg=15.0, drift_full_slip_deg=15.0)


def test_falling_off_ends_the_episode(centerline_path, tmp_path):
    from tmnf_rl.env.centerline import Centerline

    accelerate = action_index("straight", "accelerate")
    with FakeGame() as game:
        env = make(game, centerline_path, fall_drop_m=5.0, fall_penalty=10.0)
        env.reset()
        for _ in range(10):
            env.step(accelerate)
        game.height = -4.9  # the line is at height 0
        _, reward, terminated, _, _ = env.step(accelerate)
        assert not terminated
        game.height = -5.1
        _, fell_reward, terminated, _, info = env.step(accelerate)
        assert terminated and info["reason"] == "fell"
        assert fell_reward == pytest.approx(reward - 10.0, abs=0.05)  # one more step of progress, minus the penalty
        env.close()

        game.height = -8.0  # off by default
        env = make(game, centerline_path)
        env.reset()
        _, _, terminated, _, _ = env.step(accelerate)
        assert not terminated
        env.close()
        game.height = 0.0

    # A line that drops 20 m between 10 and 20 m: a car below the line where it starts, but above where it
    # drops within the window, has not fallen.
    line = fake_centerline()
    points = line.points.copy()
    points[:, 1] = -20.0 * np.clip((line.s - 10.0) / 10.0, 0.0, 1.0)
    Centerline(points, line.meta).save(tmp_path / "drop.npy")
    with FakeGame() as game:
        for window, falls in ((30.0, False), (0.0, True)):
            env = make(game, str(tmp_path / "drop.npy"), fall_drop_m=5.0, fall_window_m=window)
            env.reset()
            for _ in range(10):
                env.step(accelerate)
            game.height = -14.0
            _, _, terminated, _, info = env.step(accelerate)
            game.height = 0.0
            assert terminated == falls and info["reason"] == ("fell" if falls else None)
            env.close()
    with pytest.raises(ValueError, match="fall_drop_m"):
        EnvConfig(centerline=centerline_path, fall_drop_m=0.0)


def test_wall_contact_penalty(centerline_path, tmp_path):
    accelerate, coast = action_index("straight", "accelerate"), action_index("straight", "coast")
    contact = {10, 11, 12, 30, 31, 50}  # three contacts: 3 steps, 2 steps, 1 step

    def episode(game, **overrides):
        env = make(game, centerline_path, **overrides)
        env.reset()
        rewards, infos = [], []
        for k in range(60):
            game.wall_contact = k in contact
            _, reward, terminated, _, info = env.step(accelerate)
            assert not terminated
            rewards.append(reward)
            infos.append(info)
        game.wall_contact = False
        env.close()
        return np.array(rewards), infos

    with FakeGame() as game:
        off, infos = episode(game)
        zone = (infos[25]["progress_m"], infos[40]["progress_m"])  # around the second contact only
        everywhere, _ = episode(game, wall_contact_penalty=0.5)
        zoned, zoned_infos = episode(game, wall_contact_penalty=0.5, wall_contact_zones_m=(zone,))

    assert [info["wall_contact"] for info in infos] == [k in contact for k in range(60)]
    # where each contact began, logged with or without a penalty
    assert infos[-1]["wall_hits_m"] == tuple(round(infos[k]["progress_m"], 1) for k in (10, 30, 50))
    assert all(info["wall_penalty"] == 0.0 for info in infos) and infos[-1]["wall_penalty_total"] == 0.0
    assert off - everywhere == pytest.approx([0.5 if k in contact else 0.0 for k in range(60)])
    assert off - zoned == pytest.approx([0.5 if k in (30, 31) else 0.0 for k in range(60)])
    assert zoned_infos[-1]["wall_penalty_total"] == pytest.approx(1.0)
    assert zoned_infos[-1]["wall_hits_m"] == infos[-1]["wall_hits_m"]

    # Not refunded with the stall penalties: a car that stalls against a wall pays for every step of it.
    totals, steps = {}, {}
    with FakeGame() as game:
        for penalty in (0.0, 0.5):
            env = make(game, centerline_path, no_progress_ms=1000, refund_stall_penalties=True,
                       wall_contact_penalty=penalty)
            taken = []

            def policy(obs):
                taken.append(len(taken))
                game.wall_contact = len(taken) > 10  # touching from the 11th step on, while coasting to a stop
                return accelerate if len(taken) <= 10 else coast

            totals[penalty], info = run(env, policy)
            game.wall_contact = False
            assert info["reason"] == "no_progress" and info["wall_hits_m"]
            steps[penalty] = len(taken)
            env.close()
    assert steps[0.0] == steps[0.5] > 30
    assert totals[0.0] - totals[0.5] == pytest.approx(0.5 * (steps[0.5] - 10))

    path = tmp_path / "walls.yaml"
    path.write_text(f"centerline: {centerline_path}\nwall_contact_penalty: 0.5\nwall_contact_zones_m:\n  - [405, 605]\n")
    assert EnvConfig.from_yaml(path).wall_contact_zones_m == ((405, 605),)
    with pytest.raises(ValueError, match="wall_contact_penalty"):
        EnvConfig(centerline=centerline_path, wall_contact_penalty=-1.0)
    with pytest.raises(ValueError, match="wall_contact_zones_m"):
        EnvConfig(centerline=centerline_path, wall_contact_zones_m=((605.0, 405.0),))


def test_wall_contact_ends_the_episode(centerline_path):
    accelerate, left = action_index("straight", "accelerate"), action_index("left", "accelerate")
    contact = {10, 11, 30}  # one contact before the zone, one inside it

    def episode(game, **overrides):
        env = make(game, centerline_path, center_distance_penalty=0.05, max_center_distance_m=10.0, **overrides)
        env.reset()
        rewards, infos = [], []
        for k in range(60):
            game.wall_contact = k in contact
            # steering left first takes the car off the line: center-distance penalties to refund
            _, reward, terminated, truncated, info = env.step(left if k < 10 else accelerate)
            rewards.append(reward)
            infos.append(info)
            if terminated or truncated:
                break
        game.wall_contact = False
        env.close()
        return rewards, infos

    with FakeGame() as game:
        free, infos = episode(game)
        zone = (infos[20]["progress_m"], infos[40]["progress_m"])
        ended, ended_infos = episode(game, wall_contact_penalty=5.0, wall_contact_zones_m=(zone,),
                                     wall_contact_ends=True)
        refunded, refunded_infos = episode(game, wall_contact_penalty=5.0, wall_contact_zones_m=(zone,),
                                           wall_contact_ends=True, wall_contact_refund_penalties=True)
        anywhere, anywhere_infos = episode(game, wall_contact_ends=True)  # no zones: any contact, no penalty

    assert len(free) == 60 and free[30] > 0
    # the contact before the zone is only logged; the one in it ends the episode, terminated, with the penalty
    assert len(ended) == 31 and ended_infos[-1]["reason"] == "wall"
    assert ended_infos[-1]["wall_hits_m"] == tuple(round(infos[k]["progress_m"], 1) for k in (10, 30))
    assert ended[:30] == pytest.approx(free[:30]) and ended[30] == pytest.approx(free[30] - 5.0)
    # refunded: every per-step penalty so far (time and center distance) comes back on the wall ending
    paid = sum(0.01 + 0.05 * min(1.0, info["center_distance_m"] / 10.0) for info in infos[:31])
    assert paid > 0.31 + 0.05  # some center-distance penalty in it
    assert refunded[:30] == pytest.approx(free[:30]) and refunded[30] == pytest.approx(free[30] - 5.0 + paid)
    assert len(anywhere) == 11 and anywhere_infos[-1]["reason"] == "wall" and anywhere[-1] == pytest.approx(free[10])

    with pytest.raises(ValueError, match="wall_contact_ends"):
        EnvConfig(centerline=centerline_path, wall_contact_refund_penalties=True)


def test_a_game_that_ignores_the_inputs_is_woken_then_given_up(centerline_path, monkeypatch):
    from tmnf_rl.env import tmnf_env
    from tmnf_rl.env.client import TMIError

    accelerate, coast = action_index("straight", "accelerate"), action_index("straight", "coast")
    monkeypatch.setattr(tmnf_env, "WAKE_WAIT_S", 0.0)
    with FakeGame() as game:
        env = make(game, centerline_path, no_progress_ms=10_000)
        woken = []

        def wake(port):  # what clicking the window does: the game takes inputs again
            woken.append((port, env.client.connected))
            game.ignore_inputs = False
            return True

        monkeypatch.setattr(tmnf_env, "wake_inputs", wake)
        env.reset()
        game.ignore_inputs = True
        for _ in range(tmnf_env.INPUT_WAKE_STEPS):
            env.step(coast)  # not accelerating: nothing to notice
        for _ in range(tmnf_env.INPUT_WAKE_STEPS - 1):
            env.step(accelerate)
        assert not woken
        with pytest.raises(TMIError, match="ignored the inputs"):  # the collectors start a new episode on it
            env.step(accelerate)
        assert woken == [(game.port, False)]  # clicked while the game ran on its own
        env.reset()  # reconnects
        for _ in range(20):
            _, _, terminated, _, info = env.step(accelerate)
        assert not terminated and info["speed_kmh"] > 0
        env.close()

        # A click that does not help: the next time, before any input got through, it gives up.
        monkeypatch.setattr(tmnf_env, "wake_inputs", lambda port: woken.append(port) or True)
        env = make(game, centerline_path, no_progress_ms=10_000)
        env.reset()
        game.ignore_inputs = True
        with pytest.raises(TMIError):
            for _ in range(tmnf_env.INPUT_WAKE_STEPS):
                env.step(accelerate)
        env.reset()
        with pytest.raises(tmnf_env.InputsIgnoredError, match=f"port {game.port}"):
            for _ in range(tmnf_env.INPUT_WAKE_STEPS):
                env.step(accelerate)
        assert woken[1:] == [game.port]
        game.ignore_inputs = False
        env.close()


def test_a_map_loaded_by_command_gets_its_window_woken(centerline_path, monkeypatch):
    from tmnf_rl.env import tmnf_env

    woken = []
    monkeypatch.setattr(tmnf_env, "WAKE_WAIT_S", 0.0)
    monkeypatch.setattr(tmnf_env, "wake_inputs", lambda port: woken.append(port) or True)
    with FakeGame() as game:
        env = make(game, centerline_path, map="My Challenges/Fake.Challenge.Gbx")
        env.reset()  # in a race on the expected map: nothing loaded
        env.close()
        assert woken == [] and not any(c.startswith("map ") for c in game.commands)
        game.map_uid = "another-uid"  # on another map: the env loads its own by command, then wakes the window
        env = make(game, centerline_path, map="My Challenges/Fake.Challenge.Gbx")
        _, info = env.reset()
        assert woken == [game.port] and sum(c.startswith("map ") for c in game.commands) == 1
        for _ in range(20):
            _, _, terminated, _, info = env.step(action_index("straight", "accelerate"))
        assert not terminated and info["speed_kmh"] > 0
        env.close()


def test_wall_rays_in_the_observation(centerline_path, tmp_path):
    from tmnf_rl.env.walls import WallMap

    floor = np.zeros((80, 900), dtype=bool)  # x from -20 m, z from -50 m, 0.5 m pixels
    floor[20:60, :] = True  # walls at x = -10 and x = +10 along the first straight
    WallMap(floor, (-20.0, -50.0), 0.5, {"map_uid": "fake-uid"}).save(tmp_path / "walls.npz")
    with FakeGame() as game:
        plain = make(game, centerline_path)
        assert "rays" not in plain.layout and plain.observation_space.shape == (45,)
        plain.close()
        env = make(game, centerline_path, walls=str(tmp_path / "walls.npz"), ray_max_m=50.0)
        obs, _ = env.reset()
        assert env.observation_space.shape == (49,) and env.observation_space.contains(obs)
        # at the start, facing +z: each wheel is 0.9 m from the middle, its ray 45 degrees outward
        assert obs[env.layout["rays"]] * 50 == pytest.approx([(10 - 0.9) * np.sqrt(2)] * 4, abs=0.5)
        env.close()


def test_car_dynamics_in_the_observation(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path, include_car_dynamics=True)
        obs, _ = env.reset()
        L = env.layout
        assert env.observation_space.shape == (53,) and env.observation_space.contains(obs)
        assert obs[L["tilt"]] == pytest.approx([0, 0, 1])  # level: world up is the car's up
        assert obs[L["gear"]] == pytest.approx([0.2])  # the fake game always reports gear 1
        for _ in range(20):
            obs, *_ = env.step(action_index("left", "accelerate"))
        # on level ground the rotation is all yaw, as in yaw_rate
        assert obs[L["angular_velocity"]] == pytest.approx([0, 0, obs[L["yaw_rate"]][0]], abs=1e-6)
        assert obs[L["yaw_rate"]][0] > 0.1

        # nose 30 degrees up, pitching up at 1 rad/s and rolling at 2 rad/s
        a = np.radians(30)
        rotation = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])  # columns: left, up, forward
        left_axis, forward_axis = rotation[:, 0], rotation[:, 2]
        state = dataclasses.replace(
            CarState.from_bytes(bytes(STATE_STRUCT.size)), in_race=True, rotation=rotation,
            angular_speed=1.0 * left_axis + 2.0 * forward_axis, gear=3, turning_rate=-0.4,
        )
        obs = env.obs_builder.build(state, env.centerline.project(state.position), 0)
        assert obs[L["tilt"]] == pytest.approx([0.5, 0, np.cos(a)], abs=1e-6)
        assert obs[L["angular_velocity"]] == pytest.approx(np.array([2, 1, 0]) / np.pi, abs=1e-6)
        assert obs[L["gear"]] == pytest.approx([0.6]) and obs[L["turning_rate"]] == pytest.approx([-0.4])
        env.close()


def test_center_distance_penalty(centerline_path):
    actions = [action_index("straight", "accelerate")] * 10 + [action_index("left", "accelerate")] * 50
    rewards, distances = {}, []
    with FakeGame() as game:
        for penalty in (0.0, 0.05):
            env = make(game, centerline_path, center_distance_penalty=penalty, max_center_distance_m=10.0)
            env.reset()
            rewards[penalty] = []
            for a in actions:
                _, reward, terminated, _, info = env.step(a)
                rewards[penalty].append(reward)
                distances.append(info["center_distance_m"])
                if terminated:
                    break
            env.close()
    assert info["reason"] == "off_track"
    distances = np.array(distances[len(rewards[0.0]):])  # those of the second run (the same trajectory)
    extra = np.array(rewards[0.0]) - np.array(rewards[0.05])
    assert np.allclose(extra, 0.05 * np.minimum(1.0, distances / 10.0))
    assert extra[-1] == pytest.approx(0.05)  # capped beyond max_center_distance_m


def test_center_distance_penalty_full_distance_and_horizontal(centerline_path):
    """center_distance_full_m: the full penalty nearer the line than the off-track limit;
    center_distance_horizontal: the horizontal offset counts, not the height above or below the line."""
    turn = [action_index("straight", "accelerate")] * 10 + [action_index("left", "accelerate")] * 50

    def episode(game, actions, height=0.0, **overrides):
        env = make(game, centerline_path, max_center_distance_m=10.0, **overrides)
        env.reset()
        game.height = height
        rewards, infos = [], []
        try:
            for a in actions:
                _, reward, terminated, _, info = env.step(a)
                rewards.append(reward)
                infos.append(info)
                if terminated:
                    break
        finally:
            game.height = 0.0
            env.close()
        return np.array(rewards), infos

    with FakeGame() as game:
        plain, infos = episode(game, turn)
        tight, _ = episode(game, turn, center_distance_penalty=0.05, center_distance_full_m=4.0)
        straight = [action_index("straight", "accelerate")] * 30
        raised, raised_infos = episode(game, straight, height=3.0)
        raised_3d, _ = episode(game, straight, height=3.0, center_distance_penalty=0.05, center_distance_full_m=4.0)
        raised_flat, _ = episode(game, straight, height=3.0, center_distance_penalty=0.05, center_distance_full_m=4.0,
                                 center_distance_horizontal=True)
    distances = np.array([info["center_distance_m"] for info in infos])
    assert np.allclose(plain - tight, 0.05 * np.minimum(1.0, distances / 4.0))
    assert ((distances > 4.0) & (distances < 10.0)).any()  # full penalty while still on track

    lateral = np.array([abs(info["lateral_m"]) for info in raised_infos])
    assert lateral.max() < 0.5 and all(info["center_distance_m"] > 2.9 for info in raised_infos)
    assert np.allclose(raised - raised_3d, 0.05 * np.minimum(1.0, [i["center_distance_m"] / 4.0 for i in raised_infos]))
    assert np.allclose(raised - raised_flat, 0.05 * lateral / 4.0)
    with pytest.raises(ValueError, match="center_distance_full_m"):
        EnvConfig(centerline=centerline_path, center_distance_full_m=0.0)


def test_stall_penalties_are_refunded(centerline_path):
    coast, accelerate = action_index("straight", "coast"), action_index("straight", "accelerate")
    totals = {}
    with FakeGame() as game:
        for refund in (False, True):
            env = make(game, centerline_path, no_progress_ms=1000, refund_stall_penalties=refund)
            totals["still", refund], info = run(env, lambda obs: coast)  # never moves
            assert info["reason"] == "no_progress"
            steps = iter(range(10**6))
            totals["moved", refund], info = run(env, lambda obs: accelerate if next(steps) < 10 else coast)
            assert info["reason"] == "no_progress" and info["progress_m"] > 5
            env.close()
    # a car that never leaves the start keeps its penalties: standing or reversing there is no safe 0
    assert totals["still", False] == totals["still", True] == pytest.approx(-0.01 * 21)
    # one that drove and then stalled gets back at least the no_progress_ms of stalling
    assert totals["moved", True] - totals["moved", False] >= 0.01 * 20 - 1e-9


def test_first_steer_noise(centerline_path):
    straight, left = action_index("straight", "accelerate"), action_index("left", "accelerate")
    with FakeGame() as game:
        env = make(game, centerline_path, first_steer_noise=0.00009)

        def episode(seed, first, n=60):
            env.reset(seed=seed)
            game.steer_commands.clear()
            for a in [first] + [straight] * (n - 1):
                env.step(a)
            return env.first_steer_offset, list(game.steer_commands), env.client.last_state.position.copy()

        offsets = {}
        for seed in range(12):
            offset, commands, position = episode(seed, straight)
            assert -5 <= offset <= 5  # 0.009% of 65536
            assert commands == [offset, 0]  # the first step only, then back to the binary inputs
            offsets.setdefault(offset, []).append(position)
        assert len(offsets) > 1
        for positions in offsets.values():  # same offset, same episode
            assert all(np.array_equal(p, positions[0]) for p in positions)
        a, b = (positions[0] for positions in list(offsets.values())[:2])
        assert not np.array_equal(a, b)  # another offset, another trajectory

        offset, commands, _ = episode(3, left)
        assert commands == [-(65536 - abs(offset)), 0]  # full lock, the offset pointing inward
        env.close()

    with pytest.raises(ValueError, match="first_steer_noise"):
        EnvConfig(centerline=centerline_path, first_steer_noise=1e-6)  # below one steering unit


def test_action_sets():
    binary = ActionSet.binary()
    assert binary.n == N_ACTIONS == 9 and binary.no_op == NO_OP
    assert ACTIONS[action_index("left", "brake")] == Inputs(True, False, False, True)
    assert ACTION_NAMES[:3] == ("left+accelerate", "left+coast", "left+brake")

    analog = ActionSet.analog_steps(0.1)
    assert len(analog.steer_levels) == 21 and analog.n == 63
    assert analog.steer_levels[0] == -1.0 and analog.steer_levels[10] == 0.0 and analog.steer_levels[-1] == 1.0
    a = analog.index(-0.3, "accelerate")
    assert analog.steer(a) == pytest.approx(-0.3) and analog.steer_units(a) == round(-0.3 * 65536)
    assert analog.inputs(a) == Inputs(False, False, True, False)  # the steering keys stay released
    assert analog.index("left", "coast") == 1 and analog.index(0.04, "brake") == analog.index("straight", "brake")
    assert analog.no_op == analog.index(0.0, "coast") and analog.names[a] == "steer-30%+accelerate"
    assert analog.features(a).tolist() == pytest.approx([-0.3, 1, 0, 0])
    assert ActionSet.analog_steps(0.25).steer_levels == (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
    with pytest.raises(ValueError, match="divide 1"):
        ActionSet.analog_steps(0.3)
    with pytest.raises(ValueError, match="divide 1"):
        EnvConfig(centerline="unused.npy", analog_steer_step=0.0)


def test_analog_steering(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path, analog_steer_step=0.1)
        assert env.action_space.n == 63
        obs, _ = env.reset()
        assert env.observation_space.shape == (45 - 9 + 4,) and env.observation_space.contains(obs)
        assert obs[env.layout["prev_action"]].tolist() == [0, 0, 1, 0]  # straight + coast

        def heading_change(steer: float, n: int = 10) -> float:
            env.reset()
            game.steer_commands.clear()
            for _ in range(10):
                env.step(env.actions.index(0.0, "accelerate"))
            for _ in range(n):
                obs, *_ = env.step(env.actions.index(steer, "accelerate"))
            assert game.inputs[:2] == [False, False]  # never the binary keys
            assert game.steer_commands == [0] * 10 + [round(steer * 65536)] * n  # every step
            assert obs[env.layout["prev_action"]] == pytest.approx([steer, 1, 0, 0])
            return float(obs[env.layout["track_angle"]][0])  # sin of the heading left of the track

        half_left, full_left, half_right = heading_change(-0.5), heading_change(-1.0), heading_change(0.5)
        assert 0 < half_left < full_left  # the fake game steers in proportion, negative = left
        assert half_right == pytest.approx(-half_left, abs=1e-6)
        check_env(env, skip_render_check=True)
        env.close()


def test_analog_steering_with_first_steer_noise(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path, analog_steer_step=0.1, first_steer_noise=0.00009)
        for seed in range(6):
            for steer in (0.3, -1.0, 1.0):
                env.reset(seed=seed)
                game.steer_commands.clear()
                for _ in range(3):
                    env.step(env.actions.index(steer, "accelerate"))
                offset, units = env.first_steer_offset, round(steer * 65536)
                # the offset on the first step only, pointing inward at full lock
                first = units + offset if abs(steer) < 1 else int(steer) * (65536 - abs(offset))
                assert game.steer_commands == [first, units, units]
        env.close()


def test_time_limit_truncates(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path, max_episode_ms=1500)
        obs, info = env.reset()
        for _ in range(100):
            obs, _, terminated, truncated, info = env.step(action_index("straight", "accelerate"))
            if terminated or truncated:
                break
        assert truncated and info["reason"] == "time_limit"
        env.close()


def test_baseline_finishes_and_episodes_replay_exactly(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path)
        controller = PursuitController(env.obs_builder)
        r1, info1 = run(env, controller)
        r2, info2 = run(env, controller)
        assert info1["reason"] == "finished"
        assert info1["finish_time_ms"] == info2["finish_time_ms"]
        assert r1 == r2
        assert r1 > 30  # progress (~36) + finish bonus
        env.close()


def test_start_state_option(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path)
        env.reset()
        for _ in range(20):
            env.step(action_index("straight", "accelerate"))
        mid = env.save_state()
        _, info = env.reset(options={"start_state": mid})
        assert info["race_time_ms"] == 1000
        assert info["progress_m"] > 5
        env.close()


def test_parallel_instances(centerline_path):
    from tmnf_rl.env import make_vec_env

    with FakeGame() as g1, FakeGame() as g2:
        envs = make_vec_env(EnvConfig(centerline=centerline_path), [g1.port, g2.port])
        obs, _ = envs.reset()
        assert obs.shape == (2, envs.single_observation_space.shape[0])
        for _ in range(10):
            obs, rewards, *_ = envs.step(np.array([1, 0]))
        assert envs.get_attr("timing_anomalies") == (0, 0)
        envs.close()


def test_client_refuses_to_deadlock(centerline_path):
    with FakeGame() as game:
        client = TMIClient(port=game.port, timeout_s=5)
        client.connect(wait_s=5)
        assert client.pending
        with pytest.raises(Exception, match="waiting for us"):
            client.wait_step()
        client.continue_()
        state = client.wait_step()
        assert client.pending and state.race_time < 0
        client.close()


def test_close_disconnects_while_paused():
    """A fast game sends its next step right after C_CONTINUE. Closing with that
    step unread makes Windows reset the connection, which also discards our
    C_DISCONNECT on the game's side, so close() must read the step first."""
    import socket
    import struct
    import threading
    import time

    from tmnf_rl.env.protocol import PROTOCOL_VERSION, GameState, Msg

    server = socket.create_server(("127.0.0.1", 0))
    received = []

    def game():
        conn, _ = server.accept()
        conn.sendall(struct.pack("<iii", Msg.S_HELLO, PROTOCOL_VERSION, GameState.LOCAL_RACE))
        assert struct.unpack("<i", conn.recv(4))[0] == Msg.C_CONTINUE
        conn.sendall(struct.pack("<i", Msg.S_STEP) + bytes(STATE_STRUCT.size))
        time.sleep(0.2)  # the client has closed by now
        try:
            received.append(struct.unpack("<i", conn.recv(4))[0])
        except OSError as err:
            received.append(err)
        conn.close()

    thread = threading.Thread(target=game)
    thread.start()
    client = TMIClient(port=server.getsockname()[1], timeout_s=5)
    client.connect(wait_s=5)
    client.continue_()
    client.close()
    thread.join(5)
    server.close()
    assert received == [Msg.C_DISCONNECT]


def test_reverse_penalty(centerline_path):
    accelerate, brake = action_index("straight", "accelerate"), action_index("straight", "brake")

    def episode(game, actions, **overrides):
        env = make(game, centerline_path, **overrides)
        env.reset()
        rewards, infos = [], []
        for a in actions:
            _, reward, terminated, _, info = env.step(a)
            assert not terminated
            rewards.append(reward)
            infos.append(info)
        env.close()
        return np.array(rewards), infos

    backward = [brake] * 30  # reverses out of the start (1.5 s: before no_progress_ms ends it)
    there_and_back = [accelerate] * 40 + [brake] * 30  # brakes to a stop ~20 m in, then reverses there
    with FakeGame() as game:
        off, infos = episode(game, backward)
        on, on_infos = episode(game, backward, reverse_penalty_per_m=1.0)
        later_off, _ = episode(game, there_and_back)
        later_on, later_infos = episode(game, there_and_back, reverse_penalty_per_m=1.0)
        zoned, zoned_infos = episode(game, there_and_back, reverse_penalty_per_m=1.0, reverse_penalty_until_m=5.0)

    # Reversing out of the start: 1 per metre moved backward along the line, from the velocity.
    penalties = [info["reverse_penalty"] for info in on_infos]
    assert off - on == pytest.approx(penalties)
    assert all(info["reverse_penalty"] == 0.0 for info in infos)
    assert all(p > 0.0 for p in penalties)  # backward from the first step: braking at a standstill reverses
    assert penalties[-1] == pytest.approx(on_infos[-1]["speed_kmh"] / 3.6 * 0.05, rel=0.05)
    assert on_infos[-1]["reverse_penalty_total"] == pytest.approx(sum(penalties))
    # Driving forward costs nothing; reversing later on does, unless it is past reverse_penalty_until_m.
    later = [info["reverse_penalty"] for info in later_infos]
    assert later[:40] == [0.0] * 40 and sum(later) > 0.0
    assert later_off - later_on == pytest.approx(later)
    assert later_infos[45]["progress_m"] > 5.0
    assert all(info["reverse_penalty"] == 0.0 for info in zoned_infos)

    with pytest.raises(ValueError, match="reverse_penalty_per_m"):
        EnvConfig(centerline=centerline_path, reverse_penalty_per_m=-1.0)
    with pytest.raises(ValueError, match="reverse_penalty_until_m"):
        EnvConfig(centerline=centerline_path, reverse_penalty_until_m=0.0)
