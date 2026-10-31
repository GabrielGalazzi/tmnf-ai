import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from tmnf_rl.env import EnvConfig, PursuitController, TMIClient, TMNFEnv, action_index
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


def test_loads_the_map_from_the_menus(centerline_path):
    with FakeGame(in_race=False) as game:
        env = make(game, centerline_path, map="My Challenges/Fake.Challenge.Gbx")
        _, info = env.reset()
        assert game.commands[-1] == 'map "My Challenges/Fake.Challenge.Gbx"'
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


def test_stall_penalties_are_refunded(centerline_path):
    totals = {}
    with FakeGame() as game:
        for refund in (False, True):
            env = make(game, centerline_path, no_progress_ms=1000, refund_stall_penalties=refund)
            totals[refund], info = run(env, lambda obs: action_index("straight", "coast"))  # never moves
            assert info["reason"] == "no_progress"
            env.close()
    assert totals[False] == pytest.approx(-0.01 * 21)
    assert totals[True] == pytest.approx(0.0, abs=1e-12)  # the whole episode was a stall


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
