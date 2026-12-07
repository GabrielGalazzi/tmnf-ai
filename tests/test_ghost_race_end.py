"""Ghost-time shaping (tmnf_rl.env.ghost) and the race-end screens (TMNFEnv._leave_race_end, close())."""

import numpy as np
import pytest

from tmnf_rl.env import EnvConfig, TMIClient, TMNFEnv, action_index
from tmnf_rl.env.client import TMIError
from tmnf_rl.env.ghost import GhostTimes

from .fake_game import FakeGame, fake_centerline

DRIVE = action_index("straight", "accelerate")


@pytest.fixture
def centerline_path(tmp_path):
    path = tmp_path / "fake.npy"
    fake_centerline().save(path)
    return str(path)


def make(game: FakeGame, centerline_path: str, **overrides) -> TMNFEnv:
    cfg = EnvConfig(centerline=centerline_path, port=game.port, **overrides)
    return TMNFEnv(cfg, client=TMIClient(port=game.port, timeout_s=10))


def ghost_at_speed(centerline_path, tmp_path, speed: float) -> str:
    """A ghost that drives the whole line at a constant speed (m/s)."""
    line = fake_centerline()
    s = np.arange(0.0, line.length, 0.5)
    path = tmp_path / "ghost.npz"
    GhostTimes(s, s / speed, {"centerline_sha": line.sha()}).save(path)
    return str(path)


# ---------------------------------------------------------------------------- ghost times


def test_ghost_times_from_a_trajectory_at_constant_speed():
    line = fake_centerline()
    speed, step_ms = 25.0, 10
    t = np.arange(0.0, line.length / speed, step_ms / 1000)
    positions = line.point_at(t * speed)
    ghost = GhostTimes.from_trajectory(line, positions, step_ms)
    for s in (0.0, 50.0, 151.3, 200.0, 300.0):
        assert ghost.time_at(s) == pytest.approx(s / speed, abs=0.02)
    end = ghost.s[-1]
    assert ghost.time_at(end + 50) == pytest.approx(ghost.time_at(end) + 50 / speed, rel=0.01)  # extrapolated


def test_ghost_times_round_trip(tmp_path):
    ghost = GhostTimes(np.array([0.0, 1.0, 2.0]), np.array([0.0, 0.5, 0.75]), {"player": "x"})
    ghost.save(tmp_path / "g.npz")
    loaded = GhostTimes.load(tmp_path / "g.npz")
    assert np.array_equal(loaded.s, ghost.s) and np.array_equal(loaded.t, ghost.t)
    assert loaded.meta == {"player": "x"}
    with pytest.raises(ValueError):
        GhostTimes(np.array([0.0, 0.0]), np.array([0.0, 1.0]))


def test_ghost_config_checks(centerline_path):
    with pytest.raises(ValueError, match="needs ghost_times"):
        EnvConfig(centerline=centerline_path, ghost_reward_per_s=1.0)
    with pytest.raises(ValueError, match="ghost_gamma"):
        EnvConfig(centerline=centerline_path, ghost_times="g.npz", ghost_gamma=0.0)


# ---------------------------------------------------------------------------- ghost shaping


def drive(env: TMNFEnv, max_steps: int = 3000):
    env.reset()
    rewards, infos = [], []
    for _ in range(max_steps):
        _, reward, terminated, truncated, info = env.step(DRIVE)
        rewards.append(reward)
        infos.append(info)
        if terminated or truncated:
            break
    return rewards, infos


def test_ghost_shaping_adds_up_to_nothing_over_an_episode(centerline_path, tmp_path):
    """gamma 1: the shaping telescopes to -phi(start) = 0, whatever the episode did."""
    ghost = ghost_at_speed(centerline_path, tmp_path, speed=30.0)
    with FakeGame() as game:
        env = make(game, centerline_path, ghost_times=ghost, ghost_reward_per_s=10.0, ghost_gamma=1.0)
        _, infos = drive(env)
        assert infos[-1]["reason"] in ("finished", "off_track")  # the straight line ends somewhere
        shaping = [i["ghost_reward"] for i in infos]
        assert sum(shaping) == pytest.approx(0.0, abs=1e-9)
        assert infos[-1]["ghost_reward_total"] == pytest.approx(0.0, abs=1e-9)
        assert all(r != 0 for r in shaping[:-1])  # a signal on every step before the end
        env.close()


def test_ghost_shaping_pays_for_gaining_time(centerline_path, tmp_path):
    """Against a ghost far slower than the car, the car gains on every early step (the fake car starts from
    standstill, so its first steps can be slower than any ghost: look after it is up to speed)."""
    slow = ghost_at_speed(centerline_path, tmp_path, speed=2.0)
    with FakeGame() as game:
        env = make(game, centerline_path, ghost_times=slow, ghost_reward_per_s=10.0, ghost_gamma=1.0)
        _, infos = drive(env, max_steps=60)
        assert all(i["ghost_reward"] > 0 for i in infos[20:])
        assert infos[-1]["ghost_lead_s"] > 0
        env.close()


def test_no_ghost_no_change(centerline_path):
    with FakeGame() as game:
        env = make(game, centerline_path)
        _, infos = drive(env, max_steps=20)
        assert all(i["ghost_reward"] == 0.0 and i["ghost_lead_s"] is None for i in infos)
        env.close()


# ---------------------------------------------------------------------------- race-end screens


def test_a_game_on_the_race_end_screens_is_clicked_out(centerline_path, monkeypatch):
    from tmnf_rl.env import tmnf_env

    monkeypatch.setattr(tmnf_env, "RACE_END_WAIT_S", 0.0)
    clicks = []
    with FakeGame(in_race=False) as game:
        game.race_end = True

        def click(port):  # the second try gets it out (Improve restarts the race)
            clicks.append(port)
            if len(clicks) == 2:
                game.race_end, game.in_race = False, True
            return True

        monkeypatch.setattr(tmnf_env, "leave_race_end", click)
        env = make(game, centerline_path)
        _, info = env.reset()
        assert clicks == [game.port, game.port]
        assert info["race_time_ms"] == 0
        env.close()


def test_the_race_end_screens_raise_after_the_tries(centerline_path, monkeypatch):
    from tmnf_rl.env import tmnf_env

    monkeypatch.setattr(tmnf_env, "RACE_END_WAIT_S", 0.0)
    clicks = []
    monkeypatch.setattr(tmnf_env, "leave_race_end", lambda port: clicks.append(port) or True)
    with FakeGame(in_race=False) as game:
        game.race_end = True
        env = make(game, centerline_path, race_end_attempts=2, connect_timeout_s=5)
        with pytest.raises(TMIError, match="race-end screens"):
            env.reset()
        assert len(clicks) == 2
        env.close()
    with FakeGame(in_race=False) as game:
        game.race_end = True
        env = make(game, centerline_path, race_end_attempts=0, connect_timeout_s=5)
        with pytest.raises(TMIError, match="race-end screens"):
            env.reset()
        env.close()


def test_close_parks_the_car_at_the_start(centerline_path):
    """A car left mid-race coasts on and may finish on its own: close() rewinds it first."""
    with FakeGame() as game:
        env = make(game, centerline_path)
        env.reset()
        for _ in range(40):
            env.step(DRIVE)
        assert game.race_time > 0
        env.close()
        assert game.race_time == 0


# ---------------------------------------------------------------------------- the A01 config


def test_the_a01_ghost_config():
    from tmnf_rl.env.compat import observation_differences
    from tmnf_rl.env.tmnf_env import TMNFEnv as Env
    from tmnf_rl.ppo.config import Phase4Config

    cfg = Phase4Config.from_yaml("configs/ppo_a01_fresh_ghost.yaml")
    env_cfg = cfg.env_config()
    assert env_cfg.ghost_gamma == cfg.gamma  # the shaping is only exact with the learner's gamma
    assert env_cfg.ghost_reward_per_s > 0 and env_cfg.game_speed == 10.0
    off = ("center_distance_penalty", "landing_bonus", "finish_air_bonus_per_s", "slide_reward_per_kmh",
           "speedslide_reward_per_m", "wall_contact_penalty", "drift_reward_per_s", "fall_penalty")
    assert all(getattr(env_cfg, name) == 0 for name in off)
    assert env_cfg.final_jump_from_m is None and not env_cfg.refund_stall_penalties
    line = Phase4Config.from_yaml("configs/ppo_a01_fresh_line.yaml").env_config()
    assert observation_differences(line, env_cfg) == []  # same inputs as the earlier A01 runs
    ghost = Env(env_cfg).ghost  # its ghost was built on this center line
    assert ghost.meta["centerline_sha"] == Env(env_cfg).centerline.sha()
    assert ghost.t[-1] == pytest.approx(23.77)


def test_episode_results_carry_the_ghost(centerline_path, tmp_path):
    from tmnf_rl.eval.rollout import run_episode
    from tmnf_rl.ppo.trainer import ghost_leads

    ghost = ghost_at_speed(centerline_path, tmp_path, speed=30.0)
    with FakeGame() as game:
        env = make(game, centerline_path, ghost_times=ghost, ghost_reward_per_s=10.0, ghost_gamma=0.99)
        result = run_episode(env, lambda obs: DRIVE)
        assert result.ghost_lead_s is not None and result.ghost_reward != 0.0
        assert ghost_leads([result]) == [result.ghost_lead_s]
        env.close()
    with FakeGame() as game:
        env = make(game, centerline_path)
        result = run_episode(env, lambda obs: DRIVE)
        assert result.ghost_lead_s is None and ghost_leads([result]) == []
        env.close()
