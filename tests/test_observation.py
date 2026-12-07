"""The road observation and its schema, observation normalization, and the critic's privileged inputs."""

import dataclasses

import numpy as np
import pytest
import torch
import yaml

from tmnf_rl.env import EnvConfig, PursuitController, TMIClient, TMNFEnv
from tmnf_rl.env.centerline import Centerline
from tmnf_rl.env.schema import BINARY, CONTINUOUS, ONEHOT, PRIVILEGED, schema_for
from tmnf_rl.env.state import STATE_STRUCT, CarState
from tmnf_rl.es import MLPPolicy, MLPSpec
from tmnf_rl.nets import ObsNorm
from tmnf_rl.ppo import Phase4Config, RolloutWorker, SerialCollector
from tmnf_rl.ppo.agent import ActorCritic
from tmnf_rl.ppo.seeded import load_run, start_run, train
from tmnf_rl.tools import compare_policies, evaluate, train_seeded

from .fake_game import FakeGame, fake_centerline, walls_around
from .test_tools import run_main


@pytest.fixture
def track(tmp_path):
    """The fake track's center line and a wall map 10 m either side of it."""
    line = fake_centerline()
    line.save(tmp_path / "fake.npy")
    walls_around(line).save(tmp_path / "walls.npz")
    return str(tmp_path / "fake.npy"), str(tmp_path / "walls.npz")


def road_config(track, **fields) -> EnvConfig:
    centerline, walls = track
    return EnvConfig(**{"centerline": centerline, "walls": walls, "observation": "road", "include_progress": False,
                        **fields})


def make(game: FakeGame, cfg: EnvConfig) -> TMNFEnv:
    cfg = cfg.replace(port=game.port)
    return TMNFEnv(cfg, client=TMIClient(port=game.port, timeout_s=10))


# ---------------------------------------------------------------------- schema


def test_road_schema_names_order_and_sizes(track):
    schema = schema_for(road_config(track, analog_steer_step=0.1, include_car_dynamics=True))
    names = [f.name for f in schema.features]
    assert names == [
        "speed", "velocity", "accel_forward", "yaw_rate", "track_angle", "center_offset", "tilt",
        "angular_velocity", "gear", "turning_rate", "wheel_contact", "wheel_sliding", "rays",
        "action_steer", "action_throttle", "road", "progress", "map",
    ]
    assert schema.car_size == 45 and schema.layout["road"] == slice(45, 45 + 32 * 8)
    assert (schema.actor_size, schema.size) == (301, 310)  # progress and the map one-hot after the actor's inputs
    assert all(f.group == PRIVILEGED for f in schema.features[-2:])
    kinds = schema.kinds()
    assert set(kinds[schema.layout["wheel_contact"]]) == {BINARY}
    assert set(kinds[schema.layout["action_throttle"]]) == {ONEHOT} and set(kinds[schema.layout["map"]]) == {ONEHOT}
    assert set(kinds[schema.layout["road"]]) == {CONTINUOUS}

    # binary steering: one-hots of the last k actions; no car dynamics: tilt stays (pitch and roll)
    plain = schema_for(road_config(track, action_history=2, road_points=8, max_maps=3))
    assert plain.layout["action"].stop - plain.layout["action"].start == 2 * 9
    assert "tilt" in plain.layout and "gear" not in plain.layout
    assert plain.size == plain.actor_size + 1 + 3 and plain.road_points == 8

    # the road tensor's points share one statistic per road feature, or each entry has its own
    slots = schema.norm_slots(share_road=True)
    road = slots[schema.layout["road"]].reshape(32, 8)
    assert (road == road[0]).all() and len(set(road[0])) == 8
    assert (slots[kinds != CONTINUOUS] == -1).all() and (slots[kinds == CONTINUOUS] >= 0).all()
    assert len(set(schema.norm_slots(share_road=False)[schema.layout["road"]])) == 256
    print(schema.describe())


def test_the_schema_is_the_same_on_every_map(track, tmp_path):
    other = Centerline.from_trajectory(np.array([[0, 5, 0], [0, 5, 100], [80, 5, 160], [200, 5, 160.0]]),
                                       meta={"map_name": "Other"})
    other.save(tmp_path / "other.npy")
    walls_around(other).save(tmp_path / "other_walls.npz")
    a = TMNFEnv(road_config(track))
    b = TMNFEnv(road_config(track, centerline=str(tmp_path / "other.npy"), walls=str(tmp_path / "other_walls.npz")))
    assert a.schema == b.schema and a.observation_space == b.observation_space
    assert (a.map_key, b.map_key) == ("FakeMap", "Other")


def test_road_observation_config_checks(track):
    centerline, walls = track
    with pytest.raises(ValueError, match="needs walls"):
        EnvConfig(centerline=centerline, observation="road", include_progress=False)
    with pytest.raises(ValueError, match="include_progress"):
        EnvConfig(centerline=centerline, walls=walls, observation="road")
    with pytest.raises(ValueError, match="map_slot"):
        road_config(track, map_slot=8)
    with pytest.raises(ValueError, match="observation must be"):
        EnvConfig(centerline=centerline, observation="pixels")


def test_legacy_kinds():
    schema = schema_for(EnvConfig(centerline="x.npy", analog_steer_step=0.1))
    assert schema.size == 40 and schema.actor_size == 40  # no privileged inputs: the critic reads the same
    assert list(schema.kinds()[schema.layout["prev_action"]]) == [CONTINUOUS, ONEHOT, ONEHOT, ONEHOT]
    assert schema.kinds()[schema.layout["progress"]][0] == CONTINUOUS


# ---------------------------------------------------------------------- the road observation in the env


def test_road_observation_on_the_fake_track(track):
    with FakeGame() as game:
        env = make(game, road_config(track, analog_steer_step=0.1, map_slot=2))
        obs, _ = env.reset()
        L, B = env.layout, env.obs_builder
        assert obs.shape == (env.observation_space.shape[0],) and env.observation_space.contains(obs)
        road = B.road_tensor(obs)
        ahead = 7.0 * np.arange(1, 33)
        on_straight = ahead < 150  # the first straight is 150 m, then a 40 m left turn
        assert road[on_straight, 0] * 224 == pytest.approx(ahead[on_straight], abs=0.01)
        assert road[on_straight, 1:3] == pytest.approx(0, abs=1e-6)
        assert road[on_straight, 3] == pytest.approx(0, abs=1e-6) and road[on_straight, 4] == pytest.approx(1)
        assert road[ahead < 145, 5] == pytest.approx(0, abs=1e-6)
        in_turn = (ahead > 155) & (ahead < 205)  # inside the turn by more than half the curvature window
        assert road[in_turn, 5] == pytest.approx(10 / 40, abs=0.01)  # left = positive, x 10 m
        assert road[in_turn, 1].min() > 0 and road[-1, 3] == pytest.approx(1, abs=1e-3)  # heads 90 degrees left
        assert road[on_straight, 6:8] * 50 == pytest.approx(10, abs=0.6)  # the walls 10 m either side
        assert obs[L["progress"]] == pytest.approx([0], abs=1e-3)
        assert obs[L["map"]].tolist() == [0, 0, 1, 0, 0, 0, 0, 0]
        assert obs[L["action_throttle"]].tolist() == [0, 1, 0] * 4  # no action yet: straight + coast
        assert obs[L["tilt"]] == pytest.approx([0, 0, 1])

        accelerate, left = env.actions.index(0.0, "accelerate"), env.actions.index(-0.5, "brake")
        for _ in range(20):
            obs, *_ = env.step(accelerate)
        assert obs[L["speed"]][0] * 100 == pytest.approx(obs[L["velocity"]][0] * 100) and obs[L["speed"]][0] > 0.05
        assert obs[L["accel_forward"]][0] * 20 == pytest.approx(12 - 0.002 * (obs[L["speed"]][0] * 100) ** 2, abs=0.3)
        obs, *_ = env.step(left)
        assert obs[L["action_steer"]] == pytest.approx([-0.5, 0, 0, 0])
        assert obs[L["action_throttle"]].tolist() == [0, 0, 1] + [1, 0, 0] * 3  # newest first
        assert obs[L["accel_forward"]][0] < -0.5  # braking
        assert obs[L["progress"]][0] > 0
        env.close()


def test_baseline_drives_on_the_road_observation(track):
    """The hand-written controller reads the road tensor's points: the observation carries enough to drive."""
    with FakeGame() as game:
        env = make(game, road_config(track))
        controller = PursuitController(env.obs_builder)
        obs, info = env.reset()
        for _ in range(2000):
            obs, _, terminated, truncated, info = env.step(controller(obs))
            if terminated or truncated:
                break
        assert info["reason"] == "finished"
        env.close()


def test_road_points_follow_the_car_frame(track):
    """Pitched 30 degrees nose-up, a point 7 m ahead on the flat road is below the car's nose line."""
    env = TMNFEnv(road_config(track))
    a = np.radians(30)
    rotation = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])  # columns: left, up, forward
    state = dataclasses.replace(CarState.from_bytes(bytes(STATE_STRUCT.size)), in_race=True, rotation=rotation)
    obs = env.obs_builder.build(state, env.centerline.project(state.position), 0)
    first = env.obs_builder.road_tensor(obs)[0] * 224
    assert first[:3] == pytest.approx([7 * np.cos(a), 0, -7 * np.sin(a)], abs=1e-4)
    assert obs[env.layout["tilt"]] == pytest.approx([0.5, 0, np.cos(a)], abs=1e-6)


# ---------------------------------------------------------------------- normalization and the critic


def agent_for(env: TMNFEnv, share_road: bool = True, hidden=(16,)) -> ActorCritic:
    spec = MLPSpec(env.actor_size, int(env.action_space.n), hidden)
    return ActorCritic.initial(spec, 0, env.observation_space.shape[0], env.schema.norm_slots(share_road))


def test_obs_norm_statistics_skip_binary_and_one_hot_inputs(track):
    env = TMNFEnv(road_config(track, analog_steer_step=0.1))
    rng = np.random.default_rng(0)
    batches = [rng.normal(3.0, 2.0, (300, env.observation_space.shape[0])).astype(np.float32) for _ in range(3)]
    data = np.concatenate(batches)
    kinds = env.schema.kinds()
    for share_road in (False, True):
        agent = agent_for(env, share_road)
        for b in batches:
            agent.update_obs_norm(torch.as_tensor(b))
        norm = agent.obs_norm()
        cont = kinds == "continuous"
        road = env.layout["road"]
        car = cont.copy()
        car[road] = False
        assert norm.mean[car] == pytest.approx(data[:, car].mean(0), abs=1e-4)
        assert norm.std[car] == pytest.approx(data[:, car].std(0), rel=1e-4)
        assert (norm.mean[~cont] == 0).all() and (norm.std[~cont] == 1).all()  # untouched
        pooled = data[:, road].reshape(len(data), 32, 8)
        if share_road:
            assert norm.mean[road].reshape(32, 8)[0] == pytest.approx(pooled.mean((0, 1)), abs=1e-4)
            assert norm.std[road].reshape(32, 8)[5] == pytest.approx(pooled.std((0, 1)), rel=1e-4)
        else:
            assert norm.mean[road] == pytest.approx(data[:, road].mean(0), abs=1e-4)

        x = torch.as_tensor(data[:5])
        y = agent.normalize(x).numpy()
        assert y[:, ~cont] == pytest.approx(np.clip(data[:5, ~cont], -5, 5))  # binary and one-hot: only the clip
        assert y == pytest.approx(norm(data[:5]), abs=1e-5)
        assert np.abs(y).max() <= 5.0

    agent.reset_obs_norm()
    assert (agent.obs_norm().mean == 0).all() and agent.norm_count.sum() == 0


def test_actor_ignores_the_privileged_inputs_and_the_critic_reads_them(track):
    env = TMNFEnv(road_config(track))
    agent = agent_for(env)
    obs = torch.as_tensor(np.random.default_rng(1).uniform(-1, 1, (4, env.observation_space.shape[0])),
                          dtype=torch.float32)
    other = obs.clone()
    other[:, env.actor_size:] = torch.as_tensor([0.9] + [0, 0, 0, 0, 0, 0, 0, 1.0])  # progress, map slot 7
    with torch.no_grad():
        assert torch.equal(agent.logits(obs), agent.logits(other))
        assert not torch.allclose(agent.value(obs), agent.value(other))
    assert agent.actor[0].in_features == env.actor_size and agent.critic[0].in_features == env.observation_space.shape[0]
    # the numpy policy reads the same prefix
    policy = agent.policy()
    assert policy.logits(obs.numpy()) == pytest.approx(policy.logits(other.numpy()))


def test_the_policy_file_carries_the_normalization(track, tmp_path):
    env = TMNFEnv(road_config(track, analog_steer_step=0.1))
    agent = agent_for(env, hidden=(32, 32))
    rng = np.random.default_rng(2)
    agent.update_obs_norm(torch.as_tensor(rng.normal(1.0, 3.0, (500, env.observation_space.shape[0]))))
    agent.policy({"iteration": 1}).save(tmp_path / "p.npz")
    loaded = MLPPolicy.load(tmp_path / "p.npz")
    assert np.array_equal(loaded.norm.mean, agent.policy_norm().mean) and loaded.norm.std.shape == (env.actor_size,)
    obs = rng.normal(1.0, 3.0, (6, env.observation_space.shape[0])).astype(np.float32)
    with torch.no_grad():
        expected = agent.logits(torch.as_tensor(obs)).numpy()
    assert loaded.logits(obs) == pytest.approx(expected, abs=1e-5)
    plain = MLPPolicy(loaded.spec, loaded.params)
    assert not np.allclose(plain.logits(obs), expected, atol=1e-3)  # the normalization matters

    with pytest.raises(ValueError, match="normalization covers"):
        MLPPolicy(loaded.spec, loaded.params, norm=ObsNorm.identity(3))


def test_rollouts_apply_the_normalization_they_are_sent(track):
    env_cfg = road_config(track, max_episode_ms=3000)
    with FakeGame() as game:
        env = make(game, env_cfg)
        spec = MLPSpec(env.actor_size, int(env.action_space.n))
        params = spec.init_params(np.random.default_rng(0), output_scale=1.0)
        norm = ObsNorm(np.full(env.actor_size, 0.3), np.full(env.actor_size, 0.1))
        worker = RolloutWorker(env, spec)
        a = worker.rollout(params, 30, seed=1, norm=norm)
        worker.evaluate(params, seed=None)  # starts the next rollout afresh
        b = worker.rollout(params, 30, seed=1, norm=norm)
        worker.evaluate(params, seed=None)
        c = worker.rollout(params, 30, seed=1)
        worker.close()
    assert np.array_equal(a.actions, b.actions)  # reproducible from (weights, normalization, seed)
    assert not np.array_equal(a.actions, c.actions)
    assert a.obs.shape == (30, env.observation_space.shape[0])  # raw observations, privileged inputs included


# ---------------------------------------------------------------------- training end to end


def write_run_configs(tmp_path, track, port, **fields) -> str:
    centerline, walls = track
    env_path = tmp_path / "env.yaml"
    env_path.write_text(yaml.safe_dump({
        "centerline": centerline, "walls": walls, "port": port, "max_episode_ms": 3000, "observation": "road",
        "include_progress": False, "analog_steer_step": 0.1, "first_steer_noise": 0.00009,
    }))
    path = tmp_path / "ppo.yaml"
    defaults = {"n_steps": 64, "epochs": 2, "minibatches": 2, "eval_every": 1, "checkpoint_every": 1,
                "total_steps": 192, "hidden": [32, 32], "torch_threads": 1, "obs_norm": True,
                "distill_steps": 0, "critic_warmup_steps": 0}
    path.write_text(yaml.safe_dump({"env": str(env_path), **defaults, **fields}))
    return str(path)


def test_normalization_is_saved_in_state_pt_and_every_policy_file(tmp_path, track):
    with FakeGame() as game:
        cfg = Phase4Config.from_yaml(write_run_configs(tmp_path, track, game.port))
        env_cfg = cfg.env_config()
        run = tmp_path / "run"
        cfg, state = start_run(cfg, env_cfg, run)
        assert state.agent.normalized and state.agent.norm_count.sum() == 0
        assert state.map_slots == {"FakeMap": 0}
        with SerialCollector(env_cfg, [game.port], state.spec) as collector:
            train(cfg, run, state, collector)
    assert state.agent.norm_count[0] == 192  # speed's samples: merged from each of the 3 batches of 64
    assert state.agent.norm_count.max() == 192 * 32  # a road feature pools the 32 points

    _, _, loaded = load_run(run)
    for name in ("norm_slots", "norm_count", "norm_mean", "norm_var", "obs_mean", "obs_std"):
        assert torch.equal(getattr(loaded.agent, name), getattr(state.agent, name)), name
    assert loaded.agent.critic_obs_size == state.agent.critic_obs_size == state.spec.obs_size + 1 + 8
    assert loaded.map_slots == {"FakeMap": 0} and loaded.obs_schema == state.obs_schema

    for name in ("policy.npz", "policy_i0003.npz", "best.npz"):
        policy = MLPPolicy.load(run / name)
        assert policy.norm is not None and policy.norm.size == state.spec.obs_size, name
        assert policy.meta["obs_schema"] == state.obs_schema and policy.meta["map_slots"] == {"FakeMap": 0}
    final = MLPPolicy.load(run / "policy.npz")
    assert np.array_equal(final.norm.mean, state.agent.policy_norm().mean)


def test_frozen_normalization_stays_put(tmp_path, track):
    with FakeGame() as game:
        cfg = Phase4Config.from_yaml(write_run_configs(tmp_path, track, game.port, freeze_obs_norm=True,
                                                       total_steps=128))
        env_cfg = cfg.env_config()
        cfg, state = start_run(cfg, env_cfg, tmp_path / "run")
        with SerialCollector(env_cfg, [game.port], state.spec) as collector:
            train(cfg, tmp_path / "run", state, collector)
    assert state.agent.norm_count.sum() == 0 and (state.agent.obs_std == 1).all()


def test_tools_train_evaluate_and_compare_a_normalized_road_policy(tmp_path, track, monkeypatch, capsys):
    with FakeGame() as g1, FakeGame() as g2:
        path = write_run_configs(tmp_path, track, g1.port)
        run = tmp_path / "run"
        ports = ["--ports", str(g1.port), str(g2.port)]
        assert run_main(train_seeded, monkeypatch, "--config", path, "--run-dir", str(run), *ports) == 0
        out = capsys.readouterr().out
        assert "observation schema 'road'" in out and "observation normalization" in out
        assert run_main(train_seeded, monkeypatch, "--resume", str(run), "--total-steps", "320", *ports) == 0
        capsys.readouterr()
        # evaluate replays the recorded greedy episode exactly: it applied the same normalization
        assert run_main(evaluate, monkeypatch, str(run / "best.npz"), "--port", str(g2.port)) in (0, 1)
        out = capsys.readouterr().out
        assert "normalized inputs" in out and "identical to the episode recorded in training" in out
        assert run_main(compare_policies, monkeypatch, str(run), "--episodes", "2", *ports) == 0
        assert "2 greedy episodes" in capsys.readouterr().out
    _, _, state = load_run(run)
    assert state.train_steps == 384 and state.agent.norm_count[0] == 384
