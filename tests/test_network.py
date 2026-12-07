"""Phase 5, Stage 2: the road-and-car network (sizes, shapes, numpy against torch, files, training on the GPU and
the CPU) and steering levels by count or list, with their round trip to TMInterface's inputs."""

import numpy as np
import pytest
import torch
import yaml

from tmnf_rl.env import EnvConfig, TMIClient, TMNFEnv
from tmnf_rl.env.actions import THROTTLES, ActionSet
from tmnf_rl.env.compat import observation_differences
from tmnf_rl.env.protocol import STEER_FULL
from tmnf_rl.eval import tmi_input_script
from tmnf_rl.nets.normalization import ObsNorm
from tmnf_rl.nets.policies import load_policy, spec_from_dict, spec_to_dict
from tmnf_rl.nets.simba import SimbaForward, SimbaPolicy, SimbaSpec
from tmnf_rl.ppo import Phase4Config, SerialCollector
from tmnf_rl.ppo.agent import ActorCritic
from tmnf_rl.ppo.seeded import load_run, start_run, train
from tmnf_rl.ppo.simba import SimbaNet, get_flat, set_flat
from tmnf_rl.tools import evaluate, train_seeded

from .fake_game import FakeGame, fake_centerline, walls_around
from .test_tools import run_main

A01 = SimbaSpec(obs_size=301, n_actions=63, car_size=45, road_points=32)  # A01's road observation, 21 x 3 actions
SMALL = {"network": "simba", "width": 32, "blocks": 1, "expansion": 2, "road_channels": 8}


def perturbed_agent(spec: SimbaSpec, critic_obs_size: int, seed: int = 0) -> ActorCritic:
    slots = np.arange(critic_obs_size)
    slots[spec.car_size - 8 : spec.car_size] = -1  # some inputs not normalized, as binary ones
    slots[slots >= 0] = np.arange((slots >= 0).sum())
    agent = ActorCritic.initial(spec, seed, critic_obs_size, slots)
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in agent.parameters():
            p.add_(torch.randn_like(p) * 0.05)  # away from the init's zero biases and near-zero head
    agent.update_obs_norm(torch.randn(256, critic_obs_size, dtype=torch.float64) * 3 + 1)
    return agent


def test_default_network_size():
    assert A01.n_params == 2_048_447
    assert A01.critic(310).n_params == 2_034_817  # progress and the map one-hot join the car encoder
    net = SimbaNet(A01)
    assert sum(p.numel() for p in net.parameters()) == A01.n_params
    assert sorted(name for name, _ in net.named_parameters()) == sorted(name for name, _ in A01.param_shapes())
    with pytest.raises(ValueError, match="too few"):
        SimbaSpec(obs_size=45 + 32, n_actions=9, car_size=45, road_points=4)
    with pytest.raises(ValueError, match="obs_size"):
        SimbaSpec(obs_size=300, n_actions=63, car_size=45, road_points=32)


def test_encoder_output_shapes():
    net = SimbaNet(A01)
    obs = torch.randn(5, 301)
    road = obs[:, 45:].reshape(5, 32, 8).transpose(1, 2)  # (batch, features, points)
    r1 = net.road_conv1(road)
    r2 = net.road_conv2(r1)
    assert r1.shape == (5, 64, 30) and r2.shape == (5, 64, 14)
    assert net.road_fc(r2.flatten(1)).shape == (5, 256)
    assert net.car_fc2(net.car_fc1(obs[:, :45])).shape == (5, 256)
    assert net.merge_fc(net.merge_norm(torch.randn(5, 512))).shape == (5, 256)
    assert net.blocks[0](torch.randn(5, 256)).shape == (5, 256) and net.blocks[0].fc1.out_features == 1024
    assert net(obs).shape == (5, 63) and net(obs[0]).shape == (63,)
    critic = SimbaNet(A01.critic(310))
    assert critic.car_fc1.in_features == 45 + 9 and critic(torch.randn(3, 310)).shape == (3, 1)
    assert len(net.encoder_parameters()) == 10  # road_conv1/2, road_fc, car_fc1/2: weights and biases


@pytest.mark.parametrize("spec", [A01, SimbaSpec(obs_size=40 + 8 * 8, n_actions=9, car_size=40, road_points=8,
                                                 width=32, blocks=2, expansion=2, road_channels=8)])
def test_numpy_forward_matches_torch(spec):
    critic_size = spec.obs_size + 9
    agent = perturbed_agent(spec, critic_size)
    obs = np.random.default_rng(1).normal(0, 2, (7, critic_size)).astype(np.float32)
    policy = agent.policy()
    assert isinstance(policy, SimbaPolicy) and policy.norm.size == spec.obs_size
    with torch.no_grad():
        logits = agent.logits(torch.as_tensor(obs)).numpy()
        values = agent.value(torch.as_tensor(obs)).numpy()
    assert np.abs(logits).max() > 0.1  # a meaningful comparison
    assert policy.logits(obs) == pytest.approx(logits, abs=1e-5)
    assert policy.logits(obs[3]) == pytest.approx(logits[3], abs=1e-5)  # one observation, as a worker runs it
    critic = SimbaForward(agent.value_spec, get_flat(agent.critic))
    assert critic(agent.obs_norm()(obs))[:, 0] == pytest.approx(values, abs=1e-5)


def test_flat_vector_and_policy_file_round_trip(tmp_path):
    agent = perturbed_agent(A01, 310)
    params = agent.policy_params()
    assert params.dtype == np.float32 and params.shape == (A01.n_params,)
    other = SimbaNet(A01)
    set_flat(other, params)
    assert np.array_equal(get_flat(other), params)

    agent.policy({"iteration": 3}).save(tmp_path / "p.npz")
    loaded = load_policy(tmp_path / "p.npz")
    assert isinstance(loaded, SimbaPolicy) and loaded.spec == A01 and loaded.meta == {"iteration": 3}
    obs = np.random.default_rng(2).normal(size=(4, 310))
    assert np.array_equal(loaded.logits(obs), agent.policy().logits(obs))
    assert spec_from_dict(spec_to_dict(A01)) == A01
    assert spec_from_dict({"obs_size": 45, "n_actions": 9, "hidden": [64, 64], "activation": "tanh"}).hidden == (64, 64)
    with pytest.raises(ValueError, match="normalization covers"):
        SimbaPolicy(A01, params, norm=ObsNorm.identity(10))


def test_steering_levels_by_count_or_list():
    thirteen = ActionSet.analog_count(13)
    assert thirteen.n == 39 and thirteen.steer_levels[0] == -1 and thirteen.steer_levels[6] == 0
    assert np.allclose(np.diff(thirteen.steer_levels), 1 / 6)
    assert ActionSet.analog_count(21) == ActionSet.analog_steps(0.1)
    assert ActionSet.analog_values([1, -1, 0, 0.4, -0.4]).steer_levels == (-1, -0.4, 0, 0.4, 1)
    for bad in (lambda: ActionSet.analog_count(12), lambda: ActionSet.analog_values([-1, 1]),
                lambda: EnvConfig(centerline="x.npy", analog_steer_step=0.1, steer_levels=21)):
        with pytest.raises(ValueError):
            bad()
    a, b = EnvConfig(centerline="x.npy", analog_steer_step=0.1), EnvConfig(centerline="x.npy", steer_levels=21)
    assert observation_differences(a, b) == []  # the same action set, however it is written
    assert observation_differences(a, b.replace(steer_levels=13))[0].startswith("actions")


def test_steering_levels_round_trip_to_tmi_inputs(tmp_path):
    """Every action reaches the game as the analog steering and pedals it stands for, and maps back to itself."""
    path = tmp_path / "fake.npy"
    fake_centerline().save(path)
    with FakeGame() as game:
        env = TMNFEnv(EnvConfig(centerline=str(path), port=game.port, steer_levels=13),
                      client=TMIClient(port=game.port, timeout_s=10))
        actions = env.actions
        assert env.action_space.n == 39
        env.reset()
        for a in range(actions.n):
            _, _, terminated, truncated, _ = env.step(a)
            left, right, gas, brake = game.inputs
            assert game.analog_steer == actions.steer_units(a) and not (left or right)
            assert (gas, brake) == (actions.throttle(a) == "accelerate", actions.throttle(a) == "brake")
            throttle = THROTTLES[0] if gas else THROTTLES[2] if brake else THROTTLES[1]
            assert actions.index(game.analog_steer / STEER_FULL, throttle) == a
            if terminated or truncated:
                env.reset()
        env.close()
    script = tmi_input_script(list(range(39)), 50, action_set=actions)
    assert f"steer {-STEER_FULL}" in script and f"steer {round(STEER_FULL / 6)}" in script


# ---------------------------------------------------------------------- training


@pytest.fixture
def road_env(tmp_path):
    line = fake_centerline()
    line.save(tmp_path / "fake.npy")
    walls_around(line).save(tmp_path / "walls.npz")

    def write(port, **fields):
        path = tmp_path / "env.yaml"
        path.write_text(yaml.safe_dump({
            "centerline": str(tmp_path / "fake.npy"), "walls": str(tmp_path / "walls.npz"), "port": port,
            "max_episode_ms": 3000, "observation": "road", "include_progress": False, "road_points": 8,
            "steer_levels": 13, **fields,
        }))
        return str(path)

    return write


def write_ppo(tmp_path, env_path, **fields) -> str:
    path = tmp_path / "ppo.yaml"
    defaults = {"n_steps": 64, "epochs": 2, "minibatches": 2, "eval_every": 1, "checkpoint_every": 1,
                "total_steps": 128, "torch_threads": 1, "obs_norm": True, "distill_steps": 0,
                "critic_warmup_steps": 0, **SMALL}
    path.write_text(yaml.safe_dump({"env": env_path, **defaults, **fields}))
    return str(path)


def test_training_the_road_and_car_network(tmp_path, road_env, monkeypatch, capsys):
    with FakeGame() as g1, FakeGame() as g2:
        path = write_ppo(tmp_path, road_env(g1.port))
        run = tmp_path / "run"
        ports = ["--ports", str(g1.port), str(g2.port)]
        assert run_main(train_seeded, monkeypatch, "--config", path, "--run-dir", str(run), *ports) == 0
        assert "road-and-car network" in capsys.readouterr().out
        assert run_main(train_seeded, monkeypatch, "--resume", str(run), "--total-steps", "256", *ports) == 0
        capsys.readouterr()
        assert run_main(evaluate, monkeypatch, str(run / "best.npz"), "--port", str(g2.port)) in (0, 1)
        assert "identical to the episode recorded in training" in capsys.readouterr().out
    _, _, state = load_run(run)
    assert state.agent.simba and state.train_steps == 256
    policy = load_policy(run / "policy.npz")
    assert isinstance(policy, SimbaPolicy) and policy.spec.n_actions == 39 and policy.norm is not None
    assert np.array_equal(policy.params, state.agent.policy_params())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_the_learner_on_the_gpu(tmp_path, road_env):
    with FakeGame() as game:
        cfg = Phase4Config.from_yaml(write_ppo(tmp_path, road_env(game.port), device="cuda", total_steps=64))
        env_cfg = cfg.env_config()
        cfg, state = start_run(cfg, env_cfg, tmp_path / "run")
        assert state.agent.device.type == "cuda"
        with SerialCollector(env_cfg, [game.port], state.spec) as collector:
            train(cfg, tmp_path / "run", state, collector)
    assert state.train_steps == 64 and np.isfinite(state.agent.policy_params()).all()
    _, _, loaded = load_run(tmp_path / "run")
    assert loaded.agent.device.type == "cuda"
    assert np.array_equal(loaded.agent.policy_params(), state.agent.policy_params())


def test_steering_prior_of_a_beta():
    actions = ActionSet.analog_steps(0.1)
    prior = actions.steer_prior(0.5)
    levels = prior.reshape(-1, len(THROTTLES))
    assert prior.shape == (63,) and prior.sum() == pytest.approx(1.0)
    assert np.allclose(levels, levels[:, :1])  # throttles equal within a level
    per_level = levels.sum(1)
    assert np.allclose(per_level, per_level[::-1])  # symmetric: no side favored
    half = per_level[10:]  # straight -> full right
    assert np.all(np.diff(half) > 0) and np.all(np.diff(np.diff(half)) > 0)  # likelier, and faster, toward full lock
    assert per_level[0] == pytest.approx(0.140, abs=5e-4) and per_level[10] == pytest.approx(0.030, abs=5e-4)
    assert np.allclose(actions.steer_prior(1.0), 1 / 63)  # Beta(1, 1): uniform
    bell = ActionSet.analog_steps(0.1).steer_prior(3.0).reshape(-1, 3).sum(1)
    assert bell.argmax() == 10
    binary = ActionSet.binary().steer_prior(0.5).reshape(-1, 3).sum(1)
    assert binary[0] == binary[2] > binary[1]
    with pytest.raises(ValueError):
        actions.steer_prior(0.0)


def test_fresh_actor_starts_from_the_steering_prior(tmp_path, road_env):
    from tmnf_rl.ppo.trainer import initial_agent

    rng = np.random.default_rng(0)
    # road-and-car network (13 levels) and the MLP (legacy observation, 21 levels)
    for env_fields, net in (({}, SMALL), ({"observation": "legacy", "steer_levels": None, "analog_steer_step": 0.1,
                                          "walls": None, "include_progress": True}, {"network": "mlp"})):
        cfg = Phase4Config.from_yaml(write_ppo(tmp_path, road_env(8478, **env_fields), init_steer_beta=0.5, **net))
        env = TMNFEnv(cfg.env_config())
        agent = initial_agent(cfg, env)
        prior = env.actions.steer_prior(0.5)
        obs = torch.as_tensor(rng.uniform(-2, 2, (500, env.observation_space.shape[0])), dtype=torch.float32)
        with torch.no_grad():
            probs = torch.softmax(agent.logits(obs), -1).double().numpy()
        assert np.max(np.abs(probs - prior) / prior) < 0.1  # in every state
        uniform = initial_agent(cfg.replace(init_steer_beta=None), env)
        with torch.no_grad():
            flat = torch.softmax(uniform.logits(obs), -1).double().numpy()
        assert np.max(np.abs(flat - 1 / env.action_space.n) * env.action_space.n) < 0.1
        # the same weights otherwise: only the actor's output bias differs
        a, b = agent.policy_params(), uniform.policy_params()
        assert np.count_nonzero(a != b) <= env.action_space.n

    with pytest.raises(ValueError, match="init_steer_beta"):
        Phase4Config.from_yaml(write_ppo(tmp_path, road_env(8478), init_steer_beta=0.0, **SMALL))
    with pytest.raises(ValueError, match="init_steer_beta"):
        Phase4Config.from_yaml(write_ppo(tmp_path, road_env(8478), init_steer_beta=0.5, init_from="runs/x", **SMALL))
