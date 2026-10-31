"""Phase 2 building blocks without a game: actor-critic, advantages, PPO update, config, sampling."""

import numpy as np
import pytest
import torch

from tmnf_rl.es import MLPPolicy, MLPSpec
from tmnf_rl.ppo import PPOConfig
from tmnf_rl.ppo.agent import ActorCritic
from tmnf_rl.ppo.collector import sample_action
from tmnf_rl.ppo.trainer import Batch, compute_gae, ppo_update


def test_actor_is_the_es_policy_network():
    spec = MLPSpec(obs_size=45)
    agent = ActorCritic.initial(spec, seed=0)
    es_init = spec.init_params(np.random.default_rng(np.random.SeedSequence(0).spawn(2)[0]))  # as tmnf_rl.es.trainer
    assert np.allclose(agent.policy_params(), es_init, atol=1e-7)  # float32 copies of the same weights

    obs = np.random.default_rng(1).uniform(-1, 1, (5, 45)).astype(np.float32)
    with torch.no_grad():
        logits = agent.logits(torch.as_tensor(obs)).numpy()
    assert np.allclose(logits, agent.policy().logits(obs), atol=1e-5)

    params = agent.policy_params()
    other = ActorCritic(spec)
    other.set_policy_params(params)
    assert np.array_equal(other.policy_params(), params)
    assert agent.value(torch.as_tensor(obs)).shape == (5,)


def test_exported_policy_round_trips_through_npz(tmp_path):
    agent = ActorCritic.initial(MLPSpec(obs_size=12, hidden=(8, 8), activation="relu"), seed=3)
    agent.policy({"iteration": 4}).save(tmp_path / "p.npz")
    loaded = MLPPolicy.load(tmp_path / "p.npz")
    assert loaded.spec == agent.spec and loaded.meta == {"iteration": 4}
    assert np.array_equal(loaded.params, agent.policy_params())


def _gae_reference(rewards, values, next_values, terminated, truncated, gamma):
    """lambda = 1: discounted rewards to the episode or segment end, plus the bootstrap there, minus the value."""
    n = len(rewards)
    out = np.zeros(n)
    for t in range(n):
        total, discount, k = 0.0, 1.0, t
        while True:
            total += discount * rewards[k]
            discount *= gamma
            if terminated[k]:
                break
            if truncated[k] or k == n - 1:
                total += discount * next_values[k]
                break
            k += 1
        out[t] = total - values[t]
    return out


def test_gae_stops_at_episode_ends_and_bootstraps_cuts():
    rng = np.random.default_rng(0)
    rewards, values, cut_values = rng.normal(size=(3, 8))
    terminated = np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=bool)
    truncated = np.array([0, 0, 0, 0, 1, 0, 0, 0], dtype=bool)
    # Within an episode the next observation is the following step's, so is its value.
    ends = terminated | truncated
    ends[-1] = True
    next_values = np.where(ends, cut_values, np.append(values[1:], 0.0))
    gamma = 0.9

    full = compute_gae(rewards, values, next_values, terminated, truncated, gamma, lam=1.0)
    assert np.allclose(full, _gae_reference(rewards, values, next_values, terminated, truncated, gamma))

    td = compute_gae(rewards, values, next_values, terminated, truncated, gamma, lam=0.0)
    assert np.allclose(td, rewards + gamma * np.where(terminated, 0.0, next_values) - values)


def test_entropy_coefficient_is_annealed():
    cfg = PPOConfig(env="unused.yaml", ent_coef=0.02, ent_coef_final=0.002, ent_anneal_steps=1000)
    assert [cfg.entropy_coef(s) for s in (0, 500, 1000, 5000)] == pytest.approx([0.02, 0.011, 0.002, 0.002])
    assert cfg.replace(ent_anneal_steps=0).entropy_coef(5000) == 0.02


def test_config_validation(tmp_path):
    path = tmp_path / "ppo.yaml"
    path.write_text("env: env.yaml\nhidden: [32, 32]\nports: [1, 2]\n")
    cfg = PPOConfig.from_yaml(path)
    assert cfg.hidden == (32, 32) and cfg.ports == (1, 2)
    path.write_text("env: env.yaml\npopulation: 48\n")
    with pytest.raises(ValueError, match="population"):
        PPOConfig.from_yaml(path)
    with pytest.raises(ValueError):
        PPOConfig(env="env.yaml", n_steps=4, minibatches=8)


def test_ppo_update_favors_actions_with_positive_advantage():
    torch.manual_seed(0)
    spec = MLPSpec(obs_size=6, hidden=(16,))
    agent = ActorCritic.initial(spec, seed=0)
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-2)
    n = 256
    obs = torch.randn(n, 6)
    actions = torch.arange(n) % spec.n_actions
    with torch.no_grad():
        log_probs = torch.log_softmax(agent.logits(obs), -1).gather(1, actions[:, None]).squeeze(1)
        before = torch.softmax(agent.logits(obs), -1)[:, 0].mean()
    advantages = torch.where(actions == 0, 1.0, -0.125)
    batch = Batch(obs, actions, log_probs, advantages, returns=torch.full((n,), 3.0), explained_variance=0.0)
    cfg = PPOConfig(env="unused.yaml", epochs=4, minibatches=4)
    stats = ppo_update(agent, optimizer, batch, cfg, ent_coef=0.0, rng=np.random.default_rng(0))
    with torch.no_grad():
        after = torch.softmax(agent.logits(obs), -1)[:, 0].mean()
        value_error = (agent.value(obs) - 3.0).abs().mean()
    assert after > 1.15 * before  # the clipped objective limits how far one update moves it
    assert value_error < 2.5  # moved toward the returns from about 3
    assert stats["epochs"] == 4 and stats["clipfrac"] > 0


def test_target_kl_ends_the_epochs_early():
    spec = MLPSpec(obs_size=4, hidden=(8,))
    agent = ActorCritic.initial(spec, seed=0)
    optimizer = torch.optim.Adam(agent.parameters(), lr=0.1)
    obs = torch.randn(64, 4)
    actions = torch.zeros(64, dtype=torch.int64)
    with torch.no_grad():
        log_probs = torch.log_softmax(agent.logits(obs), -1)[:, 0]
    batch = Batch(obs, actions, log_probs, torch.ones(64), torch.zeros(64), 0.0)
    cfg = PPOConfig(env="unused.yaml", epochs=10, minibatches=2, target_kl=1e-4)
    assert ppo_update(agent, optimizer, batch, cfg, 0.0, np.random.default_rng(0))["epochs"] < 10


def test_sample_action_follows_the_softmax():
    rng = np.random.default_rng(0)
    logits = np.log(np.array([0.5, 0.3, 0.2, 1e-12]))
    counts = np.bincount([sample_action(logits, rng) for _ in range(20000)], minlength=4) / 20000
    assert np.allclose(counts, [0.5, 0.3, 0.2, 0.0], atol=0.015)
    assert sample_action(np.array([0.0, 50.0, 0.0]), rng) == 1
