"""A3C: asynchronous advantage actor-critic (Mnih et al. 2016), with a central learner (torch).

Every game instance plays the stochastic policy (actions sampled from the
softmax of the logits, as PPO's rollouts) for n_steps steps and sends the
segment. The learner makes one gradient step on it as soon as it arrives:

    advantages  n-step returns bootstrapped from the critic (gae_lambda 1), or GAE with gae_lambda < 1
    loss        -mean(log pi(a|s) * A) - ent_coef * entropy + vf_coef * 0.5 * mean((V(s) - R)^2)

and that instance gets the new weights for its next segment; the others go
on playing what they had, so a segment may come from weights a few updates
old (the policy lag, logged per row). In the paper every worker thread
computes its gradient itself and applies it to the shared weights; here the
learner computes it for the worker (its networks are 2 M parameters each on
the GPU or 4 CPU threads, and torch stays out of the workers), which is the
GA3C arrangement (Babaeizadeh et al. 2017). If segments queue up because the
learner is slower than the games, one step takes up to
max_segments_per_update of them together.

The actor and critic are PPO's ActorCritic (same networks, initialization,
normalization and init_steer_beta), so the policy files are PPO's and the
state.pt has the same layout: an A3C run can be a PPO run's init_from.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.nets.normalization import ObsNorm
from tmnf_rl.nets.policies import describe_spec, make_policy, spec_to_dict
from tmnf_rl.ppo.agent import ActorCritic
from tmnf_rl.ppo.collector import Segment
from tmnf_rl.ppo.trainer import compute_gae, initial_agent, load_agent

from .config import A3CConfig
from .loop import AsyncLearner, AsyncState, config_file, initial_state, load_torch, save_configs

ALGORITHM = "a3c"


def make_optimizer(cfg: A3CConfig, agent: ActorCritic) -> torch.optim.Optimizer:
    if cfg.optimizer == "rmsprop":
        return torch.optim.RMSprop(agent.parameters(), lr=cfg.learning_rate, alpha=cfg.rmsprop_alpha,
                                   eps=cfg.optimizer_eps)
    return torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=cfg.optimizer_eps)


def a3c_update(
    agent: ActorCritic, optimizer: torch.optim.Optimizer, segments: list[Segment], cfg: A3CConfig, ent_coef: float
) -> dict[str, float]:
    """One gradient step on the segments (rewards as given: scaled already, if the run scales them)."""
    device = agent.device
    obs = torch.as_tensor(np.concatenate([s.obs for s in segments]), device=device)
    actions = torch.as_tensor(np.concatenate([s.actions for s in segments]), device=device)
    values = agent.value(obs)
    with torch.no_grad():
        next_obs = torch.as_tensor(np.concatenate([s.next_obs for s in segments]), device=device)
        next_values = agent.value(next_obs).double().cpu().numpy()
    v = values.detach().double().cpu().numpy()
    advantages, start = [], 0
    for s in segments:
        end = start + len(s)
        advantages.append(compute_gae(s.rewards, v[start:end], next_values[start:end], s.terminated, s.truncated,
                                      cfg.gamma, cfg.gae_lambda))
        start = end
    adv = np.concatenate(advantages)
    returns = adv + v
    if cfg.normalize_advantages and len(adv) > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    adv_t = torch.as_tensor(adv, dtype=torch.float32, device=device)
    returns_t = torch.as_tensor(returns, dtype=torch.float32, device=device)

    log_p = torch.log_softmax(agent.logits(obs), -1)
    entropy = -(log_p.exp() * log_p).sum(-1).mean()
    policy_loss = -(log_p.gather(1, actions[:, None]).squeeze(1) * adv_t).mean()
    value_loss = 0.5 * ((values - returns_t) ** 2).mean()
    loss = policy_loss - ent_coef * entropy + cfg.vf_coef * value_loss
    optimizer.zero_grad()
    loss.backward()
    if cfg.max_grad_norm is not None:
        nn.utils.clip_grad_norm_(agent.actor.parameters(), cfg.max_grad_norm)
        nn.utils.clip_grad_norm_(agent.critic.parameters(), cfg.max_grad_norm)
    optimizer.step()
    var = returns.var()
    return {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        "explained_variance": float(1 - (returns - v).var() / var) if var > 0 else float("nan"),
    }


def _mean(values: list[float]) -> float:
    finite = [v for v in values if not math.isnan(v)]
    return float(np.mean(finite)) if finite else float("nan")


class A3CLearner(AsyncLearner):
    algorithm = ALGORITHM
    mode = "discrete"
    stat_columns = ("policy_loss", "value_loss", "entropy", "explained_variance", "ent_coef", "segments_per_update",
                    "policy_lag", "reward_scale")

    def __init__(self, cfg: A3CConfig, run_dir: Path, state: AsyncState, env: TMNFEnv, agent: ActorCritic,
                 optimizer: torch.optim.Optimizer):
        super().__init__(cfg, run_dir, state, env)
        self.agent, self.optimizer = agent, optimizer
        self._pending: list[tuple[int, Segment, int]] = []  # segments not trained on yet
        self._stats: dict[str, list[float]] = {}

    def worker_spec(self):
        return self.agent.spec

    def policy_params(self) -> np.ndarray:
        return self.agent.policy_params()

    def policy_norm(self) -> ObsNorm | None:
        return self.agent.policy_norm()

    def make_policy(self, params: np.ndarray, norm: ObsNorm | None, meta: dict):
        return make_policy(self.agent.spec, params, meta, norm)

    def may_dispatch(self, k: int) -> bool:
        # An instance's next segment waits for the update made from its last one: it then plays the weights
        # that include its own experience, as an A3C worker does after applying its gradient.
        return all(j != k for j, _, _ in self._pending)

    def on_segment(self, k: int, segment: Segment, version: int | None) -> None:
        self._pending.append((k, segment, version))

    def wants_to_learn(self) -> bool:
        return bool(self._pending)

    def learn(self) -> None:
        cfg, state = self.cfg, self.state
        take, self._pending = self._pending[: cfg.max_segments_per_update], self._pending[cfg.max_segments_per_update :]
        segments, scale = [], 1.0
        for k, segment, _ in take:
            scaled, scale = self.scale_rewards(k, segment)
            segments.append(scaled)
        ent_coef = cfg.entropy_coef(state.train_steps)
        stats = a3c_update(self.agent, self.optimizer, segments, cfg, ent_coef)
        if cfg.obs_norm and not cfg.freeze_obs_norm:  # after the update that used them, as PPO
            self.agent.update_obs_norm(torch.as_tensor(np.concatenate([s.obs for s in segments])))
        stats.update(ent_coef=ent_coef, segments_per_update=len(take), reward_scale=scale,
                     policy_lag=float(np.mean([state.updates - v for _, _, v in take])))
        state.updates += 1
        self.mark_dirty()
        for key, value in stats.items():
            self._stats.setdefault(key, []).append(value)

    def take_stats(self) -> dict[str, float]:
        stats = {k: _mean(v) for k, v in self._stats.items()}
        self._stats = {}
        return stats

    def stats_text(self, stats: dict[str, float]) -> str:
        if "entropy" not in stats:
            return ""
        return (f"entropy {stats['entropy']:.2f} (coef {stats['ent_coef']:.3g}) ev {stats['explained_variance']:.2f} "
                f"| {stats['segments_per_update']:.2f} segments/update, lag {stats['policy_lag']:.2f}")

    def state_dict(self) -> dict:
        return {
            "spec": spec_to_dict(self.agent.spec),
            "agent_config": self.agent.saved_config(),
            "agent": self.agent.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def description(self) -> str:
        agent = self.agent
        return (f"a3c: actor {agent.spec.n_params} parameters ({describe_spec(agent.spec)}), critic "
                f"{agent.value_spec.n_params} (input {agent.critic_obs_size}) on {agent.device}, {self.cfg.optimizer} "
                f"lr {self.cfg.learning_rate:g}, {self.cfg.n_steps} steps per segment")


def start_run(cfg: A3CConfig, env_cfg: EnvConfig, run_dir: Path) -> A3CLearner:
    """Creates the run directory and the initial networks (PPO's, for this config)."""
    env = TMNFEnv(env_cfg)  # loads the center line, does not connect
    agent = initial_agent(cfg, env)
    run_dir.mkdir(parents=True, exist_ok=False)
    save_configs(run_dir, ALGORITHM, cfg, env_cfg)
    learner = A3CLearner(cfg, run_dir, initial_state(env), env, agent, make_optimizer(cfg, agent))
    learner.save_state()
    return learner


def load_run(run_dir: Path, **overrides) -> A3CLearner:
    """A run to resume; `overrides` change config fields (e.g. total_steps) and are saved."""
    cfg = A3CConfig.from_yaml(run_dir / config_file(ALGORITHM), **overrides)
    env_cfg = EnvConfig.from_yaml(run_dir / "env_config.yaml")
    if overrides:
        save_configs(run_dir, ALGORITHM, cfg, env_cfg)
    data = load_torch(run_dir)
    agent = load_agent(data, cfg.device)
    optimizer = make_optimizer(cfg, agent)
    optimizer.load_state_dict(data["optimizer"])
    return A3CLearner(cfg, run_dir, AsyncState(**data["counters"]), TMNFEnv(env_cfg), agent, optimizer)
