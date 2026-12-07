"""TD3: twin delayed deep deterministic policy gradient (Fujimoto et al. 2018), acting in parallel with learning (torch).

The actor is PPO's network (the MLP or the road-and-car network, same sizes)
with ACTION_DIM = 2 outputs, tanh-squashed: steering and throttle in [-1, 1],
which tmnf_rl.nets.continuous maps onto the env's discrete actions (nearest
steering level; accelerate / coast / brake by thirds). The two critics are
PPO's critic network with the action appended to its inputs: Q(s, a) reads
the whole observation, the privileged inputs and the action through its car
encoder (road-and-car network), or [observation, action] (MLP). Each has a
target copy, Polyak-averaged with tau after every actor update.

One update (critic every time, actor every policy_delay-th):

    a'   = clip(actor_target(s') + clip(N(0, policy_noise), +-noise_clip), -1, 1)
    y    = r * reward_scale + gamma^k * (1 - terminated) * min(Q1_target(s', a'), Q2_target(s', a'))

with k = 1, or with n_step the steps the transition spans (r their discounted
rewards, s' the observation after the last; tmnf_rl.asyncrl.replay.n_step_segment).
    critics: minimize (Q1(s, a) - y)^2 + (Q2(s, a) - y)^2
    actor:   maximize Q1(s, actor(s)) - preact_penalty * mean(sum(max(0, |u| - preact_limit)^2)),
             u = the actor's outputs before tanh (the penalty keeps them where tanh's slope is not ~0)

The instances play actor(s) + N(0, exploration_noise), clipped (AR(1) over
the steps with exploration_noise_corr), or random actions for the first
learning_starts steps (held for several steps with it), while the learner trains; the
segments go into the replay buffer (tmnf_rl.asyncrl.replay) as they arrive.
With updates_per_step, the learner makes that many updates per training step
and an instance waits for a new job while the learner is more than one round
of segments behind; without it, the learner updates as fast as it can.

Observation normalization (as PPO's, updated from every arriving segment)
and reward scaling are applied when a batch is sampled, with the current
statistics, so stored transitions stay raw.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.nets.continuous import ACTION_DIM, ContinuousPolicy, ContinuousSpec
from tmnf_rl.nets.normalization import ObsNorm
from tmnf_rl.nets.policies import describe_spec, spec_from_dict, spec_to_dict
from tmnf_rl.ppo.agent import ActorCritic, _set_flat
from tmnf_rl.ppo.collector import Segment
from tmnf_rl.ppo.trainer import _seed, policy_spec, resolve_device

from .config import TD3Config
from .loop import AsyncLearner, AsyncState, config_file, initial_state, load_torch, save_configs
from .replay import ReplayBuffer, n_step_segment

log = logging.getLogger(__name__)

ALGORITHM = "td3"
REPLAY_FILE = "replay.npz"
_SAMPLE, _NOISE = 8, 9  # seed keys of the batch sampling and the target policy noise
_UPDATES_PER_PASS = 4  # updates between two looks at the arriving segments
SATURATED = 3.0  # |output before tanh| past which an output counts as saturated (tanh's slope < 0.01)


class TD3Agent(ActorCritic):
    """PPO's ActorCritic with a 2-output actor and twin Q critics (critic, critic2) and target copies of all three.

    critic_obs_size is the critics' input: the whole observation plus the action. The normalization
    statistics cover it too; the action's entries are never normalized (slot -1).
    """

    def __init__(self, spec, critic_obs_size: int | None = None, norm_slots: np.ndarray | None = None,
                 norm_clip: float = 5.0):
        if spec.n_actions != ACTION_DIM:
            raise ValueError(f"TD3's actor has {ACTION_DIM} outputs (steering, throttle), got {spec.n_actions}")
        super().__init__(spec, critic_obs_size, norm_slots, norm_clip)
        self.observation_size = self.critic_obs_size - ACTION_DIM  # the whole observation, without the action
        if self.observation_size < spec.obs_size:
            raise ValueError("critic_obs_size must hold the observation and the action")
        self.critic2 = copy.deepcopy(self.critic)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.critic2_target = copy.deepcopy(self.critic2).requires_grad_(False)

    @classmethod
    def initial(cls, spec, seed: int, critic_obs_size: int | None = None, norm_slots: np.ndarray | None = None,
                norm_clip: float = 5.0) -> TD3Agent:
        """PPO's initialization for the actor and the first critic; the second critic from its own seed; targets
        equal to them."""
        agent = super().initial(spec, seed, critic_obs_size, norm_slots, norm_clip)
        seq = np.random.SeedSequence(seed).spawn(4)[3]  # ActorCritic.initial uses spawn(3)'s first and third
        if agent.simba:
            agent.critic2.init_weights(torch.Generator().manual_seed(int(seq.generate_state(1)[0])), 1.0)
        else:
            _set_flat(agent.critic2, agent.value_spec, agent.value_spec.init_params(np.random.default_rng(seq), 1.0))
        agent.sync_targets()
        return agent

    def sync_targets(self) -> None:
        for net, target in self._pairs():
            target.load_state_dict(net.state_dict())

    def soft_update(self, tau: float) -> None:
        with torch.no_grad():
            for net, target in self._pairs():
                for p, tp in zip(net.parameters(), target.parameters()):
                    tp.lerp_(p, tau)

    def _pairs(self):
        return ((self.actor, self.actor_target), (self.critic, self.critic_target), (self.critic2, self.critic2_target))

    def preact(self, obs: torch.Tensor, target: bool = False) -> torch.Tensor:
        """The actor's outputs before tanh."""
        net = self.actor_target if target else self.actor
        return net(self.normalize(obs[..., : self.spec.obs_size].to(self.device)))

    def act(self, obs: torch.Tensor, target: bool = False) -> torch.Tensor:
        return torch.tanh(self.preact(obs, target))

    def q_values(self, obs: torch.Tensor, action: torch.Tensor, target: bool = False):
        x = torch.cat([self.normalize(obs.to(self.device)), action.to(self.device)], -1)
        if target:
            return self.critic_target(x).squeeze(-1), self.critic2_target(x).squeeze(-1)
        return self.critic(x).squeeze(-1), self.critic2(x).squeeze(-1)

    def q1(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """The first critic alone (the actor's objective)."""
        return self.critic(torch.cat([self.normalize(obs.to(self.device)), action], -1)).squeeze(-1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        raise TypeError("TD3's critics are Q(s, a): use q_values")

    def critic_parameters(self) -> list[nn.Parameter]:
        return [*self.critic.parameters(), *self.critic2.parameters()]

    def update_obs_norm(self, obs: torch.Tensor) -> None:
        """Merges raw observations (N, observation size) into the statistics."""
        if obs.shape[-1] == self.observation_size:
            obs = torch.cat([obs, torch.zeros(len(obs), ACTION_DIM, dtype=obs.dtype, device=obs.device)], -1)
        super().update_obs_norm(obs)


def td3_update(
    agent: TD3Agent,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    batch: dict[str, np.ndarray],
    cfg: TD3Config,
    update_actor: bool,
    generator: torch.Generator,
    reward_scale: float = 1.0,
) -> dict[str, float]:
    device = agent.device
    obs = torch.as_tensor(batch["obs"], device=device)
    action = torch.as_tensor(batch["actions"], device=device)
    reward = torch.as_tensor(batch["rewards"], device=device) * reward_scale
    next_obs = torch.as_tensor(batch["next_obs"], device=device)
    alive = 1.0 - torch.as_tensor(batch["terminated"], dtype=torch.float32, device=device)
    horizon = torch.as_tensor(batch["horizon"], dtype=torch.float32, device=device) if "horizon" in batch else 1.0
    with torch.no_grad():
        noise = torch.randn(action.shape, generator=generator, device=device) * cfg.policy_noise
        next_action = (agent.act(next_obs, target=True) + noise.clamp(-cfg.noise_clip, cfg.noise_clip)).clamp(-1, 1)
        q1_next, q2_next = agent.q_values(next_obs, next_action, target=True)
        target = reward + cfg.gamma ** horizon * alive * torch.min(q1_next, q2_next)
    q1, q2 = agent.q_values(obs, action)
    critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
    critic_opt.zero_grad()
    critic_loss.backward()
    if cfg.max_grad_norm is not None:
        nn.utils.clip_grad_norm_(agent.critic_parameters(), cfg.max_grad_norm)
    critic_opt.step()
    stats = {"critic_loss": critic_loss.item(), "q_mean": q1.mean().item(), "target_q": target.mean().item()}

    if update_actor:
        agent.critic.requires_grad_(False)  # the actor's loss differentiates through Q1, not into it
        preact = agent.preact(obs)
        actor_loss = -agent.q1(obs, torch.tanh(preact)).mean()
        loss = actor_loss
        if cfg.preact_penalty:
            penalty = cfg.preact_penalty * F.relu(preact.abs() - cfg.preact_limit).square().sum(-1).mean()
            loss = loss + penalty
            stats["preact_penalty"] = penalty.item()
        actor_opt.zero_grad()
        loss.backward()
        if cfg.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(agent.actor.parameters(), cfg.max_grad_norm)
        actor_opt.step()
        agent.critic.requires_grad_(True)
        agent.soft_update(cfg.tau)
        stats["actor_loss"] = actor_loss.item()
        size = preact.detach().abs()
        stats["actor_preact"] = size.mean().item()  # mean |output before tanh|
        stats["actor_saturated"] = (size > SATURATED).float().mean().item()
    return stats


def make_optimizers(cfg: TD3Config, agent: TD3Agent) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    actor_opt = torch.optim.Adam(agent.actor.parameters(), lr=cfg.learning_rate)
    critic_opt = torch.optim.Adam(agent.critic_parameters(), lr=cfg.critic_learning_rate or cfg.learning_rate)
    return actor_opt, critic_opt


class TD3Learner(AsyncLearner):
    algorithm = ALGORITHM
    mode = "continuous"
    stat_columns = ("critic_loss", "actor_loss", "q_mean", "target_q", "replay_size", "updates_per_step",
                    "exploration_noise", "random_actions", "reward_scale", "actor_preact", "actor_saturated",
                    "preact_penalty")

    def __init__(self, cfg: TD3Config, run_dir: Path, state: AsyncState, env: TMNFEnv, agent: TD3Agent,
                 actor_opt: torch.optim.Optimizer, critic_opt: torch.optim.Optimizer, buffer: ReplayBuffer):
        super().__init__(cfg, run_dir, state, env)
        self.agent, self.actor_opt, self.critic_opt, self.buffer = agent, actor_opt, critic_opt, buffer
        self.spec = ContinuousSpec(agent.spec, env.actions.steer_levels)
        # Streams that depend on the update count, so a resumed run does not replay the same batches.
        self.rng = np.random.default_rng(_seed(cfg, _SAMPLE, state.updates))
        self.generator = torch.Generator(device=agent.device).manual_seed(_seed(cfg, _NOISE, state.updates))
        self._stats: dict[str, list[float]] = {}
        self._random_jobs = 0
        self._jobs = 0

    # ------------------------------------------------------------------ the policy

    def worker_spec(self):
        return self.spec

    def policy_params(self) -> np.ndarray:
        return self.agent.policy_params()

    def policy_norm(self) -> ObsNorm | None:
        return self.agent.policy_norm()

    def make_policy(self, params: np.ndarray, norm: ObsNorm | None, meta: dict):
        return ContinuousPolicy(self.spec, params, meta, norm)

    # ------------------------------------------------------------------ acting and learning

    @property
    def start_steps(self) -> int:
        """Training steps after which the updates start."""
        return max(self.cfg.learning_starts, self.cfg.batch_size)

    def ready(self) -> bool:
        return self.state.train_steps >= self.start_steps and len(self.buffer) >= self.cfg.batch_size

    def owed(self) -> float:
        """Updates due by the ratio and not made yet (infinite without a ratio)."""
        if self.cfg.updates_per_step is None:
            return math.inf
        return self.cfg.updates_per_step * max(0, self.state.train_steps - self.start_steps) - self.state.updates

    def rollout_kwargs(self) -> dict:
        random_actions = self.state.train_steps < self.cfg.learning_starts
        self._jobs += 1
        self._random_jobs += random_actions
        return {"noise": self.cfg.exploration_noise, "random_actions": random_actions,
                "steer_beta": self.cfg.init_steer_beta, "noise_corr": self.cfg.exploration_noise_corr}

    def may_dispatch(self, k: int) -> bool:
        if self.cfg.updates_per_step is None or not self.ready():
            return True
        lag_limit = max(1.0, self.cfg.updates_per_step * self.collector.n_instances * self.cfg.n_steps)
        return self.owed() <= lag_limit

    def on_segment(self, k: int, segment: Segment, version: int | None) -> None:
        self.buffer.add(*n_step_segment(segment, self.cfg.n_step, self.cfg.gamma))
        self.scale_rewards(k, segment)  # only merges the returns into the statistics: the buffer keeps raw rewards
        if self.cfg.obs_norm and not self.cfg.freeze_obs_norm:
            self.agent.update_obs_norm(torch.as_tensor(segment.obs))
            self.mark_dirty()

    def wants_to_learn(self) -> bool:
        if self.cfg.updates_per_step is None:  # as fast as it can, while the instances play
            return self.ready() and self.training
        return self.ready() and self.owed() >= 1

    def learn(self) -> None:
        cfg, state = self.cfg, self.state
        n = 1 if cfg.updates_per_step is None else min(_UPDATES_PER_PASS, int(self.owed()))
        scale = self.reward_scale()
        for _ in range(n):
            batch = self.buffer.sample(cfg.batch_size, self.rng)
            update_actor = (state.updates + 1) % cfg.policy_delay == 0
            stats = td3_update(self.agent, self.actor_opt, self.critic_opt, batch, cfg, update_actor,
                               self.generator, scale)
            state.updates += 1
            if update_actor:
                self.mark_dirty()
            for key, value in stats.items():
                self._stats.setdefault(key, []).append(value)
        self._stats.setdefault("reward_scale", []).append(scale)

    def take_stats(self) -> dict[str, float]:
        stats = {k: float(np.mean(v)) for k, v in self._stats.items() if v}
        done = self.state.train_steps - self.start_steps
        stats.update(
            replay_size=len(self.buffer),
            updates_per_step=self.state.updates / done if done > 0 else float("nan"),
            exploration_noise=self.cfg.exploration_noise,
            random_actions=self._random_jobs / self._jobs if self._jobs else float("nan"),
        )
        self._stats, self._random_jobs, self._jobs = {}, 0, 0
        return stats

    def stats_text(self, stats: dict[str, float]) -> str:
        parts = [f"replay {int(stats['replay_size'])}"]
        if "critic_loss" in stats:
            parts.append(f"critic loss {stats['critic_loss']:.4g}, Q {stats['q_mean']:.3g}")
        if "actor_loss" in stats:
            parts.append(f"actor loss {stats['actor_loss']:.4g} (saturated {stats['actor_saturated']:.0%})")
        if not math.isnan(stats["random_actions"]) and stats["random_actions"] > 0:
            parts.append(f"random actions {stats['random_actions']:.0%}")
        if not math.isnan(stats["updates_per_step"]):
            parts.append(f"{stats['updates_per_step']:.3g} updates/step")
        return ", ".join(parts)

    # ------------------------------------------------------------------ files

    def state_dict(self) -> dict:
        return {
            "spec": spec_to_dict(self.agent.spec),
            "agent_config": self.agent.saved_config(),
            "agent": self.agent.state_dict(),
            "actor_optimizer": self.actor_opt.state_dict(),
            "critic_optimizer": self.critic_opt.state_dict(),
        }

    def save_replay(self) -> None:
        if self.cfg.replay_save and len(self.buffer):
            self.buffer.save(self.run_dir / REPLAY_FILE)
            log.info("replay buffer saved: %d transitions in %s", len(self.buffer), self.run_dir / REPLAY_FILE)

    def on_stop(self) -> None:
        self.save_replay()

    def _write_row(self) -> None:
        super()._write_row()
        every = self.cfg.replay_save_every
        if every and self.state.iteration % every == 0:
            self.save_replay()

    def description(self) -> str:
        agent, cfg = self.agent, self.cfg
        ratio = "as fast as it can" if cfg.updates_per_step is None else f"{cfg.updates_per_step:g} per step"
        return (f"td3: actor {agent.spec.n_params} parameters ({describe_spec(self.spec)}), 2 critics of "
                f"{agent.value_spec.n_params} (input {agent.critic_obs_size}: observation + action) on {agent.device}; "
                f"replay {cfg.buffer_size} ({self.buffer.nbytes / 1e9:.1f} GB), batch {cfg.batch_size}, updates "
                f"{ratio} after {self.start_steps} steps, {cfg.n_step}-step targets, "
                f"exploration noise {cfg.exploration_noise:g}"
                + (f" (correlation {cfg.exploration_noise_corr:g} per step)" if cfg.exploration_noise_corr else "")
                + (f", pre-tanh penalty {cfg.preact_penalty:g} past +-{cfg.preact_limit:g}" if cfg.preact_penalty
                   else ""))


def _norm_slots(cfg: TD3Config, env: TMNFEnv) -> np.ndarray | None:
    if not cfg.obs_norm:
        return None
    return np.concatenate([env.schema.norm_slots(cfg.obs_norm_share_road), np.full(ACTION_DIM, -1, dtype=np.int64)])


def initial_agent(cfg: TD3Config, env: TMNFEnv) -> TD3Agent:
    """PPO's network for this config and env with 2 outputs, its critic as the two Q critics; on cfg.device."""
    spec = dataclasses.replace(policy_spec(cfg, env), n_actions=ACTION_DIM)
    agent = TD3Agent.initial(spec, cfg.seed, env.observation_space.shape[0] + ACTION_DIM, _norm_slots(cfg, env),
                             cfg.obs_norm_clip)
    return agent.to(resolve_device(cfg.device))


def _buffer(cfg: TD3Config, env: TMNFEnv) -> ReplayBuffer:
    return ReplayBuffer(cfg.buffer_size, env.observation_space.shape[0], ACTION_DIM)


def start_run(cfg: TD3Config, env_cfg: EnvConfig, run_dir: Path) -> TD3Learner:
    env = TMNFEnv(env_cfg)  # loads the center line, does not connect
    agent = initial_agent(cfg, env)
    run_dir.mkdir(parents=True, exist_ok=False)
    save_configs(run_dir, ALGORITHM, cfg, env_cfg)
    learner = TD3Learner(cfg, run_dir, initial_state(env), env, agent, *make_optimizers(cfg, agent), _buffer(cfg, env))
    learner.save_state()
    return learner


def load_run(run_dir: Path, **overrides) -> TD3Learner:
    """A run to resume (with its replay buffer, if saved); `overrides` change config fields and are saved."""
    cfg = TD3Config.from_yaml(run_dir / config_file(ALGORITHM), **overrides)
    env_cfg = EnvConfig.from_yaml(run_dir / "env_config.yaml")
    if overrides:
        save_configs(run_dir, ALGORITHM, cfg, env_cfg)
    env = TMNFEnv(env_cfg)
    data = load_torch(run_dir)
    agent = TD3Agent.from_saved(spec_from_dict(data["spec"]), data["agent_config"], data["agent"])
    agent = agent.to(resolve_device(cfg.device))
    actor_opt, critic_opt = make_optimizers(cfg, agent)
    actor_opt.load_state_dict(data["actor_optimizer"])
    critic_opt.load_state_dict(data["critic_optimizer"])
    buffer = _buffer(cfg, env)
    path = run_dir / REPLAY_FILE
    if cfg.replay_save and path.exists():
        log.info("replay buffer: %d transitions loaded from %s", buffer.load(path), path)
    else:
        log.info("no saved replay buffer: the updates resume once it holds %d transitions", cfg.batch_size)
    return TD3Learner(cfg, run_dir, AsyncState(**data["counters"]), env, agent, actor_opt, critic_opt, buffer)
