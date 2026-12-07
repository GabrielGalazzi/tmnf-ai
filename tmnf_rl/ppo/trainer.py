"""Phase 2 training loop: PPO on the ES policy's network.

Each iteration every game instance plays the current policy for n_steps steps,
sampling its actions. The learner computes values and GAE advantages,
normalizes the advantages over the batch and makes `epochs` passes of
clipped PPO updates over shuffled minibatches. Every eval_every iterations
each instance also plays one greedy episode (argmax actions: the policy as
deployed and as tmnf_rl.tools.evaluate plays it), the counterpart of the ES
center evaluation; each instance gets its own env seed, so with
first_steer_noise the greedy episodes start differently.

With obs_norm, the learner merges each batch's observations into the
running statistics after the update (unless freeze_obs_norm), and the
workers receive them with the weights; the policy files carry them.

Run directory:
    ppo_config.yaml, env_config.yaml   the configs as used
    log.csv                            one row per iteration
    policy.npz                         the latest policy (the actor), in the ES .npz format
    policy_iNNNN.npz                   a copy of it every checkpoint_every iterations
    best.npz                           the best greedy episode so far: params, result and actions
    state.pt                           networks, optimizer and counters, for resuming

Resuming continues with the same weights, optimizer state and seeds, but the
training episodes in progress when the run stopped start over, so a resumed
run is not step-for-step identical to an uninterrupted one.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.es.policy import MLPSpec
from tmnf_rl.nets.policies import spec_from_dict, spec_to_dict
from tmnf_rl.nets.simba import SimbaSpec
from tmnf_rl.es.trainer import _append_csv, _duration, _plain, check_instances_agree
from tmnf_rl.eval.rollout import EpisodeResult

from .agent import ActorCritic
from .collector import Collector, Segment
from .config import PPOConfig

log = logging.getLogger(__name__)

# First entries of the seed keys, so that rollouts, greedy episodes and shuffles draw independent streams.
_ROLLOUT, _EVAL, _SHUFFLE = 1, 2, 3

_COUNTERS = (
    "iteration", "train_steps", "env_steps", "episodes", "wall_s", "best_return", "best_lap_ms", "finish_streak",
    "map_slots", "obs_schema",
)


@dataclass
class TrainState:
    agent: ActorCritic
    optimizer: torch.optim.Optimizer
    iteration: int = 0  # updates done
    train_steps: int = 0
    env_steps: int = 0  # training and greedy steps together, as ES counts its center evaluations
    episodes: int = 0  # every episode that ended, training and greedy
    wall_s: float = 0.0
    best_return: float = -math.inf  # best greedy episode
    best_lap_ms: int | None = None  # fastest finish of any episode, training or greedy
    finish_streak: int = 0  # consecutive evaluations in which every greedy episode finished
    # The critic's map one-hot: map name -> slot (EnvConfig.map_slot), kept for the life of the run.
    map_slots: dict = field(default_factory=dict)
    obs_schema: list | None = None  # ObservationSchema.as_list() of the run's env, also in every policy file

    @property
    def spec(self) -> MLPSpec:
        return self.agent.spec

    def policy_meta(self) -> dict:
        """What every exported policy records about its inputs."""
        return {"obs_schema": self.obs_schema, "map_slots": self.map_slots}


def make_optimizer(cfg: PPOConfig, agent: ActorCritic) -> torch.optim.Optimizer:
    return torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate, eps=1e-5)


def resolve_device(name: str) -> torch.device:
    """cpu, cuda (the CPU, with a warning, if there is no GPU) or auto."""
    if name == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if name == "cuda":
        log.warning("device: cuda, but torch sees no GPU: the learner runs on the CPU")
    return torch.device("cpu")


# ---------------------------------------------------------------------- run directory


def policy_spec(cfg: PPOConfig, env: TMNFEnv) -> MLPSpec | SimbaSpec:
    """The actor's network for this config and env (the critic's follows from it)."""
    if cfg.network == "simba":
        if env.schema.name != "road":
            raise ValueError("network: simba needs the road observation (observation: road in the env config)")
        return SimbaSpec(env.actor_size, int(env.action_space.n), env.schema.car_size, env.schema.road_points,
                         width=cfg.width, blocks=cfg.blocks, expansion=cfg.expansion, road_channels=cfg.road_channels)
    return MLPSpec(env.actor_size, int(env.action_space.n), cfg.hidden, cfg.activation)


def initial_agent(cfg: PPOConfig, env: TMNFEnv) -> ActorCritic:
    """The actor reads the env's actor inputs, the critic all of them (privileged ones included); on cfg.device.
    With init_steer_beta the actor starts from that steering distribution instead of a uniform one."""
    slots = env.schema.norm_slots(cfg.obs_norm_share_road) if cfg.obs_norm else None
    agent = ActorCritic.initial(policy_spec(cfg, env), cfg.seed, env.observation_space.shape[0], slots,
                                cfg.obs_norm_clip)
    if cfg.init_steer_beta is not None:
        agent.set_action_prior(env.actions.steer_prior(cfg.init_steer_beta))
    return agent.to(resolve_device(cfg.device))


def run_inputs(env: TMNFEnv) -> dict:
    """TrainState fields describing the run's inputs: the map-slot table and the observation schema."""
    return {"map_slots": {env.map_key: env.cfg.map_slot}, "obs_schema": env.schema.as_list()}


def start_run(cfg: PPOConfig, env_cfg: EnvConfig, run_dir: Path) -> TrainState:
    """Creates the run directory and the initial networks."""
    env = TMNFEnv(env_cfg)  # loads the center line, does not connect
    agent = initial_agent(cfg, env)
    run_dir.mkdir(parents=True, exist_ok=False)
    save_configs(run_dir, cfg, env_cfg)
    state = TrainState(agent, make_optimizer(cfg, agent), **run_inputs(env))
    save_state(run_dir, state)
    return state


def load_agent(data: dict, device: str = "cpu") -> ActorCritic:
    """The agent of a loaded state.pt (any phase, network and normalization), on `device`."""
    agent = ActorCritic.from_saved(spec_from_dict(data["spec"]), data.get("agent_config"), data["agent"])
    return agent.to(resolve_device(device))


def load_state_file(path: Path) -> dict:
    return torch.load(path, weights_only=True, map_location="cpu")


def load_run(run_dir: Path) -> tuple[PPOConfig, EnvConfig, TrainState]:
    cfg = PPOConfig.from_yaml(run_dir / "ppo_config.yaml")
    env_cfg = EnvConfig.from_yaml(run_dir / "env_config.yaml")
    data = load_state_file(run_dir / "state.pt")
    agent = load_agent(data, cfg.device)
    optimizer = make_optimizer(cfg, agent)
    optimizer.load_state_dict(data["optimizer"])
    return cfg, env_cfg, TrainState(agent, optimizer, **data["counters"])


def save_configs(run_dir: Path, cfg: PPOConfig, env_cfg: EnvConfig) -> None:
    for name, config in (("ppo_config.yaml", cfg), ("env_config.yaml", env_cfg)):
        plain = {f.name: _plain(getattr(config, f.name)) for f in fields(config)}
        (run_dir / name).write_text(yaml.safe_dump(plain, sort_keys=False))


def save_state(run_dir: Path, state: TrainState) -> None:
    data = {
        "spec": spec_to_dict(state.spec),
        "agent_config": state.agent.saved_config(),
        "agent": state.agent.state_dict(),
        "optimizer": state.optimizer.state_dict(),
        "counters": {name: getattr(state, name) for name in _COUNTERS},
    }
    tmp = run_dir / "state.pt.tmp"
    torch.save(data, tmp)
    os.replace(tmp, run_dir / "state.pt")


# ---------------------------------------------------------------------- PPO


def _seed(cfg: PPOConfig, *key: int) -> int:
    """A seed that depends only on the run's seed and `key`, so resuming draws the same streams."""
    return int(np.random.SeedSequence([cfg.seed, *key]).generate_state(1)[0])


def rollout_seed(cfg: PPOConfig, iteration: int, instance: int) -> int:
    return _seed(cfg, _ROLLOUT, iteration, instance)


def eval_seed(cfg: PPOConfig, iteration: int, instance: int) -> int:
    """Env seed of a greedy episode (draws the env's first_steer_noise)."""
    return _seed(cfg, _EVAL, iteration, instance)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    gamma: float,
    lam: float,
) -> np.ndarray:
    """Generalized advantage estimates for one segment.

    next_values[t] is the value of the observation after step t; it is
    ignored where the step reached a terminal state. The recursion stops at
    every episode end and at the end of the segment, where the last step's
    next value stands in for the rest of the episode.
    """
    advantages = np.zeros(len(rewards))
    last = 0.0
    for t in reversed(range(len(rewards))):
        bootstrap = 0.0 if terminated[t] else next_values[t]
        delta = rewards[t] + gamma * bootstrap - values[t]
        if terminated[t] or truncated[t]:
            last = 0.0
        last = delta + gamma * lam * last
        advantages[t] = last
    return advantages


@dataclass
class Batch:
    obs: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor  # of the actions under the policy that played them
    advantages: torch.Tensor  # normalized over the batch
    returns: torch.Tensor  # value targets: advantages (unnormalized) + values
    explained_variance: float
    # Phase 4: log-softmax of the frozen seed policy on obs, (N, n_actions); ppo_update then adds
    # kl_coef * KL(seed || policy) to the loss and reports the KL.
    anchor_log_probs: torch.Tensor | None = None

    def __len__(self) -> int:
        return len(self.actions)


def make_batch(agent: ActorCritic, segments: Sequence[Segment], gamma: float, lam: float) -> Batch:
    """The PPO batch, on the agent's device."""
    device = agent.device
    obs = torch.as_tensor(np.concatenate([s.obs for s in segments]), device=device)
    actions = torch.as_tensor(np.concatenate([s.actions for s in segments]), device=device)
    with torch.no_grad():
        log_probs = torch.log_softmax(agent.logits(obs), -1).gather(1, actions[:, None]).squeeze(1)
        values = agent.value(obs).double().cpu().numpy()
        next_obs = torch.as_tensor(np.concatenate([s.next_obs for s in segments]), device=device)
        next_values = agent.value(next_obs).double().cpu().numpy()
    advantages, start = [], 0
    for s in segments:
        end = start + len(s)
        advantages.append(
            compute_gae(s.rewards, values[start:end], next_values[start:end], s.terminated, s.truncated, gamma, lam)
        )
        start = end
    adv = np.concatenate(advantages)
    returns = adv + values
    var = returns.var()
    return Batch(
        obs=obs,
        actions=actions,
        log_probs=log_probs,
        advantages=torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8), dtype=torch.float32, device=device),
        returns=torch.as_tensor(returns, dtype=torch.float32, device=device),
        explained_variance=float(1 - (returns - values).var() / var) if var > 0 else float("nan"),
    )


def ppo_update(
    agent: ActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: Batch,
    cfg: PPOConfig,
    ent_coef: float,
    rng: np.random.Generator,
    kl_coef: float = 0.0,
) -> dict[str, float]:
    """Clipped-surrogate PPO epochs over shuffled minibatches; returns their mean statistics.

    With batch.anchor_log_probs, kl_coef times the mean KL(seed || policy) over the minibatch's
    states joins the loss (Phase 4's KL anchor), and its mean is reported as kl_anchor.
    """
    n = len(batch)
    size = math.ceil(n / cfg.minibatches)
    totals: dict[str, float] = {}
    updates = epochs = 0
    for _ in range(cfg.epochs):
        epochs += 1
        epoch_kl = []
        perm = rng.permutation(n)
        for start in range(0, n, size):
            idx = torch.as_tensor(perm[start : start + size], device=batch.obs.device)
            log_p = torch.log_softmax(agent.logits(batch.obs[idx]), -1)
            new_log_probs = log_p.gather(1, batch.actions[idx, None]).squeeze(1)
            entropy = -(log_p.exp() * log_p).sum(-1).mean()
            log_ratio = new_log_probs - batch.log_probs[idx]
            ratio = log_ratio.exp()
            adv = batch.advantages[idx]
            policy_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
            value_loss = 0.5 * ((agent.value(batch.obs[idx]) - batch.returns[idx]) ** 2).mean()
            loss = policy_loss - ent_coef * entropy + cfg.vf_coef * value_loss
            if batch.anchor_log_probs is not None:
                anchor = batch.anchor_log_probs[idx]
                kl_anchor = (anchor.exp() * (anchor - log_p)).sum(-1).mean()
                loss = loss + kl_coef * kl_anchor
                totals["kl_anchor"] = totals.get("kl_anchor", 0.0) + kl_anchor.item()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.actor.parameters(), cfg.max_grad_norm)
            nn.utils.clip_grad_norm_(agent.critic.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean().item()
                clipfrac = ((ratio - 1).abs() > cfg.clip_coef).float().mean().item()
            epoch_kl.append(approx_kl)
            for key, value in (
                ("policy_loss", policy_loss.item()),
                ("value_loss", value_loss.item()),
                ("entropy", entropy.item()),
                ("approx_kl", approx_kl),
                ("clipfrac", clipfrac),
            ):
                totals[key] = totals.get(key, 0.0) + value
            updates += 1
        if cfg.target_kl is not None and np.mean(epoch_kl) > cfg.target_kl:
            break
    return {**{k: v / updates for k, v in totals.items()}, "epochs": epochs}


# ---------------------------------------------------------------------- training


def train(cfg: PPOConfig, run_dir: Path, state: TrainState, collector: Collector) -> TrainState:
    """Runs iterations up to cfg.total_steps training steps or the stop criterion, updating state in place."""
    n = collector.n_instances
    if state.iteration == 0 and n > 1:
        check_instances_agree(collector, state.agent.policy_params(), eval_seed(cfg, 0, 0), state.agent.policy_norm())

    while state.train_steps < cfg.total_steps:
        t0 = time.perf_counter()
        it = state.iteration
        segments = collector.collect(
            state.agent.policy_params(), cfg.n_steps, [rollout_seed(cfg, it, k) for k in range(n)],
            norm=state.agent.policy_norm(),
        )
        batch = make_batch(state.agent, segments, cfg.gamma, cfg.gae_lambda)
        ent_coef = cfg.entropy_coef(state.train_steps)
        rng = np.random.default_rng(_seed(cfg, _SHUFFLE, it))
        stats = ppo_update(state.agent, state.optimizer, batch, cfg, ent_coef, rng)
        update_obs_norm(cfg, state.agent, batch)

        state.iteration += 1
        state.train_steps += len(batch)
        episodes = [e for s in segments for e in s.episodes]
        last = state.train_steps >= cfg.total_steps
        evals: list[EpisodeResult] = []
        if last or (cfg.eval_every > 0 and state.iteration % cfg.eval_every == 0):
            seeds = [eval_seed(cfg, state.iteration, k) for k in range(n)]
            evals = collector.evaluate(state.agent.policy_params(), seeds, norm=state.agent.policy_norm())
        elapsed = time.perf_counter() - t0

        state.env_steps += len(batch) + sum(r.steps for r in evals)
        state.episodes += len(episodes) + len(evals)
        state.wall_s += elapsed
        laps = [r.finish_time_ms for r in [*episodes, *evals] if r.finished]
        if laps and (state.best_lap_ms is None or min(laps) < state.best_lap_ms):
            state.best_lap_ms = min(laps)
        meta = {"iteration": state.iteration, "train_steps": state.train_steps, **state.policy_meta()}
        if evals:
            best = max(evals, key=lambda r: r.total_reward)
            if best.total_reward > state.best_return:
                state.best_return = best.total_reward
                _save_policy(run_dir / "best.npz", state.agent, meta, best)
            state.finish_streak = state.finish_streak + 1 if all(r.finished for r in evals) else 0
        result = evals[0] if evals else None
        _save_policy(run_dir / "policy.npz", state.agent, meta, result)
        if cfg.checkpoint_every > 0 and state.iteration % cfg.checkpoint_every == 0:
            _save_policy(run_dir / f"policy_i{state.iteration:04d}.npz", state.agent, meta, result)

        stats.update(ent_coef=ent_coef, explained_variance=batch.explained_variance)
        anomalies = sum(s.timing_anomalies for s in segments) + sum(r.timing_anomalies for r in evals)
        _append_csv(run_dir / "log.csv", _log_row(state, episodes, evals, elapsed, len(batch), anomalies, stats))
        save_state(run_dir, state)
        log.info(_progress_line(cfg, state, episodes, evals, elapsed, len(batch), stats))

        if evals and cfg.stop_after_finishes and state.finish_streak >= cfg.stop_after_finishes:
            log.info("every greedy episode finished %d evaluations in a row: stopping", state.finish_streak)
            break
    return state


def update_obs_norm(cfg: PPOConfig, agent: ActorCritic, batch: Batch) -> None:
    """Merges the batch's raw observations into the normalization statistics, after the update that used them."""
    if cfg.obs_norm and not cfg.freeze_obs_norm:
        agent.update_obs_norm(batch.obs)


def _save_policy(path: Path, agent: ActorCritic, meta: dict, result: EpisodeResult | None) -> None:
    agent.policy(
        {
            "source": "ppo",
            "algorithm": "ppo",
            **meta,
            "env_config": "env_config.yaml",
            "result": dataclasses.asdict(result) if result is not None else None,
        }
    ).save(path)


END_REASONS = ("finished", "fell", "wall", "off_track", "no_progress", "left_race", "time_limit")  # EpisodeResult.reason


def _end_counts(episodes: list[EpisodeResult]) -> dict[str, int]:
    counts = dict.fromkeys(END_REASONS, 0)
    for r in episodes:
        counts[r.reason] = counts.get(r.reason, 0) + 1
    return counts


def _zone_slips(episodes: list[EpisodeResult]) -> list[float]:
    """Mean |slip angle| in the slide zones, of the episodes that reached one."""
    return [r.zone_slip_deg for r in episodes if r.zone_slip_deg is not None]


def speedslide_ratios(episodes: list[EpisodeResult]) -> list[float]:
    """Mean |slip| / perfect speedslide angle, of the episodes where the speedslide reward applied."""
    return [r.speedslide_ratio for r in episodes if r.speedslide_ratio is not None]


def ghost_leads(episodes: list[EpisodeResult]) -> list[float]:
    """Seconds ahead of the reference ghost where each episode ended; empty without a ghost."""
    return [r.ghost_lead_s for r in episodes if r.ghost_lead_s is not None]


def final_air_seconds(episodes: list[EpisodeResult]) -> list[float]:
    """Longest final-jump flight (s) of each finished episode; empty if none flew in a final jump."""
    airs = [r.final_air_ms / 1000 for r in episodes if r.finished]
    return airs if any(airs) else []


def _log_row(
    state: TrainState,
    episodes: list[EpisodeResult],
    evals: list[EpisodeResult],
    elapsed: float,
    batch_size: int,
    anomalies: int,
    stats: dict[str, float],
) -> dict:
    returns = [r.total_reward for r in episodes]
    laps = [r.finish_time_ms for r in episodes if r.finished]
    eval_laps = [r.finish_time_ms for r in evals if r.finished]
    steps = batch_size + sum(r.steps for r in evals)
    ends = _end_counts(episodes)
    slips = _zone_slips(episodes)
    airs = final_air_seconds(episodes)
    ratios = speedslide_ratios(episodes)
    leads = ghost_leads(episodes)
    return {
        "iteration": state.iteration,
        "train_steps": state.train_steps,
        "env_steps": state.env_steps,
        "episodes": state.episodes,
        "wall_s": round(state.wall_s, 1),
        "iter_s": round(elapsed, 2),
        "steps_per_s": round(steps / elapsed, 1),
        "train_episodes": len(episodes),
        "return_mean": round(float(np.mean(returns)), 4) if returns else "",
        "return_max": round(float(np.max(returns)), 4) if returns else "",
        "finished": len(laps),
        "lap_min_ms": min(laps) if laps else "",
        # How the training episodes ended, and where (fraction of the line)
        **{f"ends_{reason}": ends[reason] for reason in END_REASONS if reason != "finished"},
        "end_progress_mean": round(float(np.mean([r.progress for r in episodes])), 4) if episodes else "",
        "landing_bonuses": sum(r.landing_bonus for r in [*episodes, *evals]),  # training and greedy
        # Finished training episodes: mean of their longest flight from the final jump on
        "final_air_s": round(float(np.mean(airs)), 3) if airs else "",
        # Slide zones (training episodes): reward earned there, and mean |slip angle| in them
        "slide_reward_mean": round(float(np.mean([r.slide_reward for r in episodes])), 4) if episodes else "",
        "zone_slip_deg": round(float(np.mean(slips)), 3) if slips else "",
        "drift_reward_mean": round(float(np.mean([r.drift_reward for r in episodes])), 4) if episodes else "",
        # Speedslide reward per training episode, and |slip| / perfect angle where it applied (1 = perfect)
        "speedslide_reward_mean": round(float(np.mean([r.speedslide_reward for r in episodes])), 4) if episodes else "",
        "speedslide_ratio": round(float(np.mean(ratios)), 3) if ratios else "",
        # Wall contacts per training episode (anywhere on the line), and the penalty paid for them in the zones
        "wall_hits_mean": round(float(np.mean([len(r.wall_hits_m) for r in episodes])), 3) if episodes else "",
        "wall_penalty_mean": round(float(np.mean([r.wall_penalty for r in episodes])), 4) if episodes else "",
        # Ghost-time shaping per training episode, and the lead over the reference ghost where they ended
        # (s; a finished lap: the ghost's lap time - this one, so negative = slower)
        "ghost_reward_mean": round(float(np.mean([r.ghost_reward for r in episodes])), 4) if episodes else "",
        "ghost_lead_s": round(float(np.mean(leads)), 3) if leads else "",
        "eval_runs": len(evals),
        "eval_return": round(float(np.mean([r.total_reward for r in evals])), 4) if evals else "",
        "eval_finished": sum(r.finished for r in evals) if evals else "",
        "eval_lap_ms": min(eval_laps) if eval_laps else "",
        "eval_progress": round(float(np.mean([r.progress for r in evals])), 4) if evals else "",
        "best_return": round(state.best_return, 4) if state.best_return > -math.inf else "",
        "best_lap_ms": state.best_lap_ms if state.best_lap_ms is not None else "",
        "timing_anomalies": anomalies,
        **{k: float(f"{v:.6g}") for k, v in stats.items()},
    }


def _progress_line(
    cfg: PPOConfig,
    state: TrainState,
    episodes: list[EpisodeResult],
    evals: list[EpisodeResult],
    elapsed: float,
    batch_size: int,
    stats: dict[str, float],
) -> str:
    parts = [f"iter {state.iteration}", f"steps {state.train_steps}/{cfg.total_steps}"]
    if episodes:
        returns = [r.total_reward for r in episodes]
        ends = _end_counts(episodes)
        others = ", ".join(f"{reason} {ends[reason]}" for reason in END_REASONS if reason != "finished" and ends[reason])
        parts.append(
            f"{len(episodes)} episodes: return mean {np.mean(returns):.2f} max {max(returns):.2f}, "
            f"finished {ends['finished']}" + (f" ({others})" if others else "")
        )
    else:
        parts.append("no episode ended")
    bonuses = sum(r.landing_bonus for r in [*episodes, *evals])
    if bonuses:
        parts.append(f"landing bonus {bonuses}")
    airs = final_air_seconds(episodes)
    if airs:
        parts.append(f"final flight {np.mean(airs):.2f} s (max {max(airs):.2f})")
    slips = _zone_slips(episodes)
    if slips:
        parts.append(f"slide {np.mean([r.slide_reward for r in episodes]):.2f} (slip {np.mean(slips):.1f} deg)")
    if any(r.drift_reward for r in episodes):
        parts.append(f"drift {np.mean([r.drift_reward for r in episodes]):.2f}")
    ratios = speedslide_ratios(episodes)
    if ratios:
        parts.append(f"speedslide {np.mean([r.speedslide_reward for r in episodes]):.2f} "
                     f"(slip/perfect {np.mean(ratios):.2f})")
    leads = ghost_leads(episodes)
    if leads:
        parts.append(f"ghost {np.mean([r.ghost_reward for r in episodes]):.2f} (lead {np.mean(leads):+.2f} s)")
    if any(r.wall_hits_m for r in episodes):
        hits = np.mean([len(r.wall_hits_m) for r in episodes])
        penalty = np.mean([r.wall_penalty for r in episodes])
        parts.append(f"walls {hits:.2f} hits" + (f" (penalty {penalty:.2f})" if penalty else ""))
    if evals:
        laps = [r.finish_time_ms for r in evals if r.finished]
        lap = f", {min(laps) / 1000:.2f} s" if laps else f", {evals[0].summary()}"
        parts.append(
            f"greedy {np.mean([r.total_reward for r in evals]):.2f} "
            f"({sum(r.finished for r in evals)}/{len(evals)} finished{lap})"
        )
    parts.append(f"entropy {stats['entropy']:.2f} (coef {stats['ent_coef']:.3g})")
    parts.append(f"kl {stats['approx_kl']:.4f} clip {stats['clipfrac']:.2f} ev {stats['explained_variance']:.2f}")
    if state.best_lap_ms is not None:
        parts.append(f"best lap {state.best_lap_ms / 1000:.2f} s")
    steps = batch_size + sum(r.steps for r in evals)
    remaining = max(0, cfg.total_steps - state.train_steps)
    eta = _duration(state.wall_s / state.train_steps * remaining) if state.train_steps else "?"
    parts.append(f"{elapsed:.1f} s, {steps / elapsed:.0f} steps/s, eta {eta}")
    return " | ".join(parts)
