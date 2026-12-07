"""Phase 4 training loop: PPO seeded with an ES policy by distillation (plan Option B), or from scratch.

A seeded run (Phase4Config.seed_checkpoint) goes through five steps:

1. Distillation data: the ES policy (tmnf_rl.ppo.seed first checks that it
   acts in this env's observation and action space) plays its argmax action,
   or with probability distill_epsilon a random one, for distill_steps
   steps. Every state it visits is labelled with its argmax action, the
   random steps' included (log rows with phase "distill"). These steps count
   in total_steps.
2. Distillation: a new actor (cfg.hidden, independent of the seed's network)
   learns the labels by cross-entropy, with label smoothing chosen so that
   the target distribution has distill_target_entropy times the maximum
   entropy, on all but distill_val_fraction of the states. Its agreement with
   the seed's argmax on the held-out states is the distillation accuracy. The
   actor then runs at temperature 1 like any PPO actor; distilled.npz keeps it.
3. Baseline: baseline_episodes greedy episodes of the seed and of the
   distilled actor, with the same env seeds: their completion rates and lap
   times, reported before PPO starts (metadata.json; the distilled actor's
   also as a "baseline" row in log.csv, with the distillation accuracy).
4. Critic warm-up: the actor is frozen (no gradients, and the optimizer
   holds only the critic) while the distilled policy collects rollouts and
   the critic alone learns their returns, until critic_warmup_steps, or
   earlier once the explained variance of a fresh batch reaches
   critic_warmup_ev.
5. PPO, as in tmnf_rl.ppo.trainer, with a new optimizer over both networks
   and optionally the KL anchor toward the frozen distilled actor (the KL is
   logged every iteration either way). For the first
   collapse_check_iterations PPO iterations, the collapse guard watches the
   completion rate of the training episodes; each rollback multiplies the
   learning rate and the clip range by rollback_factor.

Without a seed the run is PPO from the usual initial weights, with no
distillation, baseline, warm-up, anchor or guard: a control. total_steps
counts the distillation, warm-up and PPO steps together; greedy episodes
(the baselines and the evaluations) come on top, as in Phase 2. The seeded
run records the ES run's environment steps in runs/<group>/group.json, and
a control with match_total_budget takes its budget from there: the seeded
run's total_steps plus the ES run's steps.

Run directory (runs/<group>/<config name>-<date>-<time>):
    phase4_config.yaml, env_config.yaml   the configs as used (total_steps as resolved)
    metadata.json                        run kind, budget, the seed (path, sha256, ES run's steps, meta),
                                         the distillation report, the baselines, the config
    seed.npz                             a copy of the seed checkpoint (seeded runs)
    distill_data.npz                     the labelled states (obs, labels)
    distilled.npz                        the actor right after distillation: the KL anchor
    env_<label>.yaml                     every map's env config (several maps; env_config.yaml is the first's)
    log.csv                              one row per iteration; column phase: distill, baseline, warmup or ppo
    map_log.csv                          one row per map per iteration (Phase 5)
    policy.npz, policy_iNNNN.npz         the actor after the latest / every checkpoint_every-th PPO iteration
    best.npz                             the best greedy episode so far, the distilled baseline included
    best_<label>.npz                     the same per map (several maps)
    last_good.pt                         the networks the collapse guard last accepted (seeded runs)
    state.pt                             networks, optimizer, counters and phase, for resuming

Resuming continues where the run stopped, in any phase; as in Phase 2, the
episodes in progress start over.

Phase 5, Stage 3 (any run without a seed):

- Several maps (`maps`, tmnf_rl.ppo.maps): every instance plays its map,
  one learner trains on the mixed batch, and every instance refuses to run
  on another map. map_log.csv gets one row per map per iteration
  (completion, laps, section times, slide metrics, greedy episodes, reward
  scale), and every map its best_<label>.npz; log.csv's laps and best.npz
  are the primary (first) map's. Laps only count from the race start.
- Reward scaling (`reward_scaling`): each map's rewards are divided by a
  running std of its discounted returns before GAE.
- Transfer (`init_from`): a new run starts from another run's weights,
  normalization, reward scales, map slots and optimizer, optionally with a
  fresh optimizer or fresh normalization, a critic warm-up on the new maps
  (critic_warmup_steps, the warm-up of step 4) and frozen encoders for the
  first freeze_encoders_steps PPO steps.
- A critic warm-up can also be added when resuming (start_warmup).

Observation normalization (obs_norm), as in tmnf_rl.ppo.trainer: the
statistics are merged from every PPO batch after its update, and from the
distillation data before distillation; they stay fixed during the critic
warm-up, whose actor is frozen.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import logging
import math
import os
import shutil
import time
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.es.policy import MLPPolicy
from tmnf_rl.nets.policies import describe_spec, load_policy, spec_to_dict
from tmnf_rl.es.trainer import _append_csv, _duration, _plain, check_instances_agree
from tmnf_rl.eval.compare import summarize
from tmnf_rl.eval.rollout import EpisodeResult

from .agent import ActorCritic, frozen_policy
from .collector import Collector, Segment
from .config import Phase4Config
from .maps import MapPlan, RewardScaler, build_plan
from .seed import Seed, describe, es_run_budget, label_smoothing_for_entropy, load_seed
from .trainer import (
    _SHUFFLE,
    TrainState,
    _log_row,
    _progress_line,
    _seed,
    eval_seed,
    final_air_seconds,
    ghost_leads,
    initial_agent,
    load_agent,
    load_state_file,
    make_batch,
    make_optimizer,
    policy_spec,
    ppo_update,
    rollout_seed,
    speedslide_ratios,
    update_obs_norm,
)

log = logging.getLogger(__name__)

CONFIG_FILE = "phase4_config.yaml"
SEED_FILE = "seed.npz"
DISTILL_DATA_FILE = "distill_data.npz"
DISTILLED_FILE = "distilled.npz"
LAST_GOOD_FILE = "last_good.pt"
GROUP_FILE = "group.json"
MAP_LOG_FILE = "map_log.csv"

# Seed keys after tmnf_rl.ppo.trainer's (rollouts 1, greedy episodes 2, shuffles 3).
_WARMUP, _BASELINE, _DISTILL, _DISTILL_SPLIT = 4, 5, 6, 7


@dataclass
class SeededState(TrainState):
    phase: str = "ppo"  # "distill", "warmup" (critic only) or "ppo"
    ppo_iteration: int = 0
    ppo_steps: int = 0
    distill_steps: int = 0  # labelled states collected
    distill_episodes: int = 0
    distill_finished: int = 0
    distillation: dict | None = None  # the distillation report, once trained
    warmup_steps: int = 0
    warmup_episodes: int = 0  # warm-up training episodes that ended,
    warmup_finished: int = 0  # and those that finished: the distilled policy's completion rate as sampled
    seed_baseline: dict | None = None  # EvalSummary.as_dict() of the seed's greedy episodes
    baseline: dict | None = None  # the same for the distilled actor
    guard_baseline: float | None = None  # the completion rate the collapse guard holds the run to
    window: list = field(default_factory=list)  # [finished, ended] of the latest PPO iterations
    rollbacks: int = 0
    warmup_until: int = 0  # warmup_steps at which the critic warm-up ends (0: cfg.critic_warmup_steps)
    reward_stats: dict = field(default_factory=dict)  # map key -> [count, mean, var] of discounted returns
    map_best_lap_ms: dict = field(default_factory=dict)  # map label -> fastest lap from the race start
    map_best_return: dict = field(default_factory=dict)  # map label -> best greedy return (best_<label>.npz)
    transferred_from: str | None = None  # the state.pt this run started from (init_from)
    ppo_optimizer_state: dict | None = None  # PPO's optimizer, kept aside during a warm-up (saved separately)


_STATE_FIELDS = tuple(
    f.name for f in fields(SeededState) if f.name not in ("agent", "optimizer", "ppo_optimizer_state")
)


@dataclass
class CompletionGuard:
    """Completion rate of the training episodes over the last `window` iterations, against a limit.

    `history` is the state's own list, so the state saves what the guard has seen. Without a
    baseline (a run from scratch) it only measures the rate.
    """

    baseline: float | None  # the distilled policy's completion rate
    threshold: float
    window: int
    history: list

    @property
    def limit(self) -> float | None:
        return None if self.baseline is None else self.threshold * self.baseline

    def add(self, finished: int, ended: int) -> None:
        self.history.append([finished, ended])
        del self.history[: -self.window]

    @property
    def rate(self) -> float | None:
        """None until the window is full, or while no episode in it ended."""
        if len(self.history) < self.window:
            return None
        ended = sum(e for _, e in self.history)
        return sum(f for f, _ in self.history) / ended if ended else None

    def collapsed(self) -> bool | None:
        rate, limit = self.rate, self.limit
        return None if rate is None or limit is None else rate < limit

    def reset(self) -> None:
        self.history.clear()


def make_warmup_optimizer(cfg: Phase4Config, agent: ActorCritic) -> torch.optim.Optimizer:
    """Freezes the actor and returns an optimizer over the critic alone."""
    agent.actor.requires_grad_(False)
    return torch.optim.Adam(agent.critic.parameters(), lr=cfg.critic_warmup_lr, eps=1e-5)


def make_ppo_optimizer(cfg: Phase4Config, agent: ActorCritic) -> torch.optim.Optimizer:
    """Unfreezes the actor and returns PPO's optimizer over both networks."""
    agent.actor.requires_grad_(True)
    return make_optimizer(cfg, agent)


# ---------------------------------------------------------------------- run directory


def start_run(cfg: Phase4Config, env_cfg: EnvConfig, run_dir: Path) -> tuple[Phase4Config, SeededState]:
    """Creates the run directory and the initial networks; returns the config with its budget resolved.

    Raises SeedMismatchError if the seed does not fit, ValueError if match_total_budget finds no
    budget in the group's group.json.
    """
    group_dir = run_dir.parent
    budget = {"total_steps": cfg.total_steps, "matched_from": None}
    if cfg.match_total_budget:
        group = _read_group(group_dir)
        if not group.get("total_budget"):
            raise ValueError(
                f"match_total_budget: {group_dir / GROUP_FILE} has no total budget; start the seeded run first "
                "(it records the ES run's steps there)"
            )
        cfg = cfg.replace(total_steps=int(group["total_budget"]))
        budget = {"total_steps": cfg.total_steps, "matched_from": str(group_dir / GROUP_FILE),
                  "es_steps": group["es"]["env_steps"], "seeded_total_steps": group["seeded_total_steps"]}

    seed: Seed | None = None
    if cfg.seeded:
        seed = load_seed(cfg.seed_checkpoint, env_cfg, cfg.seed_env_config)
    map_configs = cfg.map_configs() if cfg.maps else {Path(cfg.env).stem: env_cfg}
    env = TMNFEnv(next(iter(map_configs.values())))  # loads the center line, does not connect
    source = load_transfer(cfg, env) if cfg.init_from else None
    agent = source["agent"] if source else initial_agent(cfg, env)
    if cfg.freeze_encoders_steps:
        agent.encoder_parameters()  # raises for the MLP, which has no encoders
    plan, slots = build_plan(map_configs, cfg.map_weights, len(map_configs), source["map_slots"] if source else {})

    run_dir.mkdir(parents=True, exist_ok=False)
    save_configs(run_dir, cfg, plan.primary.config)
    if cfg.maps:
        for m in plan.maps:
            _write_config(run_dir / f"env_{m.label}.yaml", m.config)
    es_run = None
    if seed is not None:
        shutil.copyfile(seed.path, run_dir / SEED_FILE)
        es_run = es_run_budget(seed)
        _write_group(group_dir, run_dir, cfg, es_run)
    write_metadata(run_dir, cfg, plan.primary.config, seed, es_run, budget)
    _update_metadata(
        run_dir, observation=env.schema.as_list(),
        maps={m.label: {"key": m.key, "slot": slots[m.key], "weight": cfg.map_weights.get(m.label, 1.0),
                        "env_config": f"env_{m.label}.yaml" if cfg.maps else "env_config.yaml"} for m in plan.maps},
        transfer=None if source is None else {
            "from": source["path"], "map_slots": source["map_slots"], "reset_optimizer": cfg.reset_optimizer,
            "reset_obs_norm": cfg.reset_obs_norm, "optimizer_loaded": source["optimizer"] is not None,
            "critic_warmup_steps": cfg.critic_warmup_steps, "freeze_encoders_steps": cfg.freeze_encoders_steps,
        },
    )
    phase = "distill" if seed is not None else "ppo"
    state = SeededState(agent, make_ppo_optimizer(cfg, agent), phase=phase, map_slots=slots,
                        obs_schema=env.schema.as_list())
    if source is not None:
        state.transferred_from = source["path"]
        state.reward_stats = {k: v for k, v in source["reward_stats"].items() if k in slots}
        if source["optimizer"] is not None:
            state.optimizer.load_state_dict(source["optimizer"])
        if cfg.critic_warmup_steps:
            start_warmup(cfg, state, cfg.critic_warmup_steps)
    save_state(run_dir, state)
    return cfg, state


def load_transfer(cfg: Phase4Config, env: TMNFEnv) -> dict:
    """The bundle a transfer starts from (cfg.init_from: a run directory or its state.pt), checked to fit.

    Returns the agent (normalization reset with reset_obs_norm), the source's map slots and reward scales,
    and its PPO optimizer state (None with reset_optimizer, or if the source never reached PPO).
    """
    path = Path(cfg.init_from)
    path = path / "state.pt" if path.is_dir() else path
    if not path.exists():
        raise ValueError(f"init_from: {path} does not exist")
    data = load_state_file(path)
    agent = load_agent(data, cfg.device)
    expected = policy_spec(cfg, env)
    if spec_to_dict(agent.spec) != spec_to_dict(expected):
        raise ValueError(f"init_from: {path} holds the network {describe_spec(agent.spec)}, but this config and env "
                         f"build {describe_spec(expected)}: use the same network settings and observation")
    counters = data["counters"]
    schema = counters.get("obs_schema")
    if agent.critic_obs_size != env.observation_space.shape[0] or (schema is not None and schema != env.schema.as_list()):
        raise ValueError(f"init_from: {path} was trained on another observation schema than this run's maps give")
    if agent.normalized != cfg.obs_norm:
        raise ValueError(f"init_from: {path} {'has' if agent.normalized else 'has no'} observation normalization; "
                         f"set obs_norm: {str(agent.normalized).lower()}")
    if cfg.reset_obs_norm:
        agent.reset_obs_norm()
    optimizer = None
    if not cfg.reset_optimizer:
        optimizer = data["optimizer"] if counters.get("phase", "ppo") == "ppo" else data.get("ppo_optimizer")
        if optimizer is None:
            log.warning("init_from: %s stopped before PPO; the optimizer starts afresh", path)
    log.info("transfer from %s: %s, maps %s%s%s", path, describe_spec(agent.spec), counters.get("map_slots", {}),
             ", fresh optimizer" if optimizer is None else "", ", fresh normalization" if cfg.reset_obs_norm else "")
    return {"agent": agent, "map_slots": dict(counters.get("map_slots", {})),
            "reward_stats": dict(counters.get("reward_stats", {})), "optimizer": optimizer, "path": str(path)}


def start_warmup(cfg: Phase4Config, state: SeededState, steps: int) -> None:
    """Switches to a critic warm-up of `steps` steps (actor frozen); PPO's optimizer state is kept for after it."""
    if state.phase == "ppo":
        state.ppo_optimizer_state = copy.deepcopy(state.optimizer.state_dict())
    state.phase = "warmup"
    state.warmup_until = state.warmup_steps + steps
    state.optimizer = make_warmup_optimizer(cfg, state.agent)


def run_map_configs(run_dir: Path, cfg: Phase4Config) -> dict[str, EnvConfig]:
    """label -> env config as saved in the run directory (map slots resolved)."""
    if cfg.maps:
        return {label: EnvConfig.from_yaml(run_dir / f"env_{label}.yaml") for label in cfg.maps}
    return {Path(cfg.env).stem: EnvConfig.from_yaml(run_dir / "env_config.yaml")}


def make_plan(cfg: Phase4Config, run_dir: Path, state: SeededState, n_instances: int) -> MapPlan:
    """The run's maps and which instance plays which (cfg.map_weights over n_instances)."""
    plan, slots = build_plan(run_map_configs(run_dir, cfg), cfg.map_weights, n_instances, state.map_slots)
    state.map_slots = slots
    return plan


def load_run(run_dir: Path) -> tuple[Phase4Config, EnvConfig, SeededState]:
    cfg = Phase4Config.from_yaml(run_dir / CONFIG_FILE)
    env_cfg = EnvConfig.from_yaml(run_dir / "env_config.yaml")
    data = load_state_file(run_dir / "state.pt")
    agent = load_agent(data, cfg.device)
    counters = data["counters"]
    warmup = counters["phase"] == "warmup"
    optimizer = make_warmup_optimizer(cfg, agent) if warmup else make_ppo_optimizer(cfg, agent)
    optimizer.load_state_dict(data["optimizer"])
    state = SeededState(agent, optimizer, **counters)
    state.ppo_optimizer_state = data.get("ppo_optimizer")
    return cfg, env_cfg, state


def save_configs(run_dir: Path, cfg: Phase4Config, env_cfg: EnvConfig) -> None:
    for name, config in ((CONFIG_FILE, cfg), ("env_config.yaml", env_cfg)):
        _write_config(run_dir / name, config)


def _write_config(path: Path, config) -> None:
    path.write_text(yaml.safe_dump(_plain_config(config), sort_keys=False))


def save_state(run_dir: Path, state: SeededState) -> None:
    data = {
        "spec": spec_to_dict(state.spec),
        "agent_config": state.agent.saved_config(),
        "agent": state.agent.state_dict(),
        "optimizer": state.optimizer.state_dict(),
        "counters": {name: getattr(state, name) for name in _STATE_FIELDS},
    }
    if state.ppo_optimizer_state is not None:
        data["ppo_optimizer"] = state.ppo_optimizer_state
    tmp = run_dir / "state.pt.tmp"
    torch.save(data, tmp)
    os.replace(tmp, run_dir / "state.pt")


def _plain_config(config) -> dict:
    return {f.name: _plain(getattr(config, f.name)) for f in fields(config)}


def _read_group(group_dir: Path) -> dict:
    path = group_dir / GROUP_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def _write_group(group_dir: Path, run_dir: Path, cfg: Phase4Config, es_run: dict | None) -> None:
    """group.json, the experiment group's shared record of the budget: the ES run's steps and the seeded run's."""
    group = _read_group(group_dir)
    if group.get("seeded_run") and group["seeded_run"] != run_dir.name:
        log.warning("%s named seeded run %s; %s replaces it", group_dir / GROUP_FILE, group["seeded_run"], run_dir.name)
    group.update(
        es=es_run,
        seeded_run=run_dir.name,
        seeded_total_steps=cfg.total_steps,
        # budget (b): the ES run plus everything the seeded run trains on (distillation, warm-up, PPO)
        total_budget=es_run["env_steps"] + cfg.total_steps if es_run else None,
    )
    (group_dir / GROUP_FILE).write_text(json.dumps(group, indent=2))


def write_metadata(
    run_dir: Path, cfg: Phase4Config, env_cfg: EnvConfig, seed: Seed | None, es_run: dict | None, budget: dict
) -> None:
    """metadata.json: what the run is, its budget, and where its seed came from (path, sha256, ES run, meta)."""
    seed_info = None
    if seed is not None:
        meta = seed.policy.meta
        seed_info = {
            "checkpoint": cfg.seed_checkpoint,
            "resolved": str(seed.path.resolve()),
            "sha256": hashlib.sha256(seed.path.read_bytes()).hexdigest(),
            "env_config": str(seed.env_config_path),
            "network": describe(seed.spec),
            "es_run": es_run,
            "meta": {k: v for k, v in meta.items() if k != "result"},
            "recorded_result": _result_summary(meta.get("result")),
        }
    metadata = {
        "run": "seeded" if cfg.seeded else "scratch",
        "group": cfg.group,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "budget": budget,
        "seed": seed_info,
        "distillation": None,  # filled in as they happen
        "seed_baseline": None,
        "baseline": None,
        "config": _plain_config(cfg),
        "env_config": _plain_config(env_cfg),
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))


def _update_metadata(run_dir: Path, **changes) -> None:
    path = run_dir / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata.update(changes)
    path.write_text(json.dumps(metadata, indent=2))


def _result_summary(result: dict | None) -> dict | None:
    if result is None:
        return None
    return {k: result.get(k) for k in ("total_reward", "steps", "finished", "finish_time_ms", "progress", "reason", "seed")}


def load_anchor(run_dir: Path) -> nn.Sequential | None:
    """The frozen distilled actor, the KL anchor's reference (None before distillation or without a seed)."""
    path = run_dir / DISTILLED_FILE
    return frozen_policy(load_policy(path)) if path.exists() else None


# ---------------------------------------------------------------------- distillation and critic warm-up


def distill_actor(
    agent: ActorCritic, obs: np.ndarray, labels: np.ndarray, cfg: Phase4Config, rng: np.random.Generator
) -> dict:
    """Trains the actor on (state, seed action) pairs by label-smoothed cross-entropy; returns the report.

    The smoothing makes the target distribution's entropy cfg.distill_target_entropy times the
    maximum. Accuracy = agreement of the actor's argmax with the seed's, on the held-out states.
    """
    n_actions = agent.spec.n_actions
    target = cfg.distill_target_entropy * math.log(n_actions)
    smoothing = label_smoothing_for_entropy(n_actions, target)
    perm = rng.permutation(len(labels))
    n_val = max(1, round(len(labels) * cfg.distill_val_fraction))
    val, train = perm[:n_val], perm[n_val:]
    device = agent.device
    x = torch.as_tensor(obs, dtype=torch.float32, device=device)
    y = torch.as_tensor(labels, dtype=torch.int64, device=device)
    optimizer = torch.optim.Adam(agent.actor.parameters(), lr=cfg.distill_lr)
    losses = []
    for _ in range(cfg.distill_epochs):
        order = rng.permutation(train)
        total = 0.0
        for start in range(0, len(order), cfg.distill_batch_size):
            idx = torch.as_tensor(order[start : start + cfg.distill_batch_size], device=device)
            loss = F.cross_entropy(agent.logits(x[idx]), y[idx], label_smoothing=smoothing)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        losses.append(total / len(train))
    optimizer.zero_grad()  # leaves no gradients behind on the actor

    def measure(idx: np.ndarray) -> tuple[float, float, float]:
        idx = torch.as_tensor(idx, device=device)
        with torch.no_grad():
            logits = agent.logits(x[idx])
            log_p = torch.log_softmax(logits, -1)
            accuracy = (logits.argmax(-1) == y[idx]).float().mean().item()
            entropy = -(log_p.exp() * log_p).sum(-1).mean().item()
            loss = F.cross_entropy(logits, y[idx], label_smoothing=smoothing).item()
        return accuracy, entropy, loss

    val_accuracy, val_entropy, val_loss = measure(val)
    train_accuracy, _, _ = measure(train)
    return {
        "samples": len(labels),
        "val_samples": len(val),
        "label_smoothing": round(smoothing, 6),
        "target_entropy": round(target, 4),
        "max_entropy": round(math.log(n_actions), 4),
        "epochs": cfg.distill_epochs,
        "train_loss": round(losses[-1], 5),
        "val_loss": round(val_loss, 5),
        "train_accuracy": round(train_accuracy, 4),
        "val_accuracy": round(val_accuracy, 4),
        "val_entropy": round(val_entropy, 4),
        "loss_by_epoch": [round(v, 5) for v in losses],
        "label_share": [round(float(v), 4) for v in np.bincount(labels, minlength=n_actions) / len(labels)],
    }


def critic_update(
    agent: ActorCritic, optimizer: torch.optim.Optimizer, batch, cfg: Phase4Config, rng: np.random.Generator
) -> dict[str, float]:
    """Value-loss epochs over shuffled minibatches, for the critic alone; returns the mean value loss."""
    n = len(batch)
    size = math.ceil(n / cfg.minibatches)
    total, updates = 0.0, 0
    for _ in range(cfg.epochs):
        perm = rng.permutation(n)
        for start in range(0, n, size):
            idx = torch.as_tensor(perm[start : start + size], device=batch.obs.device)
            value_loss = 0.5 * ((agent.value(batch.obs[idx]) - batch.returns[idx]) ** 2).mean()
            optimizer.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(agent.critic.parameters(), cfg.max_grad_norm)
            optimizer.step()
            total += value_loss.item()
            updates += 1
    with torch.no_grad():  # the distilled policy's entropy on these states (it does not change in the warm-up)
        log_p = torch.log_softmax(agent.logits(batch.obs), -1)
        entropy = -(log_p.exp() * log_p).sum(-1).mean().item()
    return {"value_loss": total / updates, "entropy": entropy, "epochs": cfg.epochs}


# ---------------------------------------------------------------------- training


def train(
    cfg: Phase4Config, run_dir: Path, state: SeededState, collector: Collector, plan: MapPlan | None = None
) -> SeededState:
    """Runs the remaining steps (distillation, baselines, warm-up, PPO) up to cfg.total_steps, updating state.

    plan: which map every instance plays (make_plan); default: from the run directory, over the collector's
    instances. The collector's instances must be on those maps, in that order (plan.configs(ports)).
    """
    n = collector.n_instances
    plan = plan or make_plan(cfg, run_dir, state, n)
    if len(plan.instances) != n:
        raise ValueError(f"the map plan has {len(plan.instances)} instances, the collector {n}")
    if state.env_steps == 0 and n > 1:
        _check_instances(cfg, state, collector, plan)
    scaler = RewardScaler(cfg.gamma, state.reward_stats) if cfg.reward_scaling else None
    seed = MLPPolicy.load(run_dir / SEED_FILE) if cfg.seeded else None
    if state.phase == "distill":
        _distill(cfg, run_dir, state, collector, seed)
    if seed is not None and state.baseline is None:
        _measure_baselines(cfg, run_dir, state, collector, seed)
    while state.phase == "warmup":
        _warmup_iteration(cfg, run_dir, state, collector, plan, scaler)

    if cfg.seeded and state.ppo_iteration == 0:
        _arm_guard(cfg, run_dir, state)
    # Measures the rolling completion rate in every run; holds a seeded one to the distilled policy's.
    guard = CompletionGuard(state.guard_baseline, cfg.collapse_threshold, cfg.collapse_window, state.window)
    anchor = load_anchor(run_dir)
    if anchor is not None:
        anchor = anchor.to(state.agent.device)
    while state.train_steps < cfg.total_steps:
        if _ppo_iteration(cfg, run_dir, state, collector, anchor, guard, plan, scaler):
            break
    return state


def _check_instances(cfg: Phase4Config, state: SeededState, collector: Collector, plan: MapPlan) -> None:
    """Every instance plays the same greedy episode; the instances of each map must agree (and be on it)."""
    params, norm = state.agent.policy_params(), state.agent.policy_norm()
    if not plan.multi:
        check_instances_agree(collector, params, eval_seed(cfg, 0, 0), norm)
        return
    results = collector.evaluate_on_all(params, eval_seed(cfg, 0, 0), norm)
    for m in plan.maps:
        group = [results[k] for k in plan.instances_of(m.label)]
        if all(r == group[0] for r in group[1:]):
            log.info("map %s: its %d instance(s) agree on the initial policy (%s)", m.label, len(group),
                     group[0].summary())
        else:
            log.error("map %s: its instances disagree on the same policy (%s): check that they run the same map "
                      "with the same settings", m.label, "; ".join(r.summary() for r in group))


def _scaled_batch(cfg: Phase4Config, state: SeededState, segments: list[Segment], plan: MapPlan,
                  scaler: RewardScaler | None):
    """The PPO batch, every map's rewards divided by its reward scale with reward_scaling; and the scales."""
    if scaler is None:
        return make_batch(state.agent, segments, cfg.gamma, cfg.gae_lambda), {}
    keys = [plan.by_label(label).key for label in plan.instances]
    scaled, scales = scaler.scale(segments, keys)
    return make_batch(state.agent, scaled, cfg.gamma, cfg.gae_lambda), scales


def _set_encoders_frozen(cfg: Phase4Config, state: SeededState) -> bool:
    """Freezes the encoders for the first freeze_encoders_steps PPO steps; returns whether they are frozen."""
    if not cfg.freeze_encoders_steps:
        return False
    frozen = state.ppo_steps < cfg.freeze_encoders_steps
    for p in state.agent.encoder_parameters():
        p.requires_grad_(not frozen)
    return frozen


def _distill(cfg: Phase4Config, run_dir: Path, state: SeededState, collector: Collector, seed: MLPPolicy) -> None:
    """Collects the labelled states (resuming a partial collection), then trains the actor on them."""
    obs, labels = np.zeros((0, seed.spec.obs_size), dtype=np.float32), np.zeros(0, dtype=np.int64)
    path = run_dir / DISTILL_DATA_FILE
    if path.exists():
        with np.load(path) as data:  # rows beyond distill_steps were collected but not counted: dropped
            obs, labels = data["obs"][: state.distill_steps], data["labels"][: state.distill_steps]
    n = collector.n_instances
    while state.distill_steps < cfg.distill_steps:
        t0 = time.perf_counter()
        r = state.iteration
        segments = collector.collect(seed.params, cfg.n_steps, [_seed(cfg, _DISTILL, r, k) for k in range(n)],
                                     spec=seed.spec, epsilon=cfg.distill_epsilon, norm=seed.norm)
        new_obs = np.concatenate([s.obs for s in segments])
        obs = np.concatenate([obs, new_obs])
        labels = np.concatenate([labels, seed.logits(new_obs).argmax(axis=1).astype(np.int64)])
        elapsed = time.perf_counter() - t0
        np.savez(path, obs=obs, labels=labels)

        episodes = [e for s in segments for e in s.episodes]
        state.iteration += 1
        state.train_steps += len(new_obs)
        state.distill_steps += len(new_obs)
        state.distill_episodes += len(episodes)
        state.distill_finished += sum(r.finished for r in episodes)
        state.env_steps += len(new_obs)
        state.episodes += len(episodes)
        state.wall_s += elapsed
        anomalies = sum(s.timing_anomalies for s in segments)
        _append_csv(run_dir / "log.csv", _row("distill", state, episodes, [], elapsed, len(new_obs), anomalies, {}))
        save_state(run_dir, state)
        log.info(
            "distillation data: %d/%d states | %d episodes of the seed with epsilon %g, finished %d | %.1f s",
            state.distill_steps, cfg.distill_steps, len(episodes), cfg.distill_epsilon,
            sum(r.finished for r in episodes), elapsed,
        )

    t0 = time.perf_counter()
    if cfg.obs_norm and not cfg.freeze_obs_norm:  # the actor learns on normalized inputs from the start
        state.agent.update_obs_norm(torch.as_tensor(obs))
    report = distill_actor(state.agent, obs, labels, cfg, np.random.default_rng(_seed(cfg, _DISTILL_SPLIT)))
    state.wall_s += time.perf_counter() - t0
    report["seed_episodes"], report["seed_finished"] = state.distill_episodes, state.distill_finished
    state.distillation = report
    state.agent.policy({"source": "distilled", "seed_checkpoint": cfg.seed_checkpoint,
                        "env_config": "env_config.yaml"}).save(run_dir / DISTILLED_FILE)
    _update_metadata(run_dir, distillation=report)
    log.info(
        "distilled %d states into %s: held-out agreement with the seed %.1f%% (train %.1f%%), entropy %.3f nats "
        "(target %.3f, label smoothing %.4f), loss %.4f", report["samples"], describe_spec(state.spec),
        100 * report["val_accuracy"], 100 * report["train_accuracy"], report["val_entropy"],
        report["target_entropy"], report["label_smoothing"], report["val_loss"],
    )
    if cfg.critic_warmup_steps > 0:
        state.phase, state.optimizer = "warmup", make_warmup_optimizer(cfg, state.agent)
        state.warmup_until = state.warmup_steps + cfg.critic_warmup_steps
    else:
        state.phase, state.optimizer = "ppo", make_ppo_optimizer(cfg, state.agent)
    save_state(run_dir, state)


def _measure_baselines(
    cfg: Phase4Config, run_dir: Path, state: SeededState, collector: Collector, seed: MLPPolicy
) -> None:
    """Greedy episodes of the seed and of the distilled actor, with the same env seeds, before PPO."""
    t0 = time.perf_counter()
    n = collector.n_instances
    params = state.agent.policy_params()
    seed_results: list[EpisodeResult] = []
    results: list[EpisodeResult] = []
    for r in range(math.ceil(cfg.baseline_episodes / n)):
        seeds = [_seed(cfg, _BASELINE, r, k) for k in range(n)]
        seed_results += collector.evaluate(seed.params, seeds, spec=seed.spec, norm=seed.norm)
        results += collector.evaluate(params, seeds, norm=state.agent.policy_norm())
    elapsed = time.perf_counter() - t0
    if not results:
        state.seed_baseline = state.baseline = {"episodes": 0}
        _update_metadata(run_dir, seed_baseline=state.seed_baseline, baseline=state.baseline)
        save_state(run_dir, state)
        return

    seed_summary, summary = summarize(seed_results), summarize(results)
    state.seed_baseline, state.baseline = seed_summary.as_dict(), summary.as_dict()
    state.env_steps += sum(r.steps for r in [*seed_results, *results])
    state.episodes += len(seed_results) + len(results)
    state.wall_s += elapsed
    _note_laps(state, results)
    best = max(results, key=lambda r: r.total_reward)
    state.best_return = best.total_reward
    _save_policy(run_dir / "best.npz", cfg, state, best)
    _update_metadata(run_dir, seed_baseline=state.seed_baseline, baseline=state.baseline)
    anomalies = sum(r.timing_anomalies for r in [*seed_results, *results])
    stats = {"distill_accuracy": state.distillation["val_accuracy"], "entropy": state.distillation["val_entropy"]}
    _append_csv(run_dir / "log.csv", _row("baseline", state, [], results, elapsed, 0, anomalies, stats))
    save_state(run_dir, state)
    log.info("seed, %d greedy episodes: %s", len(seed_results), seed_summary.line())
    log.info("distilled actor, the same episodes: %s", summary.line())


def _warmup_iteration(
    cfg: Phase4Config,
    run_dir: Path,
    state: SeededState,
    collector: Collector,
    plan: MapPlan,
    scaler: RewardScaler | None,
) -> None:
    t0 = time.perf_counter()
    it = state.iteration
    seeds = [_seed(cfg, _WARMUP, it, k) for k in range(collector.n_instances)]
    segments = collector.collect(state.agent.policy_params(), cfg.n_steps, seeds, norm=state.agent.policy_norm())
    batch, scales = _scaled_batch(cfg, state, segments, plan, scaler)  # explained variance before training on it
    stats = critic_update(state.agent, state.optimizer, batch, cfg, np.random.default_rng(_seed(cfg, _SHUFFLE, it)))
    stats["explained_variance"] = batch.explained_variance
    elapsed = time.perf_counter() - t0

    episodes = [e for s in segments for e in s.episodes]
    state.iteration += 1
    state.train_steps += len(batch)
    state.warmup_steps += len(batch)
    state.warmup_episodes += len(episodes)
    state.warmup_finished += sum(r.finished for r in episodes)
    state.env_steps += len(batch)
    state.episodes += len(episodes)
    state.wall_s += elapsed
    laps, _ = _lap_results(plan, segments, [])
    _note_laps(state, laps)

    ev = batch.explained_variance
    reached = cfg.critic_warmup_ev is not None and ev >= cfg.critic_warmup_ev
    done = reached or state.warmup_steps >= (state.warmup_until or cfg.critic_warmup_steps)
    anomalies = sum(s.timing_anomalies for s in segments)
    _append_csv(run_dir / "log.csv", _row("warmup", state, episodes, [], elapsed, len(batch), anomalies, stats,
                                          lap_episodes=laps))
    _log_maps(run_dir, "warmup", state, plan, segments, [], scales)
    finished = sum(r.finished for r in episodes)
    log.info(
        "warm-up %d: steps %d/%d | %d episodes, finished %d | value loss %.4g, explained variance %.3f "
        "| entropy %.2f | %.1f s, %.0f steps/s",
        it + 1, state.warmup_steps, state.warmup_until or cfg.critic_warmup_steps, len(episodes), finished,
        stats["value_loss"], ev, stats["entropy"], elapsed, len(batch) / elapsed,
    )
    if done:
        why = f"explained variance {ev:.3f} >= {cfg.critic_warmup_ev}" if reached else "step budget reached"
        log.info("critic warm-up done after %d steps (%s); PPO starts", state.warmup_steps, why)
        state.phase = "ppo"
        state.optimizer = make_ppo_optimizer(cfg, state.agent)
        if state.ppo_optimizer_state is not None:  # a transfer's or a resumed run's optimizer, kept aside
            state.optimizer.load_state_dict(state.ppo_optimizer_state)
            state.ppo_optimizer_state = None
    save_state(run_dir, state)


def _arm_guard(cfg: Phase4Config, run_dir: Path, state: SeededState) -> None:
    """Sets the collapse guard's reference and saves the starting networks as the last good ones."""
    if state.warmup_episodes:
        state.guard_baseline = state.warmup_finished / state.warmup_episodes
        source = f"{state.warmup_finished}/{state.warmup_episodes} warm-up episodes (sampled)"
    elif state.baseline and state.baseline.get("episodes"):
        state.guard_baseline = state.baseline["completion_rate"]
        source = f"{state.baseline['finished']}/{state.baseline['episodes']} greedy baseline episodes"
    else:
        state.guard_baseline, source = None, "nothing"
    torch.save(_snapshot(state), run_dir / LAST_GOOD_FILE)
    save_state(run_dir, state)

    greedy = state.baseline["completion_rate"] if state.baseline and state.baseline.get("episodes") else None
    if state.warmup_episodes and greedy and state.guard_baseline < 0.5 * greedy:
        log.warning(
            "sampled, the distilled policy finished %.0f%% of its warm-up episodes, greedy %.0f%%: its entropy is "
            "probably too high for PPO to start from it (lower distill_target_entropy)",
            100 * state.guard_baseline, 100 * greedy,
        )
    if state.guard_baseline is None or cfg.collapse_check_iterations == 0:
        log.info("collapse guard off")
    elif state.guard_baseline == 0:
        log.warning("the distilled policy finished none of %s: the collapse guard cannot fire", source)
    else:
        log.info(
            "collapse guard: the distilled policy finished %.0f%% (%s); for the first %d PPO iterations, warn%s "
            "below %.0f%% over %d iterations", 100 * state.guard_baseline, source, cfg.collapse_check_iterations,
            " and roll back" if cfg.collapse_rollback else "", 100 * cfg.collapse_threshold * state.guard_baseline,
            cfg.collapse_window,
        )


def _snapshot(state: SeededState) -> dict:
    return {
        "agent": copy.deepcopy(state.agent.state_dict()),
        "optimizer": copy.deepcopy(state.optimizer.state_dict()),
        "ppo_iteration": state.ppo_iteration,
    }


def _ppo_iteration(
    cfg: Phase4Config,
    run_dir: Path,
    state: SeededState,
    collector: Collector,
    anchor: nn.Module | None,
    guard: CompletionGuard,
    plan: MapPlan,
    scaler: RewardScaler | None,
) -> bool:
    """One PPO iteration; returns whether the stop criterion was met."""
    t0 = time.perf_counter()
    n = collector.n_instances
    it = state.iteration
    guarding = guard.limit is not None and state.ppo_iteration < cfg.collapse_check_iterations
    before = _snapshot(state) if guarding else None  # the networks that play this iteration's rollouts
    segments = collector.collect(state.agent.policy_params(), cfg.n_steps, [rollout_seed(cfg, it, k) for k in range(n)],
                                 norm=state.agent.policy_norm())
    batch, scales = _scaled_batch(cfg, state, segments, plan, scaler)
    if anchor is not None:
        with torch.no_grad():
            batch.anchor_log_probs = torch.log_softmax(anchor(batch.obs), -1)
    ent_coef = cfg.entropy_coef(state.ppo_steps)
    kl_coef = cfg.kl_anchor_coef_at(state.ppo_steps)
    scale = cfg.rollback_scale(state.rollbacks)  # 1 until a rollback
    for group in state.optimizer.param_groups:
        group["lr"] = cfg.learning_rate * scale
    step_cfg = cfg.replace(clip_coef=cfg.clip_coef * scale) if scale != 1 else cfg
    rng = np.random.default_rng(_seed(cfg, _SHUFFLE, it))
    frozen = _set_encoders_frozen(cfg, state)
    stats = ppo_update(state.agent, state.optimizer, batch, step_cfg, ent_coef, rng, kl_coef)
    update_obs_norm(cfg, state.agent, batch)

    state.iteration += 1
    state.ppo_iteration += 1
    state.train_steps += len(batch)
    state.ppo_steps += len(batch)
    episodes = [e for s in segments for e in s.episodes]
    last = state.train_steps >= cfg.total_steps
    evals: list[EpisodeResult] = []
    if last or (cfg.eval_every > 0 and state.ppo_iteration % cfg.eval_every == 0):
        evals = collector.evaluate(state.agent.policy_params(), [eval_seed(cfg, state.iteration, k) for k in range(n)],
                                   norm=state.agent.policy_norm())
    elapsed = time.perf_counter() - t0

    state.env_steps += len(batch) + sum(r.steps for r in evals)
    state.episodes += len(episodes) + len(evals)
    state.wall_s += elapsed
    lap_episodes, lap_evals = _lap_results(plan, segments, evals)
    _note_laps(state, [*lap_episodes, *lap_evals])
    if evals:
        primary = [evals[k] for k in plan.instances_of(plan.primary.label)] if plan.multi else evals
        best = max(primary, key=lambda r: r.total_reward)
        if best.total_reward > state.best_return:
            state.best_return = best.total_reward
            _save_policy(run_dir / "best.npz", cfg, state, best)
        if plan.multi:
            for m in plan.maps:
                best = max((evals[k] for k in plan.instances_of(m.label)), key=lambda r: r.total_reward)
                if best.total_reward > state.map_best_return.get(m.label, -math.inf):
                    state.map_best_return[m.label] = best.total_reward
                    _save_policy(run_dir / f"best_{m.label}.npz", cfg, state, best, f"env_{m.label}.yaml")
        state.finish_streak = state.finish_streak + 1 if all(r.finished for r in evals) else 0
    result = evals[0] if evals else None
    _save_policy(run_dir / "policy.npz", cfg, state, result)
    if cfg.checkpoint_every > 0 and state.ppo_iteration % cfg.checkpoint_every == 0:
        _save_policy(run_dir / f"policy_i{state.ppo_iteration:04d}.npz", cfg, state, result)

    guard.add(sum(r.finished for r in episodes), len(episodes))
    window_rate, collapse = guard.rate, ""
    if guarding and window_rate is not None:
        collapse = int(guard.collapsed())
        if collapse:
            _on_collapse(cfg, run_dir, state, guard, window_rate)
        else:
            torch.save(before, run_dir / LAST_GOOD_FILE)

    stats.update(ent_coef=ent_coef, explained_variance=batch.explained_variance,
                 learning_rate=cfg.learning_rate * scale, clip_coef=step_cfg.clip_coef)
    if anchor is not None:
        stats["kl_anchor_coef"] = kl_coef
    if cfg.freeze_encoders_steps:
        stats["encoders_frozen"] = float(frozen)
    anomalies = sum(s.timing_anomalies for s in segments) + sum(r.timing_anomalies for r in evals)
    _append_csv(run_dir / "log.csv",
                _row("ppo", state, episodes, evals, elapsed, len(batch), anomalies, stats, window_rate, collapse,
                     lap_episodes=lap_episodes, lap_evals=lap_evals))
    maps_line = _log_maps(run_dir, "ppo", state, plan, segments, evals, scales)
    save_state(run_dir, state)
    line = _progress_line(cfg, state, episodes, evals, elapsed, len(batch), stats)
    if plan.multi or scales:
        line += f" | {maps_line}"
    if frozen:
        line += " | encoders frozen"
    if anchor is not None:
        line += f" | kl to distilled {stats['kl_anchor']:.4f} (coef {kl_coef:.3g})"
    if window_rate is not None:
        line += f" | completion {window_rate:.0%} over {cfg.collapse_window}"
        if guarding:
            line += f" (limit {guard.limit:.0%})"
    if scale != 1:
        line += f" | lr {cfg.learning_rate * scale:.3g} clip {step_cfg.clip_coef:.3g}"
    log.info(line)

    if evals and cfg.stop_after_finishes and state.finish_streak >= cfg.stop_after_finishes:
        log.info("every greedy episode finished %d evaluations in a row: stopping", state.finish_streak)
        return True
    return False


def _on_collapse(
    cfg: Phase4Config, run_dir: Path, state: SeededState, guard: CompletionGuard, rate: float
) -> None:
    log.warning(
        "COLLAPSE: PPO iteration %d: the training episodes of the last %d iterations finished %.0f%% of the time, "
        "below %.2f x the distilled policy's %.0f%%", state.ppo_iteration, cfg.collapse_window, 100 * rate,
        cfg.collapse_threshold, 100 * guard.baseline,
    )
    if not cfg.collapse_rollback:
        return
    if state.rollbacks >= cfg.max_rollbacks:
        log.warning("not rolling back: already did %d times (max_rollbacks)", state.rollbacks)
        return
    good = torch.load(run_dir / LAST_GOOD_FILE, weights_only=True, map_location=state.agent.device)
    state.agent.load_state_dict(good["agent"])
    state.optimizer.load_state_dict(good["optimizer"])
    state.rollbacks += 1
    guard.reset()
    scale = cfg.rollback_scale(state.rollbacks)
    log.warning(
        "rolled back to the networks that played PPO iteration %d (rollback %d of at most %d); learning rate %.3g, "
        "clip range %.3g from now on", good["ppo_iteration"] + 1, state.rollbacks, cfg.max_rollbacks,
        cfg.learning_rate * scale, cfg.clip_coef * scale,
    )


def _note_laps(state: SeededState, results: list[EpisodeResult]) -> None:
    laps = [r.finish_time_ms for r in results if r.finished]
    if laps and (state.best_lap_ms is None or min(laps) < state.best_lap_ms):
        state.best_lap_ms = min(laps)


def _save_policy(
    path: Path, cfg: Phase4Config, state: SeededState, result: EpisodeResult | None, env_config: str = "env_config.yaml"
) -> None:
    state.agent.policy(
        {
            "source": "ppo",
            "algorithm": "ppo",
            "run": "seeded" if cfg.seeded else "scratch",
            "iteration": state.ppo_iteration,
            "train_steps": state.train_steps,
            "ppo_steps": state.ppo_steps,
            "seed_checkpoint": cfg.seed_checkpoint,
            "config": _plain_config(cfg),
            "env_config": env_config,
            **state.policy_meta(),
            "result": dataclasses.asdict(result) if result is not None else None,
        }
    ).save(path)


# Columns after tmnf_rl.ppo.trainer's, the same in every row so that every kind of run shares one layout.
_STAT_COLUMNS = (
    "policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac", "epochs", "ent_coef", "explained_variance",
    "kl_anchor", "kl_anchor_coef", "learning_rate", "clip_coef", "distill_accuracy", "encoders_frozen",
)


def _row(
    phase: str,
    state: SeededState,
    episodes: list[EpisodeResult],
    evals: list[EpisodeResult],
    elapsed: float,
    batch_size: int,
    anomalies: int,
    stats: dict[str, float],
    window_rate: float | None = None,
    collapse: int | str = "",
    lap_episodes: list[EpisodeResult] | None = None,
    lap_evals: list[EpisodeResult] | None = None,
) -> dict:
    """lap_episodes / lap_evals: the episodes whose finishes count as laps (the primary map's, from the race
    start); default: all of them."""
    finished = sum(r.finished for r in episodes)
    row = {
        "phase": phase,
        **_log_row(state, episodes, evals, elapsed, batch_size, anomalies, {}),
        "ppo_iteration": state.ppo_iteration,
        "ppo_steps": state.ppo_steps,
        "distill_steps": state.distill_steps,
        "warmup_steps": state.warmup_steps,
        # Training episodes that finished: this iteration's share, and over the last collapse_window iterations
        "completion_rate": round(finished / len(episodes), 4) if episodes else "",
        "completion_window": round(window_rate, 4) if window_rate is not None else "",
        "collapse": collapse,
        "rollbacks": state.rollbacks,
    }
    if lap_episodes is not None:
        laps = [r.finish_time_ms for r in lap_episodes if r.finished]
        row["lap_min_ms"] = min(laps) if laps else ""
    if lap_evals is not None:
        laps = [r.finish_time_ms for r in lap_evals if r.finished]
        row["eval_lap_ms"] = min(laps) if laps else ""
    for name in _STAT_COLUMNS:
        value = stats.get(name)
        row[name] = "" if value is None or math.isnan(value) else float(f"{value:.6g}")
    return row


# ---------------------------------------------------------------------- per-map results


def _lap_results(plan: MapPlan, segments: list[Segment], evals: list[EpisodeResult]):
    """The primary map's training episodes from the race start, and its greedy episodes: what counts as laps."""
    instances = plan.instances_of(plan.primary.label)
    episodes = [e for k in instances for e in segments[k].episodes if e.start_index is None]
    return episodes, [evals[k] for k in instances if k < len(evals)]


def _sections(results: list[EpisodeResult]) -> tuple[list[float | None], list[int | None]]:
    """Mean and best time of every section (between section marks, the last one up to the finish), over the
    race-start episodes that completed it."""
    durations: dict[int, list[int]] = {}
    for r in results:
        bounds = [0, *r.section_times_ms] + ([r.finish_time_ms] if r.finished else [])
        for k in range(len(bounds) - 1):
            if bounds[k] is not None and bounds[k + 1] is not None:
                durations.setdefault(k, []).append(bounds[k + 1] - bounds[k])
    n = max(durations) + 1 if durations else 0
    return ([float(np.mean(durations[k])) if k in durations else None for k in range(n)],
            [min(durations[k]) if k in durations else None for k in range(n)])


def _log_maps(run_dir: Path, phase: str, state: SeededState, plan: MapPlan, segments: list[Segment],
              evals: list[EpisodeResult], scales: dict) -> str:
    """One map_log.csv row per map; returns a short summary for the console."""
    parts = []
    for m in plan.maps:
        instances = plan.instances_of(m.label)
        episodes = [e for k in instances for e in segments[k].episodes]
        from_start = [e for e in episodes if e.start_index is None]
        greedy = [evals[k] for k in instances if k < len(evals)]
        laps = [r.finish_time_ms for r in [*from_start, *greedy] if r.finished]
        if laps and min(laps) < state.map_best_lap_ms.get(m.label, math.inf):
            state.map_best_lap_ms[m.label] = min(laps)
        train_laps = [r.finish_time_ms for r in from_start if r.finished]
        slips = [r.zone_slip_deg for r in episodes if r.zone_slip_deg is not None]
        ratios = speedslide_ratios(episodes)
        airs = final_air_seconds(episodes)
        sec_mean, sec_min = _sections(from_start)
        greedy_laps = [r.finish_time_ms for r in greedy if r.finished]
        best = state.map_best_lap_ms.get(m.label)
        _append_csv(run_dir / MAP_LOG_FILE, {
            "phase": phase,
            "iteration": state.iteration,
            "ppo_iteration": state.ppo_iteration,
            "train_steps": state.train_steps,
            "map": m.label,
            "key": m.key,
            "slot": m.config.map_slot,
            "instances": len(instances),
            "episodes": len(episodes),
            "finished": sum(r.finished for r in episodes),
            "completion_rate": round(sum(r.finished for r in episodes) / len(episodes), 4) if episodes else "",
            "race_start_episodes": len(from_start),
            "lap_min_ms": min(train_laps) if train_laps else "",
            "lap_mean_ms": round(float(np.mean(train_laps)), 1) if train_laps else "",
            "best_lap_ms": best if best is not None else "",
            "return_mean": round(float(np.mean([r.total_reward for r in episodes])), 4) if episodes else "",
            "progress_mean": round(float(np.mean([r.progress for r in episodes])), 4) if episodes else "",
            "slide_reward_mean": round(float(np.mean([r.slide_reward for r in episodes])), 4) if episodes else "",
            "zone_slip_deg": round(float(np.mean(slips)), 3) if slips else "",
            "drift_reward_mean": round(float(np.mean([r.drift_reward for r in episodes])), 4) if episodes else "",
            "speedslide_reward_mean": round(float(np.mean([r.speedslide_reward for r in episodes])), 4) if episodes else "",
            "speedslide_ratio": round(float(np.mean(ratios)), 3) if ratios else "",
            "wall_hits_mean": round(float(np.mean([len(r.wall_hits_m) for r in episodes])), 3) if episodes else "",
            "wall_penalty_mean": round(float(np.mean([r.wall_penalty for r in episodes])), 4) if episodes else "",
            "ghost_reward_mean": round(float(np.mean([r.ghost_reward for r in episodes])), 4) if episodes else "",
            "ghost_lead_s": round(float(np.mean(leads)), 3) if (leads := ghost_leads(episodes)) else "",
            "final_air_s": round(float(np.mean(airs)), 3) if airs else "",
            "fell": sum(r.reason == "fell" for r in episodes),
            "wall_ends": sum(r.reason == "wall" for r in episodes),
            "section_mean_ms": ";".join("" if v is None else f"{v:.0f}" for v in sec_mean),
            "section_min_ms": ";".join("" if v is None else str(v) for v in sec_min),
            "eval_runs": len(greedy),
            "eval_finished": sum(r.finished for r in greedy) if greedy else "",
            "eval_lap_ms": min(greedy_laps) if greedy_laps else "",
            "eval_return": round(float(np.mean([r.total_reward for r in greedy])), 4) if greedy else "",
            "reward_scale": round(scales[m.key], 6) if m.key in scales else "",
        })
        text = f"{m.label}: {sum(r.finished for r in episodes)}/{len(episodes)} finished"
        if best is not None:
            text += f", best {best / 1000:.2f} s"
        if m.key in scales:
            text += f", reward x{scales[m.key]:.3g}"
        parts.append(text)
    return " | ".join(parts)


def run_summary(cfg: Phase4Config, state: SeededState) -> str:
    best_lap = f"{state.best_lap_ms / 1000:.2f} s" if state.best_lap_ms is not None else "none yet"
    before = state.distill_steps + state.warmup_steps
    parts = f" ({state.distill_steps} distillation, {state.warmup_steps} critic warm-up)" if before else ""
    rollbacks = f", {state.rollbacks} rollback(s)" if state.rollbacks else ""
    return (
        f"{state.ppo_iteration} PPO iterations, {state.train_steps} training steps{parts}, {state.env_steps} with "
        f"the greedy episodes, in {_duration(state.wall_s)}; best greedy return {state.best_return:.2f}, "
        f"best lap {best_lap}{rollbacks}"
    )
