from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from tmnf_rl.env.config import EnvConfig

KL_ANCHOR_SCHEDULES = ("linear", "exponential")
NETWORKS = ("mlp", "simba")
DEVICES = ("cpu", "cuda", "auto")
_EXP_DECAY_RATE = 5.0  # of the exponential KL anchor schedule, see Phase4Config.kl_anchor_coef_at


@dataclass(frozen=True)
class PPOConfig:
    env: str | None = None  # environment config: YAML of EnvConfig fields (a Phase 4 config may give `maps` instead)
    env_overrides: dict = field(default_factory=dict)  # EnvConfig fields changed for training only
    ports: tuple[int, ...] | None = None  # one per game instance; None = the env config's port

    # Budget
    total_steps: int = 3_000_000  # training env steps, all instances together
    n_steps: int = 512  # steps per instance per iteration (512 x 50 ms = 25.6 s of race time)

    # PPO
    learning_rate: float = 3e-4  # Adam
    epochs: int = 10  # passes over each iteration's batch
    minibatches: int = 4  # per epoch
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5  # applied to the actor and the critic separately
    target_kl: float | None = None  # end an iteration's epochs early once the approximate KL exceeds this
    # Entropy bonus, annealed linearly from ent_coef to ent_coef_final over the first ent_anneal_steps
    # training steps (0 = ent_coef throughout): high early on so that the policy keeps exploring.
    ent_coef: float = 0.02
    ent_coef_final: float = 0.002
    ent_anneal_steps: int = 1_000_000
    seed: int = 0

    # Policy network: the same as ES, so that the comparison is fair. The critic has the same
    # hidden layers and its own weights.
    hidden: tuple[int, ...] = (64, 64)
    activation: str = "tanh"
    # network: "mlp" (hidden, activation above) or "simba" (Phase 5, Stage 2; needs the road observation):
    # separate actor and critic, each with a road encoder (Conv1D(8 -> road_channels, k3) -> Conv1D(k3,
    # stride 2) -> Linear width), a car encoder (MLP -> width), LayerNorm + Linear, `blocks` pre-LayerNorm
    # residual blocks (width -> expansion x width -> width, ReLU) and a final LayerNorm. 256/3/4/64: about
    # 2.0 M parameters per network (tmnf_rl.nets.simba).
    network: str = "mlp"
    width: int = 256
    blocks: int = 3
    expansion: int = 4
    road_channels: int = 64
    # Initial steering distribution of a fresh actor (None = uniform over the actions): the actor's output
    # bias is the log of a symmetric Beta(init_steer_beta, init_steer_beta) over the steering levels
    # (ActionSet.steer_prior, throttles equal), and the head's small initial weights leave that the
    # starting policy in every state. Below 1 the levels get likelier toward full lock on both sides
    # (0.5 with 21 levels: 14.0% for each full lock, 3.0% for straight); 1 is uniform. Fresh networks
    # only: a transfer (init_from) or a distilled seed brings its own actor.
    init_steer_beta: float | None = None
    # Where the learner runs: "cpu", "cuda" (falls back to the CPU with a warning when there is no GPU) or
    # "auto". The rollout workers always run the actor in numpy on the CPU.
    device: str = "cpu"
    # Learner threads (the games wait during the update). 2048 samples x 10 epochs take ~0.25 s
    # at 64x64 on any thread count; at 256x256, 0.77 s on 1 thread and 0.51 s on 4.
    torch_threads: int = 1

    # Observation normalization: running mean and std of the continuous inputs (the schema's kinds,
    # tmnf_rl.env.schema; binary and one-hot inputs pass unchanged), applied to both networks as
    # (obs - mean) / std clipped to +-obs_norm_clip. The learner merges each batch into the
    # statistics after the update, and the workers get them with the weights every iteration.
    # obs_norm_share_road: the road tensor's points share one statistic per road feature (its
    # convolution shares weights along the points); false = one per entry. freeze_obs_norm: stop
    # updating them (the saved statistics stay in use). Off = Phase 2-4 behaviour.
    obs_norm: bool = False
    obs_norm_clip: float = 5.0
    obs_norm_share_road: bool = True
    freeze_obs_norm: bool = False

    # Bookkeeping
    eval_every: int = 5  # greedy episode on every instance every N iterations (0 = only after the last)
    checkpoint_every: int = 25  # keep a copy of the policy every N iterations
    stop_after_finishes: int = 0  # stop once all greedy episodes finished this many evaluations in a row (0 = never)

    def __post_init__(self):
        if self.n_steps < 1 or self.epochs < 1 or self.minibatches < 1:
            raise ValueError("n_steps, epochs and minibatches must be at least 1")
        if self.minibatches > self.n_steps:
            raise ValueError(f"{self.minibatches} minibatches out of {self.n_steps} steps per instance")
        if not (0 < self.gamma <= 1 and 0 <= self.gae_lambda <= 1):
            raise ValueError("gamma must be in (0, 1] and gae_lambda in [0, 1]")
        if self.ent_anneal_steps < 0:
            raise ValueError("ent_anneal_steps must be 0 (no annealing) or positive")
        if self.obs_norm_clip <= 0:
            raise ValueError(f"obs_norm_clip must be positive, got {self.obs_norm_clip}")
        if self.init_steer_beta is not None and self.init_steer_beta <= 0:
            raise ValueError(f"init_steer_beta must be positive (or null for uniform), got {self.init_steer_beta}")
        if self.network not in NETWORKS:
            raise ValueError(f"network must be one of {NETWORKS}, got {self.network!r}")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {self.device!r}")
        if not self.env and not getattr(self, "maps", None):
            raise ValueError("set env, the environment config" + (" (or maps)" if hasattr(self, "maps") else ""))

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> PPOConfig:
        data = yaml.safe_load(Path(path).read_text()) or {}
        data.update(overrides)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
        for key in ("hidden", "ports"):
            if key in data and data[key] is not None:
                data[key] = tuple(data[key])
        if data.get("env_overrides") is None:
            data.pop("env_overrides", None)
        return cls(**data)

    def env_config(self) -> EnvConfig:
        return EnvConfig.from_yaml(self.env, **self.env_overrides)

    def entropy_coef(self, train_steps: int) -> float:
        """The entropy coefficient after `train_steps` training steps."""
        if self.ent_anneal_steps == 0:
            return self.ent_coef
        frac = min(1.0, train_steps / self.ent_anneal_steps)
        return self.ent_coef + frac * (self.ent_coef_final - self.ent_coef)

    def replace(self, **changes) -> PPOConfig:
        return dataclasses.replace(self, **changes)


@dataclass(frozen=True)
class Phase4Config(PPOConfig):
    """Phase 4: PPO seeded with an ES policy by distillation (plan Option B), or PPO from scratch.

    One trainer (tmnf_rl.ppo.seeded) runs both. With seed_checkpoint, the ES policy plays (with a
    little epsilon noise) to collect states labelled with its actions, a new actor learns them by
    cross-entropy, a new critic is warmed up, and PPO starts from there with the KL anchor and the
    collapse guard; without it, PPO starts from the usual initial weights: a control run.
    total_steps counts the distillation and warm-up steps too.
    """

    # Gentle defaults: the distilled actor already drives, and large early updates can wreck it
    # before the critic's advantages mean anything. The first control run uses the same settings.
    total_steps: int = 3_000_000  # training steps: distillation data, critic warm-up and PPO
    learning_rate: float = 1e-4
    clip_coef: float = 0.1
    ent_coef: float = 0.001
    ent_coef_final: float = 0.001
    ent_anneal_steps: int = 0
    # The actor and critic: independent of the seed's network, which only labels states.
    hidden: tuple[int, ...] = (256, 256)
    torch_threads: int = 4

    # Run directories go to runs/<group>/, so a seeded run and its controls sit side by side
    # (python -m tmnf_rl.tools.compare_runs --group runs/<group>). The seeded run records the ES
    # run's steps in runs/<group>/group.json.
    group: str = "phase4"
    # Control runs only: take the budget from group.json instead of total_steps, i.e. the seeded
    # run's total_steps plus the ES run's environment steps (equal total budgets, ES included).
    match_total_budget: bool = False

    # The seed: an .npz saved by an ES run (any MLPPolicy file works) that acts in this env's
    # observation and action space; the env config it was trained with (by default the
    # env_config.yaml next to it) must build the same observation. None = PPO from scratch.
    seed_checkpoint: str | None = None
    seed_env_config: str | None = None
    # Greedy episodes of the seed and of the distilled actor before PPO (rounded up to a multiple
    # of the instances): their completion rates and lap times.
    baseline_episodes: int = 16

    # Distillation. The seed plays its argmax action, or with probability distill_epsilon a random
    # one, for distill_steps steps (all instances together, counted in total_steps); every state it
    # visits is labelled with its argmax action, the random steps' included, so the actor also
    # learns how the seed recovers from slightly off states. The actor then learns the labels by
    # cross-entropy with label smoothing chosen so that the target distribution's entropy is
    # distill_target_entropy times the maximum (ln n_actions), and runs at temperature 1.
    # distill_val_fraction of the states are held out to measure the agreement with the seed.
    distill_steps: int = 50_000
    distill_epsilon: float = 0.05
    distill_target_entropy: float = 0.05
    distill_epochs: int = 20
    distill_lr: float = 1e-3
    distill_batch_size: int = 512
    distill_val_fraction: float = 0.1

    # Critic warm-up: with the actor frozen, the distilled policy collects rollouts and only the
    # critic learns, for critic_warmup_steps or until the explained variance of a fresh batch
    # (measured before training on it) reaches critic_warmup_ev (None = always the full budget).
    # On the fake track, 1e-3 got a new critic to an explained variance of ~0.8 in ~4k steps,
    # 3e-4 in ~12k.
    critic_warmup_steps: int = 75_000
    critic_warmup_lr: float = 1e-3
    critic_warmup_ev: float | None = 0.9

    # KL anchor: adds coef * KL(distilled || policy), per state over the batch, to the PPO loss,
    # toward the actor as distillation left it (frozen); the coefficient decays from
    # kl_anchor_coef to 0 over the first kl_anchor_decay_steps PPO steps, linearly or
    # exponentially. 0 = off (the KL is still logged).
    kl_anchor_coef: float = 0.0
    kl_anchor_schedule: str = "linear"
    kl_anchor_decay_steps: int = 1_000_000

    # Collapse guard, for the first collapse_check_iterations PPO iterations: once the training
    # episodes of the last collapse_window iterations finish less often than collapse_threshold
    # times the distilled policy did in the warm-up (or greedily, without a warm-up), warn, and
    # with collapse_rollback restore the last networks that were above it and multiply the
    # learning rate and the clip range by rollback_factor, at most max_rollbacks times. The rate
    # over collapse_window iterations is logged in every run (completion_window), seeded or not.
    collapse_threshold: float = 0.5
    collapse_window: int = 5
    collapse_check_iterations: int = 100
    collapse_rollback: bool = False
    max_rollbacks: int = 3
    rollback_factor: float = 0.5

    # Several maps (Phase 5, Stage 3): map label -> env config YAML, instead of `env`. Every map must give the
    # same observation schema; the first is the primary map (env_config.yaml, best.npz, the laps in log.csv).
    # map_weights: instances per map in proportion (e.g. {A01: 6, slide: 2} over 8 ports; default equal),
    # given in the order of `maps`. Each instance must be in a race on its map: the run refuses a mismatch.
    maps: dict = field(default_factory=dict)
    map_weights: dict = field(default_factory=dict)
    # Divide each map's rewards by a running std of its discounted returns, so that one map does not
    # dominate the mixed batch (the statistics are saved with the run and carried over by a transfer).
    reward_scaling: bool = False
    # Transfer: start this new run from another run's state.pt (a run directory): weights, observation
    # normalization, reward scales, map slots and optimizer state, as one bundle. The network settings must
    # match it. reset_optimizer / reset_obs_norm start those afresh instead. critic_warmup_steps (above) may
    # then warm up the critic on the new maps before PPO, with the actor frozen.
    init_from: str | None = None
    reset_optimizer: bool = False
    reset_obs_norm: bool = False
    # Freeze the road and car encoders (both networks; network: simba) for the first N PPO steps of the run,
    # e.g. after a transfer, so that the new maps first train the trunk and heads.
    freeze_encoders_steps: int = 0

    def __post_init__(self):
        super().__post_init__()
        if not self.group or Path(self.group).name != self.group:
            raise ValueError(f"group must be a plain directory name, got {self.group!r}")
        if self.kl_anchor_schedule not in KL_ANCHOR_SCHEDULES:
            raise ValueError(f"kl_anchor_schedule must be one of {KL_ANCHOR_SCHEDULES}, got {self.kl_anchor_schedule!r}")
        if self.kl_anchor_coef < 0 or (self.kl_anchor_coef and self.kl_anchor_decay_steps <= 0):
            raise ValueError("kl_anchor_coef must not be negative, and kl_anchor_decay_steps must be positive with it")
        if min(self.distill_steps, self.critic_warmup_steps, self.baseline_episodes) < 0:
            raise ValueError("distill_steps, critic_warmup_steps and baseline_episodes must not be negative")
        if self.distill_steps + self.critic_warmup_steps >= self.total_steps:
            raise ValueError(
                f"distill_steps + critic_warmup_steps ({self.distill_steps + self.critic_warmup_steps}) "
                f"leave no PPO steps of {self.total_steps}"
            )
        if not (0 <= self.distill_epsilon <= 1 and 0 <= self.distill_target_entropy < 1
                and 0 < self.distill_val_fraction < 1):
            raise ValueError("distill_epsilon must be in [0, 1], distill_target_entropy in [0, 1) "
                             "and distill_val_fraction in (0, 1)")
        if self.distill_epochs < 1 or self.distill_batch_size < 1:
            raise ValueError("distill_epochs and distill_batch_size must be at least 1")
        if self.collapse_threshold < 0 or self.collapse_window < 1 or self.max_rollbacks < 0:
            raise ValueError("collapse_threshold and max_rollbacks must not be negative, collapse_window at least 1")
        if not 0 < self.rollback_factor <= 1:
            raise ValueError(f"rollback_factor must be in (0, 1], got {self.rollback_factor}")
        if self.seed_checkpoint is None and (self.distill_steps or self.kl_anchor_coef):
            raise ValueError(
                "distill_steps and kl_anchor_coef need a seed_checkpoint; set them to 0 for PPO from scratch"
            )
        if self.critic_warmup_steps and not (self.seeded or self.init_from):
            raise ValueError(
                "critic_warmup_steps needs a seed_checkpoint or init_from (a trained actor); set it to 0 for PPO "
                "from scratch (train_seeded --resume ... --critic-warmup N warms up an existing run's critic)"
            )
        if self.env and self.maps:
            raise ValueError("set env or maps, not both")
        for label in self.map_weights:
            if label not in self.maps:
                raise ValueError(f"map_weights names {label!r}, which is not in maps ({sorted(self.maps)})")
        if self.maps and self.seeded:
            raise ValueError("a seeded run trains on one map: use env, not maps")
        if self.init_from and self.seeded:
            raise ValueError("init_from (transfer) and seed_checkpoint (distillation) exclude each other")
        if self.init_steer_beta is not None and (self.init_from or self.seeded):
            raise ValueError("init_steer_beta sets a fresh actor's starting distribution: not with init_from or "
                             "seed_checkpoint, which bring their own actor")
        if (self.reset_optimizer or self.reset_obs_norm) and not self.init_from:
            raise ValueError("reset_optimizer and reset_obs_norm only apply to a transfer (init_from)")
        if self.freeze_encoders_steps < 0:
            raise ValueError("freeze_encoders_steps must not be negative")
        if self.seed_checkpoint is not None and not self.distill_steps:
            raise ValueError("a seeded run needs distill_steps: the actor learns the seed's actions from them")
        if self.seed_checkpoint is not None and self.match_total_budget:
            raise ValueError("match_total_budget is for control runs: a seeded run's budget is total_steps")

    @property
    def seeded(self) -> bool:
        return self.seed_checkpoint is not None

    def map_configs(self) -> dict[str, EnvConfig]:
        """label -> env config (env_overrides applied): `maps`, or the single `env` (labelled by its file name)."""
        if self.maps:
            return {label: EnvConfig.from_yaml(path, **self.env_overrides) for label, path in self.maps.items()}
        return {Path(self.env).stem: EnvConfig.from_yaml(self.env, **self.env_overrides)}

    def env_config(self) -> EnvConfig:
        """The primary map's env config."""
        return next(iter(self.map_configs().values()))

    def rollback_scale(self, rollbacks: int) -> float:
        """What the learning rate and the clip range are multiplied by after `rollbacks` rollbacks."""
        return self.rollback_factor**rollbacks

    def kl_anchor_coef_at(self, ppo_steps: int) -> float:
        """The KL anchor's coefficient after `ppo_steps` PPO steps (distillation and warm-up excluded).

        linear: kl_anchor_coef * (1 - f), f = ppo_steps / kl_anchor_decay_steps, capped at 1.
        exponential: kl_anchor_coef * (e^(-5f) - e^-5) / (1 - e^-5): falls fast at first (7.6% of
        kl_anchor_coef is left at f = 0.5) and reaches exactly 0 at f = 1, like the linear one.
        """
        if not self.kl_anchor_coef:
            return 0.0
        frac = min(1.0, ppo_steps / self.kl_anchor_decay_steps)
        if self.kl_anchor_schedule == "linear":
            return self.kl_anchor_coef * (1.0 - frac)
        floor = math.exp(-_EXP_DECAY_RATE)
        return self.kl_anchor_coef * max(0.0, (math.exp(-_EXP_DECAY_RATE * frac) - floor) / (1.0 - floor))
