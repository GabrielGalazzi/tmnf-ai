"""Configs of the asynchronous learners: A3C and TD3.

Both share with PPO's configs (tmnf_rl.ppo.config) the environment, the
networks, the observation normalization, reward scaling and the bookkeeping,
under the same names, so that a PPO config's values carry over line by line
and the networks are built by the same code (tmnf_rl.ppo.trainer.policy_spec).
The bookkeeping counts "iterations" of iteration_steps training steps (4096 =
PPO's 8 instances x 512 steps), so eval_every and checkpoint_every mean what
they mean in a PPO config, and log.csv has one row per iteration.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from tmnf_rl.env.config import EnvConfig

NETWORKS = ("mlp", "simba")
DEVICES = ("cpu", "cuda", "auto")
OPTIMIZERS = ("rmsprop", "adam")


@dataclass(frozen=True)
class AsyncConfig:
    env: str | None = None  # environment config: YAML of EnvConfig fields
    env_overrides: dict = field(default_factory=dict)  # EnvConfig fields changed for training only
    ports: tuple[int, ...] | None = None  # one per game instance; None = the env config's port
    # Run directories go to runs/<group>/<config name>-<date>-<time> unless --run-dir is given.
    group: str = "async"

    total_steps: int = 3_000_000  # training env steps, all instances together
    n_steps: int = 32  # steps per rollout job: a worker plays this many, sends them, and gets new weights
    gamma: float = 0.99
    seed: int = 0

    # Networks, as in PPOConfig: "mlp" (hidden, activation) or "simba" (the road-and-car network; needs the
    # road observation). The actor reads the actor's inputs, the critics the whole observation.
    hidden: tuple[int, ...] = (256, 256)
    activation: str = "tanh"
    network: str = "mlp"
    width: int = 256
    blocks: int = 3
    expansion: int = 4
    road_channels: int = 64
    # Where the learner runs. Unlike PPO's, these learners train while the games run, and the games render
    # on the GPU: with 8 instances rendering, a road-and-car update took ~5x longer on the RTX 4070 than on
    # 4 CPU threads (2026-11-04). "cuda" falls back to the CPU with a warning when there is no GPU.
    device: str = "cpu"
    torch_threads: int = 4

    # Observation normalization, as in PPOConfig: running mean and std of the continuous inputs, updated from
    # every segment as it arrives; the workers get the statistics with the weights.
    obs_norm: bool = False
    obs_norm_clip: float = 5.0
    obs_norm_share_road: bool = True
    freeze_obs_norm: bool = False
    # Divide the rewards by a running std of the discounted returns (tmnf_rl.ppo.maps.RewardScaler).
    reward_scaling: bool = False

    # Bookkeeping, in iterations of iteration_steps training steps.
    iteration_steps: int = 4096
    eval_every: int = 25  # greedy episode on every instance every N iterations (0 = only at the end)
    checkpoint_every: int = 100  # keep a copy of the policy every N iterations
    stop_after_finishes: int = 0  # stop once all greedy episodes finished this many evaluations in a row (0 = never)

    def __post_init__(self):
        if not self.env:
            raise ValueError("set env, the environment config")
        if not self.group or Path(self.group).name != self.group:
            raise ValueError(f"group must be a plain directory name, got {self.group!r}")
        if min(self.n_steps, self.iteration_steps, self.total_steps) < 1:
            raise ValueError("n_steps, iteration_steps and total_steps must be at least 1")
        if self.eval_every < 0 or self.checkpoint_every < 0 or self.stop_after_finishes < 0:
            raise ValueError("eval_every, checkpoint_every and stop_after_finishes must not be negative")
        if not 0 < self.gamma <= 1:
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")
        if self.obs_norm_clip <= 0:
            raise ValueError(f"obs_norm_clip must be positive, got {self.obs_norm_clip}")
        if self.network not in NETWORKS:
            raise ValueError(f"network must be one of {NETWORKS}, got {self.network!r}")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {self.device!r}")
        if self.torch_threads < 1:
            raise ValueError("torch_threads must be at least 1")

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides):
        data = yaml.safe_load(Path(path).read_text()) or {}
        data.update(overrides)
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
        for key in ("hidden", "ports"):
            if data.get(key) is not None:
                data[key] = tuple(data[key])
        if data.get("env_overrides") is None:
            data.pop("env_overrides", None)
        return cls(**data)

    def env_config(self) -> EnvConfig:
        return EnvConfig.from_yaml(self.env, **self.env_overrides)

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)


@dataclass(frozen=True)
class A3CConfig(AsyncConfig):
    """A3C (Mnih et al. 2016): every instance plays the stochastic policy for n_steps steps and sends them; the
    learner makes one advantage actor-critic gradient step on them as soon as they arrive and hands the
    instance the new weights. The instances never wait for each other, so a segment may have been played
    by weights a few updates old (policy lag, logged). No replay, no clipping, no epochs.

    The actor and critic are PPO's (tmnf_rl.ppo.agent.ActorCritic, the same networks and initialization),
    so the policy files, state.pt and init_steer_beta are PPO's too.
    """

    group: str = "a3c"
    n_steps: int = 32  # t_max: the segment one gradient step is made from (32 x 50 ms = 1.6 s of race time)
    learning_rate: float = 1e-4
    optimizer: str = "rmsprop"  # "rmsprop" (the paper's) or "adam"
    rmsprop_alpha: float = 0.99  # RMSprop's decay
    optimizer_eps: float = 1e-5
    # 1.0 = the paper's n-step returns (bootstrapped from the segment's last state); below 1, GAE as in PPO.
    gae_lambda: float = 1.0
    normalize_advantages: bool = False  # over each update's samples (PPO normalizes over its batch)
    vf_coef: float = 0.5
    max_grad_norm: float | None = 0.5  # applied to the actor and the critic separately, as in PPO; null = no clipping
    # Entropy bonus, annealed linearly from ent_coef to ent_coef_final over ent_anneal_steps (0 = constant).
    ent_coef: float = 0.01
    ent_coef_final: float = 0.01
    ent_anneal_steps: int = 0
    # The fresh actor's steering distribution, as in PPOConfig (None = uniform over the actions).
    init_steer_beta: float | None = None
    # When segments queue up (the learner slower than the instances), one gradient step takes up to this
    # many of them together instead of one each (GA3C, Babaeizadeh et al. 2017). 1 = always one segment.
    max_segments_per_update: int = 4

    def __post_init__(self):
        super().__post_init__()
        if self.learning_rate <= 0 or self.optimizer_eps <= 0:
            raise ValueError("learning_rate and optimizer_eps must be positive")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {self.optimizer!r}")
        if not 0 <= self.gae_lambda <= 1 or not 0 < self.rmsprop_alpha < 1:
            raise ValueError("gae_lambda must be in [0, 1] and rmsprop_alpha in (0, 1)")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive (or null for no clipping)")
        if self.ent_anneal_steps < 0:
            raise ValueError("ent_anneal_steps must be 0 (no annealing) or positive")
        if self.init_steer_beta is not None and self.init_steer_beta <= 0:
            raise ValueError(f"init_steer_beta must be positive (or null for uniform), got {self.init_steer_beta}")
        if self.max_segments_per_update < 1:
            raise ValueError("max_segments_per_update must be at least 1")

    def entropy_coef(self, train_steps: int) -> float:
        if self.ent_anneal_steps == 0:
            return self.ent_coef
        frac = min(1.0, train_steps / self.ent_anneal_steps)
        return self.ent_coef + frac * (self.ent_coef_final - self.ent_coef)


@dataclass(frozen=True)
class TD3Config(AsyncConfig):
    """TD3 (Fujimoto et al. 2018): a deterministic actor with two outputs, steering and throttle in [-1, 1]
    (tmnf_rl.nets.continuous maps them onto the env's discrete actions), twin Q critics with target networks,
    target policy smoothing, delayed actor updates, and a replay buffer. The instances play the actor plus
    Gaussian exploration noise (random actions for the first learning_starts steps) while the learner trains,
    in parallel; updates_per_step keeps the two in step.
    """

    group: str = "td3"
    n_steps: int = 64  # per rollout job: the actor's weights are refreshed at the start of each
    learning_rate: float = 1e-4  # Adam, actor and critics
    critic_learning_rate: float | None = None  # None = learning_rate
    batch_size: int = 256
    buffer_size: int = 1_000_000  # transitions; ~2.5 GB of RAM with A01's 310 inputs
    # Random actions (steering by init_steer_beta, throttle uniform) for the first learning_starts training
    # steps; the updates start after them.
    learning_starts: int = 25_000
    # Gradient updates per training step after learning_starts: the instances wait when the learner falls
    # behind by more than one round of segments. Each update samples batch_size transitions, so 0.04 x 256
    # reuses every transition ~10 times, as PPO's 10 epochs do. null = no ratio: the learner updates as fast
    # as it can and the instances never wait.
    updates_per_step: float | None = 0.04
    tau: float = 0.005  # target networks: Polyak averaging after every actor update
    # n-step targets: y = the next n_step rewards the instance actually got (discounted) + gamma^n x min Q'
    # (fewer steps where the episode or the rollout job ends). At 50 ms a step, one action barely changes
    # what happens, so 1-step Q(s, a) is nearly flat in a (measured at A01's start: 0.035 across the whole
    # steering range, Q ~ -1.1); n steps let the critic see what a deviation held for n steps (as
    # exploration_noise_corr makes them) leads to. 1 = TD3's 1-step targets.
    n_step: int = 1
    policy_delay: int = 2  # critic updates per actor (and target) update
    policy_noise: float = 0.2  # target policy smoothing: Gaussian noise on the target action, std
    noise_clip: float = 0.5  # ... clipped to +-this
    exploration_noise: float = 0.1  # Gaussian noise on the played action, std (actions clipped to [-1, 1])
    # Exploration that lasts long enough to change where the car goes (one 50 ms step does not): the noise is
    # AR(1), n_t = c n_(t-1) + sqrt(1 - c^2) N(0, exploration_noise), restarted with each episode (std still
    # exploration_noise, correlated over ~1/(1 - c) steps: 0.95 = 20 steps = 1 s), and a random action before
    # learning_starts is kept for the next step with probability c (held 1/(1 - c) steps on average).
    # 0 = independent every step.
    exploration_noise_corr: float = 0.0
    # Keeps the actor out of tanh's flat tails, where its gradient vanishes and the noise cannot move it off
    # full lock: the actor's loss adds preact_penalty x (mean over the batch of the sum over both outputs of
    # max(0, |u| - preact_limit)^2), u = the output before tanh. tanh(2) = 0.964 still plays full lock and
    # accelerate. 0 = off.
    preact_penalty: float = 0.0
    preact_limit: float = 2.0
    max_grad_norm: float | None = None  # per network; null = no clipping (as in TD3)
    # Steering of the random actions before learning_starts: symmetric Beta(beta, beta) over [-1, 1], the
    # continuous counterpart of PPO's init_steer_beta (0.5: U-shaped, full lock likeliest). None = uniform.
    init_steer_beta: float | None = None
    # Save the replay buffer (replay.npz) when the run stops (the end, or Ctrl+C) and every
    # replay_save_every iterations (0 = only then), and load it on --resume. Without it a resumed run starts
    # with an empty buffer and waits for batch_size transitions.
    replay_save: bool = True
    replay_save_every: int = 0

    def __post_init__(self):
        super().__post_init__()
        if self.learning_rate <= 0 or (self.critic_learning_rate is not None and self.critic_learning_rate <= 0):
            raise ValueError("learning_rate and critic_learning_rate must be positive")
        if self.batch_size < 1 or self.buffer_size < self.batch_size:
            raise ValueError("batch_size must be at least 1 and buffer_size at least batch_size")
        if self.learning_starts < 0:
            raise ValueError("learning_starts must not be negative")
        if self.updates_per_step is not None and self.updates_per_step <= 0:
            raise ValueError("updates_per_step must be positive (or null for no ratio)")
        if not 0 < self.tau <= 1 or self.policy_delay < 1:
            raise ValueError("tau must be in (0, 1] and policy_delay at least 1")
        if not 1 <= self.n_step <= 1000:
            raise ValueError(f"n_step must be in [1, 1000], got {self.n_step}")
        if min(self.policy_noise, self.noise_clip, self.exploration_noise) < 0:
            raise ValueError("policy_noise, noise_clip and exploration_noise must not be negative")
        if not 0 <= self.exploration_noise_corr < 1:
            raise ValueError(f"exploration_noise_corr must be in [0, 1), got {self.exploration_noise_corr}")
        if self.preact_penalty < 0 or self.preact_limit <= 0:
            raise ValueError("preact_penalty must not be negative and preact_limit must be positive")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive (or null for no clipping)")
        if self.init_steer_beta is not None and self.init_steer_beta <= 0:
            raise ValueError(f"init_steer_beta must be positive (or null for uniform), got {self.init_steer_beta}")
        if self.replay_save_every < 0:
            raise ValueError("replay_save_every must not be negative")
