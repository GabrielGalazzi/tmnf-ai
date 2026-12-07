"""Actor and critic networks for PPO, in torch.

The actor is exactly the ES policy network (tmnf_rl.es.policy.MLPSpec) and
converts to and from its flat parameter vector, so a PPO policy is saved as
the same .npz and plays through the same numpy code, in the rollout workers
and in tmnf_rl.tools.evaluate. The critic is a separate MLP with the same
hidden layers and one output. Both start from MLPSpec.init_params: with the
same seed, the actor starts from the very weights an ES run starts from.

With the road observation the critic reads the whole observation and the
actor only its first spec.obs_size entries: the critic's privileged inputs
(progress, map one-hot) come last (tmnf_rl.env.schema).

With a SimbaSpec (the road observation's network, Phase 5 Stage 2) both
networks are tmnf_rl.ppo.simba.SimbaNet instead, initialized orthogonally from
the seed; the actor converts to the flat float32 vector of
tmnf_rl.nets.simba and plays through its numpy SimbaPolicy. The agent may
live on a GPU (agent.to(device)): logits() and value() move their inputs to it,
and the numpy exports come back to the CPU.

Observation normalization (optional, norm_slots): running mean and variance
of the continuous inputs, kept as buffers (so state_dict, state.pt and the
rollback snapshots carry them), updated by the learner from each batch with
update_obs_norm and applied to both networks' inputs as (obs - mean) / std,
clipped. Inputs that share a slot share statistics (the road tensor's points,
by default); slot -1 = not normalized (binary and one-hot inputs).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from tmnf_rl.es.policy import MLPPolicy, MLPSpec
from tmnf_rl.nets.normalization import ObsNorm
from tmnf_rl.nets.policies import make_policy
from tmnf_rl.nets.simba import SimbaSpec

from .simba import SimbaNet, get_flat, set_flat

ACTIVATIONS: dict[str, type[nn.Module]] = {"tanh": nn.Tanh, "relu": nn.ReLU}  # as in tmnf_rl.es.policy
NORM_EPS = 1e-8  # added to the variance


def _mlp(spec: MLPSpec) -> nn.Sequential:
    layers: list[nn.Module] = []
    for k, (fan_in, fan_out) in enumerate(spec.shapes):
        layers.append(nn.Linear(fan_in, fan_out))
        if k < len(spec.shapes) - 1:
            layers.append(ACTIVATIONS[spec.activation]())
    return nn.Sequential(*layers)


def _linears(net: nn.Sequential) -> list[nn.Linear]:
    return [m for m in net if isinstance(m, nn.Linear)]


def _get_flat(net: nn.Sequential) -> np.ndarray:
    """The weights in MLPPolicy's layout: per layer W (fan_in, fan_out) row-major, then b."""
    chunks = []
    for layer in _linears(net):
        chunks += [layer.weight.detach().cpu().numpy().T.ravel(), layer.bias.detach().cpu().numpy()]
    return np.concatenate(chunks).astype(np.float64)


def _set_flat(net: nn.Sequential, spec: MLPSpec, params: np.ndarray) -> None:
    with torch.no_grad():
        for layer, (w, b) in zip(_linears(net), MLPPolicy(spec, params).layers):
            layer.weight.copy_(torch.as_tensor(w.T))
            layer.bias.copy_(torch.as_tensor(b))


class _Normalized(nn.Module):
    """A frozen policy network behind its input slice and normalization (Phase 4's KL anchor)."""

    def __init__(self, net: nn.Module, n_inputs: int, norm: ObsNorm | None):
        super().__init__()
        self.net, self.n_inputs = net, n_inputs
        self.norm = norm
        if norm is not None:
            self.register_buffer("mean", torch.as_tensor(norm.mean, dtype=torch.float32))
            self.register_buffer("std", torch.as_tensor(norm.std, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs[..., : self.n_inputs]
        if self.norm is not None:
            x = torch.clamp((x - self.mean) / self.std, -self.norm.clip, self.norm.clip)
        return self.net(x)


def frozen_policy(policy) -> nn.Module:
    """The policy's network as a torch module without gradients, on raw observations: Phase 4's fixed KL anchor."""
    if isinstance(policy.spec, SimbaSpec):
        net = SimbaNet(policy.spec)
        set_flat(net, policy.params)
    else:
        net = _mlp(policy.spec)
        _set_flat(net, policy.spec, policy.params)
    return _Normalized(net, policy.spec.obs_size, policy.norm).requires_grad_(False)


class ActorCritic(nn.Module):
    def __init__(
        self,
        spec: MLPSpec | SimbaSpec,
        critic_obs_size: int | None = None,
        norm_slots: np.ndarray | None = None,
        norm_clip: float = 5.0,
    ):
        super().__init__()
        self.spec = spec
        self.critic_obs_size = critic_obs_size or spec.obs_size
        if self.critic_obs_size < spec.obs_size:
            raise ValueError(f"the critic's input ({self.critic_obs_size}) must include the actor's ({spec.obs_size})")
        self.simba = isinstance(spec, SimbaSpec)
        if self.simba:
            self.value_spec = spec.critic(self.critic_obs_size)
            self.actor, self.critic = SimbaNet(spec), SimbaNet(self.value_spec)
        else:
            self.value_spec = MLPSpec(self.critic_obs_size, 1, spec.hidden, spec.activation)
            self.actor, self.critic = _mlp(spec), _mlp(self.value_spec)
        self.norm_clip = norm_clip
        self.normalized = norm_slots is not None
        if self.normalized:
            slots = np.asarray(norm_slots, dtype=np.int64)
            if slots.shape != (self.critic_obs_size,):
                raise ValueError(f"norm_slots must have one entry per input ({self.critic_obs_size}), got {slots.shape}")
            n_slots = int(slots.max()) + 1 if len(slots) else 0
            self.register_buffer("norm_slots", torch.as_tensor(slots))
            self.register_buffer("norm_count", torch.zeros(n_slots, dtype=torch.float64))
            self.register_buffer("norm_mean", torch.zeros(n_slots, dtype=torch.float64))
            self.register_buffer("norm_var", torch.ones(n_slots, dtype=torch.float64))
            # Per input, from the statistics (0 and 1 where not normalized): what the networks apply.
            self.register_buffer("obs_mean", torch.zeros(self.critic_obs_size))
            self.register_buffer("obs_std", torch.ones(self.critic_obs_size))

    @classmethod
    def initial(
        cls,
        spec: MLPSpec | SimbaSpec,
        seed: int,
        critic_obs_size: int | None = None,
        norm_slots: np.ndarray | None = None,
        norm_clip: float = 5.0,
    ) -> ActorCritic:
        """MLP: normalized-column init, the actor matching an ES run's initial center for the same seed.
        Road-and-car network: orthogonal init (actor head gain 0.01, critic's 1)."""
        agent = cls(spec, critic_obs_size, norm_slots, norm_clip)
        actor_seed, _, critic_seed = np.random.SeedSequence(seed).spawn(3)  # ES: init, search = spawn(2)
        if agent.simba:
            for net, seq, gain in ((agent.actor, actor_seed, 0.01), (agent.critic, critic_seed, 1.0)):
                net.init_weights(torch.Generator().manual_seed(int(seq.generate_state(1)[0])), gain)
            return agent
        agent.set_policy_params(spec.init_params(np.random.default_rng(actor_seed)))
        _set_flat(agent.critic, agent.value_spec, agent.value_spec.init_params(np.random.default_rng(critic_seed), 1.0))
        return agent

    def set_action_prior(self, probs: np.ndarray) -> None:
        """Sets the actor's output bias to log(probs), centered. With a fresh head's small weights (gain
        0.01) the logits are then about that bias in every state, so the initial policy samples about
        these probabilities."""
        head = self.actor.head if self.simba else _linears(self.actor)[-1]
        logp = np.log(np.asarray(probs, dtype=np.float64))
        if logp.shape != head.bias.shape:
            raise ValueError(f"expected {head.bias.shape[0]} action probabilities, got {logp.shape}")
        with torch.no_grad():
            head.bias.copy_(torch.as_tensor(logp - logp.mean(), dtype=head.bias.dtype, device=head.bias.device))

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encoder_parameters(self) -> list[nn.Parameter]:
        """The road and car encoders of both networks (road-and-car network only)."""
        if not self.simba:
            raise ValueError("only the road-and-car network has encoders to freeze (network: simba)")
        return self.actor.encoder_parameters() + self.critic.encoder_parameters()

    def saved_config(self) -> dict:
        """What the constructor needs besides the spec, for state.pt (from_saved rebuilds the agent)."""
        return {"critic_obs_size": self.critic_obs_size, "normalized": self.normalized, "norm_clip": self.norm_clip}

    @classmethod
    def from_saved(cls, spec: MLPSpec | SimbaSpec, config: dict | None, state_dict: dict) -> ActorCritic:
        """The agent saved as (spec, saved_config(), state_dict()); config None = a Phase 2-4 state.pt."""
        config = config or {}
        slots = state_dict["norm_slots"].cpu().numpy() if config.get("normalized") else None
        agent = cls(spec, config.get("critic_obs_size"), slots, config.get("norm_clip", 5.0))
        agent.load_state_dict(state_dict)
        return agent

    # ------------------------------------------------------------------ forward

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        """Normalized inputs; obs may be the first entries of the observation only (the actor's)."""
        if not self.normalized:
            return obs
        n = obs.shape[-1]
        return torch.clamp((obs - self.obs_mean[:n]) / self.obs_std[:n], -self.norm_clip, self.norm_clip)

    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.normalize(obs[..., : self.spec.obs_size].to(self.device)))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self.normalize(obs.to(self.device))).squeeze(-1)

    # ------------------------------------------------------------------ normalization

    def update_obs_norm(self, obs: torch.Tensor) -> None:
        """Merges a batch of raw observations (N, critic_obs_size) into the running statistics."""
        if not self.normalized or len(obs) == 0:
            return
        x = obs.detach().to(self.norm_mean.device, torch.float64)
        valid = self.norm_slots >= 0
        slots = self.norm_slots[valid]
        n_slots = len(self.norm_mean)
        # Per input, then per slot by the law of total variance (inputs sharing a slot pool their samples).
        mean_d, var_d = x[:, valid].mean(0), x[:, valid].var(0, unbiased=False)
        dims = torch.zeros(n_slots, dtype=torch.float64, device=x.device).index_add_(0, slots, torch.ones_like(mean_d))
        b_mean = torch.zeros_like(dims).index_add_(0, slots, mean_d) / dims
        b_var = torch.zeros_like(dims).index_add_(0, slots, var_d + (mean_d - b_mean[slots]) ** 2) / dims
        b_count = dims * len(x)
        count = self.norm_count
        total = count + b_count
        delta = b_mean - self.norm_mean
        self.norm_mean += delta * b_count / total
        self.norm_var.copy_((self.norm_var * count + b_var * b_count + delta**2 * count * b_count / total) / total)
        self.norm_count.copy_(total)
        self._refresh_norm()

    def reset_obs_norm(self) -> None:
        if self.normalized:
            self.norm_count.zero_()
            self.norm_mean.zero_()
            self.norm_var.fill_(1.0)
            self._refresh_norm()

    def _refresh_norm(self) -> None:
        valid = self.norm_slots >= 0
        slots = self.norm_slots[valid]
        self.obs_mean[valid] = self.norm_mean[slots].to(self.obs_mean.dtype)
        self.obs_std[valid] = torch.sqrt(self.norm_var[slots] + NORM_EPS).to(self.obs_std.dtype)

    def obs_norm(self) -> ObsNorm | None:
        """The normalization of the critic's inputs as numpy (None without normalization)."""
        if not self.normalized:
            return None
        return ObsNorm(self.obs_mean.detach().cpu().double().numpy(), self.obs_std.detach().cpu().double().numpy(),
                       self.norm_clip)

    def policy_norm(self) -> ObsNorm | None:
        """The normalization of the actor's inputs: what the rollout workers and exported policies apply."""
        norm = self.obs_norm()
        return norm.head(self.spec.obs_size) if norm is not None else None

    # ------------------------------------------------------------------ the actor as numpy

    def policy_params(self) -> np.ndarray:
        """The actor as a flat vector for the numpy policy: float64 for the MLP (as ES), float32 for the
        road-and-car network (its torch weights are float32, and 8 MB per iteration goes to every worker)."""
        return get_flat(self.actor) if self.simba else _get_flat(self.actor)

    def set_policy_params(self, params: np.ndarray) -> None:
        if self.simba:
            set_flat(self.actor, params)
        else:
            _set_flat(self.actor, self.spec, params)

    def policy(self, meta: dict | None = None):
        """The actor as numpy: MLPPolicy or SimbaPolicy, with the actor's normalization."""
        return make_policy(self.spec, self.policy_params(), meta, self.policy_norm())
