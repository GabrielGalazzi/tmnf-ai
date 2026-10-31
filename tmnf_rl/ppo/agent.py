"""Actor and critic networks for PPO, in torch.

The actor is exactly the ES policy network (tmnf_rl.es.policy.MLPSpec) and
converts to and from its flat parameter vector, so a PPO policy is saved as
the same .npz and plays through the same numpy code, in the rollout workers
and in tmnf_rl.tools.evaluate. The critic is a separate MLP with the same
hidden layers and one output. Both start from MLPSpec.init_params: with the
same seed, the actor starts from the very weights an ES run starts from.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from tmnf_rl.es.policy import MLPPolicy, MLPSpec

ACTIVATIONS: dict[str, type[nn.Module]] = {"tanh": nn.Tanh, "relu": nn.ReLU}  # as in tmnf_rl.es.policy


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
        chunks += [layer.weight.detach().numpy().T.ravel(), layer.bias.detach().numpy()]
    return np.concatenate(chunks).astype(np.float64)


def _set_flat(net: nn.Sequential, spec: MLPSpec, params: np.ndarray) -> None:
    with torch.no_grad():
        for layer, (w, b) in zip(_linears(net), MLPPolicy(spec, params).layers):
            layer.weight.copy_(torch.as_tensor(w.T))
            layer.bias.copy_(torch.as_tensor(b))


def frozen_policy(policy: MLPPolicy) -> nn.Sequential:
    """The policy's MLP as a torch module without gradients: Phase 4's fixed KL anchor."""
    net = _mlp(policy.spec)
    _set_flat(net, policy.spec, policy.params)
    return net.requires_grad_(False)


class ActorCritic(nn.Module):
    def __init__(self, spec: MLPSpec):
        super().__init__()
        self.spec = spec
        self.value_spec = MLPSpec(spec.obs_size, 1, spec.hidden, spec.activation)
        self.actor = _mlp(spec)
        self.critic = _mlp(self.value_spec)

    @classmethod
    def initial(cls, spec: MLPSpec, seed: int) -> ActorCritic:
        """Normalized-column init; the actor matches an ES run's initial center for the same seed."""
        agent = cls(spec)
        actor_seed, _, critic_seed = np.random.SeedSequence(seed).spawn(3)  # ES: init, search = spawn(2)
        agent.set_policy_params(spec.init_params(np.random.default_rng(actor_seed)))
        _set_flat(agent.critic, agent.value_spec, agent.value_spec.init_params(np.random.default_rng(critic_seed), 1.0))
        return agent

    def logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def policy_params(self) -> np.ndarray:
        """The actor as a flat float64 vector for MLPPolicy."""
        return _get_flat(self.actor)

    def set_policy_params(self, params: np.ndarray) -> None:
        _set_flat(self.actor, self.spec, params)

    def policy(self, meta: dict | None = None) -> MLPPolicy:
        return MLPPolicy(self.spec, self.policy_params(), meta)
