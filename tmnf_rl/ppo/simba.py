"""The road-and-car network in torch (the learner's copy); the numpy copy and the layout are in tmnf_rl.nets.simba."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tmnf_rl.nets.simba import ENCODER_PREFIXES, KERNEL, SimbaSpec


class _Block(nn.Module):
    """Pre-LayerNorm residual block: x + fc2(relu(fc1(norm(x))))."""

    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.relu(self.fc1(self.norm(x))))


class SimbaNet(nn.Module):
    def __init__(self, spec: SimbaSpec):
        super().__init__()
        self.spec = spec
        c, w = spec.road_channels, spec.width
        self.road_conv1 = nn.Conv1d(spec.road_features, c, KERNEL)
        self.road_conv2 = nn.Conv1d(c, c, KERNEL, stride=2)
        self.road_fc = nn.Linear(c * spec.conv2_length, w)
        self.car_fc1 = nn.Linear(spec.car_size + spec.extra_size, w)
        self.car_fc2 = nn.Linear(w, w)
        self.merge_norm = nn.LayerNorm(2 * w)
        self.merge_fc = nn.Linear(2 * w, w)
        self.blocks = nn.ModuleList(_Block(w, w * spec.expansion) for _ in range(spec.blocks))
        self.out_norm = nn.LayerNorm(w)
        self.head = nn.Linear(w, spec.n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        s = self.spec
        lead = obs.shape[:-1]
        x = obs.reshape(-1, obs.shape[-1])
        car = x[:, : s.car_size]
        if s.extra_size:
            car = torch.cat([car, x[:, s.car_size + s.road_size : s.obs_size]], dim=1)
        road = x[:, s.car_size : s.car_size + s.road_size].reshape(len(x), s.road_points, s.road_features)
        r = F.relu(self.road_conv1(road.transpose(1, 2)))  # (batch, features, points)
        r = F.relu(self.road_conv2(r))
        r = F.relu(self.road_fc(r.flatten(1)))
        c = F.relu(self.car_fc2(F.relu(self.car_fc1(car))))
        h = self.merge_fc(self.merge_norm(torch.cat([r, c], dim=1)))
        for block in self.blocks:
            h = block(h)
        return self.head(self.out_norm(h)).reshape(*lead, -1)

    def init_weights(self, generator: torch.Generator, head_gain: float) -> None:
        """Orthogonal weights (gain sqrt 2 before a ReLU, 1 into the residual stream, head_gain for the head),
        zero biases, LayerNorms at identity: the usual PPO initialization, seeded."""
        relu = math.sqrt(2.0)
        gains = {"road_conv1": relu, "road_conv2": relu, "road_fc": relu, "car_fc1": relu, "car_fc2": relu,
                 "merge_fc": 1.0, "head": head_gain}
        with torch.no_grad():
            for name, module in self.named_modules():
                if isinstance(module, (nn.Linear, nn.Conv1d)):
                    gain = gains.get(name, relu if name.endswith("fc1") else 1.0)
                    weight = module.weight.view(module.weight.shape[0], -1)
                    nn.init.orthogonal_(weight, gain=gain, generator=generator)
                    module.bias.zero_()
                elif isinstance(module, nn.LayerNorm):
                    module.weight.fill_(1.0)
                    module.bias.zero_()

    def encoder_parameters(self) -> list[nn.Parameter]:
        return [p for name, p in self.named_parameters() if name.startswith(ENCODER_PREFIXES)]


def get_flat(net: SimbaNet, dtype=np.float32) -> np.ndarray:
    """The flat vector of tmnf_rl.nets.simba (spec order, torch layout)."""
    state = net.state_dict()
    return np.concatenate([state[name].detach().cpu().numpy().ravel() for name, _ in net.spec.param_shapes()]).astype(dtype)


def set_flat(net: SimbaNet, params: np.ndarray) -> None:
    from tmnf_rl.nets.simba import unflatten

    state = net.state_dict()
    with torch.no_grad():
        for name, array in unflatten(net.spec, np.asarray(params)).items():
            state[name].copy_(torch.as_tensor(array, dtype=state[name].dtype))
