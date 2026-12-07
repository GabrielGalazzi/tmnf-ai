"""The road-and-car network (Phase 5, Stage 2): its spec and its forward pass in numpy.

For the road observation (tmnf_rl.env.schema): the observation is
[car features | road tensor (points x 8, point-major) | privileged], and

    road encoder: Conv1D(8 -> C, k3) -> ReLU -> Conv1D(C -> C, k3, stride 2) -> ReLU -> flatten -> Linear W -> ReLU
    car encoder:  Linear(car (+ privileged) -> W) -> ReLU -> Linear(W -> W) -> ReLU
    concat -> LayerNorm(2W) -> Linear(2W -> W)
    SimBa trunk:  `blocks` x [x + Linear(E*W -> W)(ReLU(Linear(W -> E*W)(LayerNorm(x))))], then LayerNorm(W)
    head:         Linear(W -> n_actions) for the actor, Linear(W -> 1) for the critic

The actor reads the actor's inputs (car + road); the critic's car encoder
also reads the privileged inputs (extra_size, after the road tensor). C =
road_channels (64), W = width (256), E = expansion (4).

The parameters are one flat vector in the order of SimbaSpec.param_shapes(),
each array in torch's layout (Linear (out, in), Conv1d (out, in, kernel)),
so the torch module (tmnf_rl.ppo.simba) and this numpy code share it.
SimbaPolicy runs in float32 in the rollout workers (torch-free) and matches
torch to about 1e-6.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .normalization import ObsNorm

KERNEL = 3
LAYER_NORM_EPS = 1e-5  # torch's default
ENCODER_PREFIXES = ("road_", "car_")  # the parameters frozen by freeze_encoders_steps


@dataclass(frozen=True)
class SimbaSpec:
    obs_size: int  # inputs read: the actor's prefix (actor) or the whole observation (critic)
    n_actions: int  # outputs: logits, or 1 for the critic's value
    car_size: int  # car features at the start of the observation
    road_points: int
    road_features: int = 8
    extra_size: int = 0  # privileged inputs after the road tensor, fed to the car encoder (critic)
    width: int = 256
    blocks: int = 3
    expansion: int = 4
    road_channels: int = 64

    def __post_init__(self):
        if self.car_size + self.road_size + self.extra_size != self.obs_size:
            raise ValueError(f"car {self.car_size} + road {self.road_size} + extra {self.extra_size} "
                             f"!= obs_size {self.obs_size}")
        if self.conv2_length < 1:
            raise ValueError(f"{self.road_points} road points are too few for the two convolutions (at least 5)")
        if min(self.width, self.blocks + 1, self.expansion, self.road_channels, self.n_actions) < 1:
            raise ValueError("width, expansion, road_channels and n_actions must be positive, blocks not negative")

    @property
    def road_size(self) -> int:
        return self.road_points * self.road_features

    @property
    def conv1_length(self) -> int:
        return self.road_points - KERNEL + 1

    @property
    def conv2_length(self) -> int:
        return (self.conv1_length - KERNEL) // 2 + 1 if self.conv1_length >= KERNEL else 0

    def param_shapes(self) -> list[tuple[str, tuple[int, ...]]]:
        """(name, shape) of every parameter, in the flat vector's order; names as in the torch module."""
        c, w, h = self.road_channels, self.width, self.width * self.expansion
        shapes = [
            ("road_conv1.weight", (c, self.road_features, KERNEL)), ("road_conv1.bias", (c,)),
            ("road_conv2.weight", (c, c, KERNEL)), ("road_conv2.bias", (c,)),
            ("road_fc.weight", (w, c * self.conv2_length)), ("road_fc.bias", (w,)),
            ("car_fc1.weight", (w, self.car_size + self.extra_size)), ("car_fc1.bias", (w,)),
            ("car_fc2.weight", (w, w)), ("car_fc2.bias", (w,)),
            ("merge_norm.weight", (2 * w,)), ("merge_norm.bias", (2 * w,)),
            ("merge_fc.weight", (w, 2 * w)), ("merge_fc.bias", (w,)),
        ]
        for i in range(self.blocks):
            shapes += [
                (f"blocks.{i}.norm.weight", (w,)), (f"blocks.{i}.norm.bias", (w,)),
                (f"blocks.{i}.fc1.weight", (h, w)), (f"blocks.{i}.fc1.bias", (h,)),
                (f"blocks.{i}.fc2.weight", (w, h)), (f"blocks.{i}.fc2.bias", (w,)),
            ]
        shapes += [("out_norm.weight", (w,)), ("out_norm.bias", (w,)),
                   ("head.weight", (self.n_actions, w)), ("head.bias", (self.n_actions,))]
        return shapes

    @property
    def n_params(self) -> int:
        return sum(math.prod(shape) for _, shape in self.param_shapes())

    def critic(self, obs_size: int) -> SimbaSpec:
        """The critic's spec: the whole observation in, the privileged part through the car encoder, one output."""
        return dataclasses.replace(self, obs_size=obs_size, n_actions=1, extra_size=obs_size - self.car_size - self.road_size)


def unflatten(spec: SimbaSpec, params: np.ndarray) -> dict[str, np.ndarray]:
    """name -> array view of the flat vector."""
    out, i = {}, 0
    for name, shape in spec.param_shapes():
        n = math.prod(shape)
        out[name] = params[i : i + n].reshape(shape)
        i += n
    if i != len(params):
        raise ValueError(f"{spec} has {i} parameters, got a vector of {len(params)}")
    return out


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + LAYER_NORM_EPS) * weight + bias


class SimbaForward:
    """The network as numpy arrays laid out for a fast forward pass (transposed, im2col-ready)."""

    def __init__(self, spec: SimbaSpec, params: np.ndarray, dtype=np.float32):
        p = {k: np.ascontiguousarray(v, dtype=dtype) for k, v in unflatten(spec, np.asarray(params)).items()}
        self.spec, self.dtype = spec, dtype
        c, length2 = spec.road_channels, spec.conv2_length
        # The road tensor stays (points, features); a convolution is a matmul over gathered windows.
        self.idx1 = np.arange(spec.conv1_length)[:, None] + np.arange(KERNEL)[None, :]
        self.idx2 = 2 * np.arange(length2)[:, None] + np.arange(KERNEL)[None, :]
        # (out, in, k) -> (k * in, out), to match windows flattened as (k, in)
        self.w1 = np.ascontiguousarray(p["road_conv1.weight"].transpose(2, 1, 0).reshape(-1, c))
        self.w2 = np.ascontiguousarray(p["road_conv2.weight"].transpose(2, 1, 0).reshape(-1, c))
        self.b1, self.b2 = p["road_conv1.bias"], p["road_conv2.bias"]
        # torch flattens (channels, length); our activations are (length, channels)
        fc = p["road_fc.weight"].reshape(spec.width, c, length2).transpose(0, 2, 1).reshape(spec.width, -1)
        self.road_fc = (np.ascontiguousarray(fc.T), p["road_fc.bias"])
        self.linear = {name: (np.ascontiguousarray(p[f"{name}.weight"].T), p[f"{name}.bias"])
                       for name in ("car_fc1", "car_fc2", "merge_fc", "head")}
        self.norm = {name: (p[f"{name}.weight"], p[f"{name}.bias"]) for name in ("merge_norm", "out_norm")}
        self.blocks = [
            ((p[f"blocks.{i}.norm.weight"], p[f"blocks.{i}.norm.bias"]),
             (np.ascontiguousarray(p[f"blocks.{i}.fc1.weight"].T), p[f"blocks.{i}.fc1.bias"]),
             (np.ascontiguousarray(p[f"blocks.{i}.fc2.weight"].T), p[f"blocks.{i}.fc2.bias"]))
            for i in range(spec.blocks)
        ]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        s = self.spec
        x = np.asarray(obs, dtype=self.dtype)
        single = x.ndim == 1
        x = x[None] if single else x.reshape(-1, x.shape[-1])
        car = x[:, : s.car_size]
        if s.extra_size:
            car = np.concatenate([car, x[:, s.car_size + s.road_size : s.obs_size]], axis=1)
        road = x[:, s.car_size : s.car_size + s.road_size].reshape(len(x), s.road_points, s.road_features)
        r = np.maximum(road[:, self.idx1].reshape(len(x), s.conv1_length, -1) @ self.w1 + self.b1, 0)
        r = np.maximum(r[:, self.idx2].reshape(len(x), s.conv2_length, -1) @ self.w2 + self.b2, 0)
        r = np.maximum(r.reshape(len(x), -1) @ self.road_fc[0] + self.road_fc[1], 0)
        w, b = self.linear["car_fc1"]
        c = np.maximum(car @ w + b, 0)
        w, b = self.linear["car_fc2"]
        c = np.maximum(c @ w + b, 0)
        h = _layer_norm(np.concatenate([r, c], axis=1), *self.norm["merge_norm"])
        w, b = self.linear["merge_fc"]
        h = h @ w + b
        for norm, (w1, b1), (w2, b2) in self.blocks:
            h = h + np.maximum(_layer_norm(h, *norm) @ w1 + b1, 0) @ w2 + b2
        h = _layer_norm(h, *self.norm["out_norm"])
        w, b = self.linear["head"]
        out = h @ w + b
        return out[0] if single else out.reshape(*np.shape(obs)[:-1], -1)


class SimbaPolicy:
    """The actor in numpy, as MLPPolicy: logits(obs), argmax on call, .npz save/load with its normalization."""

    def __init__(self, spec: SimbaSpec, params: np.ndarray, meta: dict | None = None, norm: ObsNorm | None = None):
        params = np.asarray(params)
        if params.shape != (spec.n_params,):
            raise ValueError(f"the network has {spec.n_params} parameters, got an array of shape {params.shape}")
        if norm is not None and norm.size != spec.obs_size:
            raise ValueError(f"the normalization covers {norm.size} inputs, the network has {spec.obs_size}")
        self.spec = spec
        self.params = params
        self.meta = dict(meta or {})
        self.norm = norm
        self._forward = SimbaForward(spec, params)

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)[..., : self.spec.obs_size]
        if self.norm is not None:
            x = self.norm(x)
        return self._forward(x).astype(np.float64)

    def __call__(self, obs: np.ndarray) -> int:
        return int(np.argmax(self.logits(obs)))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            params=self.params.astype(np.float32),  # the torch weights are float32: lossless, half the size
            spec=json.dumps({"kind": "simba", **dataclasses.asdict(self.spec)}),
            meta=json.dumps(self.meta),
            **(self.norm.arrays() if self.norm is not None else {}),
        )
