"""Any policy network from its spec: the MLP (tmnf_rl.es.policy), the road-and-car network (simba), or either
of them as TD3's continuous-action actor (tmnf_rl.nets.continuous).

Specs are saved as JSON with a "kind" ("mlp", "simba" or "continuous", which
holds its network's spec under "net"); files without one are MLPs
(everything written before Phase 5). The MLP classes are imported
inside the functions: tmnf_rl.es imports this module, and the MLP module
imports tmnf_rl.es.

torch-free: the rollout workers use it.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from .continuous import ContinuousPolicy, ContinuousSpec
from .normalization import ObsNorm
from .simba import SimbaPolicy, SimbaSpec


def spec_kind(spec) -> str:
    if isinstance(spec, ContinuousSpec):
        return "continuous"
    return "simba" if isinstance(spec, SimbaSpec) else "mlp"


def spec_to_dict(spec) -> dict:
    if isinstance(spec, ContinuousSpec):
        return {"kind": "continuous", "net": spec_to_dict(spec.net), "steer_levels": list(spec.steer_levels)}
    return {"kind": spec_kind(spec), **dataclasses.asdict(spec)}


def spec_from_dict(data: dict):
    from tmnf_rl.es.policy import MLPSpec

    data = dict(data)
    kind = data.pop("kind", "mlp")
    if kind == "simba":
        return SimbaSpec(**data)
    if kind == "mlp":
        return MLPSpec(**data)
    if kind == "continuous":
        return ContinuousSpec(spec_from_dict(data["net"]), tuple(data["steer_levels"]))
    raise ValueError(f"unknown network kind {kind!r}")


def make_policy(spec, params: np.ndarray, meta: dict | None = None, norm: ObsNorm | None = None):
    """The numpy policy of a spec and its flat parameters."""
    if isinstance(spec, ContinuousSpec):
        return ContinuousPolicy(spec, params, meta, norm)
    if isinstance(spec, SimbaSpec):
        return SimbaPolicy(spec, params, meta, norm)
    from tmnf_rl.es.policy import MLPPolicy

    return MLPPolicy(spec, params, meta, norm)


def load_policy(path: str | Path):
    """An .npz written by any trainer: MLPPolicy, SimbaPolicy or ContinuousPolicy, with its normalization if it
    has one."""
    with np.load(path) as data:
        spec = spec_from_dict(json.loads(str(data["spec"])))
        return make_policy(spec, data["params"], json.loads(str(data["meta"])), ObsNorm.from_arrays(data))


def describe_spec(spec) -> str:
    if isinstance(spec, ContinuousSpec):
        return (f"{describe_spec(spec.net)} (tanh: steering, throttle) -> {spec.n_actions} env actions "
                f"({len(spec.steer_levels)} steering levels x 3 throttles)")
    if isinstance(spec, SimbaSpec):
        extra = f" + {spec.extra_size} privileged" if spec.extra_size else ""
        return (f"road-and-car network: car {spec.car_size}{extra} + road {spec.road_points}x{spec.road_features} "
                f"(conv {spec.road_channels}) -> {spec.width} x {spec.blocks} residual blocks (x{spec.expansion}) "
                f"-> {spec.n_actions}")
    return f"{spec.obs_size} -> {' -> '.join(map(str, spec.hidden))} -> {spec.n_actions} ({spec.activation})"
