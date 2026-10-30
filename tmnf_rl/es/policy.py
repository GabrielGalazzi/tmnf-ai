"""Small MLP policy in numpy: the network the Phase 1 optimizers search over.

All weights live in one flat float64 vector so that evolution strategies can
perturb them directly. For each layer the vector holds the (fan_in, fan_out)
weight matrix, row-major, then the bias. The action is the argmax of the
output logits, so a policy is deterministic and, the game being
deterministic too, so is its score.

Policies are saved as .npz: `params`, plus `spec` and `meta` as JSON strings,
so that other trainers (PPO in Phase 2) can load or export the same network.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tmnf_rl.env.actions import N_ACTIONS

ACTIVATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(x, 0.0),
}


@dataclass(frozen=True)
class MLPSpec:
    obs_size: int
    n_actions: int = N_ACTIONS
    hidden: tuple[int, ...] = (64, 64)
    activation: str = "tanh"

    def __post_init__(self):
        object.__setattr__(self, "hidden", tuple(int(h) for h in self.hidden))  # lists from JSON/YAML
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {self.activation!r}, expected one of {sorted(ACTIVATIONS)}")

    @property
    def shapes(self) -> list[tuple[int, int]]:
        """(fan_in, fan_out) of every layer."""
        sizes = [self.obs_size, *self.hidden, self.n_actions]
        return list(zip(sizes[:-1], sizes[1:]))

    @property
    def n_params(self) -> int:
        return sum(fan_in * fan_out + fan_out for fan_in, fan_out in self.shapes)

    def init_params(self, rng: np.random.Generator, output_scale: float = 0.01) -> np.ndarray:
        """Normalized-column init (Salimans et al. 2017).

        Each unit's incoming weights have unit norm and the biases are zero;
        the output layer is scaled down so the initial logits are small.
        """
        chunks = []
        for k, (fan_in, fan_out) in enumerate(self.shapes):
            w = rng.standard_normal((fan_in, fan_out))
            w /= np.linalg.norm(w, axis=0, keepdims=True)
            if k == len(self.shapes) - 1:
                w *= output_scale
            chunks += [w.ravel(), np.zeros(fan_out)]
        return np.concatenate(chunks)


class MLPPolicy:
    def __init__(self, spec: MLPSpec, params: np.ndarray, meta: dict | None = None):
        params = np.asarray(params, dtype=np.float64)
        if params.shape != (spec.n_params,):
            raise ValueError(f"{spec} has {spec.n_params} parameters, got an array of shape {params.shape}")
        self.spec = spec
        self.params = params
        self.meta = dict(meta or {})
        self.layers: list[tuple[np.ndarray, np.ndarray]] = []  # (weights, bias), views into params
        i = 0
        for fan_in, fan_out in spec.shapes:
            w = params[i : i + fan_in * fan_out].reshape(fan_in, fan_out)
            i += fan_in * fan_out
            self.layers.append((w, params[i : i + fan_out]))
            i += fan_out
        self._activation = ACTIVATIONS[spec.activation]

    def logits(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        for w, b in self.layers[:-1]:
            x = self._activation(x @ w + b)
        w, b = self.layers[-1]
        return x @ w + b

    def __call__(self, obs: np.ndarray) -> int:
        return int(np.argmax(self.logits(obs)))

    # ------------------------------------------------------------------ io

    def save(self, path: str | Path) -> None:
        """Writes an .npz; `meta` must be JSON-serializable."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            params=self.params,
            spec=json.dumps(dataclasses.asdict(self.spec)),
            meta=json.dumps(self.meta),
        )

    @classmethod
    def load(cls, path: str | Path) -> MLPPolicy:
        with np.load(path) as data:
            spec = MLPSpec(**json.loads(str(data["spec"])))
            return cls(spec, data["params"], json.loads(str(data["meta"])))
