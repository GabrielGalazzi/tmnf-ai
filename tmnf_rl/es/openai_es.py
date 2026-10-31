"""OpenAI-ES (Salimans et al. 2017, "Evolution Strategies as a Scalable
Alternative to Reinforcement Learning").

Each generation samples population/2 Gaussian directions and evaluates both
signs (mirrored sampling), turns the scores into centered ranks so that only
their order matters, and feeds the resulting gradient estimate to Adam.
Ask/tell interface, maximizes fitness.
"""

from __future__ import annotations

import numpy as np


def centered_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks scaled to [-0.5, 0.5]; tied values share their average rank.

    Averaging ties matters here: early on many candidates stall in the same
    way and score exactly the same, and arbitrary ranks among them would
    push the search in a random direction.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    n = len(x)
    if n < 2:
        return np.zeros(n)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(n)
    ranks[order] = np.arange(n, dtype=np.float64)
    _, first, counts = np.unique(x[order], return_index=True, return_counts=True)
    for start, count in zip(first, counts):
        if count > 1:
            ranks[order[start : start + count]] = start + (count - 1) / 2
    return ranks / (n - 1) - 0.5


class Adam:
    """Adam on a flat parameter vector; step() returns the update for a gradient to descend."""

    def __init__(self, n: int, learning_rate: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.learning_rate = learning_rate
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = np.zeros(n)
        self.v = np.zeros(n)
        self.t = 0

    def step(self, grad: np.ndarray) -> np.ndarray:
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad**2
        a = self.learning_rate * np.sqrt(1 - self.beta2**self.t) / (1 - self.beta1**self.t)
        return -a * self.m / (np.sqrt(self.v) + self.eps)


class OpenAIES:
    name = "openai_es"

    def __init__(
        self,
        theta: np.ndarray,
        population: int,
        sigma: float,
        learning_rate: float,
        weight_decay: float = 0.0,
        seed: int | np.random.SeedSequence | None = 0,
    ):
        if population < 2 or population % 2:
            raise ValueError(f"population must be even (mirrored pairs), got {population}")
        self.theta = np.array(theta, dtype=np.float64)
        self.population = population
        self.sigma = sigma
        self.weight_decay = weight_decay
        self.optimizer = Adam(self.theta.size, learning_rate)
        self.rng = np.random.default_rng(seed)
        self.generation = 0
        self._eps: np.ndarray | None = None

    @property
    def center(self) -> np.ndarray:
        """The unperturbed parameters, the policy to deploy."""
        return self.theta

    def ask(self) -> np.ndarray:
        """(population, n) candidates: theta + sigma * eps for the first half, - for the second."""
        half = self.rng.standard_normal((self.population // 2, self.theta.size))
        self._eps = np.concatenate([half, -half])
        return self.theta + self.sigma * self._eps

    def tell(self, fitness: np.ndarray) -> dict[str, float]:
        """Updates theta from the candidates' scores (higher is better)."""
        if self._eps is None:
            raise RuntimeError("tell() needs a preceding ask()")
        fitness = np.asarray(fitness, dtype=np.float64)
        if fitness.shape != (self.population,):
            raise ValueError(f"expected {self.population} scores, got shape {fitness.shape}")
        grad = centered_ranks(fitness) @ self._eps / (self.population * self.sigma)
        step = self.optimizer.step(-grad + self.weight_decay * self.theta)
        self.theta = self.theta + step
        self._eps = None
        self.generation += 1
        return {
            "sigma": self.sigma,
            "grad_norm": float(np.linalg.norm(grad)),
            "step_norm": float(np.linalg.norm(step)),
            "center_norm": float(np.linalg.norm(self.theta)),
        }
