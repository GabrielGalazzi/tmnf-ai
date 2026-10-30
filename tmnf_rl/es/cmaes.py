"""Separable CMA-ES (Ros & Hansen 2008, "A Simple Modification in CMA-ES
Achieving Linear Time and Space Complexity").

CMA-ES with a diagonal covariance. Full CMA-ES keeps an n x n covariance and
eigendecomposes it; with the ~8k weights of the policy network that is about
0.5 GB and far too slow per generation, so the diagonal variant is the usual
choice for neural networks. The learning rates follow Hansen's tutorial
(arXiv:1604.00772), with the covariance rates scaled by (n + 2) / 3 as in
the paper. Ask/tell interface, maximizes fitness.
"""

from __future__ import annotations

import numpy as np


class SepCMAES:
    name = "sep_cmaes"

    def __init__(
        self, mean: np.ndarray, population: int, sigma: float, seed: int | np.random.SeedSequence | None = 0
    ):
        if population < 4:
            raise ValueError(f"population must be at least 4, got {population}")
        self.mean = np.array(mean, dtype=np.float64)
        self.population = population
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)
        self.generation = 0

        n = self.mean.size
        self.mu = population // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = w / w.sum()
        self.mueff = 1.0 / np.sum(self.weights**2)

        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.damps = 1 + 2 * max(0.0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        cmu = 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff)
        scale = (n + 2) / 3  # a diagonal can be learned this much faster than a full matrix
        self.c1 = min(1.0, c1 * scale)
        self.cmu = min(1.0 - self.c1, cmu * scale)
        self.chi_n = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))  # E||N(0, I)||

        self.diag_c = np.ones(n)
        self.ps = np.zeros(n)
        self.pc = np.zeros(n)
        self._z: np.ndarray | None = None

    @property
    def center(self) -> np.ndarray:
        """The distribution mean, the policy to deploy."""
        return self.mean

    def ask(self) -> np.ndarray:
        """(population, n) candidates mean + sigma * sqrt(C) z."""
        self._z = self.rng.standard_normal((self.population, self.mean.size))
        return self.mean + self.sigma * self._z * np.sqrt(self.diag_c)

    def tell(self, fitness: np.ndarray) -> dict[str, float]:
        """Updates the distribution from the candidates' scores (higher is better)."""
        if self._z is None:
            raise RuntimeError("tell() needs a preceding ask()")
        fitness = np.asarray(fitness, dtype=np.float64)
        if fitness.shape != (self.population,):
            raise ValueError(f"expected {self.population} scores, got shape {fitness.shape}")
        n = self.mean.size
        best = np.argsort(-fitness, kind="stable")[: self.mu]
        d = np.sqrt(self.diag_c)
        z = self._z[best]
        zw = self.weights @ z
        yw = d * zw
        self.mean = self.mean + self.sigma * yw

        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * zw
        ps_norm = float(np.linalg.norm(self.ps))
        hsig = ps_norm / np.sqrt(1 - (1 - self.cs) ** (2 * (self.generation + 1))) < (1.4 + 2 / (n + 1)) * self.chi_n
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw

        c1a = self.c1 * (1 - (1 - hsig) * self.cc * (2 - self.cc))  # makes up for pc when hsig stalls it
        self.diag_c = (
            (1 - c1a - self.cmu) * self.diag_c
            + self.c1 * self.pc**2
            + self.cmu * (self.weights @ (z * d) ** 2)
        )
        self.sigma *= float(np.exp(min(1.0, (self.cs / self.damps) * (ps_norm / self.chi_n - 1))))

        self._z = None
        self.generation += 1
        std = self.sigma * np.sqrt(self.diag_c)
        return {
            "sigma": self.sigma,
            "std_min": float(std.min()),
            "std_max": float(std.max()),
            "center_norm": float(np.linalg.norm(self.mean)),
        }
