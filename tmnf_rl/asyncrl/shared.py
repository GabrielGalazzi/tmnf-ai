"""The actor's latest weights in shared memory: the learner writes them, every rollout worker reads them.

A3C hands an instance new weights after every gradient step, i.e. every few
hundred milliseconds per instance. Sending the road-and-car actor (2 M
float32, 8 MB) through each worker's pipe every time would keep the learner
busy pickling; instead the learner writes them once into a shared block,
with a version number (its update count) and the actor's input
normalization, and a worker copies them out when it starts a job. A lock
keeps a copy from mixing two versions.

Layout: version (int64), has_norm (int64), norm clip (float64), the flat
parameters (the policy's dtype), then norm mean and std (float64 each).

torch-free: the rollout workers use it.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from multiprocessing import shared_memory

import numpy as np

from tmnf_rl.nets.normalization import ObsNorm

_HEADER = 24  # version, has_norm, clip


@dataclass(frozen=True)
class WeightsHandle:
    """What a spawned worker needs to attach to the block (picklable)."""

    name: str
    n_params: int
    dtype: str
    norm_size: int
    lock: object  # multiprocessing lock of the spawn context

    def attach(self) -> SharedWeights:
        return SharedWeights(self.n_params, np.dtype(self.dtype), self.norm_size, self.lock, name=self.name)


class SharedWeights:
    def __init__(self, n_params: int, dtype, norm_size: int, lock=None, name: str | None = None):
        """Creates the block (name None) or attaches to an existing one."""
        self.n_params, self.dtype, self.norm_size = int(n_params), np.dtype(dtype), int(norm_size)
        params_end = _HEADER + self.n_params * self.dtype.itemsize
        norm_start = -(-params_end // 8) * 8  # 8-byte aligned
        size = norm_start + 2 * 8 * self.norm_size
        self._owner = name is None
        self._shm = shared_memory.SharedMemory(name=name, create=self._owner, size=size if self._owner else 0)
        self.lock = lock if lock is not None else mp.get_context("spawn").Lock()
        buf = self._shm.buf
        self._header = np.ndarray(2, dtype=np.int64, buffer=buf, offset=0)
        self._clip = np.ndarray(1, dtype=np.float64, buffer=buf, offset=16)
        self._params = np.ndarray(self.n_params, dtype=self.dtype, buffer=buf, offset=_HEADER)
        self._mean = np.ndarray(self.norm_size, dtype=np.float64, buffer=buf, offset=norm_start)
        self._std = np.ndarray(self.norm_size, dtype=np.float64, buffer=buf, offset=norm_start + 8 * self.norm_size)
        if self._owner:
            self._header[:] = (-1, 0)  # nothing written yet

    @classmethod
    def for_params(cls, params: np.ndarray, norm_size: int) -> SharedWeights:
        return cls(len(params), np.asarray(params).dtype, norm_size)

    def handle(self) -> WeightsHandle:
        return WeightsHandle(self._shm.name, self.n_params, self.dtype.str, self.norm_size, self.lock)

    def write(self, params: np.ndarray, norm: ObsNorm | None, version: int) -> None:
        params = np.asarray(params, dtype=self.dtype)
        if params.shape != (self.n_params,):
            raise ValueError(f"expected {self.n_params} parameters, got {params.shape}")
        if norm is not None and norm.size != self.norm_size:
            raise ValueError(f"expected a normalization of {self.norm_size} inputs, got {norm.size}")
        with self.lock:
            self._params[:] = params
            if norm is not None:
                self._mean[:], self._std[:], self._clip[0] = norm.mean, norm.std, norm.clip
            self._header[:] = (version, norm is not None)

    def read(self) -> tuple[int, np.ndarray, ObsNorm | None]:
        """(version, a copy of the parameters, the normalization or None)."""
        with self.lock:
            version, has_norm = (int(v) for v in self._header)
            if version < 0:
                raise RuntimeError("no weights written to the shared block yet")
            params = self._params.copy()
            norm = ObsNorm(self._mean.copy(), self._std.copy(), float(self._clip[0])) if has_norm else None
        return version, params, norm

    def close(self) -> None:
        if self._shm is None:
            return
        del self._header, self._clip, self._params, self._mean, self._std  # views keep the buffer exported
        self._shm.close()
        if self._owner:
            self._shm.unlink()
        self._shm = None
