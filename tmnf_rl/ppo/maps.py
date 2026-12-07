"""Several maps in one PPO run (Phase 5, Stage 3): instances per map, map slots, and per-map reward scaling.

A run's maps are its config's `maps` (label -> env config), or its single
`env`. Every game instance is given one map, by the config's map_weights
(e.g. {A01: 6, slide: 2} over 8 ports); one learner trains on the mixed
batch. Maps are put on the instances by hand, so in a multi-map run every
instance's env refuses to run on another map than its config's (strict_map).

Every map must give the same observation schema (it does when the configs
agree on the observation settings); a map's slot in the critic's map one-hot
comes from the run's table (map key -> slot), which a transfer carries over
and extends with the new maps.

Reward scaling divides each map's rewards by a running estimate of the
standard deviation of its discounted returns, so that a map with larger
rewards does not dominate the mixed batch. The statistics live in the run's
state (map key -> [count, mean, var]) and so in its checkpoints.

torch-free.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.env.compat import observation_differences

from .collector import Segment

log = logging.getLogger(__name__)

LABEL = re.compile(r"[A-Za-z0-9_.-]+")
REWARD_SCALE_EPS = 1e-8


@dataclass(frozen=True)
class RunMap:
    label: str  # the config's name for it (logs, env_<label>.yaml)
    key: str  # the map's own name (TMNFEnv.map_key): its entry in the map-slot table
    config: EnvConfig  # map_slot set from the table


@dataclass(frozen=True)
class MapPlan:
    maps: tuple[RunMap, ...]  # in the config's order; the first is the primary map (env_config.yaml, best.npz)
    instances: tuple[str, ...]  # the map label of every instance, in the collector's order

    @property
    def multi(self) -> bool:
        return len(self.maps) > 1

    @property
    def primary(self) -> RunMap:
        return self.maps[0]

    def by_label(self, label: str) -> RunMap:
        return next(m for m in self.maps if m.label == label)

    def instances_of(self, label: str) -> list[int]:
        return [k for k, lab in enumerate(self.instances) if lab == label]

    def configs(self, ports: Sequence[int]) -> list[EnvConfig]:
        """Every instance's env config: its map's, on its port; strict about the map in a multi-map run."""
        if len(ports) != len(self.instances):
            raise ValueError(f"{len(ports)} ports for {len(self.instances)} instances")
        return [self.by_label(lab).config.replace(port=port, strict_map=self.multi or self.by_label(lab).config.strict_map)
                for lab, port in zip(self.instances, ports)]


def check_label(label: str) -> None:
    if not LABEL.fullmatch(label):
        raise ValueError(f"map label {label!r}: use letters, digits, '_', '.' or '-' (it names env_<label>.yaml)")


def allocate(labels: Sequence[str], weights: dict, n_instances: int) -> list[str]:
    """Every instance's map: in proportion to the weights (default 1 each), each map at least one instance.

    Largest remainder; instances are handed out in the labels' order, so {A01: 6, slide: 2} over 8 ports
    gives the first 6 to A01 and the last 2 to slide.
    """
    if n_instances < len(labels):
        raise ValueError(f"{len(labels)} maps need at least as many game instances, got {n_instances}")
    w = np.array([float(weights.get(label, 1.0)) for label in labels])
    if (w <= 0).any():
        raise ValueError(f"map weights must be positive, got {dict(zip(labels, w))}")
    quota = w / w.sum() * n_instances
    counts = np.maximum(1, np.floor(quota)).astype(int)
    while counts.sum() > n_instances:  # the minimum of one pushed it over: take from the most over quota
        over = np.where(counts > 1, counts - quota, -np.inf)
        counts[int(np.argmax(over))] -= 1
    while counts.sum() < n_instances:  # largest remainder
        counts[int(np.argmax(quota - counts))] += 1
    return [label for label, c in zip(labels, counts) for _ in range(c)]


def assign_slots(keys: Sequence[str], slots: dict, max_maps: int) -> dict:
    """The map-slot table with every key in it: known maps keep their slot, new ones take the lowest free one."""
    table = dict(slots)
    for key in keys:
        if key in table:
            continue
        free = [s for s in range(max_maps) if s not in table.values()]
        if not free:
            raise ValueError(f"no free map slot for {key!r}: all {max_maps} (max_maps) are taken by {sorted(table)}")
        table[key] = free[0]
    return table


def build_plan(map_configs: dict, weights: dict, n_instances: int, slots: dict) -> tuple[MapPlan, dict]:
    """The run's maps (schemas checked) and the instance allocation; returns the plan and the slot table."""
    for label in map_configs:
        check_label(label)
    envs = {label: TMNFEnv(cfg) for label, cfg in map_configs.items()}  # loads lines and walls, does not connect
    labels = list(map_configs)
    first = envs[labels[0]]
    for label in labels[1:]:
        env = envs[label]
        if env.schema != first.schema:
            raise ValueError(
                f"map {label!r} gives another observation schema than {labels[0]!r}: every map must give the same "
                f"inputs (observation, road_points, action_history, max_maps, actions, include_car_dynamics, ...)\n"
                f"{labels[0]}: {first.schema.as_list()}\n{label}: {env.schema.as_list()}"
            )
        other = [d for d in observation_differences(first.cfg, env.cfg) if not d.startswith(("centerline", "walls"))]
        if other:
            log.warning("map %s builds its inputs with other settings than %s (same schema): %s", label, labels[0],
                        "; ".join(other))
    keys = {label: envs[label].map_key for label in labels}
    if len(set(keys.values())) < len(keys):
        log.warning("two map labels share a map (%s): they also share its slot and reward scale", keys)
    table = assign_slots(list(keys.values()), slots, first.cfg.max_maps)
    maps = tuple(RunMap(label, keys[label], map_configs[label].replace(map_slot=table[keys[label]])) for label in labels)
    return MapPlan(maps, tuple(allocate(labels, weights, n_instances))), table


# ---------------------------------------------------------------------- reward scaling


class RewardScaler:
    """Per map, rewards / std of the discounted return (running statistics over all of the map's instances).

    `stats` is the run state's dict (map key -> [count, mean, var]), updated in place, so checkpoints carry
    it. The running discounted return of each instance carries over from one segment to the next and
    restarts with every episode (Segment.starts, and after an episode's end).
    """

    def __init__(self, gamma: float, stats: dict):
        self.gamma = gamma
        self.stats = stats
        self._returns: dict[int, float] = {}

    def scale(self, segments: Sequence[Segment], keys: Sequence[str]) -> tuple[list[Segment], dict[str, float]]:
        """The segments with scaled rewards (instance k's map key is keys[k]), after merging them into the
        statistics; returns them and every map's scale (1 / std)."""
        samples: dict[str, list[np.ndarray]] = {}
        for k, (seg, key) in enumerate(zip(segments, keys)):
            ret = self._returns.get(k, 0.0)
            out = np.empty(len(seg))
            for t in range(len(seg)):
                if seg.starts is not None and seg.starts[t]:
                    ret = 0.0
                ret = self.gamma * ret + seg.rewards[t]
                out[t] = ret
                if seg.terminated[t] or seg.truncated[t]:
                    ret = 0.0
            self._returns[k] = ret
            samples.setdefault(key, []).append(out)
        for key, values in samples.items():
            self._merge(key, np.concatenate(values))
        scales = {key: self.scale_of(key) for key in set(keys)}
        return [dataclasses.replace(seg, rewards=seg.rewards * scales[key]) for seg, key in zip(segments, keys)], scales

    def scale_of(self, key: str) -> float:
        count, _, var = self.stats.get(key, (0, 0.0, 1.0))
        return 1.0 / math.sqrt(var + REWARD_SCALE_EPS) if count > 1 else 1.0

    def _merge(self, key: str, x: np.ndarray) -> None:
        count, mean, var = self.stats.get(key, (0, 0.0, 1.0))
        n, b_mean, b_var = len(x), float(x.mean()), float(x.var())
        total = count + n
        delta = b_mean - mean
        mean += delta * n / total
        var = (var * count + b_var * n + delta**2 * count * n / total) / total
        self.stats[key] = [int(total), float(mean), float(var)]
