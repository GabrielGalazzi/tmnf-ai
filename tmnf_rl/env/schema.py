"""The observation schema: every input's name, position, size and kind, in one place.

schema_for(cfg) is the only definition of what the observation vector holds
and in which order; ObservationBuilder fills it by name, the networks split
it by group and the normalization reads the kinds. It depends on EnvConfig
fields only (never on the map), so every map gives the same schema.

Two schemas (EnvConfig.observation):

- "legacy": the Phase 1-4 vector (see tmnf_rl.env.observation), unchanged.
- "road": car features in the car frame, the last `action_history` actions,
  a road tensor of `road_points` center-line points ahead, and, last, the
  critic's privileged inputs (progress and a map one-hot), which the actor
  never sees.

Groups: "car" and "road" are the actor's inputs; "privileged" features come
last, so the actor's input is a prefix of the observation (actor_size) and
the critic's is the whole vector.

Kinds: "continuous" inputs are normalized by running statistics (when the
trainer turns that on); "binary" and "onehot" inputs are left as they are.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CONTINUOUS, BINARY, ONEHOT = "continuous", "binary", "onehot"
CAR, ROAD, PRIVILEGED = "car", "road", "privileged"

OBSERVATIONS = ("legacy", "road")

# Per road point, in this order, all in the car frame (see tmnf_rl.env.road)
ROAD_FEATURES = (
    "forward",  # offset to the point along the car's nose / road extent
    "left",  # offset to its left / road extent
    "up",  # offset along its roof / road extent
    "heading_sin",  # the line's heading at the point relative to the car's, + = toward the car's left
    "heading_cos",
    "curvature",  # signed (+ = turning left), smoothed over curvature_window_m, x 10 m
    "wall_left",  # perpendicular distance from the point to the wall on the line's left / ray_max_m
    "wall_right",  # and on its right
)


@dataclass(frozen=True)
class Feature:
    name: str
    size: int
    kind: str  # CONTINUOUS, BINARY or ONEHOT
    group: str  # CAR, ROAD or PRIVILEGED
    note: str = ""
    entry_kinds: tuple[str, ...] = ()  # per entry, when they differ (the legacy analog prev_action)

    @property
    def kinds(self) -> tuple[str, ...]:
        return self.entry_kinds or (self.kind,) * self.size


@dataclass(frozen=True)
class ObservationSchema:
    name: str  # "legacy" or "road"
    features: tuple[Feature, ...]
    road_points: int = 0  # the road tensor: (road_points, len(ROAD_FEATURES)), point-major in the vector

    def __post_init__(self):
        groups = [f.group for f in self.features]
        if PRIVILEGED in groups and any(g != PRIVILEGED for g in groups[groups.index(PRIVILEGED):]):
            raise ValueError("privileged features must come last: the actor's input is a prefix of the observation")

    @property
    def layout(self) -> dict[str, slice]:
        out, start = {}, 0
        for f in self.features:
            out[f.name] = slice(start, start + f.size)
            start += f.size
        return out

    @property
    def size(self) -> int:
        return sum(f.size for f in self.features)

    @property
    def actor_size(self) -> int:
        """The actor's inputs: everything before the privileged features."""
        return sum(f.size for f in self.features if f.group != PRIVILEGED)

    @property
    def car_size(self) -> int:
        return sum(f.size for f in self.features if f.group == CAR)

    @property
    def road_slice(self) -> slice | None:
        return self.layout.get("road")

    def kinds(self) -> np.ndarray:
        """The kind of every entry of the vector, (size,) of str."""
        return np.array([k for f in self.features for k in f.kinds], dtype=object)

    def continuous_mask(self) -> np.ndarray:
        return self.kinds() == CONTINUOUS

    def norm_slots(self, share_road: bool) -> np.ndarray:
        """Statistics slot of every entry for the running normalization, -1 = not normalized.

        Every continuous entry has its own slot, except that with share_road the road tensor's
        entries share one slot per road feature (pooled over the points), as its convolution
        shares weights over the points.
        """
        slots = np.full(self.size, -1, dtype=np.int64)
        layout, n = self.layout, 0
        for f in self.features:
            sl = layout[f.name]
            if f.name == "road" and share_road:
                k = len(ROAD_FEATURES)
                slots[sl] = n + np.tile(np.arange(k), self.road_points)
                n += k
                continue
            for i, kind in enumerate(f.kinds):
                if kind == CONTINUOUS:
                    slots[sl.start + i] = n
                    n += 1
        return slots

    def as_list(self) -> list[list]:
        """[name, size, kind, group] per feature, for JSON (checkpoint meta)."""
        return [[f.name, f.size, "/".join(f.entry_kinds) or f.kind, f.group] for f in self.features]

    def describe(self) -> str:
        """The schema as a table, printed at the start of a run."""
        layout = self.layout
        rows = [("index", "name", "size", "kind", "group", "")]
        for f in self.features:
            sl = layout[f.name]
            kind = "/".join(f.entry_kinds) if f.entry_kinds else f.kind
            rows.append((f"{sl.start}-{sl.stop - 1}", f.name, str(f.size), kind, f.group, f.note))
        widths = [max(len(r[i]) for r in rows) for i in range(5)]
        lines = [f"observation schema '{self.name}': {self.size} inputs, {self.actor_size} for the actor"]
        lines += ["  " + "  ".join(c.ljust(w) for c, w in zip(r[:5], widths)) + (f"  {r[5]}" if r[5] else "") for r in rows]
        if self.road_points:
            lines.append(f"  road tensor: {self.road_points} points x {len(ROAD_FEATURES)} features, point-major: "
                         + ", ".join(ROAD_FEATURES))
        return "\n".join(line.rstrip() for line in lines)


def schema_for(cfg) -> ObservationSchema:
    """The observation schema of an EnvConfig: the single definition of the observation vector."""
    actions = cfg.actions
    if cfg.observation == "legacy":
        return _legacy(cfg, actions)
    return _road(cfg, actions)


def _legacy(cfg, actions) -> ObservationSchema:
    f = [
        Feature("wheel_contact", 4, BINARY, CAR),
        Feature("wheel_sliding", 4, BINARY, CAR),
        Feature("track_angle", 2, CONTINUOUS, CAR),
        Feature("velocity", 3, CONTINUOUS, CAR),
        Feature("yaw_rate", 1, CONTINUOUS, CAR),
    ]
    if cfg.include_car_dynamics:
        f += [
            Feature("tilt", 3, CONTINUOUS, CAR),
            Feature("angular_velocity", 3, CONTINUOUS, CAR),
            Feature("gear", 1, CONTINUOUS, CAR),
            Feature("turning_rate", 1, CONTINUOUS, CAR),
        ]
    f += [
        Feature("center_offset", 1, CONTINUOUS, CAR),
        Feature("lookahead", 2 * len(cfg.lookahead_m), CONTINUOUS, CAR),
    ]
    if cfg.walls is not None:
        f.append(Feature("rays", 4, CONTINUOUS, CAR))
    if actions.analog:  # steering fraction, then a throttle one-hot
        f.append(Feature("prev_action", 4, ONEHOT, CAR, entry_kinds=(CONTINUOUS, ONEHOT, ONEHOT, ONEHOT)))
    else:
        f.append(Feature("prev_action", actions.n, ONEHOT, CAR))
    if cfg.include_progress:
        f.append(Feature("progress", 1, CONTINUOUS, CAR))  # the actor's input in the legacy schema
    return ObservationSchema("legacy", tuple(f))


def _road(cfg, actions) -> ObservationSchema:
    k = cfg.action_history
    f = [
        Feature("speed", 1, CONTINUOUS, CAR, "|velocity| / 100 m/s"),
        Feature("velocity", 3, CONTINUOUS, CAR, "forward, left, up in the car frame / 100 m/s"),
        Feature("accel_forward", 1, CONTINUOUS, CAR, "change of forward velocity since the last step / 20 m/s^2"),
        Feature("yaw_rate", 1, CONTINUOUS, CAR, "rad/s / pi, + = turning left"),
        Feature("track_angle", 2, CONTINUOUS, CAR, "sin, cos of the car's heading left of the line"),
        Feature("center_offset", 1, CONTINUOUS, CAR, "signed distance to the line, + = left / max_center_distance_m"),
        Feature("tilt", 3, CONTINUOUS, CAR, "world up in the car frame (forward, left, up): pitch and roll"),
    ]
    if cfg.include_car_dynamics:
        f += [
            Feature("angular_velocity", 3, CONTINUOUS, CAR, "about forward, left, up / pi"),
            Feature("gear", 1, CONTINUOUS, CAR, "gear / 5"),
            Feature("turning_rate", 1, CONTINUOUS, CAR, "the game's TurningRate"),
        ]
    f += [
        Feature("wheel_contact", 4, BINARY, CAR, "FL, FR, BL, BR"),
        Feature("wheel_sliding", 4, BINARY, CAR, "FL, FR, BL, BR"),
        Feature("rays", 4, CONTINUOUS, CAR, "wall distance 45 degrees out from each wheel / ray_max_m"),
    ]
    if actions.analog:
        f += [
            Feature("action_steer", k, CONTINUOUS, CAR, f"last {k} steering fractions, newest first, + = right"),
            Feature("action_throttle", 3 * k, ONEHOT, CAR, f"last {k} throttles one-hot (accelerate, coast, brake)"),
        ]
    else:
        f.append(Feature("action", actions.n * k, ONEHOT, CAR, f"last {k} actions one-hot, newest first"))
    f += [
        Feature("road", cfg.road_points * len(ROAD_FEATURES), CONTINUOUS, ROAD,
                f"{cfg.road_points} points every {cfg.road_spacing_m:g} m ahead"),
        Feature("progress", 1, CONTINUOUS, PRIVILEGED, "fraction of the line done (critic only)"),
        Feature("map", cfg.max_maps, ONEHOT, PRIVILEGED, "map slot one-hot (critic only)"),
    ]
    return ObservationSchema("road", tuple(f), road_points=cfg.road_points)
