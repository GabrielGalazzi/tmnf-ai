"""Observation vector, filled by name from the schema (tmnf_rl.env.schema), every entry scaled to roughly [-1, 1].

Legacy schema (EnvConfig.observation "legacy", Phases 1-4):

| block          | dims        | content                                            |
|----------------|-------------|----------------------------------------------------|
| wheel_contact  | 4           | ground contact per wheel (FL, FR, BL, BR)          |
| wheel_sliding  | 4           | sliding per wheel                                  |
| track_angle    | 2           | sin/cos of the car heading relative to the track   |
| velocity       | 3           | forward, left, up speed in the car frame           |
| yaw_rate       | 1           | rotation about the vertical axis                   |
| tilt           | 0 or 3      | world up in the car frame (forward, left, up): pitch and roll |
| angular_velocity | 0 or 3    | rotation rate about the car's forward, left, up axes |
| gear           | 0 or 1      | engine gear / 5                                    |
| turning_rate   | 0 or 1      | the game's TurningRate (steering as applied)       |
| center_offset  | 1           | signed distance to the center line, + = left       |
| lookahead      | 2 x K       | next center-line points as (forward, left) in car frame |
| rays           | 0 or 4      | wall distance 45 degrees outward from each wheel / ray_max_m (walls.py) |
| prev_action    | 9 or 4      | one-hot; with analog steering: steering (-1 full left .. +1 full right), throttle one-hot |
| progress       | 0 or 1      | fraction of the track done (Phase 1 only)          |

Road schema ("road"): see schema._road for the list. Car features in the car
frame, the last action_history actions, the road tensor (tmnf_rl.env.road)
and the critic's privileged inputs (progress, map one-hot) at the end.
`python -m tmnf_rl.tools.train_seeded` prints the schema at the start of a run.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from typing import TYPE_CHECKING

from .actions import THROTTLES, ActionSet
from .centerline import Centerline, Projection
from .geometry import heading_2d, left_of, to_car_2d, world_to_local, xz
from .road import RoadTensor
from .schema import schema_for
from .state import CarState
from .walls import WallMap

if TYPE_CHECKING:
    from .config import EnvConfig

VELOCITY_SCALE = 100.0  # m/s (360 km/h)
ANGULAR_SPEED_SCALE = np.pi  # rad/s, yaw_rate and angular_velocity
GEAR_SCALE = 5.0
ACCEL_SCALE = 20.0  # m/s^2, accel_forward
OBS_CLIP = 5.0
WORLD_UP = np.array([0.0, 1.0, 0.0])


class ObservationBuilder:
    def __init__(
        self,
        cfg: EnvConfig,
        centerline: Centerline,
        walls: WallMap | None = None,
        road: RoadTensor | None = None,
    ):
        self.centerline = centerline
        self.lookahead_m = np.asarray(cfg.lookahead_m, dtype=np.float64)
        self.lookahead_scale = float(self.lookahead_m.max())
        self.center_scale = cfg.max_center_distance_m
        self.include_progress = cfg.include_progress
        self.walls = walls
        self.ray_max_m = cfg.ray_max_m
        self.include_car_dynamics = cfg.include_car_dynamics
        self.actions: ActionSet = cfg.actions
        self.road = road
        self.map_slot = cfg.map_slot
        self.action_history = cfg.action_history
        self.schema = schema_for(cfg)
        self.layout: dict[str, slice] = self.schema.layout
        self.size = self.schema.size
        if self.schema.name == "road" and (road is None or walls is None):
            raise ValueError("the road observation needs a wall map (EnvConfig.walls) for its rays and road tensor")

    def build(
        self,
        state: CarState,
        proj: Projection,
        prev_action: int,
        history: Sequence[int] | None = None,
        accel_forward: float = 0.0,
    ) -> np.ndarray:
        """The observation; history = the last actions, newest first (default: prev_action only),
        accel_forward = change of forward velocity since the last step, m/s^2 (road schema)."""
        if self.schema.name == "road":
            return self._build_road(state, proj, history or (prev_action,), accel_forward)
        obs = np.zeros(self.size, dtype=np.float32)
        L = self.layout

        obs[L["wheel_contact"]] = state.wheel_contact
        obs[L["wheel_sliding"]] = state.wheel_sliding

        heading = heading_2d(state.rotation)
        obs[L["track_angle"]] = (heading @ left_of(proj.tangent), heading @ proj.tangent)

        left, up, forward = world_to_local(state.rotation, state.linear_speed)
        obs[L["velocity"]] = np.array([forward, left, up]) / VELOCITY_SCALE
        obs[L["yaw_rate"]] = state.angular_speed[1] / ANGULAR_SPEED_SCALE
        if self.include_car_dynamics:
            self._car_dynamics(obs, state)
        obs[L["center_offset"]] = proj.lateral / self.center_scale

        ahead = self.centerline.point_at(proj.s + self.lookahead_m)
        local = to_car_2d(xz(ahead), xz(state.position), heading)
        obs[L["lookahead"]] = local.ravel() / self.lookahead_scale
        if self.walls is not None:
            obs[L["rays"]] = self.walls.wheel_rays(state.position, heading, self.ray_max_m) / self.ray_max_m

        obs[L["prev_action"]] = self.actions.features(prev_action)
        if self.include_progress:
            obs[L["progress"]] = proj.s / self.centerline.length

        return np.clip(obs, -OBS_CLIP, OBS_CLIP)

    def _car_dynamics(self, obs: np.ndarray, state: CarState) -> None:
        L = self.layout
        left, up, forward = world_to_local(state.rotation, WORLD_UP)
        obs[L["tilt"]] = (forward, left, up)
        if self.include_car_dynamics:
            left, up, forward = world_to_local(state.rotation, state.angular_speed)
            obs[L["angular_velocity"]] = np.array([forward, left, up]) / ANGULAR_SPEED_SCALE
            obs[L["gear"]] = state.gear / GEAR_SCALE
            obs[L["turning_rate"]] = state.turning_rate

    def _build_road(
        self, state: CarState, proj: Projection, history: Sequence[int], accel_forward: float
    ) -> np.ndarray:
        obs = np.zeros(self.size, dtype=np.float32)
        L = self.layout

        heading = heading_2d(state.rotation)
        left, up, forward = world_to_local(state.rotation, state.linear_speed)
        obs[L["speed"]] = state.speed / VELOCITY_SCALE
        obs[L["velocity"]] = np.array([forward, left, up]) / VELOCITY_SCALE
        obs[L["accel_forward"]] = accel_forward / ACCEL_SCALE
        obs[L["yaw_rate"]] = state.angular_speed[1] / ANGULAR_SPEED_SCALE
        obs[L["track_angle"]] = (heading @ left_of(proj.tangent), heading @ proj.tangent)
        obs[L["center_offset"]] = proj.lateral / self.center_scale
        self._car_dynamics(obs, state)  # tilt always, the rest with include_car_dynamics
        obs[L["wheel_contact"]] = state.wheel_contact
        obs[L["wheel_sliding"]] = state.wheel_sliding
        obs[L["rays"]] = self.walls.wheel_rays(state.position, heading, self.ray_max_m) / self.ray_max_m

        k = self.action_history
        recent = list(history[:k]) + [self.actions.no_op] * (k - len(history))
        if self.actions.analog:
            obs[L["action_steer"]] = [self.actions.steer(a) for a in recent]
            throttle = np.zeros((k, len(THROTTLES)), dtype=np.float32)
            throttle[np.arange(k), [a % len(THROTTLES) for a in recent]] = 1.0
            obs[L["action_throttle"]] = throttle.ravel()
        else:
            onehot = np.zeros((k, self.actions.n), dtype=np.float32)
            onehot[np.arange(k), recent] = 1.0
            obs[L["action"]] = onehot.ravel()

        obs[L["road"]] = self.road.features(state, proj.s).ravel()
        obs[L["progress"]] = proj.s / self.centerline.length
        obs[L["map"].start + self.map_slot] = 1.0
        return np.clip(obs, -OBS_CLIP, OBS_CLIP)

    # ------------------------------------------------------------------ for the hand-written controller

    @property
    def lookahead_distances(self) -> np.ndarray:
        """Distances ahead along the line of the points lookahead_points returns, metres."""
        return self.road.offsets_m if self.schema.name == "road" else self.lookahead_m

    def lookahead_points(self, obs: np.ndarray) -> np.ndarray:
        """(K, 2) lookahead points in metres, (forward, left), from an observation."""
        if self.schema.name == "road":
            return self.road_tensor(obs)[:, :2] * self.road.extent_m
        return obs[self.layout["lookahead"]].reshape(-1, 2) * self.lookahead_scale

    def road_tensor(self, obs: np.ndarray) -> np.ndarray:
        """(road_points, 8) road tensor of an observation (road schema)."""
        return obs[..., self.layout["road"]].reshape(*obs.shape[:-1], self.schema.road_points, -1)

    def forward_speed(self, obs: np.ndarray) -> float:
        """Forward speed in m/s from an observation."""
        return float(obs[self.layout["velocity"]][0] * VELOCITY_SCALE)

