"""Observation vector (plan section 1), every entry scaled to roughly [-1, 1].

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
"""

from __future__ import annotations

import numpy as np

from .actions import BINARY, ActionSet
from .centerline import Centerline, Projection
from .geometry import heading_2d, left_of, to_car_2d, world_to_local, xz
from .state import CarState
from .walls import WallMap

VELOCITY_SCALE = 100.0  # m/s (360 km/h)
ANGULAR_SPEED_SCALE = np.pi  # rad/s, yaw_rate and angular_velocity
GEAR_SCALE = 5.0
OBS_CLIP = 5.0
WORLD_UP = np.array([0.0, 1.0, 0.0])


class ObservationBuilder:
    def __init__(
        self,
        centerline: Centerline,
        lookahead_m: tuple[float, ...],
        max_center_distance_m: float,
        include_progress: bool,
        walls: WallMap | None = None,
        ray_max_m: float = 50.0,
        include_car_dynamics: bool = False,
        actions: ActionSet = BINARY,
    ):
        self.centerline = centerline
        self.lookahead_m = np.asarray(lookahead_m, dtype=np.float64)
        self.lookahead_scale = float(self.lookahead_m.max())
        self.center_scale = max_center_distance_m
        self.include_progress = include_progress
        self.walls = walls
        self.ray_max_m = ray_max_m
        self.include_car_dynamics = include_car_dynamics
        self.actions = actions

        sizes = {
            "wheel_contact": 4,
            "wheel_sliding": 4,
            "track_angle": 2,
            "velocity": 3,
            "yaw_rate": 1,
            "tilt": 3,
            "angular_velocity": 3,
            "gear": 1,
            "turning_rate": 1,
            "center_offset": 1,
            "lookahead": 2 * len(self.lookahead_m),
            "rays": 4,
            "prev_action": actions.feature_size,
        }
        if not include_car_dynamics:
            for name in ("tilt", "angular_velocity", "gear", "turning_rate"):
                del sizes[name]
        if walls is None:
            del sizes["rays"]
        if include_progress:
            sizes["progress"] = 1
        self.layout: dict[str, slice] = {}
        start = 0
        for name, n in sizes.items():
            self.layout[name] = slice(start, start + n)
            start += n
        self.size = start

    def build(self, state: CarState, proj: Projection, prev_action: int) -> np.ndarray:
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
            left, up, forward = world_to_local(state.rotation, WORLD_UP)
            obs[L["tilt"]] = (forward, left, up)
            left, up, forward = world_to_local(state.rotation, state.angular_speed)
            obs[L["angular_velocity"]] = np.array([forward, left, up]) / ANGULAR_SPEED_SCALE
            obs[L["gear"]] = state.gear / GEAR_SCALE
            obs[L["turning_rate"]] = state.turning_rate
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

    def lookahead_points(self, obs: np.ndarray) -> np.ndarray:
        """(K, 2) lookahead points in metres, (forward, left), from an observation."""
        return obs[self.layout["lookahead"]].reshape(-1, 2) * self.lookahead_scale

    def forward_speed(self, obs: np.ndarray) -> float:
        """Forward speed in m/s from an observation."""
        return float(obs[self.layout["velocity"]][0] * VELOCITY_SCALE)
