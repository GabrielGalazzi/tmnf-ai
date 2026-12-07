"""Hand-written baseline: steer toward a lookahead point, slow down for corners.

It reads nothing but the observation vector, so a lap with this controller
also shows that the observation carries enough information to drive.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .observation import ObservationBuilder


@dataclass
class PursuitController:
    builder: ObservationBuilder
    deadband_rad: float = 0.04
    lookahead_base_m: float = 8.0
    lookahead_per_mps: float = 0.5
    max_speed_mps: float = 80.0
    corner_speed_mps: float = 22.0  # target speed for a 90 degree corner
    brake_margin_mps: float = 8.0
    corner_horizon_s: float = 1.5

    def __call__(self, obs: np.ndarray) -> int:
        speed = self.builder.forward_speed(obs)
        points = self.builder.lookahead_points(obs)
        dists = self.builder.lookahead_distances

        target = np.clip(self.lookahead_base_m + self.lookahead_per_mps * speed, dists[0], dists[-1])
        fwd, left = points[np.argmin(np.abs(dists - target))]
        alpha = np.arctan2(left, fwd)
        if alpha > self.deadband_rad:
            steer = "left"
        elif alpha < -self.deadband_rad:
            steer = "right"
        else:
            steer = "straight"

        horizon = dists <= max(20.0, speed * self.corner_horizon_s)
        bend = np.max(np.abs(np.arctan2(points[horizon, 1], points[horizon, 0])))
        severity = np.clip(bend / (np.pi / 2), 0.0, 1.0)
        limit = self.max_speed_mps - (self.max_speed_mps - self.corner_speed_mps) * severity
        if speed > limit + self.brake_margin_mps:
            throttle = "brake"
        elif speed > limit:
            throttle = "coast"
        else:
            throttle = "accelerate"
        return self.builder.actions.index(steer, throttle)  # full lock with analog steering too
