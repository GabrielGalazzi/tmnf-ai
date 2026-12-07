"""The road tensor: center-line points ahead of the car, with the line's shape and the walls there.

For a car at progress s, point j (j = 0 .. road_points - 1) is the center
line at s + (j + 1) * road_spacing_m, so 32 points 7 m apart reach 224 m
ahead. Each point has the 8 features of tmnf_rl.env.schema.ROAD_FEATURES:

1-3. offset from the car to the point in the car frame (forward, left, up),
     divided by the road's extent (road_points * road_spacing_m). The full
     3D car frame: on a ramp or in the air the points move with the car.
4-5. sin and cos of the line's horizontal heading at the point relative to
     the car's heading (+ = the line heads to the car's left).
6.   signed curvature of the line (+ = turning left), in rad/m averaged
     over curvature_window_m centered on the point (the heading change
     across the window over its length), times 10 m. The line is a racing
     line sampled every 0.5 m, so the raw point-to-point curvature is noise.
7-8. perpendicular distance from the point to the wall on the line's left
     and on its right, from the wall map, at most ray_max_m, divided by it.
     A point off the modeled floor reads 0 on both sides.

The heading, curvature and wall distances depend only on the line, so they
are computed once per line point when the env loads, and each step only
interpolates them at the 32 arc lengths. Past the end of the line the
points continue straight (Centerline.point_at), with curvature 0 and the
last point's wall distances.
"""

from __future__ import annotations

import numpy as np

from .centerline import Centerline
from .geometry import heading_2d, left_of, normalize, world_to_local, xz
from .schema import ROAD_FEATURES
from .state import CarState
from .walls import WallMap

CURVATURE_SCALE = 10.0  # m: curvature (rad/m) x 10, so a 40 m radius reads 0.25
_REF = np.array([0.0, 1.0])  # (x, z) direction of heading angle 0 (+z)


def heading_angle(direction: np.ndarray) -> np.ndarray:
    """Angle of (x, z) direction(s) from +z, positive toward the left (geometry.left_of)."""
    d = np.asarray(direction, dtype=np.float64)
    return np.arctan2(d @ left_of(_REF), d @ _REF)


class RoadTensor:
    def __init__(
        self,
        centerline: Centerline,
        walls: WallMap,
        points: int = 32,
        spacing_m: float = 7.0,
        curvature_window_m: float = 5.0,
        ray_max_m: float = 50.0,
    ):
        if points < 1 or spacing_m <= 0 or curvature_window_m <= 0:
            raise ValueError("road_points, road_spacing_m and curvature_window_m must be positive")
        self.centerline = centerline
        self.points = points
        self.spacing_m = spacing_m
        self.extent_m = points * spacing_m
        self.offsets_m = spacing_m * np.arange(1, points + 1)
        self.ray_max_m = ray_max_m

        line = centerline
        # Unwrapped heading of every segment, then of every point (mean of the segments around it).
        seg_heading = np.unwrap(heading_angle(normalize(xz(np.diff(line.points, axis=0)))))
        self.heading = np.concatenate([[seg_heading[0]], (seg_heading[:-1] + seg_heading[1:]) / 2, [seg_heading[-1]]])
        half = curvature_window_m / 2
        self.curvature = (self._heading_at(line.s + half) - self._heading_at(line.s - half)) / curvature_window_m

        tangents = np.stack([np.sin(self.heading), np.cos(self.heading)], axis=1) @ np.stack([left_of(_REF), _REF])
        normals = left_of(tangents)
        origins = xz(line.points)
        n = len(origins)
        dist = walls.cast(np.concatenate([origins, origins]), np.concatenate([normals, -normals]), ray_max_m)
        self.wall_left, self.wall_right = dist[:n], dist[n:]

    def _heading_at(self, s: np.ndarray) -> np.ndarray:
        return np.interp(s, self.centerline.s, self.heading)  # constant past both ends

    def features(self, state: CarState, s: float) -> np.ndarray:
        """(points, 8) road tensor for a car whose projection on the line is at arc length s."""
        q = s + self.offsets_m
        out = np.empty((self.points, len(ROAD_FEATURES)))
        ahead = self.centerline.point_at(q)
        left, up, forward = world_to_local(state.rotation, (ahead - state.position).T)
        out[:, 0], out[:, 1], out[:, 2] = forward, left, up
        out[:, :3] /= self.extent_m
        relative = self._heading_at(q) - heading_angle(heading_2d(state.rotation))
        out[:, 3], out[:, 4] = np.sin(relative), np.cos(relative)
        out[:, 5] = np.interp(q, self.centerline.s, self.curvature, right=0.0) * CURVATURE_SCALE
        out[:, 6] = np.interp(q, self.centerline.s, self.wall_left) / self.ray_max_m
        out[:, 7] = np.interp(q, self.centerline.s, self.wall_right) / self.ray_max_m
        return out
