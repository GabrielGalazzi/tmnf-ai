"""Frame conventions.

World: y is up, the track plane is (x, z). 2D vectors in this package are
(x, z) pairs.

Car: the plugin sends the rows of the car's rotation matrix (mat3 x/y/z).
We assume, as Linesight does with the same game data, that the *columns* of
that row-stacked matrix are the car's axes in world coordinates:
column 0 = left, column 1 = up, column 2 = forward. Equivalently
v_local = R.T @ v_world. `python -m tmnf_rl.tools.probe` checks this against
the game's own CurrentLocalSpeed; flip ROTATION_COLUMNS_ARE_AXES if it fails.

"Left" in 2D assumes a right-handed world (left = up x forward). The probe
also checks that the Left key turns the car that way; flip
WORLD_IS_RIGHT_HANDED if it does not. Only the hand-written controller cares:
a learned policy is indifferent to the sign.
"""

from __future__ import annotations

import numpy as np

ROTATION_COLUMNS_ARE_AXES = True
WORLD_IS_RIGHT_HANDED = True


def car_axes(rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(left, up, forward) unit vectors of the car in world coordinates."""
    m = rotation if ROTATION_COLUMNS_ARE_AXES else rotation.T
    return m[:, 0], m[:, 1], m[:, 2]


def world_to_local(rotation: np.ndarray, v: np.ndarray) -> np.ndarray:
    """World vector -> car frame (left, up, forward)."""
    m = rotation if ROTATION_COLUMNS_ARE_AXES else rotation.T
    return m.T @ v


def xz(v: np.ndarray) -> np.ndarray:
    """Horizontal (x, z) part of 3D vector(s)."""
    return np.asarray(v)[..., [0, 2]]


def left_of(direction: np.ndarray) -> np.ndarray:
    """Horizontal unit vector to the left of a 2D (x, z) direction."""
    d = np.asarray(direction)
    left = np.stack([d[..., 1], -d[..., 0]], axis=-1)
    return left if WORLD_IS_RIGHT_HANDED else -left


def normalize(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def heading_2d(rotation: np.ndarray) -> np.ndarray:
    """Unit (x, z) direction the car points in, ignoring pitch."""
    _, up, forward = car_axes(rotation)
    h = xz(forward)
    if np.linalg.norm(h) < 1e-3:  # nose straight up or down: fall back to the roof
        h = -xz(up) if forward[1] > 0 else xz(up)
    return normalize(h)


def slip_angle_deg(rotation: np.ndarray, velocity: np.ndarray) -> float:
    """Angle between the car's nose and its direction of travel in the car's horizontal plane,
    degrees, + = moving toward the car's left. 0 at a standstill."""
    left, _, forward = world_to_local(rotation, velocity)
    return float(np.degrees(np.arctan2(left, forward)))


def in_polygon(point_xz: np.ndarray, polygon: np.ndarray) -> bool:
    """Whether a world (x, z) point lies inside a polygon of (x, z) vertices (even-odd rule)."""
    x, z = point_xz
    a = np.asarray(polygon, dtype=float)
    b = np.roll(a, -1, axis=0)
    crosses = (a[:, 1] > z) != (b[:, 1] > z)  # edges spanning the point's z
    with np.errstate(divide="ignore", invalid="ignore"):
        x_at = a[:, 0] + (z - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return bool(np.count_nonzero(crosses & (x < x_at)) % 2)


def to_car_2d(points_xz: np.ndarray, origin_xz: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """Expresses world (x, z) points as (forward, left) metres relative to the car."""
    d = np.asarray(points_xz) - origin_xz
    return np.stack([d @ heading, d @ left_of(heading)], axis=-1)


def rotation_check(state) -> tuple[float, float]:
    """Relative error of the active rotation convention and of the opposite one.

    Both are measured against the game's own CurrentLocalSpeed, so this is
    only meaningful while the car is moving.
    """
    v, ref = state.linear_speed, state.local_speed
    scale = max(np.linalg.norm(ref), 1e-6)
    other = state.rotation @ v if ROTATION_COLUMNS_ARE_AXES else state.rotation.T @ v
    active_err = np.linalg.norm(world_to_local(state.rotation, v) - ref) / scale
    other_err = np.linalg.norm(other - ref) / scale
    return float(active_err), float(other_err)
