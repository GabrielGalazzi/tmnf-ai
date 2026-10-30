"""Car state block sent by the plugin on every control tick."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

# Must match WriteState() in plugin/TMRLBridge.as.
STATE_INTS = 20
STATE_FLOATS = 30
STATE_STRUCT = struct.Struct(f"<{STATE_INTS}i{STATE_FLOATS}f")

WHEEL_NAMES = ("front_left", "front_right", "back_left", "back_right")


@dataclass(frozen=True)
class CarState:
    race_time: int  # ms; negative during the countdown
    tick_time: int
    in_race: bool
    cp_count: int
    cp_target: int  # -1 until the first checkpoint callback
    finish_time: int  # ms, -1 while not finished
    gear: int
    lateral_contact: bool  # touching a wall
    wheel_contact: np.ndarray  # (4,) bool, order WHEEL_NAMES
    wheel_sliding: np.ndarray  # (4,) bool
    wheel_material: np.ndarray  # (4,) int, TM::PlugSurfaceMaterialId
    position: np.ndarray  # (3,) world, y is up
    rotation: np.ndarray  # (3, 3) rows are the plugin's mat3 x/y/z (see geometry.py)
    linear_speed: np.ndarray  # (3,) world, m/s
    angular_speed: np.ndarray  # (3,) rad/s
    local_speed: np.ndarray  # (3,) SceneVehicleCar.CurrentLocalSpeed
    rpm: float
    input_steer: float
    input_gas: float
    input_brake: float
    turning_rate: float
    wheel_damper: np.ndarray  # (4,)

    @property
    def finished(self) -> bool:
        return self.finish_time >= 0

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.linear_speed))

    @classmethod
    def from_bytes(cls, data: bytes) -> CarState:
        values = STATE_STRUCT.unpack(data)
        ints = np.array(values[:STATE_INTS], dtype=np.int64)
        floats = np.array(values[STATE_INTS:], dtype=np.float64)
        wheels = ints[8:20].reshape(4, 3)
        return cls(
            race_time=int(ints[0]),
            tick_time=int(ints[1]),
            in_race=bool(ints[2]),
            cp_count=int(ints[3]),
            cp_target=int(ints[4]),
            finish_time=int(ints[5]),
            gear=int(ints[6]),
            lateral_contact=bool(ints[7]),
            wheel_contact=wheels[:, 0].astype(bool),
            wheel_sliding=wheels[:, 1].astype(bool),
            wheel_material=wheels[:, 2].copy(),
            position=floats[0:3],
            rotation=floats[3:12].reshape(3, 3),
            linear_speed=floats[12:15],
            angular_speed=floats[15:18],
            local_speed=floats[18:21],
            rpm=float(floats[21]),
            input_steer=float(floats[22]),
            input_gas=float(floats[23]),
            input_brake=float(floats[24]),
            turning_rate=float(floats[25]),
            wheel_damper=floats[26:30],
        )

    def to_bytes(self) -> bytes:
        """Inverse of from_bytes (used by the test double of the plugin)."""
        wheels = np.stack([self.wheel_contact, self.wheel_sliding, self.wheel_material], axis=1)
        ints = [
            self.race_time,
            self.tick_time,
            int(self.in_race),
            self.cp_count,
            self.cp_target,
            self.finish_time,
            self.gear,
            int(self.lateral_contact),
            *wheels.astype(int).ravel().tolist(),
        ]
        floats = [
            *self.position,
            *self.rotation.ravel(),
            *self.linear_speed,
            *self.angular_speed,
            *self.local_speed,
            self.rpm,
            self.input_steer,
            self.input_gas,
            self.input_brake,
            self.turning_rate,
            *self.wheel_damper,
        ]
        return STATE_STRUCT.pack(*ints, *floats)
