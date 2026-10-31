from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from .protocol import DEFAULT_PORT, STEER_FULL


@dataclass(frozen=True)
class EnvConfig:
    centerline: str  # .npy from tmnf_rl.tools.record_centerline
    map: str | None = None  # argument of TMInterface's `map` command; None = use the loaded map
    port: int = DEFAULT_PORT

    # Timing
    step_ms: int = 50  # control period (multiple of 10 ms): 50 ms = 20 Hz
    game_speed: float = 10.0
    max_episode_ms: int = 60_000

    # Termination
    no_progress_ms: int = 2_000
    no_progress_min_m: float = 1.0  # gain needed to reset the no-progress clock
    max_center_distance_m: float = 20.0  # 3D distance from the center line = off track / fell

    # Observation
    lookahead_m: tuple[float, ...] = (5, 10, 15, 20, 30, 40, 50, 60, 80, 100)
    include_progress: bool = True  # plan: drop after Phase 1 to avoid map memorization

    # Reward
    progress_reward_per_m: float = 0.1
    time_penalty: float = 0.01  # per step
    finish_bonus: float = 10.0
    finish_time_bonus_per_s: float = 0.5  # per second left before max_episode_ms
    # Per step, times the distance from the center line / max_center_distance_m. Without it, driving
    # straight on past a turn still earns progress until the car is max_center_distance_m away.
    center_distance_penalty: float = 0.0
    # On a no_progress ending, give back the per-step penalties of the stalled steps, so that
    # crashing and stopping costs no more than leaving the track (which ends the episode at once).
    refund_stall_penalties: bool = False

    # Exploration: the first step's steering gets a random analog offset of up to this fraction of
    # full lock either way (TMInterface's steering resolution is 1/65536), drawn on every reset.
    first_steer_noise: float = 0.0

    # Bridge
    plugin_timeout_ms: int = 60_000  # the game drops us if Python is silent this long
    connect_timeout_s: float = 120.0
    hide_race_ui: bool = False
    autologin: str | None = None  # TMNF profile name, needed for unattended extra instances
    tmi_commands: tuple[str, ...] = field(
        default=(
            "set unfocused_fps_limit false",
            "set skip_map_load_screens true",
            "set autorewind false",
        )
    )

    def __post_init__(self):
        if self.first_steer_noise and not 1 <= self.first_steer_noise * STEER_FULL <= STEER_FULL:
            raise ValueError(
                f"first_steer_noise must be between 1/{STEER_FULL} (one steering unit) and 1, "
                f"got {self.first_steer_noise}"
            )

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> EnvConfig:
        data = yaml.safe_load(Path(path).read_text()) or {}
        data.update(overrides)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
        for key in ("lookahead_m", "tmi_commands"):
            if key in data and data[key] is not None:
                data[key] = tuple(data[key])
        return cls(**data)

    def replace(self, **changes) -> EnvConfig:
        return dataclasses.replace(self, **changes)
