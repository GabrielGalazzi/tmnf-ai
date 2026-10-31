from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from .actions import ActionSet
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
    # Airborne = no wheel touching the ground. False: an airborne car is only ended as off track
    # once it lands, since the line may follow another flight than the car's (a replay's jump).
    off_track_while_airborne: bool = True

    # Observation
    lookahead_m: tuple[float, ...] = (5, 10, 15, 20, 30, 40, 50, 60, 80, 100)
    include_progress: bool = True  # plan: drop after Phase 1 to avoid map memorization
    # Wall map (.npz from tmnf_rl.tools.build_walls): adds 4 rays, one from each wheel 45 degrees
    # outward, giving the distance to the nearest wall up to ray_max_m. None = no rays.
    walls: str | None = None
    ray_max_m: float = 50.0
    # Adds 8 values the plugin already sends: tilt (world up in the car frame, i.e. pitch and roll),
    # angular velocity in the car frame, gear and the game's TurningRate. Off by default so that
    # older run directories keep their observation size.
    include_car_dynamics: bool = False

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
    # Not for a car that never made progress: refunded, reversing out of the start scored exactly
    # 0, more than creeping forward, and PPO learned to do just that (ppo_a01-20261031-113056).
    refund_stall_penalties: bool = False
    # Final jump: from this progress (metres along the line) on, an airborne car earns, instead of
    # the center-distance penalty, final_jump_reward_per_m per metre it moves toward the end of the
    # line in that step (its velocity along the direction to the finish, times step_ms). None = off.
    final_jump_from_m: float | None = None
    final_jump_reward_per_m: float = 0.1
    # Bonus for finishing at most landing_window_ms after touching down from a flight that took off
    # in the final jump and lasted at least landing_min_air_ms, or while still in such a flight.
    # Touchdown is the first control tick with a wheel on the ground, so up to step_ms late.
    landing_bonus: float = 0.0
    landing_window_ms: int = 200
    landing_min_air_ms: int = 1000
    # Slide zones: (from_m, to_m) stretches of the line where every km/h the car gains while a wheel
    # slides earns slide_reward_per_kmh. Only speed above the fastest the car has been in that zone
    # this episode counts, so braking and sliding back up to speed earns nothing. The other reward
    # terms (center-distance penalty included) are unchanged there.
    slide_zones_m: tuple[tuple[float, float], ...] = ()
    slide_reward_per_kmh: float = 0.1
    # Slip mode (None = the wheel-flag mode above). A zone step then pays slide_reward_per_kmh per
    # km/h gained times min(1, |slip angle| / slide_full_slip_deg), with no wheel flag needed, so
    # half the full slip earns half. The slip angle is between the car's nose and its direction of
    # travel; the A01 WR ghost holds 2.4-3.2 degrees through both zones (under 0.4 on straights).
    # The gain is counted above the fastest the car has been this episode, so braking before a
    # zone and speeding back up in it earns nothing either.
    slide_full_slip_deg: float | None = None

    # Actions: None = steer with the left/right keys (9 actions). A step (e.g. 0.1) steers through
    # the analog input instead, at every multiple of the step from full left to full right (0.1:
    # 21 levels, 63 actions); the observation's previous action then becomes the steering fraction
    # plus a throttle one-hot (4 values instead of a one-hot of all actions).
    analog_steer_step: float | None = None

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
        if self.landing_bonus and self.final_jump_from_m is None:
            raise ValueError("landing_bonus needs final_jump_from_m (where the final jump starts)")
        if self.landing_window_ms < 0 or self.landing_min_air_ms < 0:
            raise ValueError("landing_window_ms and landing_min_air_ms must not be negative")
        for zone in self.slide_zones_m:
            if len(zone) != 2 or not zone[0] < zone[1]:
                raise ValueError(f"slide_zones_m: expected [from_m, to_m] pairs with from_m < to_m, got {list(zone)}")
        if self.slide_full_slip_deg is not None and self.slide_full_slip_deg <= 0:
            raise ValueError(f"slide_full_slip_deg must be positive, got {self.slide_full_slip_deg}")
        ActionSet.for_step(self.analog_steer_step)  # raises on a step that does not divide 1

    @property
    def actions(self) -> ActionSet:
        return ActionSet.for_step(self.analog_steer_step)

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
        if "slide_zones_m" in data:
            data["slide_zones_m"] = tuple(tuple(zone) for zone in data["slide_zones_m"] or ())
        return cls(**data)

    def replace(self, **changes) -> EnvConfig:
        return dataclasses.replace(self, **changes)
