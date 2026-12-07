"""Whether two env configs build the same observation and actions.

A policy only means something in an env that builds the same observation
from the same state. There is no learned observation normalization in this
project: every input is scaled by fixed constants and by EnvConfig fields
(lookahead_m, max_center_distance_m, ray_max_m, ...), and the center line
and wall map files define the lookahead, offset and ray values. So two env
configs are compatible when they agree on every field except the reward,
termination and connection settings, with the center line and wall files
byte-identical. Phase 4 checks this before an ES policy labels states for
the PPO actor.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

from .config import EnvConfig

# EnvConfig fields that do not change what the policy sees or does. A difference in the reward or
# termination ones is worth a log line; every other field (and any added later) must match.
REWARD_AND_TERMINATION_FIELDS = (
    "max_episode_ms", "no_progress_ms", "no_progress_min_m", "off_track_while_airborne",
    "progress_reward_per_m", "time_penalty", "finish_bonus", "finish_time_bonus_per_s",
    "center_distance_penalty", "center_distance_full_m", "center_distance_horizontal", "refund_stall_penalties", "final_jump_from_m", "final_jump_reward_per_m",
    "landing_bonus", "landing_window_ms", "landing_min_air_ms", "finish_air_bonus_per_s", "slide_zones_m",
    "slide_reward_per_kmh",
    "slide_full_slip_deg", "slide_zones_xz", "speedslide_reward_per_m", "speedslide_min_kmh", "speedslide_tolerance",
    "first_steer_noise", "center_distance_zones_m", "section_marks_m", "start_states",
    "start_state_prob", "drift_reward_per_s", "drift_zones_m", "drift_min_speed_kmh", "drift_min_slip_deg",
    "drift_full_slip_deg", "drift_max_slip_deg", "fall_drop_m", "fall_window_m", "fall_penalty",
    "wall_contact_penalty", "wall_contact_zones_m", "wall_contact_ends", "wall_contact_refund_penalties",
    "ghost_times", "ghost_reward_per_s", "ghost_gamma", "reverse_penalty_per_m", "reverse_penalty_until_m",
)
RUNTIME_FIELDS = (
    "map", "port", "game_speed", "plugin_timeout_ms", "connect_timeout_s", "hide_race_ui", "autologin", "tmi_commands",
    "map_slot",  # the critic's map one-hot: not an input of the actor
    "strict_map", "race_end_attempts",
)
FILE_FIELDS = ("centerline", "walls")  # compared by content
# Compared through the action set they build (0.1 steps and 21 levels are the same set)
ACTION_FIELDS = ("analog_steer_step", "steer_levels", "steer_values")
# Fields only one of the two observations reads (EnvConfig.observation)
ROAD_ONLY_FIELDS = ("road_points", "road_spacing_m", "curvature_window_m", "action_history", "max_maps")
LEGACY_ONLY_FIELDS = ("lookahead_m",)


def _same_file(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return a == b
    pa, pb = Path(a), Path(b)
    if pa.resolve() == pb.resolve():
        return True
    return pa.exists() and pb.exists() and pa.read_bytes() == pb.read_bytes()


def observation_differences(a: EnvConfig, b: EnvConfig) -> list[str]:
    """The fields on which the two env configs would build different observations or actions."""
    skip = set(REWARD_AND_TERMINATION_FIELDS) | set(RUNTIME_FIELDS) | set(ACTION_FIELDS)
    if a.actions != b.actions:
        out_actions = [f"actions: {len(a.actions.steer_levels)} steering levels {a.actions.steer_levels} "
                       f"vs {len(b.actions.steer_levels)} {b.actions.steer_levels}"]
    else:
        out_actions = []
    if a.observation == b.observation:
        skip |= set(ROAD_ONLY_FIELDS if a.observation == "legacy" else LEGACY_ONLY_FIELDS)
    out = []
    for f in fields(EnvConfig):
        name = f.name
        if name in skip or (name == "ray_max_m" and a.walls is None and b.walls is None):  # no rays
            continue
        x, y = getattr(a, name), getattr(b, name)
        if name in FILE_FIELDS:
            if not _same_file(x, y):
                out.append(f"{name}: {x} vs {y} (different files)")
        elif x != y:
            out.append(f"{name}: {x!r} vs {y!r}")
    return out_actions + out


def other_differences(a: EnvConfig, b: EnvConfig) -> list[str]:
    """Reward and termination fields that differ: allowed, but worth knowing."""
    return [
        f"{name}: {getattr(a, name)!r} vs {getattr(b, name)!r}"
        for name in REWARD_AND_TERMINATION_FIELDS
        if getattr(a, name) != getattr(b, name)
    ]
