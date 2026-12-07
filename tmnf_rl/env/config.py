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
    # older run directories keep their observation size. (The road observation always has tilt.)
    include_car_dynamics: bool = False
    # Which observation (tmnf_rl.env.schema): "legacy" = the Phase 1-4 vector above; "road" = car
    # features in the car frame, the last action_history actions, a road tensor of road_points
    # center-line points every road_spacing_m ahead (offset, relative heading, curvature smoothed
    # over curvature_window_m, wall distances; needs `walls`) instead of lookahead_m, and the
    # critic's privileged inputs last: progress and a one-hot of map_slot out of max_maps slots.
    # The road observation never gives the actor progress: set include_progress to false.
    observation: str = "legacy"
    road_points: int = 32
    road_spacing_m: float = 7.0
    curvature_window_m: float = 5.0
    action_history: int = 4
    max_maps: int = 8
    # The map's slot in the critic's one-hot. The trainer sets it from the run's map table (saved in
    # its checkpoints); the actor never sees it.
    map_slot: int = 0

    # Reward
    progress_reward_per_m: float = 0.1
    time_penalty: float = 0.01  # per step
    # Reverse penalty: reverse_penalty_per_m (0 = off) for every metre the car moves backward along the
    # line in a step (its horizontal velocity against the line's direction, times step_ms), while its
    # progress is under reverse_penalty_until_m (None = the whole line). Behind the line's first point
    # the progress reward cannot see backward motion (progress stays at 0 there), so reversing out of
    # the start cost no more than standing still (runs/a01_fresh/ghost, 2026-12-06: every episode
    # reversed out of the start block until no_progress ended it). Not part of the stall refund.
    reverse_penalty_per_m: float = 0.0
    reverse_penalty_until_m: float | None = None
    finish_bonus: float = 10.0
    finish_time_bonus_per_s: float = 0.5  # per second left before max_episode_ms
    # Per step, times the distance from the center line / center_distance_full_m (capped at 1). Without
    # it, driving straight on past a turn still earns progress until the car is max_center_distance_m away.
    center_distance_penalty: float = 0.0
    # Where the center-distance penalty reaches its full value: None = max_center_distance_m (the off-track
    # limit). Smaller makes the line worth following tightly without ending episodes any sooner.
    center_distance_full_m: float | None = None
    # Measure that penalty's distance horizontally (|lateral|, square to the line) instead of in 3D: a car on
    # the line's course is not penalized for flying lower or higher than the replay the line came from
    # (A01's line is in the air over the first descent, ~360-460 m).
    center_distance_horizontal: bool = False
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
    # Bonus for finishing: finish_air_bonus_per_s per second of the longest flight that took off in
    # the final jump, measured up to the finish if the car crosses the line in the air. A longer
    # jump toward the finish pays more. Flight times are counted in control ticks (step_ms).
    finish_air_bonus_per_s: float = 0.0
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
    # Slide zones as areas instead of stretches of the line (not both): polygons of world (x, z)
    # vertices, as in the game's top view. A step is in zone k when the car's position is inside
    # polygon k, whatever line it takes through it.
    slide_zones_xz: tuple[tuple[tuple[float, float], ...], ...] = ()
    # Speedslide reward: speedslide_reward_per_m (0 = off) per metre of progress, times how close |slip|
    # is to the perfect speedslide angle for the car's forward speed (env/speedslide.py, after
    # TM-AlgoCrack): 1 at that angle, falling linearly to 0 at speedslide_tolerance x the angle away from
    # it (1.0: 0 with no slip and at twice the angle). Only at speedslide_min_kmh or faster, with a wheel
    # on the ground, inside the slide zones (none = the whole line). Paid per metre of progress, not
    # per second, so a slower or longer way through a zone earns nothing more.
    speedslide_reward_per_m: float = 0.0
    speedslide_min_kmh: float = 400.0
    speedslide_tolerance: float = 1.0
    # Drift reward: drift_reward_per_s (0 = off) per second, times a share of the slip angle: 0 up to
    # drift_min_slip_deg, rising linearly to 1 at drift_full_slip_deg, 0 again past drift_max_slip_deg
    # (a spin). Only at drift_min_speed_kmh or faster, with a wheel on the ground, and inside
    # drift_zones_m ([from_m, to_m] stretches of the line; none = the whole line). Unlike the slide
    # reward it pays for holding the slip, not for gaining speed: a drift loses speed.
    drift_reward_per_s: float = 0.0
    drift_zones_m: tuple[tuple[float, float], ...] = ()
    drift_min_speed_kmh: float = 100.0
    drift_min_slip_deg: float = 5.0
    drift_full_slip_deg: float = 15.0
    drift_max_slip_deg: float = 45.0

    # Falling off: a car more than fall_drop_m below the center line has fallen off the track (off a
    # platform without barriers, to the ground below): the episode ends ("fell") and fall_penalty is
    # subtracted. The line's height there is its lowest point within fall_window_m of the car's
    # progress, so a line that drops (a jump down) raises no false alarm. None = off.
    fall_drop_m: float | None = None
    fall_window_m: float = 30.0
    fall_penalty: float = 0.0

    # Wall contact: wall_contact_penalty (0 = off) is subtracted on every step on which the game reports
    # the car touching a wall (SceneVehicleCar.HasAnyLateralContact; in the air too), while its progress
    # is inside wall_contact_zones_m ([from_m, to_m] stretches of the line; none = the whole line). A
    # longer scrape costs more. Kept out of refund_stall_penalties' refund. Where each contact began
    # is logged on the whole line, penalty or not (info["wall_hits_m"]).
    wall_contact_penalty: float = 0.0
    wall_contact_zones_m: tuple[tuple[float, float], ...] = ()
    # With wall_contact_ends, such a contact (in a zone) also ends the episode at once ("wall"; terminated,
    # so the returns, and through them PPO's advantages, carry the penalty and the lost rest of the lap
    # back to the steps that led there). With wall_contact_refund_penalties, that ending also gives back
    # every per-step penalty of the episode (time and center distance), so it costs the wall penalty
    # and the lap it cut short, nothing for the time spent before it.
    wall_contact_ends: bool = False
    wall_contact_refund_penalties: bool = False

    # Ghost-time shaping (potential-based, so it cannot change which policy is best; tmnf_rl.env.ghost):
    # ghost_times is a .npz from tmnf_rl.tools.build_ghost_times, a reference run's race time along this
    # center line. Every step pays ghost_reward_per_s x (ghost_gamma x lead' - lead), lead = the ghost's
    # time at the car's progress - the car's race time (s), and lead' = 0 when the episode terminates:
    # about ghost_reward_per_s per second gained on the ghost in that step. Summed over an episode it
    # gives back -lead at the start (0 from the race start). ghost_gamma must be the learner's gamma.
    ghost_times: str | None = None
    ghost_reward_per_s: float = 0.0
    ghost_gamma: float = 0.99

    # Actions: None = steer with the left/right keys (9 actions). A step (e.g. 0.1) steers through
    # the analog input instead, at every multiple of the step from full left to full right (0.1:
    # 21 levels, 63 actions); the observation's previous action then becomes the steering fraction
    # plus a throttle one-hot (4 values instead of a one-hot of all actions).
    analog_steer_step: float | None = None
    # The same by number of levels (odd: 21 = analog_steer_step 0.1, 13 = 39 actions), or as an explicit
    # list of fractions of full lock that includes 0. Set at most one of the three.
    steer_levels: int | None = None
    steer_values: tuple[float, ...] | None = None

    # Center-distance penalty by zone: [from_m, to_m, coef] stretches of the line where coef replaces
    # center_distance_penalty (e.g. a lower one where a slide may leave the line).
    center_distance_zones_m: tuple[tuple[float, float, float], ...] = ()
    # Section marks (metres along the line): the race time at which each is first passed, for per-map
    # section times in the logs. Nothing else changes.
    section_marks_m: tuple[float, ...] = ()

    # Start states: savestate files (raw bytes of TMIClient.save_state, e.g. from tmnf_rl.tools.capture_states)
    # that training rollouts start from with probability start_state_prob instead of the race start. Greedy
    # evaluations always start at the race start, and an episode that started elsewhere never counts as a
    # lap. A state is only valid on the instance's map; whether a car rewound mid-race keeps its speed is
    # checked by tmnf_rl.tools.check_savestate.
    start_states: tuple[str, ...] = ()
    start_state_prob: float = 0.0

    # Exploration: the first step's steering gets a random analog offset of up to this fraction of
    # full lock either way (TMInterface's steering resolution is 1/65536), drawn on every reset.
    first_steer_noise: float = 0.0

    # Bridge
    plugin_timeout_ms: int = 60_000  # the game drops us if Python is silent this long
    connect_timeout_s: float = 120.0
    # A game found on the race-end screens (a race that finished without the plugin; podium or "new
    # personal record" dialog) is brought back by real mouse clicks on Ok and Improve
    # (launcher.leave_race_end), up to this many tries on each connect; 0 = raise instead.
    race_end_attempts: int = 5
    hide_race_ui: bool = False
    # Refuse to run (MapMismatchError) unless the game is on the center line's map (its uid); the
    # multi-map trainer sets it on every instance, whose maps are put on by hand.
    strict_map: bool = False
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
        if self.finish_air_bonus_per_s and self.final_jump_from_m is None:
            raise ValueError("finish_air_bonus_per_s needs final_jump_from_m (where the final jump starts)")
        if self.finish_air_bonus_per_s < 0:
            raise ValueError("finish_air_bonus_per_s must not be negative")
        if self.landing_window_ms < 0 or self.landing_min_air_ms < 0:
            raise ValueError("landing_window_ms and landing_min_air_ms must not be negative")
        for zone in self.slide_zones_m:
            if len(zone) != 2 or not zone[0] < zone[1]:
                raise ValueError(f"slide_zones_m: expected [from_m, to_m] pairs with from_m < to_m, got {list(zone)}")
        if self.center_distance_full_m is not None and self.center_distance_full_m <= 0:
            raise ValueError(f"center_distance_full_m must be positive, got {self.center_distance_full_m}")
        for zone in self.center_distance_zones_m:
            if len(zone) != 3 or not zone[0] < zone[1] or zone[2] < 0:
                raise ValueError(f"center_distance_zones_m: expected [from_m, to_m, coef] with from_m < to_m and "
                                 f"coef >= 0, got {list(zone)}")
        if list(self.section_marks_m) != sorted(self.section_marks_m) or any(m <= 0 for m in self.section_marks_m):
            raise ValueError(f"section_marks_m must be positive and increasing, got {list(self.section_marks_m)}")
        if not 0 <= self.start_state_prob <= 1 or (self.start_state_prob > 0 and not self.start_states):
            raise ValueError("start_state_prob must be in [0, 1], and above 0 only with start_states")
        if self.slide_full_slip_deg is not None and self.slide_full_slip_deg <= 0:
            raise ValueError(f"slide_full_slip_deg must be positive, got {self.slide_full_slip_deg}")
        if self.slide_zones_m and self.slide_zones_xz:
            raise ValueError("give the slide zones as slide_zones_m or as slide_zones_xz, not both")
        for polygon in self.slide_zones_xz:
            if len(polygon) < 3 or any(len(vertex) != 2 for vertex in polygon):
                raise ValueError(f"slide_zones_xz: expected polygons of 3 or more [x, z] vertices, got {polygon}")
        if self.speedslide_reward_per_m < 0 or self.speedslide_min_kmh < 0:
            raise ValueError("speedslide_reward_per_m and speedslide_min_kmh must not be negative")
        if self.speedslide_tolerance <= 0:
            raise ValueError(f"speedslide_tolerance must be positive, got {self.speedslide_tolerance}")
        for zone in self.drift_zones_m:
            if len(zone) != 2 or not zone[0] < zone[1]:
                raise ValueError(f"drift_zones_m: expected [from_m, to_m] pairs with from_m < to_m, got {list(zone)}")
        if self.drift_reward_per_s < 0 or self.drift_min_speed_kmh < 0:
            raise ValueError("drift_reward_per_s and drift_min_speed_kmh must not be negative")
        if not 0 <= self.drift_min_slip_deg < self.drift_full_slip_deg <= self.drift_max_slip_deg:
            raise ValueError("expected 0 <= drift_min_slip_deg < drift_full_slip_deg <= drift_max_slip_deg, got "
                             f"{self.drift_min_slip_deg}, {self.drift_full_slip_deg}, {self.drift_max_slip_deg}")
        if self.fall_drop_m is not None and self.fall_drop_m <= 0:
            raise ValueError(f"fall_drop_m must be positive, got {self.fall_drop_m}")
        if self.fall_window_m < 0 or self.fall_penalty < 0:
            raise ValueError("fall_window_m and fall_penalty must not be negative")
        if self.ghost_reward_per_s < 0 or (self.ghost_reward_per_s and not self.ghost_times):
            raise ValueError("ghost_reward_per_s must not be negative, and needs ghost_times")
        if not 0 < self.ghost_gamma <= 1:
            raise ValueError(f"ghost_gamma must be in (0, 1], got {self.ghost_gamma}")
        if self.reverse_penalty_per_m < 0:
            raise ValueError(f"reverse_penalty_per_m must not be negative, got {self.reverse_penalty_per_m}")
        if self.reverse_penalty_until_m is not None and self.reverse_penalty_until_m <= 0:
            raise ValueError(f"reverse_penalty_until_m must be positive (or null), got {self.reverse_penalty_until_m}")
        if self.race_end_attempts < 0:
            raise ValueError(f"race_end_attempts must not be negative, got {self.race_end_attempts}")
        if self.wall_contact_penalty < 0:
            raise ValueError(f"wall_contact_penalty must not be negative, got {self.wall_contact_penalty}")
        if self.wall_contact_refund_penalties and not self.wall_contact_ends:
            raise ValueError("wall_contact_refund_penalties refunds on a wall ending: it needs wall_contact_ends")
        for zone in self.wall_contact_zones_m:
            if len(zone) != 2 or not zone[0] < zone[1]:
                raise ValueError(f"wall_contact_zones_m: expected [from_m, to_m] pairs with from_m < to_m, "
                                 f"got {list(zone)}")
        self.actions  # raises on a step that does not divide 1, an even level count, ...
        from .schema import OBSERVATIONS

        if self.observation not in OBSERVATIONS:
            raise ValueError(f"observation must be one of {OBSERVATIONS}, got {self.observation!r}")
        if self.observation == "road":
            if self.walls is None:
                raise ValueError("observation: road needs walls (a wall map from tmnf_rl.tools.build_walls)")
            if self.include_progress:
                raise ValueError("observation: road gives progress to the critic only; set include_progress: false")
            if min(self.road_points, self.action_history, self.max_maps) < 1:
                raise ValueError("road_points, action_history and max_maps must be at least 1")
            if self.road_spacing_m <= 0 or self.curvature_window_m <= 0:
                raise ValueError("road_spacing_m and curvature_window_m must be positive")
        if not 0 <= self.map_slot < self.max_maps:
            raise ValueError(f"map_slot {self.map_slot} is outside the {self.max_maps} map slots (max_maps)")

    @property
    def actions(self) -> ActionSet:
        return ActionSet.from_config(self.analog_steer_step, self.steer_levels, self.steer_values)

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> EnvConfig:
        data = yaml.safe_load(Path(path).read_text()) or {}
        data.update(overrides)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
        for key in ("lookahead_m", "tmi_commands", "steer_values", "section_marks_m", "start_states"):
            if key in data and data[key] is not None:
                data[key] = tuple(data[key])
        for key in ("slide_zones_m", "drift_zones_m", "center_distance_zones_m", "wall_contact_zones_m"):
            if key in data:
                data[key] = tuple(tuple(zone) for zone in data[key] or ())
        if "slide_zones_xz" in data:
            data["slide_zones_xz"] = tuple(tuple(tuple(v) for v in polygon) for polygon in data["slide_zones_xz"] or ())
        return cls(**data)

    def replace(self, **changes) -> EnvConfig:
        return dataclasses.replace(self, **changes)
