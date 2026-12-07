"""Gymnasium environment for TMNF driven through the TMRL Bridge plugin."""

from __future__ import annotations

import functools
import logging
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .centerline import Centerline, Projection
from .client import TMIClient, TMIError
from .config import EnvConfig
from .geometry import in_polygon, rotation_check, slip_angle_deg, world_to_local
from .ghost import GhostTimes
from .launcher import leave_race_end, wake_inputs
from .observation import OBS_CLIP, ObservationBuilder
from .protocol import STEER_FULL, GameState
from .road import RoadTensor
from .speedslide import closeness, perfect_slip_deg, surface_multiplier
from .state import CarState
from .walls import WallMap

log = logging.getLogger(__name__)


class MapMismatchError(RuntimeError):
    """The game is on another map than the env config's center line (EnvConfig.strict_map)."""


class InputsIgnoredError(RuntimeError):
    """The game keeps ignoring the inputs (InputGas stays 0 with accelerate held), even after a wake."""


# The game ignoring the inputs (TMInterface's map command leaves a race so until its window is clicked):
# after this many steps in a row with accelerate sent and the game's InputGas at 0, the env wakes the
# window (see _wake) and reconnects; if it happens again before any input got through, it gives up.
INPUT_WAKE_STEPS = 10
WAKE_WAIT_S = 1.0  # the game runs on its own this long after the click, to take it in
RACE_END_WAIT_S = 2.0  # after the clicks on the race-end screens, before checking the game again


class TMNFEnv(gym.Env):
    """One game instance, one car, discrete actions, lockstep control.

    Episodes start from a savestate captured at race time 0 (or one passed as
    reset(options={"start_state": bytes})), so every episode replays exactly:
    with first_steer_noise, every episode from the same reset(seed=...).
    """

    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | str | Path, client: TMIClient | None = None):
        if not isinstance(config, EnvConfig):
            config = EnvConfig.from_yaml(config)
        self.cfg = config
        self.centerline = Centerline.load(config.centerline)
        self.walls = WallMap.load(config.walls) if config.walls else None
        self.ghost = GhostTimes.load(config.ghost_times) if config.ghost_times else None
        if self.ghost is not None and self.ghost.meta.get("centerline_sha") not in (None, self.centerline.sha()):
            log.warning("ghost times %s were built for another center line than %s", config.ghost_times,
                        config.centerline)
        if self.walls is not None and self.walls.meta.get("map_uid") != self.centerline.meta.get("map_uid"):
            log.warning("wall map %s is for map %s, the center line for %s", config.walls,
                        self.walls.meta.get("map_uid"), self.centerline.meta.get("map_uid"))
        road = None
        if config.observation == "road":
            road = RoadTensor(self.centerline, self.walls, config.road_points, config.road_spacing_m,
                              config.curvature_window_m, config.ray_max_m)
        self.obs_builder = ObservationBuilder(config, self.centerline, self.walls, road)
        self.schema = self.obs_builder.schema
        # The actor's inputs are the first actor_size entries; the critic also gets the rest (privileged).
        self.actor_size = self.schema.actor_size
        self.actions = config.actions
        self._slide_polygons = [np.asarray(polygon, dtype=float) for polygon in config.slide_zones_xz]
        self.action_space = spaces.Discrete(self.actions.n)
        self.observation_space = spaces.Box(-OBS_CLIP, OBS_CLIP, (self.obs_builder.size,), np.float32)

        self.client = client or TMIClient(port=config.port)
        self.start_state: bytes | None = None
        self.start_states = [Path(p).read_bytes() for p in config.start_states]  # per-map savestates
        self.start_index: int | None = None  # which of them the episode started from (None = the race start)
        self._section_times: list[int | None] = []
        self._rotation_checked = False
        self._map_loaded = False  # by TMInterface's map command since the last start state: wake the inputs
        self._ignored_steps = 0  # steps in a row with accelerate sent but not applied
        self._woken = False  # woken since an input last got through

        # Episode bookkeeping
        self._start_race_time = 0
        self._last_race_time = 0
        self._s = 0.0
        self._best_s = 0.0
        self._best_s_time = 0
        self._prev_action = self.actions.no_op
        self._history: list[int] = []  # the last action_history actions, newest first (road observation)
        self._forward_speed = 0.0  # m/s, for accel_forward (road observation)
        self._steps = 0
        self._stall_penalty = 0.0  # per-step penalties since the last progress
        self._episode_penalties = 0.0  # per-step penalties of the whole episode (wall_contact_refund_penalties)
        # Flights: first airborne tick of the current one (None on the ground), whether it took off
        # in the final jump, the touchdown of the last flight that qualifies for landing_bonus, and
        # the longest landed flight that took off in the final jump (ms, finish_air_bonus_per_s).
        self._air_start: int | None = None
        self._air_start_final = False
        self._landing_time: int | None = None
        self._final_air_ms = 0
        # Slide zones: the previous step's speed, the episode's top speed and, per zone entered, the
        # fastest speed reached there; episode totals for info (slide reward, |slip| over zone steps).
        self._speed_kmh = self._top_kmh = 0.0
        self._zone_best: dict[int, float] = {}
        self._slide_total, self._zone_slip_sum, self._zone_steps = 0.0, 0.0, 0
        self._drift_total = 0.0
        # Speedslide reward: episode total, and |slip| / perfect angle summed over the steps it applied to
        self._speedslide_total, self._speedslide_ratio_sum, self._speedslide_steps = 0.0, 0.0, 0
        # Wall contact: whether the last tick touched a wall, where each contact began (progress, m),
        # and the episode's wall_contact_penalty total.
        self._touching_wall = False
        self._wall_hits: list[float] = []
        self._wall_total = 0.0
        # Ghost-time shaping: the potential of the current state and the episode's total
        self._ghost_phi = 0.0
        self._ghost_total = 0.0
        self._reverse_total = 0.0  # the episode's reverse_penalty_per_m total
        self.first_steer_offset: int | None = None  # first_steer_noise: analog units added on the first step
        self.timing_anomalies = 0  # control ticks whose race-time spacing != step_ms
        # Wall-clock time of the last step (game simulation + round trip). Kept
        # out of `info` so that info stays deterministic.
        self.last_step_real_ms = 0.0

    # ------------------------------------------------------------------ gym api

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        self._ensure_ready()

        start, self.start_index = options.get("start_state"), None
        # Training rollouts ask for random starts; evaluations (no option) always start at the race start.
        if start is None and options.get("random_start") and self.start_states and self.cfg.start_state_prob > 0:
            if self.np_random.random() < self.cfg.start_state_prob:
                self.start_index = int(self.np_random.integers(len(self.start_states)))
                start = self.start_states[self.start_index]
        state = self._rewind(start or self.start_state)
        proj = self.centerline.project(state.position)

        self._start_race_time = self._last_race_time = state.race_time
        self._s = self._best_s = proj.s
        self._best_s_time = state.race_time
        self._prev_action = self.actions.no_op
        self._history = []
        self._forward_speed = forward_speed(state)
        self._steps = 0
        self._ignored_steps = 0
        self._stall_penalty = 0.0
        self._air_start, self._air_start_final, self._landing_time = None, False, None
        self._final_air_ms = 0
        self._speed_kmh = self._top_kmh = state.speed * 3.6
        self._zone_best = {}
        self._slide_total, self._zone_slip_sum, self._zone_steps = 0.0, 0.0, 0
        self._drift_total = 0.0
        self._speedslide_total, self._speedslide_ratio_sum, self._speedslide_steps = 0.0, 0.0, 0
        self._touching_wall, self._wall_hits, self._wall_total = state.lateral_contact, [], 0.0
        self._episode_penalties = 0.0
        self._ghost_phi, self._ghost_total = self._ghost_potential(state.race_time, proj.s), 0.0
        self._reverse_total = 0.0
        self._section_times = [None for mark in self.cfg.section_marks_m if mark <= proj.s]  # behind a mid-race start
        if self.cfg.first_steer_noise:
            k = int(self.cfg.first_steer_noise * STEER_FULL)
            self.first_steer_offset = int(self.np_random.integers(-k, k, endpoint=True))

        obs = self.obs_builder.build(state, proj, self._prev_action, self._history, 0.0)
        return obs, self._info(state, proj)

    def step(self, action):
        a = int(action)
        cfg = self.cfg

        t0 = time.perf_counter()
        self._send_action(a)
        state = self.client.wait_step()
        real_dt = time.perf_counter() - t0

        race_dt = state.race_time - self._last_race_time
        if race_dt != cfg.step_ms:
            self.timing_anomalies += 1
            log.debug("control tick spacing %d ms (expected %d)", race_dt, cfg.step_ms)
        self._last_race_time = state.race_time
        self._steps += 1
        if not self._rotation_checked:
            self._check_rotation(state)
        self._check_inputs(a, state)

        proj = self.centerline.project(state.position, hint_s=self._s)
        progress = proj.s - self._s
        self._s = proj.s
        airborne = not state.wheel_contact.any()
        final_jump = cfg.final_jump_from_m is not None and proj.s >= cfg.final_jump_from_m
        self._track_flight(state, airborne, final_jump)

        marks = cfg.section_marks_m
        while len(self._section_times) < len(marks) and proj.s >= marks[len(self._section_times)]:
            self._section_times.append(state.race_time - self._start_race_time)
        coef = next((c for lo, hi, c in cfg.center_distance_zones_m if lo <= proj.s < hi), cfg.center_distance_penalty)
        line_distance = abs(proj.lateral) if cfg.center_distance_horizontal else proj.distance
        distance_penalty = coef * min(1.0, line_distance / (cfg.center_distance_full_m or cfg.max_center_distance_m))
        reward = cfg.progress_reward_per_m * progress
        reverse_penalty = cfg.reverse_penalty_per_m * self._reverse_m(state, proj) if cfg.reverse_penalty_per_m else 0.0
        self._reverse_total += reverse_penalty
        reward -= reverse_penalty  # not part of the stall refund
        if airborne and final_jump:
            distance_penalty = 0.0
            reward += cfg.final_jump_reward_per_m * self._speed_to_finish(state) * cfg.step_ms / 1000
        slip_deg = slip_angle_deg(state.rotation, state.linear_speed)
        zone = self._slide_zone(state, proj.s)
        slide_reward = self._slide_reward(state, zone, slip_deg)
        self._slide_total += slide_reward
        drift_reward = self._drift_reward(state, proj.s, slip_deg, airborne)
        self._drift_total += drift_reward
        speedslide_reward, perfect_deg = self._speedslide_reward(state, zone, slip_deg, progress)
        self._speedslide_total += speedslide_reward
        reward += slide_reward + drift_reward + speedslide_reward
        penalty = cfg.time_penalty + distance_penalty
        reward -= penalty
        self._episode_penalties += penalty
        if proj.s > self._best_s + cfg.no_progress_min_m:
            self._best_s, self._best_s_time = proj.s, state.race_time
            self._stall_penalty = 0.0
        else:
            self._stall_penalty += penalty
        wall_hit = self._wall_contact(state, proj.s)
        wall_penalty = cfg.wall_contact_penalty if wall_hit else 0.0  # not part of the stall refund
        self._wall_total += wall_penalty
        reward -= wall_penalty

        elapsed = state.race_time - self._start_race_time
        terminated, truncated, reason = False, False, None
        landing_bonus = False
        air_bonus = 0.0
        if state.finished:
            terminated, reason = True, "finished"
            time_left_s = max(0.0, (cfg.max_episode_ms - (state.finish_time - self._start_race_time)) / 1000)
            reward += cfg.finish_bonus + cfg.finish_time_bonus_per_s * time_left_s
            if cfg.landing_bonus and self._landed_at_finish(state):
                reward += cfg.landing_bonus
                landing_bonus = True
            if cfg.finish_air_bonus_per_s:
                air_bonus = cfg.finish_air_bonus_per_s * self._final_air_time(state) / 1000
                reward += air_bonus
        elif not state.in_race:
            terminated, reason = True, "left_race"
        elif self._fell(state, proj.s):
            terminated, reason = True, "fell"
            reward -= cfg.fall_penalty
        elif wall_hit and cfg.wall_contact_ends:
            terminated, reason = True, "wall"
            if cfg.wall_contact_refund_penalties:
                reward += self._episode_penalties
        elif proj.distance > cfg.max_center_distance_m and (cfg.off_track_while_airborne or not airborne):
            terminated, reason = True, "off_track"
        elif state.race_time - self._best_s_time > cfg.no_progress_ms:
            terminated, reason = True, "no_progress"
            # Only after some progress: a car that never left the start did not crash, and a
            # refund there makes reversing or standing still a safe 0 that beats driving slowly.
            if cfg.refund_stall_penalties and self._best_s_time > self._start_race_time:
                reward += self._stall_penalty
        elif elapsed >= cfg.max_episode_ms:
            truncated, reason = True, "time_limit"

        ghost_reward = 0.0
        if self.ghost is not None:  # potential-based: a terminal state's potential is 0
            phi = 0.0 if terminated else self._ghost_potential(state.race_time, proj.s)
            ghost_reward = cfg.ghost_gamma * phi - self._ghost_phi
            self._ghost_phi = phi
            self._ghost_total += ghost_reward
            reward += ghost_reward

        self._prev_action = a
        self._history = [a, *self._history[: cfg.action_history - 1]]
        speed = forward_speed(state)
        accel = (speed - self._forward_speed) / (race_dt / 1000) if race_dt > 0 else 0.0
        self._forward_speed = speed
        self.last_step_real_ms = real_dt * 1000
        obs = self.obs_builder.build(state, proj, a, self._history, accel)
        info = self._info(state, proj)
        info.update(
            race_dt_ms=race_dt, reason=reason, landing_bonus=landing_bonus,
            final_air_ms=self._final_air_time(state), air_bonus=air_bonus, slide_reward=slide_reward,
            slip_deg=slip_deg, slide_reward_total=self._slide_total,
            zone_slip_deg=self._zone_slip_sum / self._zone_steps if self._zone_steps else None,
            drift_reward=drift_reward, drift_reward_total=self._drift_total,
            speedslide_reward=speedslide_reward, speedslide_reward_total=self._speedslide_total,
            perfect_slip_deg=perfect_deg,
            speedslide_ratio=self._speedslide_ratio_sum / self._speedslide_steps if self._speedslide_steps else None,
            wall_penalty=wall_penalty, wall_penalty_total=self._wall_total, wall_hits_m=tuple(self._wall_hits),
            ghost_reward=ghost_reward, ghost_reward_total=self._ghost_total,
            ghost_lead_s=self._ghost_lead(state.race_time, proj.s),
            reverse_penalty=reverse_penalty, reverse_penalty_total=self._reverse_total,
        )
        return obs, float(reward), terminated, truncated, info

    def close(self):
        # Park the car at the start first: left mid-race, it coasts on, and if it crosses the line the game
        # finishes for real and may stop on the "new personal record" dialog (the plugin also restarts the
        # race when a client drops, since 2026-12-06; this covers an older plugin).
        c = self.client
        if c.pending and self.start_state is not None:
            try:
                c.rewind(self.start_state)
            except TMIError:
                pass
        c.close()  # disconnects while paused; the game then runs on by itself

    # ------------------------------------------------------------------ extras

    def save_state(self) -> bytes:
        """Savestate of the current tick, e.g. for curriculum start points."""
        return self.client.save_state()

    def set_game_speed(self, speed: float) -> None:
        self.client.set_speed(speed)

    @property
    def layout(self) -> dict[str, slice]:
        return self.obs_builder.layout

    @property
    def map_key(self) -> str:
        """The map's name in a run's map-slot table: the center line's map name, else its file name."""
        return self.centerline.meta.get("map_name") or Path(self.cfg.centerline).stem

    # ------------------------------------------------------------------ internals

    def _info(self, state: CarState, proj: Projection) -> dict:
        return {
            "race_time_ms": state.race_time,
            "progress_m": proj.s,
            "progress": proj.s / self.centerline.length,
            "speed_kmh": state.speed * 3.6,
            "lateral_m": proj.lateral,
            "center_distance_m": proj.distance,
            "wall_contact": state.lateral_contact,
            "airborne": not state.wheel_contact.any(),
            "sliding": bool(state.wheel_sliding.any()),
            "finished": state.finished,
            "finish_time_ms": state.finish_time if state.finished else None,
            "start_index": self.start_index,
            "section_times_ms": tuple(self._section_times),
        }

    def _track_flight(self, state: CarState, airborne: bool, final_jump: bool) -> None:
        if airborne:
            if self._air_start is None:
                self._air_start, self._air_start_final = state.race_time, final_jump
        elif self._air_start is not None:
            if self._air_start_final and state.race_time - self._air_start >= self.cfg.landing_min_air_ms:
                self._landing_time = state.race_time
            if self._air_start_final:
                self._final_air_ms = max(self._final_air_ms, self._flight_end(state) - self._air_start)
            self._air_start = None

    @staticmethod
    def _flight_end(state: CarState) -> int:
        """Race time a flight is measured up to: this tick, or the finish if it came first."""
        return min(state.race_time, state.finish_time) if state.finished else state.race_time

    def _final_air_time(self, state: CarState) -> int:
        """The longest flight (ms) that took off in the final jump, the one in progress included."""
        if self._air_start is not None and self._air_start_final:
            return max(self._final_air_ms, self._flight_end(state) - self._air_start)
        return self._final_air_ms

    def _landed_at_finish(self, state: CarState) -> bool:
        """Whether a finish earns landing_bonus (see EnvConfig)."""
        cfg = self.cfg
        if self._air_start is not None:  # still flying
            return self._air_start_final and state.race_time - self._air_start >= cfg.landing_min_air_ms
        return self._landing_time is not None and state.finish_time - self._landing_time <= cfg.landing_window_ms

    def _slide_zone(self, state: CarState, s: float) -> int | None:
        """The slide zone the car is in: by progress (slide_zones_m) or by position (slide_zones_xz)."""
        if self._slide_polygons:
            xz = state.position[[0, 2]]
            return next((k for k, polygon in enumerate(self._slide_polygons) if in_polygon(xz, polygon)), None)
        return next((k for k, (lo, hi) in enumerate(self.cfg.slide_zones_m) if lo <= s < hi), None)

    def _slide_reward(self, state: CarState, zone: int | None, slip_deg: float) -> float:
        """slide_reward_per_kmh times the km/h gained in a slide zone, while sliding (see EnvConfig)."""
        cfg = self.cfg
        speed = state.speed * 3.6
        previous, self._speed_kmh = self._speed_kmh, speed
        top, self._top_kmh = self._top_kmh, max(self._top_kmh, speed)
        if zone is None:
            return 0.0
        self._zone_slip_sum += abs(slip_deg)
        self._zone_steps += 1
        if cfg.slide_full_slip_deg is None:
            best = self._zone_best.get(zone, previous)  # entering the zone: measured from the step before
            self._zone_best[zone] = max(best, speed)
            sliding = 1.0 if state.wheel_sliding.any() else 0.0
        else:
            best = top
            sliding = min(1.0, abs(slip_deg) / cfg.slide_full_slip_deg)
        if sliding and speed > best:
            return cfg.slide_reward_per_kmh * (speed - best) * sliding
        return 0.0

    def _check_inputs(self, a: int, state: CarState) -> None:
        """Wakes, then gives up on, a game that ignores the inputs."""
        accelerate = self.actions.inputs(a).accelerate
        if accelerate and state.input_gas:
            self._woken = False
        self._ignored_steps = self._ignored_steps + 1 if accelerate and not state.input_gas else 0
        if self._ignored_steps < INPUT_WAKE_STEPS:
            return
        if self._woken:
            raise InputsIgnoredError(
                f"the game on port {self.cfg.port} ignores the inputs (InputGas 0 with accelerate held), even after a "
                "click was posted to its window: click the game window once, then resume"
            )
        log.warning("the game on port %d ignores the inputs: clicking its window and reconnecting", self.cfg.port)
        self._wake()
        raise TMIError(f"the game on port {self.cfg.port} ignored the inputs; woke its window, reconnecting")

    def _wake(self) -> None:
        """Clicks the game window (launcher.wake_inputs) while the game runs on its own: a click posted while
        the plugin holds the game in lockstep has no effect (seen 2026-11-01). Disconnects; the next reset
        reconnects and captures a new start state."""
        self.client.close()
        if not wake_inputs(self.cfg.port):
            log.warning("found no window of the game on port %d to click", self.cfg.port)
        time.sleep(WAKE_WAIT_S)
        self._woken = True
        self.start_state = None

    def _speedslide_reward(self, state: CarState, zone: int | None, slip_deg: float,
                           progress: float) -> tuple[float, float | None]:
        """This step's speedslide reward (see EnvConfig) and the perfect slip angle it was measured
        against (None where the reward does not apply)."""
        cfg = self.cfg
        if not cfg.speedslide_reward_per_m or state.speed * 3.6 < cfg.speedslide_min_kmh:
            return 0.0, None
        if zone is None and (cfg.slide_zones_m or cfg.slide_zones_xz):
            return 0.0, None
        multiplier = surface_multiplier(state.wheel_contact, state.wheel_material)
        forward = float(world_to_local(state.rotation, state.linear_speed)[2])
        if multiplier == 0.0 or forward <= 0.0:  # in the air, or not moving forward
            return 0.0, None
        perfect = perfect_slip_deg(forward, multiplier)
        self._speedslide_ratio_sum += abs(slip_deg) / perfect
        self._speedslide_steps += 1
        share = closeness(slip_deg, perfect, cfg.speedslide_tolerance)
        return cfg.speedslide_reward_per_m * share * max(0.0, progress), perfect

    def _drift_reward(self, state: CarState, s: float, slip_deg: float, airborne: bool) -> float:
        """drift_reward_per_s for this step, times the slip angle's share (see EnvConfig)."""
        cfg = self.cfg
        if not cfg.drift_reward_per_s or airborne or state.speed * 3.6 < cfg.drift_min_speed_kmh:
            return 0.0
        if cfg.drift_zones_m and not any(lo <= s < hi for lo, hi in cfg.drift_zones_m):
            return 0.0
        slip = abs(slip_deg)
        if slip > cfg.drift_max_slip_deg:
            return 0.0
        share = (slip - cfg.drift_min_slip_deg) / (cfg.drift_full_slip_deg - cfg.drift_min_slip_deg)
        return cfg.drift_reward_per_s * min(1.0, max(0.0, share)) * cfg.step_ms / 1000

    def _wall_contact(self, state: CarState, s: float) -> bool:
        """Notes where a wall contact begins; whether the car touches a wall inside a zone (see EnvConfig)."""
        cfg = self.cfg
        touching = state.lateral_contact
        if touching and not self._touching_wall:
            self._wall_hits.append(round(float(s), 1))
        self._touching_wall = touching
        if not touching or not (cfg.wall_contact_penalty or cfg.wall_contact_ends):
            return False
        return not cfg.wall_contact_zones_m or any(lo <= s < hi for lo, hi in cfg.wall_contact_zones_m)

    def _reverse_m(self, state: CarState, proj: Projection) -> float:
        """Metres moved backward along the line this step, inside reverse_penalty_until_m (see EnvConfig).

        From the velocity, not from progress: behind the line's first point progress stays at 0."""
        until = self.cfg.reverse_penalty_until_m
        if until is not None and proj.s >= until:
            return 0.0
        along = float(state.linear_speed[[0, 2]] @ proj.tangent)  # horizontal, + = toward the finish
        return max(0.0, -along) * self.cfg.step_ms / 1000

    def _ghost_lead(self, race_time_ms: int, s: float) -> float | None:
        """Seconds ahead of the reference ghost (negative = behind) at progress s; None without one."""
        return None if self.ghost is None else self.ghost.time_at(s) - race_time_ms / 1000

    def _ghost_potential(self, race_time_ms: int, s: float) -> float:
        lead = self._ghost_lead(race_time_ms, s)
        return 0.0 if lead is None else self.cfg.ghost_reward_per_s * lead

    def _fell(self, state: CarState, s: float) -> bool:
        """Whether the car is more than fall_drop_m below the line's lowest point within fall_window_m."""
        cfg = self.cfg
        if cfg.fall_drop_m is None:
            return False
        line = self.centerline
        lo, hi = np.searchsorted(line.s, [s - cfg.fall_window_m, s + cfg.fall_window_m])
        lowest = line.points[max(0, min(lo, len(line.s) - 1)) : max(hi, lo + 1), 1].min()
        return bool(state.position[1] < lowest - cfg.fall_drop_m)

    def _speed_to_finish(self, state: CarState) -> float:
        """Velocity component toward the end of the line, m/s (negative when moving away)."""
        to_finish = self.centerline.points[-1] - state.position
        distance = float(np.linalg.norm(to_finish))
        return float(state.linear_speed @ to_finish) / distance if distance > 0 else 0.0

    def _send_action(self, a: int) -> None:
        """Sends the inputs and lets the game run to the next control tick.

        With analog steering every step sends the action's steering through
        the analog input, after releasing the binary keys.

        With first_steer_noise the first step adds the offset drawn at reset
        to the action's steering, pointing inward at full lock. With binary
        steering that step steers through the analog input instead, and the
        second step sets the analog input back to 0, before the binary inputs,
        in case the game lets whichever input changed last win (unverified).
        """
        inputs = self.actions.inputs(a)
        offset = self.first_steer_offset  # None without first_steer_noise
        first = offset is not None and self._steps == 0
        if self.actions.analog or first:
            steer = self.actions.steer_units(a)
            if first:
                steer += offset
                if abs(steer) > STEER_FULL:  # past full lock: the offset points inward instead
                    steer = int(np.sign(steer)) * (STEER_FULL - abs(offset))
            self.client.act(False, False, inputs.accelerate, inputs.brake, steer=steer)
        elif offset is not None and self._steps == 1:
            self.client.set_steer(0)
            self.client.act(*inputs)
        else:
            self.client.act(*inputs)

    def _ensure_ready(self) -> None:
        c = self.client
        if not c.connected:
            c.connect(wait_s=self.cfg.connect_timeout_s)
            self._configure()
        if self.start_state is None:
            c.wait_for_race_start(restart=True, timeout_s=self.cfg.connect_timeout_s)
            self._check_map()
            if self._map_loaded:  # the map command leaves the race ignoring inputs until the window is clicked
                self._map_loaded = False
                log.info("map loaded by command: clicking the game window on port %d", self.cfg.port)
                self._wake()
                c.connect(wait_s=self.cfg.connect_timeout_s)
                self._configure()  # on the map now: loads nothing
                c.wait_for_race_start(restart=True, timeout_s=self.cfg.connect_timeout_s)
            if self.cfg.hide_race_ui:
                c.toggle_ui(False)
            self.start_state = c.save_state()
            if not self.start_state:
                raise TMIError("could not save the start state (not in a race?)")

    def _configure(self) -> None:
        """Runs while the plugin is paused on the hello."""
        c, cfg = self.client, self.cfg
        if c.ping().game_state == GameState.LOCAL_RACE_END_DIALOG:
            self._leave_race_end()
        c.set_plugin_timeout(cfg.plugin_timeout_ms)
        c.set_step_period(cfg.step_ms)
        c.set_speed(cfg.game_speed)
        for command in cfg.tmi_commands:
            c.execute(command)
        if cfg.autologin:
            c.execute(f"set autologin {cfg.autologin}")

        ping = c.ping()
        if cfg.map and not (ping.in_race and self._on_expected_map()):
            log.info("loading map %s", cfg.map)
            c.execute(f"map {_quote(cfg.map)}")
            self._map_loaded = True
        elif not ping.in_race:
            log.warning("the game is not in a race: load the map, or set `map` in the config")

    def _leave_race_end(self) -> None:
        """Brings back a game stuck on the race-end screens (a race that finished without the plugin holding
        the finish; a lap faster than the session's best adds the "new personal record" dialog). From there
        the bridge cannot restart the race, and waiting for it used to time out after connect_timeout_s.
        Clicks Ok and Improve (launcher.leave_race_end, real mouse clicks) and reconnects, up to
        race_end_attempts times. Returns connected and paused on the hello."""
        c, cfg = self.client, self.cfg
        for attempt in range(1, cfg.race_end_attempts + 1):
            log.warning("the game on port %d is on the race-end screens: clicking Ok and Improve (try %d of %d; "
                        "this moves the mouse for a second)", cfg.port, attempt, cfg.race_end_attempts)
            c.close()
            if not leave_race_end(cfg.port):
                raise TMIError(f"the game on port {cfg.port} is on the race-end screens, and no window of it was "
                               "found to click")
            time.sleep(RACE_END_WAIT_S)
            c.connect(wait_s=cfg.connect_timeout_s)
            if c.ping().game_state != GameState.LOCAL_RACE_END_DIALOG:
                log.info("the game on port %d left the race-end screens", cfg.port)
                return
        raise TMIError(f"the game on port {cfg.port} is on the race-end screens (podium or new-record dialog); "
                       f"{cfg.race_end_attempts} tries to click its way out failed: click Ok, then Improve")

    def _on_expected_map(self) -> bool:
        uid = self.centerline.meta.get("map_uid")
        return uid is None or self.client.get_map().uid == uid

    def _check_map(self) -> None:
        uid = self.centerline.meta.get("map_uid")
        if uid is None:
            if self.cfg.strict_map:
                log.warning("strict_map: %s records no map uid, so the map cannot be checked", self.cfg.centerline)
            return
        current = self.client.get_map()
        if current.uid != uid and self.cfg.strict_map:
            raise MapMismatchError(
                f"the game on port {self.cfg.port} is on '{current.name}' (uid {current.uid}), but its map config "
                f"expects '{self.centerline.meta.get('map_name')}' (uid {uid}, {self.cfg.centerline}): put that "
                "instance on the right map, or fix the allocation of instances to maps"
            )
        if current.uid != uid:
            log.warning(
                "center line %s was recorded on '%s' but the game is on '%s'",
                self.cfg.centerline,
                self.centerline.meta.get("map_name"),
                current.name,
            )

    def _rewind(self, start: bytes) -> CarState:
        c = self.client
        c.current_step()  # make sure the game is paused on a tick
        if not c.rewind(start):
            log.warning("rewind failed (not in a race); restarting the race")
            c.wait_for_race_start(restart=True, timeout_s=self.cfg.connect_timeout_s)
            if not c.rewind(start):
                raise TMIError("rewind to the start state failed")
        return c.get_state()

    def _check_rotation(self, state: CarState) -> None:
        if np.linalg.norm(state.local_speed) < 10.0:
            return
        self._rotation_checked = True
        active, other = rotation_check(state)
        if active > 0.1 and other < 0.05:
            log.error(
                "rotation convention looks transposed (error %.2f vs %.2f): "
                "flip ROTATION_COLUMNS_ARE_AXES in tmnf_rl/env/geometry.py",
                active,
                other,
            )
        elif active > 0.1:
            log.warning("could not confirm the rotation convention (errors %.2f / %.2f)", active, other)


def forward_speed(state: CarState) -> float:
    """Velocity along the car's nose, m/s (negative when reversing)."""
    return float(world_to_local(state.rotation, state.linear_speed)[2])


def _quote(path: str) -> str:
    return path if path.startswith('"') else f'"{path}"'


def make_env(config: EnvConfig | str | Path, port: int | None = None) -> TMNFEnv:
    if not isinstance(config, EnvConfig):
        config = EnvConfig.from_yaml(config)
    if port is not None:
        config = config.replace(port=port)
    return TMNFEnv(config)


def make_vec_env(config: EnvConfig | str | Path, ports: list[int]) -> gym.vector.AsyncVectorEnv:
    """One subprocess per game instance (see tmnf_rl.tools.launch)."""
    return gym.vector.AsyncVectorEnv([functools.partial(make_env, config, port) for port in ports])
