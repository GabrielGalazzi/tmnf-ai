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
from .geometry import rotation_check, slip_angle_deg
from .observation import OBS_CLIP, ObservationBuilder
from .protocol import STEER_FULL
from .state import CarState
from .walls import WallMap

log = logging.getLogger(__name__)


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
        if self.walls is not None and self.walls.meta.get("map_uid") != self.centerline.meta.get("map_uid"):
            log.warning("wall map %s is for map %s, the center line for %s", config.walls,
                        self.walls.meta.get("map_uid"), self.centerline.meta.get("map_uid"))
        self.obs_builder = ObservationBuilder(
            self.centerline, config.lookahead_m, config.max_center_distance_m, config.include_progress,
            self.walls, config.ray_max_m, config.include_car_dynamics, config.actions,
        )
        self.actions = config.actions
        self.action_space = spaces.Discrete(self.actions.n)
        self.observation_space = spaces.Box(-OBS_CLIP, OBS_CLIP, (self.obs_builder.size,), np.float32)

        self.client = client or TMIClient(port=config.port)
        self.start_state: bytes | None = None
        self._rotation_checked = False

        # Episode bookkeeping
        self._start_race_time = 0
        self._last_race_time = 0
        self._s = 0.0
        self._best_s = 0.0
        self._best_s_time = 0
        self._prev_action = self.actions.no_op
        self._steps = 0
        self._stall_penalty = 0.0  # per-step penalties since the last progress
        # Flights: first airborne tick of the current one (None on the ground), whether it took off
        # in the final jump, and the touchdown of the last flight that qualifies for landing_bonus.
        self._air_start: int | None = None
        self._air_start_final = False
        self._landing_time: int | None = None
        # Slide zones: the previous step's speed, the episode's top speed and, per zone entered, the
        # fastest speed reached there; episode totals for info (slide reward, |slip| over zone steps).
        self._speed_kmh = self._top_kmh = 0.0
        self._zone_best: dict[int, float] = {}
        self._slide_total, self._zone_slip_sum, self._zone_steps = 0.0, 0.0, 0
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

        start = options.get("start_state") or self.start_state
        state = self._rewind(start)
        proj = self.centerline.project(state.position)

        self._start_race_time = self._last_race_time = state.race_time
        self._s = self._best_s = proj.s
        self._best_s_time = state.race_time
        self._prev_action = self.actions.no_op
        self._steps = 0
        self._stall_penalty = 0.0
        self._air_start, self._air_start_final, self._landing_time = None, False, None
        self._speed_kmh = self._top_kmh = state.speed * 3.6
        self._zone_best = {}
        self._slide_total, self._zone_slip_sum, self._zone_steps = 0.0, 0.0, 0
        if self.cfg.first_steer_noise:
            k = int(self.cfg.first_steer_noise * STEER_FULL)
            self.first_steer_offset = int(self.np_random.integers(-k, k, endpoint=True))

        obs = self.obs_builder.build(state, proj, self._prev_action)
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

        proj = self.centerline.project(state.position, hint_s=self._s)
        progress = proj.s - self._s
        self._s = proj.s
        airborne = not state.wheel_contact.any()
        final_jump = cfg.final_jump_from_m is not None and proj.s >= cfg.final_jump_from_m
        self._track_flight(state, airborne, final_jump)

        distance_penalty = cfg.center_distance_penalty * min(1.0, proj.distance / cfg.max_center_distance_m)
        reward = cfg.progress_reward_per_m * progress
        if airborne and final_jump:
            distance_penalty = 0.0
            reward += cfg.final_jump_reward_per_m * self._speed_to_finish(state) * cfg.step_ms / 1000
        slip_deg = slip_angle_deg(state.rotation, state.linear_speed)
        slide_reward = self._slide_reward(state, proj.s, slip_deg)
        self._slide_total += slide_reward
        reward += slide_reward
        penalty = cfg.time_penalty + distance_penalty
        reward -= penalty
        if proj.s > self._best_s + cfg.no_progress_min_m:
            self._best_s, self._best_s_time = proj.s, state.race_time
            self._stall_penalty = 0.0
        else:
            self._stall_penalty += penalty

        elapsed = state.race_time - self._start_race_time
        terminated, truncated, reason = False, False, None
        landing_bonus = False
        if state.finished:
            terminated, reason = True, "finished"
            time_left_s = max(0.0, (cfg.max_episode_ms - (state.finish_time - self._start_race_time)) / 1000)
            reward += cfg.finish_bonus + cfg.finish_time_bonus_per_s * time_left_s
            if cfg.landing_bonus and self._landed_at_finish(state):
                reward += cfg.landing_bonus
                landing_bonus = True
        elif not state.in_race:
            terminated, reason = True, "left_race"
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

        self._prev_action = a
        self.last_step_real_ms = real_dt * 1000
        obs = self.obs_builder.build(state, proj, a)
        info = self._info(state, proj)
        info.update(
            race_dt_ms=race_dt, reason=reason, landing_bonus=landing_bonus, slide_reward=slide_reward,
            slip_deg=slip_deg, slide_reward_total=self._slide_total,
            zone_slip_deg=self._zone_slip_sum / self._zone_steps if self._zone_steps else None,
        )
        return obs, float(reward), terminated, truncated, info

    def close(self):
        self.client.close()  # disconnects while paused; the game then runs on by itself

    # ------------------------------------------------------------------ extras

    def save_state(self) -> bytes:
        """Savestate of the current tick, e.g. for curriculum start points."""
        return self.client.save_state()

    def set_game_speed(self, speed: float) -> None:
        self.client.set_speed(speed)

    @property
    def layout(self) -> dict[str, slice]:
        return self.obs_builder.layout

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
        }

    def _track_flight(self, state: CarState, airborne: bool, final_jump: bool) -> None:
        if airborne:
            if self._air_start is None:
                self._air_start, self._air_start_final = state.race_time, final_jump
        elif self._air_start is not None:
            if self._air_start_final and state.race_time - self._air_start >= self.cfg.landing_min_air_ms:
                self._landing_time = state.race_time
            self._air_start = None

    def _landed_at_finish(self, state: CarState) -> bool:
        """Whether a finish earns landing_bonus (see EnvConfig)."""
        cfg = self.cfg
        if self._air_start is not None:  # still flying
            return self._air_start_final and state.race_time - self._air_start >= cfg.landing_min_air_ms
        return self._landing_time is not None and state.finish_time - self._landing_time <= cfg.landing_window_ms

    def _slide_reward(self, state: CarState, s: float, slip_deg: float) -> float:
        """slide_reward_per_kmh times the km/h gained in a slide zone, while sliding (see EnvConfig)."""
        cfg = self.cfg
        speed = state.speed * 3.6
        previous, self._speed_kmh = self._speed_kmh, speed
        top, self._top_kmh = self._top_kmh, max(self._top_kmh, speed)
        zone = next((k for k, (lo, hi) in enumerate(cfg.slide_zones_m) if lo <= s < hi), None)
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
            if self.cfg.hide_race_ui:
                c.toggle_ui(False)
            self.start_state = c.save_state()
            if not self.start_state:
                raise TMIError("could not save the start state (not in a race?)")

    def _configure(self) -> None:
        """Runs while the plugin is paused on the hello."""
        c, cfg = self.client, self.cfg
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
        elif not ping.in_race:
            log.warning("the game is not in a race: load the map, or set `map` in the config")

    def _on_expected_map(self) -> bool:
        uid = self.centerline.meta.get("map_uid")
        return uid is None or self.client.get_map().uid == uid

    def _check_map(self) -> None:
        uid = self.centerline.meta.get("map_uid")
        if uid is None:
            return
        current = self.client.get_map()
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
