"""In-process stand-in for TMNF + plugin/TMRLBridge.as.

A kinematic car on a flat L-shaped track (150 m straight, 90 degree left turn
of radius 40 m, 150 m straight), simulated in 10 ms ticks and served over the
real bridge protocol, so the client and environment can be tested without
the game. Its rotation matrix follows the convention in tmnf_rl/env/geometry.py.
"""

from __future__ import annotations

import math
import select
import socket
import struct
import threading

import numpy as np

from tmnf_rl.env.centerline import Centerline
from tmnf_rl.env.protocol import PROTOCOL_VERSION, STEER_FULL, GameState, Msg
from tmnf_rl.env.state import CarState

TURN_RADIUS = 40.0
STRAIGHT_1 = 150.0
STRAIGHT_2 = 150.0
FINISH_X = TURN_RADIUS + STRAIGHT_2 - 5.0
COUNTDOWN_MS = -500
MAP_NAME, MAP_UID = "FakeMap", "fake-uid"

_SAVE = struct.Struct("<idddddi")


def track_points(step: float = 0.25) -> np.ndarray:
    a = np.stack([np.zeros(600), np.linspace(0, STRAIGHT_1, 600)], axis=1)
    theta = np.linspace(0, np.pi / 2, 300)
    b = np.stack([TURN_RADIUS - TURN_RADIUS * np.cos(theta), STRAIGHT_1 + TURN_RADIUS * np.sin(theta)], axis=1)
    c = np.stack([np.linspace(TURN_RADIUS, TURN_RADIUS + STRAIGHT_2, 600), np.full(600, STRAIGHT_1 + TURN_RADIUS)], axis=1)
    xz = np.concatenate([a, b[1:], c[1:]])
    return np.stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]], axis=1)


def fake_centerline() -> Centerline:
    return Centerline.from_trajectory(track_points(), spacing=0.5, meta={"map_name": MAP_NAME, "map_uid": MAP_UID})


class _Dropped(Exception):
    pass


class FakeGame:
    def __init__(self, in_race: bool = True, start_race_time: int = COUNTDOWN_MS):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(1)
        self.server.settimeout(0.05)
        self.port = self.server.getsockname()[1]

        self.commands: list[str] = []
        self.speed = 1.0
        self.period = 50
        self.timeout_s = 10.0
        self.in_race = in_race
        self.inputs = [False, False, False, False]  # left, right, up, down
        self.analog_steer = 0  # C_SET_STEER, used while neither left nor right is held
        self.steer_commands: list[int] = []
        self.airborne = False  # set by tests: no wheel touches the ground (the car itself stays on the track)
        self.sliding = False  # set by tests: every wheel slides (the physics stay the same)
        self.slip_deg = 0.0  # set by tests: the reported velocity points this far left of the nose (same physics)
        self._restart()
        self.race_time = start_race_time

        self._conn: socket.socket | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    # ------------------------------------------------------------------ lifecycle

    def __enter__(self) -> FakeGame:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.server.close()

    # ------------------------------------------------------------------ physics

    def _restart(self) -> None:
        self.race_time = COUNTDOWN_MS
        self.x = self.z = self.psi = self.v = 0.0
        self.yaw_rate = 0.0
        self.finish_time = -1

    def _tick(self) -> None:
        if self.race_time >= 0:
            dt = 0.01
            left, right, up, down = self.inputs
            if up:
                a = 12.0
            elif down:
                a = -25.0 if self.v > 0 else -8.0
            else:
                a = -2.0 * np.sign(self.v)
            a -= 0.002 * self.v * abs(self.v)
            self.v = float(np.clip(self.v + a * dt, -15.0, 90.0))
            steer = float(left) - float(right) if left or right else -self.analog_steer / STEER_FULL
            self.yaw_rate = steer * min(2.5, abs(self.v) / 15.0) * np.sign(self.v)
            self.psi += self.yaw_rate * dt
            self.x += math.sin(self.psi) * self.v * dt
            self.z += math.cos(self.psi) * self.v * dt
        self.race_time += 10
        if self.finish_time < 0 and self.x >= FINISH_X and abs(self.z - (STRAIGHT_1 + TURN_RADIUS)) < 20:
            self.finish_time = self.race_time

    def _state(self) -> CarState:
        c, s = math.cos(self.psi), math.sin(self.psi)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        travel = self.psi + math.radians(self.slip_deg)
        linear = np.array([math.sin(travel) * self.v, 0.0, math.cos(travel) * self.v])
        return CarState(
            race_time=self.race_time if self.in_race else 0,
            tick_time=self.race_time if self.in_race else 0,
            in_race=self.in_race,
            cp_count=0,
            cp_target=1,
            finish_time=self.finish_time,
            gear=1,
            lateral_contact=False,
            wheel_contact=np.full(4, not self.airborne),
            wheel_sliding=np.full(4, self.sliding),
            wheel_material=np.zeros(4, dtype=int),
            position=np.array([self.x, 0.0, self.z]),
            rotation=rotation,
            linear_speed=linear,
            angular_speed=np.array([0.0, self.yaw_rate, 0.0]),
            local_speed=rotation.T @ linear,
            rpm=0.0,
            input_steer=float(self.inputs[0]) - float(self.inputs[1]) if self.inputs[0] or self.inputs[1]
            else -self.analog_steer / STEER_FULL,
            input_gas=float(self.inputs[2]),
            input_brake=float(self.inputs[3]),
            turning_rate=0.0,
            wheel_damper=np.zeros(4),
        )

    # ------------------------------------------------------------------ protocol

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._conn, _ = self.server.accept()
            except (socket.timeout, OSError):
                continue
            self._conn.settimeout(self.timeout_s)
            try:
                game_state = GameState.LOCAL_RACE if self.in_race else GameState.MENUS
                self._send("<iii", Msg.S_HELLO, PROTOCOL_VERSION, game_state)
                self._serve_until_continue()
                while not self._stop.is_set():
                    if not self.in_race:
                        self._serve_available()
                        continue
                    if self.race_time % self.period == 0:
                        self._conn.sendall(struct.pack("<i", Msg.S_STEP) + self._state().to_bytes())
                        self._serve_until_continue()
                    self._tick()
            except (_Dropped, OSError):
                pass
            finally:
                self._conn.close()
                self._conn = None

    def _send(self, fmt: str, *values) -> None:
        self._conn.sendall(struct.pack(fmt, *values))

    def _recv(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self._conn.recv(n - len(buf))
            if not chunk:
                raise _Dropped
            buf += chunk
        return buf

    def _read(self, fmt: str):
        return struct.unpack(fmt, self._recv(struct.calcsize(fmt)))

    def _serve_until_continue(self) -> None:
        while not self._stop.is_set():
            (msg,) = self._read("<i")
            if msg == Msg.C_CONTINUE:
                return
            self._handle(msg)

    def _serve_available(self) -> None:
        ready, _, _ = select.select([self._conn], [], [], 0.01)
        if ready:
            (msg,) = self._read("<i")
            if msg != Msg.C_CONTINUE:
                self._handle(msg)

    def _handle(self, msg: int) -> None:
        if msg == Msg.C_SET_INPUTS:
            self.inputs = [b > 0 for b in self._read("<4B")]
        elif msg == Msg.C_SET_STEER:
            (self.analog_steer,) = self._read("<i")
            self.steer_commands.append(self.analog_steer)
        elif msg == Msg.C_SET_SPEED:
            (self.speed,) = self._read("<f")
        elif msg == Msg.C_SET_STEP_PERIOD:
            (period,) = self._read("<i")
            self.period = max(10, period // 10 * 10)
        elif msg == Msg.C_SET_TIMEOUT:
            self._read("<I")
        elif msg == Msg.C_EXECUTE:
            (n,) = self._read("<i")
            command = self._recv(n).decode()
            self.commands.append(command)
            if command.startswith("map "):
                self.in_race = True
                self._restart()
        elif msg == Msg.C_GET_STATE:
            self._conn.sendall(struct.pack("<i", Msg.S_RESPONSE) + self._state().to_bytes())
        elif msg == Msg.C_SAVE_STATE:
            data = (
                _SAVE.pack(self.race_time, self.x, self.z, self.psi, self.v, self.yaw_rate, self.finish_time)
                if self.in_race
                else b""
            )
            self._conn.sendall(struct.pack("<ii", Msg.S_RESPONSE, len(data)) + data)
        elif msg == Msg.C_REWIND:
            (n,) = self._read("<i")
            data = self._recv(n)
            ok = int(self.in_race and n > 0)
            if ok:
                self.race_time, self.x, self.z, self.psi, self.v, self.yaw_rate, self.finish_time = _SAVE.unpack(data)
                self.finish_time = -1
            self._send("<ii", Msg.S_RESPONSE, ok)
        elif msg == Msg.C_GIVE_UP:
            if self.in_race:
                self._restart()
        elif msg == Msg.C_GET_MAP:
            name, uid = MAP_NAME.encode(), MAP_UID.encode()
            self._conn.sendall(
                struct.pack("<ii", Msg.S_RESPONSE, len(name)) + name + struct.pack("<i", len(uid)) + uid
            )
        elif msg == Msg.C_TOGGLE_UI:
            self._read("<i")
        elif msg == Msg.C_PING:
            game_state = GameState.LOCAL_RACE if self.in_race else GameState.MENUS
            self._send("<iiii", Msg.S_RESPONSE, game_state, int(self.in_race), self.race_time if self.in_race else 0)
        elif msg == Msg.C_DISCONNECT:
            raise _Dropped
        else:
            raise _Dropped
