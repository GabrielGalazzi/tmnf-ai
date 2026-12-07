"""In-process stand-in for TMNF + plugin/TMRLBridge.as.

A kinematic car on a flat track, simulated in 10 ms ticks and served over the
real bridge protocol, so the client and environment can be tested without
the game. Its rotation matrix follows the convention in tmnf_rl/env/geometry.py.

Two tracks (FakeGame(track=...)), each its own "map" (name and uid):
- "L" (default): 150 m straight, 90 degree left turn of radius 40 m, 150 m straight.
- "R": 120 m straight, 90 degree right turn of radius 30 m, 120 m straight.
The car is not confined to the track; the finish is crossed 5 m before the
end of the track's line, within 20 m of it.
"""

from __future__ import annotations

import math
import select
import socket
import struct
import threading

import numpy as np

from tmnf_rl.env.centerline import Centerline
from tmnf_rl.env.geometry import xz
from tmnf_rl.env.protocol import PROTOCOL_VERSION, STEER_FULL, GameState, Msg
from tmnf_rl.env.state import CarState
from tmnf_rl.env.walls import WallMap

TURN_RADIUS = 40.0
STRAIGHT_1 = 150.0
STRAIGHT_2 = 150.0
COUNTDOWN_MS = -500
MAP_NAME, MAP_UID = "FakeMap", "fake-uid"
# track -> (straight, turn radius, straight, turn direction: +1 left / -1 right, map name, map uid)
TRACKS = {
    "L": (STRAIGHT_1, TURN_RADIUS, STRAIGHT_2, 1, MAP_NAME, MAP_UID),
    "R": (120.0, 30.0, 120.0, -1, "FakeMapRight", "fake-uid-right"),
}

_SAVE = struct.Struct("<idddddi")


def track_points(step: float = 0.25, track: str = "L") -> np.ndarray:
    s1, r, s2, side, _, _ = TRACKS[track]
    a = np.stack([np.zeros(600), np.linspace(0, s1, 600)], axis=1)
    theta = np.linspace(0, np.pi / 2, 300)
    b = np.stack([side * (r - r * np.cos(theta)), s1 + r * np.sin(theta)], axis=1)
    c = np.stack([side * np.linspace(r, r + s2, 600), np.full(600, s1 + r)], axis=1)
    xz = np.concatenate([a, b[1:], c[1:]])
    return np.stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]], axis=1)


def fake_centerline(track: str = "L") -> Centerline:
    _, _, _, _, name, uid = TRACKS[track]
    return Centerline.from_trajectory(track_points(track=track), spacing=0.5, meta={"map_name": name, "map_uid": uid})


def walls_around(line: Centerline, half_width: float = 10.0, resolution: float = 0.5, margin: float = 40.0) -> WallMap:
    """A road half_width metres either side of the line (as a raster: walls at about +-half_width)."""
    from scipy.ndimage import distance_transform_edt

    p = xz(line.points)
    origin = p.min(axis=0) - margin
    shape = tuple(np.ceil((p.max(axis=0) + margin - origin) / resolution).astype(int))
    on_line = np.ones(shape, dtype=bool)
    ij = np.floor((p - origin) / resolution).astype(int)
    on_line[ij[:, 0], ij[:, 1]] = False
    floor = distance_transform_edt(on_line) * resolution <= half_width
    return WallMap(floor, (float(origin[0]), float(origin[1])), resolution, {"map_uid": line.meta.get("map_uid")})


def fake_walls(track: str = "L") -> WallMap:
    return walls_around(fake_centerline(track))


class _Dropped(Exception):
    pass


class FakeGame:
    def __init__(self, in_race: bool = True, start_race_time: int = COUNTDOWN_MS, track: str = "L",
                 protocol: int = PROTOCOL_VERSION):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(1)
        self.server.settimeout(0.05)
        self.port = self.server.getsockname()[1]

        self.track = track
        self.map_name, self.map_uid = TRACKS[track][4:]
        end = track_points(track=track)[-2:, [0, 2]]
        self._finish_point, self._finish_dir = end[1], (end[1] - end[0]) / np.linalg.norm(end[1] - end[0])
        self.protocol = protocol  # what the hello says (1 = a plugin without savestate slots)
        self.slots: dict[int, bytes] = {}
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
        self.height = 0.0  # set by tests: the car's height (the line is at 0), e.g. below the track after a fall
        self.wall_contact = False  # set by tests: reported as touching a wall (the physics stay the same)
        self.ignore_inputs = False  # set by tests: inputs neither applied nor reported (the lock after a map command)
        self.race_end = False  # set by tests (with in_race False): on the race-end screens (podium, record dialog)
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
            left, right, up, down = (False,) * 4 if self.ignore_inputs else self.inputs
            if up:
                a = 12.0
            elif down:
                a = -25.0 if self.v > 0 else -8.0
            else:
                a = -2.0 * np.sign(self.v)
            a -= 0.002 * self.v * abs(self.v)
            self.v = float(np.clip(self.v + a * dt, -15.0, 90.0))
            steer = float(left) - float(right) if left or right else -self.analog_steer / STEER_FULL * (not self.ignore_inputs)
            self.yaw_rate = steer * min(2.5, abs(self.v) / 15.0) * np.sign(self.v)
            self.psi += self.yaw_rate * dt
            self.x += math.sin(self.psi) * self.v * dt
            self.z += math.cos(self.psi) * self.v * dt
        self.race_time += 10
        if self.finish_time < 0:
            d = np.array([self.x, self.z]) - self._finish_point
            along = d @ self._finish_dir
            if along >= -5.0 and abs(d @ np.array([self._finish_dir[1], -self._finish_dir[0]])) < 20:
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
            lateral_contact=self.wall_contact,
            wheel_contact=np.full(4, not self.airborne),
            wheel_sliding=np.full(4, self.sliding),
            wheel_material=np.zeros(4, dtype=int),
            position=np.array([self.x, self.height, self.z]),
            rotation=rotation,
            linear_speed=linear,
            angular_speed=np.array([0.0, self.yaw_rate, 0.0]),
            local_speed=rotation.T @ linear,
            rpm=0.0,
            input_steer=float(self.inputs[0]) - float(self.inputs[1]) if self.inputs[0] or self.inputs[1]
            else -self.analog_steer / STEER_FULL,
            input_gas=float(self.inputs[2] and not self.ignore_inputs),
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
                self._send("<iii", Msg.S_HELLO, self.protocol, self._game_state())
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

    def _game_state(self) -> int:
        if self.race_end:
            return GameState.LOCAL_RACE_END_DIALOG
        return GameState.LOCAL_RACE if self.in_race else GameState.MENUS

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
            if command.startswith("map "):  # loads its own track
                self.map_name, self.map_uid = TRACKS[self.track][4:]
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
        elif msg == Msg.C_SAVE_SLOT and self.protocol >= 2:
            (slot,) = self._read("<i")
            ok = int(self.in_race and 0 <= slot < 16)
            if ok:
                self.slots[slot] = _SAVE.pack(self.race_time, self.x, self.z, self.psi, self.v, self.yaw_rate,
                                              self.finish_time)
            self._send("<ii", Msg.S_RESPONSE, ok)
        elif msg == Msg.C_REWIND_SLOT and self.protocol >= 2:
            (slot,) = self._read("<i")
            ok = int(self.in_race and slot in self.slots)
            if ok:
                self.race_time, self.x, self.z, self.psi, self.v, self.yaw_rate, _ = _SAVE.unpack(self.slots[slot])
                self.finish_time = -1
            self._send("<ii", Msg.S_RESPONSE, ok)
        elif msg == Msg.C_GIVE_UP:
            if self.in_race:
                self._restart()
        elif msg == Msg.C_GET_MAP:
            name, uid = self.map_name.encode(), self.map_uid.encode()
            self._conn.sendall(
                struct.pack("<ii", Msg.S_RESPONSE, len(name)) + name + struct.pack("<i", len(uid)) + uid
            )
        elif msg == Msg.C_TOGGLE_UI:
            self._read("<i")
        elif msg == Msg.C_PING:
            self._send("<iiii", Msg.S_RESPONSE, self._game_state(), int(self.in_race), self.race_time if self.in_race else 0)
        elif msg == Msg.C_DISCONNECT:
            raise _Dropped
        else:
            raise _Dropped
