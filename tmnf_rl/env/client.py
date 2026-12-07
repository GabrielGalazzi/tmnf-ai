"""Python side of the TMRL Bridge plugin (plugin/TMRLBridge.as).

The plugin blocks the game on every control tick and sends an S_STEP message
with the car state. While it waits, Python may send any number of commands
(set inputs, rewind, ...); C_CONTINUE lets the game run until the next tick.
`TMIClient.pending` tells whether the game is currently waiting on us.
"""

from __future__ import annotations

import logging
import select
import socket
import struct
import time
from dataclasses import dataclass

from .protocol import DEFAULT_PORT, MIN_PROTOCOL_VERSION, PROTOCOL_VERSION, GameState, Msg
from .state import STATE_STRUCT, CarState

log = logging.getLogger(__name__)

_I32 = struct.Struct("<i")


class TMIError(RuntimeError):
    """Connection lost, timed out or protocol mismatch."""


@dataclass(frozen=True)
class MapInfo:
    name: str
    uid: str


@dataclass(frozen=True)
class PingInfo:
    game_state: int
    in_race: bool
    race_time: int


class TMIClient:
    def __init__(self, port: int = DEFAULT_PORT, host: str = "127.0.0.1", timeout_s: float = 30.0):
        self.port = port
        self.host = host
        self.timeout_s = timeout_s
        self.pending = False  # the plugin is blocked waiting for C_CONTINUE
        self.last_state: CarState | None = None  # state of the pending step, if any
        self._sock: socket.socket | None = None
        self._queued_step: CarState | None = None  # S_STEP that arrived while awaiting a reply
        self.plugin_version = PROTOCOL_VERSION  # what the plugin's hello said

    # ------------------------------------------------------------------ connection

    @property
    def connected(self) -> bool:
        return self._sock is not None

    def connect(self, wait_s: float = 120.0) -> int:
        """Connects and completes the hello handshake. Returns the game state.

        The plugin stays blocked after the hello (pending=True) so the caller can
        configure it before calling continue_().
        """
        deadline = time.monotonic() + wait_s
        while True:
            try:
                sock = socket.create_connection((self.host, self.port), timeout=2.0)
                break
            except OSError as err:
                if time.monotonic() > deadline:
                    raise TMIError(
                        f"could not connect to the TMRL Bridge on {self.host}:{self.port}. "
                        "Is the game running with the plugin loaded?"
                    ) from err
                time.sleep(0.5)

        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock = sock
        self.pending = False
        self.last_state = None
        self._queued_step = None

        # The plugin only greets us once the game has left its start-up screen.
        tag = self._read_i32(timeout_s=max(1.0, deadline - time.monotonic()))
        if tag != Msg.S_HELLO:
            self.close()
            raise TMIError(f"expected hello from the plugin, got message {tag}")
        version, game_state = self._read_struct("<ii")
        if not MIN_PROTOCOL_VERSION <= version <= PROTOCOL_VERSION:
            self.close()
            raise TMIError(
                f"plugin protocol v{version}, client v{PROTOCOL_VERSION}: reinstall plugin/TMRLBridge.as"
            )
        self.plugin_version = version
        self.pending = True
        log.info("connected to TMRL Bridge on port %d (game state %d)", self.port, game_state)
        return game_state

    def close(self) -> None:
        """Disconnects; the plugin then releases the controls and resets the game speed.

        The disconnect is sent while the game is paused on a step. Otherwise the
        game's next step message can reach us after we close: Windows answers
        unread data with a connection reset, the reset also discards our
        disconnect on the plugin's side, and the game stays paused (window "Not
        Responding") until the plugin's timeout runs out.
        """
        if self._sock is None:
            return
        try:
            if not self.pending and self._queued_step is None:
                ready, _, _ = select.select([self._sock], [], [], 0.5)  # no step comes in the menus
                if ready:
                    self.wait_step(timeout_s=0.5)
            self._send(_I32.pack(Msg.C_DISCONNECT))
        except TMIError:
            pass  # the connection is already gone
        if self._sock is not None:
            self._sock.close()
        self._sock = None
        self.pending = False
        self.last_state = None
        self._queued_step = None

    def __enter__(self) -> TMIClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ stepping

    def continue_(self) -> None:
        """Lets the game run until the next control tick."""
        if not self.pending:
            return
        self._send(struct.pack("<i", Msg.C_CONTINUE))
        self.pending = False
        self.last_state = None

    def act(self, left: bool, right: bool, accelerate: bool, brake: bool, steer: int | None = None) -> None:
        """Sets the binary inputs (and the analog steering, if given) and continues, in a single packet."""
        self._require_pending("act")
        packet = struct.pack("<i4B", Msg.C_SET_INPUTS, left, right, accelerate, brake)
        if steer is not None:
            packet += struct.pack("<ii", Msg.C_SET_STEER, int(steer))
        self._send(packet + struct.pack("<i", Msg.C_CONTINUE))
        self.pending = False
        self.last_state = None

    def wait_step(self, timeout_s: float | None = None) -> CarState:
        """Blocks until the next S_STEP. The game is then paused (pending=True)."""
        if self._queued_step is not None:
            state, self._queued_step = self._queued_step, None
            return state
        if self.pending:
            raise TMIError("the game is waiting for us: call continue_() or act() before wait_step()")
        tag = self._read_i32(timeout_s)
        if tag != Msg.S_STEP:
            raise TMIError(f"expected a step message, got {tag}")
        return self._read_step_payload()

    def current_step(self, timeout_s: float | None = None) -> CarState:
        """The paused step if there is one, otherwise the next one."""
        if self.pending and self.last_state is not None:
            return self.last_state
        self.continue_()  # releases a pending hello
        return self.wait_step(timeout_s)

    def wait_for_race_start(self, restart: bool = True, timeout_s: float = 120.0) -> CarState:
        """Advances to race time 0 and returns that (paused) step.

        With restart=True a race already under way is restarted with give_up().
        """
        state = self.current_step(timeout_s)
        restarted = False
        if restart and state.race_time > 0:
            self.give_up()
            restarted = True
        seen_countdown = state.race_time < 0
        while not (state.race_time == 0 and (seen_countdown or not restarted)):
            self.continue_()
            state = self.wait_step(timeout_s)
            seen_countdown |= state.race_time < 0
        return state

    # ------------------------------------------------------------------ commands

    def set_inputs(self, left: bool, right: bool, accelerate: bool, brake: bool) -> None:
        self._send(struct.pack("<i4B", Msg.C_SET_INPUTS, left, right, accelerate, brake))

    def set_steer(self, value: int) -> None:
        """Analog steering in [-65536, 65536]."""
        self._send(struct.pack("<ii", Msg.C_SET_STEER, int(value)))

    def set_speed(self, speed: float) -> None:
        self._send(struct.pack("<if", Msg.C_SET_SPEED, speed))

    def set_step_period(self, period_ms: int) -> None:
        if period_ms % 10:
            raise ValueError("the step period must be a multiple of 10 ms (one physics tick)")
        self._send(struct.pack("<ii", Msg.C_SET_STEP_PERIOD, period_ms))

    def set_plugin_timeout(self, timeout_ms: int) -> None:
        """How long the plugin waits for us before dropping the connection."""
        self._send(struct.pack("<iI", Msg.C_SET_TIMEOUT, timeout_ms))

    def execute(self, command: str) -> None:
        """Runs a TMInterface console command, e.g. 'map "My Challenges/Toy.Challenge.Gbx"'."""
        data = command.encode()
        self._send(struct.pack("<ii", Msg.C_EXECUTE, len(data)) + data)

    def give_up(self) -> None:
        self._send(struct.pack("<i", Msg.C_GIVE_UP))

    def toggle_ui(self, visible: bool) -> None:
        self._send(struct.pack("<ii", Msg.C_TOGGLE_UI, int(visible)))

    def get_state(self) -> CarState:
        self._request(struct.pack("<i", Msg.C_GET_STATE))
        return CarState.from_bytes(self._recv_exact(STATE_STRUCT.size))

    def save_state(self) -> bytes:
        """Serialized simulation state; empty when not in a race."""
        self._request(struct.pack("<i", Msg.C_SAVE_STATE))
        (length,) = self._read_struct("<i")
        return self._recv_exact(length) if length > 0 else b""

    def rewind(self, state: bytes) -> bool:
        """Rewinds to a state from save_state(). False if not in a race."""
        self._request(struct.pack("<ii", Msg.C_REWIND, len(state)) + state)
        (ok,) = self._read_struct("<i")
        return bool(ok)

    def save_slot(self, slot: int) -> bool:
        """Keeps a savestate of the current tick inside the game (protocol 2), never serialized."""
        self._require_protocol(2, "save_slot")
        self._request(struct.pack("<ii", Msg.C_SAVE_SLOT, slot))
        (ok,) = self._read_struct("<i")
        return bool(ok)

    def rewind_slot(self, slot: int) -> bool:
        """Rewinds to a state kept by save_slot(). False if not in a race or the slot is empty."""
        self._require_protocol(2, "rewind_slot")
        self._request(struct.pack("<ii", Msg.C_REWIND_SLOT, slot))
        (ok,) = self._read_struct("<i")
        return bool(ok)

    def _require_protocol(self, version: int, what: str) -> None:
        if self.plugin_version < version:
            raise TMIError(f"{what} needs plugin protocol v{version} (the game runs v{self.plugin_version}): "
                           "run python -m tmnf_rl.tools.install_plugin while nothing is training")

    def get_map(self) -> MapInfo:
        self._request(struct.pack("<i", Msg.C_GET_MAP))
        (name_len,) = self._read_struct("<i")
        name = self._recv_exact(name_len).decode("utf-8", errors="replace")
        (uid_len,) = self._read_struct("<i")
        uid = self._recv_exact(uid_len).decode("utf-8", errors="replace")
        return MapInfo(name=name, uid=uid)

    def ping(self) -> PingInfo:
        self._request(struct.pack("<i", Msg.C_PING))
        game_state, in_race, race_time = self._read_struct("<iii")
        return PingInfo(game_state=game_state, in_race=bool(in_race), race_time=race_time)

    def in_menus(self) -> bool:
        return self.ping().game_state == GameState.MENUS

    # ------------------------------------------------------------------ plumbing

    def _require_pending(self, what: str) -> None:
        if not self.pending:
            raise TMIError(f"{what}() needs the game to be paused on a step; call wait_step() first")

    def _request(self, payload: bytes) -> None:
        """Sends a request and reads up to its S_RESPONSE tag.

        If the request was sent while the game was running, the plugin answers
        on its next control tick, so an S_STEP can arrive first; it is queued
        and returned by the next wait_step().
        """
        self._send(payload)
        while True:
            tag = self._read_i32()
            if tag == Msg.S_RESPONSE:
                return
            if tag == Msg.S_STEP and self._queued_step is None:
                self._queued_step = self._read_step_payload()
                continue
            raise TMIError(f"unexpected message {tag} while waiting for a reply")

    def _read_step_payload(self) -> CarState:
        state = CarState.from_bytes(self._recv_exact(STATE_STRUCT.size))
        self.pending = True
        self.last_state = state
        return state

    def _send(self, data: bytes) -> None:
        if self._sock is None:
            raise TMIError("not connected")
        try:
            self._sock.sendall(data)
        except OSError as err:
            self._lost(err)

    def _read_i32(self, timeout_s: float | None = None) -> int:
        return _I32.unpack(self._recv_exact(4, timeout_s))[0]

    def _read_struct(self, fmt: str) -> tuple:
        return struct.unpack(fmt, self._recv_exact(struct.calcsize(fmt)))

    def _recv_exact(self, n: int, timeout_s: float | None = None) -> bytes:
        if self._sock is None:
            raise TMIError("not connected")
        self._sock.settimeout(self.timeout_s if timeout_s is None else timeout_s)
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        try:
            while got < n:
                k = self._sock.recv_into(view[got:])
                if k == 0:
                    raise ConnectionResetError("connection closed by the plugin")
                got += k
        except OSError as err:  # includes socket.timeout
            self._lost(err)
        return bytes(buf)

    def _lost(self, err: Exception) -> None:
        sock, self._sock = self._sock, None
        self.pending = False
        if sock is not None:
            sock.close()
        raise TMIError(f"lost connection to the TMRL Bridge on port {self.port}: {err}") from err
