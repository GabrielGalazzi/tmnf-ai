"""Reading TMNF replays (.Replay.Gbx) to build center lines.

Only what a center line needs is decoded:

- the replay header: map uid, environment, race time, player
- the embedded map's XML header: map name and medal times
- the first ghost: car position and speed every 100 ms, finish and
  checkpoint times, respawn count

A Gbx body is LZO1X-compressed; a small pure-Python decompressor avoids a
native dependency. Many body chunks carry no size, so walking them requires
knowing every chunk format. Instead, the ghost's sample chunk is located by
its id and validated: its zlib stream must inflate to the declared size and
start with the CSceneVehicleCar class id. The ghost's time chunks are
"skippable" chunks tagged PIKS with an explicit size, so they are found
reliably the same way.
"""

from __future__ import annotations

import re
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import normalize

CLASS_REPLAY = 0x03093000
# The same class under a later engine's numbering, written by some tools (a TMNF replay, exever
# 2.11.26, whose header says type="replay": "TAS Training - SpeedSlide.Replay.Gbx")
CLASS_ALIASES = {0x2407E000: CLASS_REPLAY}
CHUNK_REPLAY_HEADER = 0x03093000
CHUNK_REPLAY_MAP = 0x03093002
CHUNKS_GHOST_SAMPLES = (0x0303F005, 0x0303F006)
CHUNK_GHOST_RACE_TIME = 0x03092005
CHUNK_GHOST_RESPAWNS = 0x03092008
CHUNK_GHOST_CHECKPOINTS = 0x0309200B
CLASS_VEHICLE_CAR = 0x0A02B000

_U32 = struct.Struct("<I")
_SAMPLE = struct.Struct("<3fHhhh")  # position, rotation (3 x quantized), speed


class ReplayError(ValueError):
    pass


@dataclass(frozen=True)
class Replay:
    map_uid: str
    map_name: str | None
    environment: str
    player: str
    race_time_ms: int  # the ghost's finish time
    checkpoint_times_ms: tuple[int, ...]
    respawns: int | None
    medal_times_ms: dict[str, int] = field(default_factory=dict)  # bronze, silver, gold, author
    sample_period_ms: int = 100
    positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # (N, 3), sample i at i * period
    speeds: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (N,) m/s

    def trajectory(self, step_ms: int = 10, max_jump_ratio: float = 1.5) -> np.ndarray:
        """Car positions every step_ms from race time 0 to the finish.

        Between samples the path is a cubic Hermite spline whose tangents
        follow the central difference of the samples, scaled to the recorded
        speed. Raises ReplayError if the car jumps between two samples
        farther than its speed allows (a respawn).
        """
        p, v = self.positions, self.speeds
        n = len(p)
        if n < 2:
            raise ReplayError("the ghost has fewer than two samples")
        period = self.sample_period_ms
        end_ms = min(self.race_time_ms if self.race_time_ms > 0 else (n - 1) * period, (n - 1) * period)

        last = int(np.ceil(end_ms / period))
        chord = np.linalg.norm(np.diff(p[: last + 1], axis=0), axis=1)
        expected = (v[:last] + v[1 : last + 1]) / 2 * period / 1000
        jumps = np.flatnonzero(chord > max_jump_ratio * expected + 3.0)
        if len(jumps):
            i = int(jumps[0])
            raise ReplayError(
                f"the car moves {chord[i]:.0f} m between {i * period} and {(i + 1) * period} ms, "
                f"far more than its speed allows (a respawn?); use a replay without respawns"
            )

        direction = np.empty_like(p)
        direction[1:-1] = p[2:] - p[:-2]
        direction[0], direction[-1] = p[1] - p[0], p[-1] - p[-2]
        tangent = normalize(direction) * (v * period / 1000)[:, None]

        t = np.arange(0.0, end_ms, step_ms)
        t = np.append(t, end_ms)
        u = t / period
        i = np.clip(np.floor(u).astype(int), 0, n - 2)
        s = (u - i)[:, None]
        h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
        h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
        return h00 * p[i] + h10 * tangent[i] + h01 * p[i + 1] + h11 * tangent[i + 1]


def read_replay(path: str | Path) -> Replay:
    data = Path(path).read_bytes()
    header_chunks, body = _split_gbx(data)

    if CHUNK_REPLAY_HEADER not in header_chunks:
        raise ReplayError("replay header chunk missing")
    r = _Reader(header_chunks[CHUNK_REPLAY_HEADER])
    version = r.u32()
    if version < 2:
        raise ReplayError(f"replay header version {version} is too old")
    map_uid, environment, _author = r.lookback(), r.lookback(), r.lookback()
    header_time = r.u32()
    player = strip_formatting(r.string())

    map_name, medals = _embedded_map_info(body)
    samples_at, period, positions, speeds = _ghost_samples(body)
    race_time = _skippable_u32(body, CHUNK_GHOST_RACE_TIME, samples_at)
    respawns = _skippable_u32(body, CHUNK_GHOST_RESPAWNS, samples_at)

    return Replay(
        map_uid=map_uid,
        map_name=map_name,
        environment=environment,
        player=player,
        race_time_ms=race_time if race_time is not None else header_time,
        checkpoint_times_ms=_checkpoint_times(body, samples_at),
        respawns=respawns,
        medal_times_ms=medals,
        sample_period_ms=period,
        positions=positions,
        speeds=speeds,
    )


def strip_formatting(text: str) -> str:
    """Removes TrackMania $-codes from a nickname or map name."""
    return re.sub(r"\$(\$|[0-9a-fA-F]{3}|[lLhH]\[[^\]]*\]|.)", lambda m: "$" if m.group(1) == "$" else "", text)


# ---------------------------------------------------------------------- gbx container


def _split_gbx(data: bytes, expected_class: int = CLASS_REPLAY) -> tuple[dict[int, bytes], bytes]:
    """Returns the header chunks and the (decompressed) body."""
    if data[:3] != b"GBX":
        raise ReplayError("not a Gbx file")
    version = struct.unpack_from("<H", data, 3)[0]
    if version < 6:
        raise ReplayError(f"Gbx version {version} is not supported")
    fmt = data[5:9]
    if fmt[:1] != b"B":
        raise ReplayError("text Gbx files are not supported")
    class_id, user_size = struct.unpack_from("<II", data, 9)
    class_id = CLASS_ALIASES.get(class_id, class_id)
    if class_id != expected_class:
        if expected_class == CLASS_REPLAY:
            raise ReplayError(f"not a replay (class 0x{class_id:08X}); expected a .Replay.Gbx")
        raise ReplayError(f"unexpected Gbx class 0x{class_id:08X} (expected 0x{expected_class:08X})")

    off = 17
    header_end = off + user_size
    chunks: dict[int, bytes] = {}
    if user_size:
        (n,) = _U32.unpack_from(data, off)
        off += 4
        table = [struct.unpack_from("<II", data, off + 8 * k) for k in range(n)]
        off += 8 * n
        for chunk_id, size in table:
            size &= 0x7FFFFFFF  # top bit marks "heavy" chunks
            chunks[chunk_id] = data[off : off + size]
            off += size
    if off != header_end:
        raise ReplayError("malformed Gbx header")

    _num_nodes, num_external = struct.unpack_from("<II", data, header_end)
    if num_external:
        raise ReplayError("Gbx files with external references are not supported")
    off = header_end + 8
    if fmt[2:3] == b"C":
        size, compressed_size = struct.unpack_from("<II", data, off)
        body = lzo1x_decompress(data[off + 8 : off + 8 + compressed_size], size)
    else:
        body = data[off:]
    return chunks, body


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self._lookback_seen = False
        self._lookback: list[str] = []

    def u32(self) -> int:
        (v,) = _U32.unpack_from(self.data, self.pos)
        self.pos += 4
        return v

    def string(self) -> str:
        n = self.u32()
        s = self.data[self.pos : self.pos + n].decode("utf-8", errors="replace")
        self.pos += n
        return s.lstrip("﻿")

    def lookback(self) -> str:
        """Gbx 'lookback' string: new strings are stored once, then referenced by index."""
        if not self._lookback_seen:
            self._lookback_seen = True
            self.u32()  # lookback version
        index = self.u32()
        if index == 0xFFFFFFFF:
            return ""
        if index & 0xC0000000:
            if index & 0x3FFFFFFF == 0:
                s = self.string()
                self._lookback.append(s)
                return s
            return self._lookback[(index & 0x3FFFFFFF) - 1]
        return str(index)  # a well-known id (collection numbers); not needed here


# ---------------------------------------------------------------------- body contents


def _embedded_map_info(body: bytes) -> tuple[str | None, dict[str, int]]:
    """Map name and medal times from the XML header of the map stored in the replay."""
    if len(body) < 8 or _U32.unpack_from(body, 0)[0] != CHUNK_REPLAY_MAP:
        return None, {}
    (size,) = _U32.unpack_from(body, 4)
    xml = re.search(rb"<header type=\"challenge\".*?</header>", body[8 : 8 + size], re.S)
    if not xml:
        return None, {}
    text = xml.group(0).decode("utf-8", errors="replace")
    name = re.search(r'<ident [^>]*name="([^"]*)"', text)
    times = re.search(r"<times ([^>]*)/>", text)
    medals = {}
    if times:
        attrs = dict(re.findall(r'(\w+)="(-?\d+)"', times.group(1)))
        for medal, key in (("bronze", "bronze"), ("silver", "silver"), ("gold", "gold"), ("author", "authortime")):
            if key in attrs and int(attrs[key]) > 0:
                medals[medal] = int(attrs[key])
    return (strip_formatting(name.group(1)) if name else None), medals


def _ghost_samples(body: bytes) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Offset of the first ghost's sample chunk, sample period, positions and speeds."""
    hits = []
    for chunk_id in CHUNKS_GHOST_SAMPLES:
        pattern = _U32.pack(chunk_id)
        i = body.find(pattern)
        while i >= 0:
            hits.append((i, chunk_id))
            i = body.find(pattern, i + 1)

    for offset, chunk_id in sorted(hits):
        pos = offset + 4 + (4 if chunk_id == 0x0303F006 else 0)  # 0x0303F006 adds an "is replaying" flag
        if pos + 8 > len(body):
            continue
        size, compressed_size = struct.unpack_from("<II", body, pos)
        if not 0 < compressed_size <= len(body) - pos - 8 or size > 64 << 20:
            continue
        try:
            record = zlib.decompress(body[pos + 8 : pos + 8 + compressed_size])
        except zlib.error:
            continue
        if len(record) == size and record[:4] == _U32.pack(CLASS_VEHICLE_CAR):
            return (offset, *_parse_samples(record))
    raise ReplayError("no ghost found in the replay")


def _parse_samples(record: bytes) -> tuple[int, np.ndarray, np.ndarray]:
    _class_id, _skip_list2, _unknown, period, _unknown2, data_size = struct.unpack_from("<6I", record, 0)
    states = record[24 : 24 + data_size]
    off = 24 + data_size
    (n,) = _U32.unpack_from(record, off)
    if n == 0:
        raise ReplayError("the ghost has no samples")
    (first,) = _U32.unpack_from(record, off + 4)
    sample_size = _U32.unpack_from(record, off + 8)[0] if n > 1 else data_size - first
    if sample_size == 0xFFFFFFFF:
        raise ReplayError("ghosts with variable-size samples are not supported")
    if sample_size < _SAMPLE.size or first + n * sample_size > data_size:
        raise ReplayError("unexpected ghost sample layout")

    positions = np.empty((n, 3))
    speeds = np.empty(n)
    for k in range(n):
        x, y, z, _angle, _axis_heading, _axis_pitch, speed = _SAMPLE.unpack_from(states, first + k * sample_size)
        positions[k] = (x, y, z)
        speeds[k] = 0.0 if speed == -0x8000 else np.exp(speed / 1000.0)
    return period, positions, speeds


def _find_skippable(body: bytes, chunk_id: int, start: int) -> bytes | None:
    """Payload of the first skippable chunk (id, 'PIKS', size, payload) at or after start."""
    i = body.find(_U32.pack(chunk_id) + b"PIKS", start)
    if i < 0:
        return None
    (size,) = _U32.unpack_from(body, i + 8)
    return body[i + 12 : i + 12 + size]


def _skippable_u32(body: bytes, chunk_id: int, start: int) -> int | None:
    payload = _find_skippable(body, chunk_id, start)
    return _U32.unpack_from(payload)[0] if payload and len(payload) >= 4 else None


def _checkpoint_times(body: bytes, start: int) -> tuple[int, ...]:
    payload = _find_skippable(body, CHUNK_GHOST_CHECKPOINTS, start)
    if not payload or len(payload) < 4:
        return ()
    (n,) = _U32.unpack_from(payload)
    if len(payload) < 4 + 8 * n:
        return ()
    return tuple(_U32.unpack_from(payload, 4 + 8 * k)[0] for k in range(n))


# ---------------------------------------------------------------------- lzo


def lzo1x_decompress(src: bytes, size: int) -> bytes:
    """LZO1X decompression (the format of Gbx bodies)."""
    out = bytearray()
    ip = 0
    state = 0  # literals copied after the last match (0-3), or 4 after a long literal run

    def extended(base: int) -> int:
        nonlocal ip
        zeros = 0
        while src[ip] == 0:
            zeros += 1
            ip += 1
        value = zeros * 255 + base + src[ip]
        ip += 1
        return value

    try:
        if src[0] > 17:
            t = src[0] - 17
            out += src[1 : 1 + t]
            ip = 1 + t
            state = t if t < 4 else 4

        while True:
            t = src[ip]
            ip += 1
            if t < 16:
                if state == 0:  # literal run
                    t = (extended(15) if t == 0 else t) + 3
                    out += src[ip : ip + t]
                    ip += t
                    state = 4
                    continue
                trailing = t & 3
                if state < 4:  # 2-byte match close behind
                    pos = len(out) - 1 - (t >> 2) - (src[ip] << 2)
                    length = 2
                else:  # 3-byte match just past the M2 window
                    pos = len(out) - 1 - 0x800 - (t >> 2) - (src[ip] << 2)
                    length = 3
                ip += 1
            elif t >= 64:  # M2
                trailing = t & 3
                pos = len(out) - 1 - ((t >> 2) & 7) - (src[ip] << 3)
                ip += 1
                length = (t >> 5) + 1
            elif t >= 32:  # M3
                length = (t & 31) + 2
                if length == 2:
                    length = extended(31) + 2
                v = src[ip] | src[ip + 1] << 8
                ip += 2
                pos = len(out) - 1 - (v >> 2)
                trailing = v & 3
            else:  # M4, or the end-of-stream marker
                length = (t & 7) + 2
                if length == 2:
                    length = extended(7) + 2
                v = src[ip] | src[ip + 1] << 8
                ip += 2
                pos = len(out) - ((t & 8) << 11) - (v >> 2)
                trailing = v & 3
                if pos == len(out):
                    break
                pos -= 0x4000

            if pos < 0:
                raise ReplayError("corrupt LZO stream (match before start)")
            if len(out) - pos >= length:
                out += out[pos : pos + length]
            else:  # overlapping match repeats the bytes being written
                for k in range(length):
                    out.append(out[pos + k])
            state = trailing
            out += src[ip : ip + trailing]
            ip += trailing
    except IndexError as err:
        raise ReplayError("truncated LZO stream") from err

    if len(out) != size:
        raise ReplayError(f"LZO stream inflated to {len(out)} bytes, expected {size}")
    return bytes(out)
