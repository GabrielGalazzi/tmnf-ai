"""Blocks of a TMNF map, from a .Challenge.Gbx or the map stored in a .Replay.Gbx.

Only the block list (body chunk 0x0304301F) is decoded: per block a lookback
name, a direction, x/y/z in blocks and flags. Walking the body chunks before
it would need every chunk format, so the chunk is found by its id instead.
Block names are lookback strings, most of them defined earlier in the body
(the block stock) and referenced by index. The table of those definitions is
rebuilt by scanning the body for new-string entries (0x40000000 or 0x80000000,
a length, printable text), which in practice yields exactly the defined
strings; a name that does not resolve raises.

Block (x, y, z) covers world x in [32x, 32x+32], z in [32z, 32z+32], base
height 8y; pieces larger than one block use their minimum corner.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

from .replay import (
    CHUNK_REPLAY_MAP, CLASS_ALIASES, CLASS_REPLAY, ReplayError, _split_gbx,
)

CLASS_CHALLENGE = 0x03043000
CHUNK_BLOCKS = 0x0304301F
BLOCK_SIZE_M = 32.0
BLOCK_HEIGHT_M = 8.0

_U32 = struct.Struct("<I")
_NEW_STRING = re.compile(rb"(?:\x00\x00\x00\x40|\x00\x00\x00\x80)(.{4})", re.S)


@dataclass(frozen=True)
class Block:
    name: str
    dir: int  # 0-3; for road blocks the driving direction is +z, -x, -z, +x
    x: int
    y: int
    z: int
    flags: int


@dataclass(frozen=True)
class MapBlocks:
    uid: str
    name: str
    blocks: tuple[Block, ...]


def read_blocks(path: str | Path) -> MapBlocks:
    """Blocks of a .Challenge.Gbx, or of the map embedded in a .Replay.Gbx."""
    data = Path(path).read_bytes()
    class_id = _U32.unpack_from(data, 9)[0] if len(data) >= 13 else None
    if CLASS_ALIASES.get(class_id, class_id) == CLASS_REPLAY:
        _, body = _split_gbx(data)
        if len(body) < 8 or _U32.unpack_from(body, 0)[0] != CHUNK_REPLAY_MAP:
            raise ReplayError("the replay holds no map")
        (size,) = _U32.unpack_from(body, 4)
        data = body[8 : 8 + size]
    _, body = _split_gbx(data, CLASS_CHALLENGE)

    defined = [(m.start(), m.end()) for m in _NEW_STRING.finditer(body)]
    pos = body.find(_U32.pack(CHUNK_BLOCKS))
    while pos >= 0:
        try:
            return _parse_block_chunk(body, pos + 4, _strings_before(body, defined, pos))
        except (ReplayError, struct.error, IndexError, UnicodeDecodeError):
            pos = body.find(_U32.pack(CHUNK_BLOCKS), pos + 1)  # the id also occurred inside other data
    raise ReplayError("block list (chunk 0x0304301F) not found")


def _strings_before(body: bytes, defined: list[tuple[int, int]], end: int) -> list[str]:
    strings = []
    for start, after in defined:
        if start >= end:
            break
        (n,) = _U32.unpack_from(body, after - 4)
        text = body[after : after + n]
        if 1 <= n <= 256 and all(32 <= c < 127 for c in text):
            strings.append(text.decode("ascii"))
    return strings


def _parse_block_chunk(body: bytes, pos: int, strings: list[str]) -> MapBlocks:
    r = _ChunkReader(body, pos, strings)
    uid, _environment, _author = r.lookback(), r.lookback(), r.lookback()
    name = r.string()
    r.lookback(), r.lookback(), r.lookback()  # decoration
    size = [r.u32() for _ in range(3)]
    r.u32()  # need_unlock
    r.u32()  # version
    count = r.u32()
    if not (0 < max(size) <= 255 and count < 100_000):
        raise ReplayError("implausible block list")
    blocks: list[Block] = []
    while len(blocks) < count:
        block_name = r.lookback()
        d, x, y, z = r.bytes(4)
        flags = r.u32()
        if flags == 0xFFFFFFFF:  # an entry that does not count as a block
            continue
        if flags & 0x8000:
            r.lookback()  # author
            r.u32()  # skin node reference
        if flags & 0x100000:
            r.u32()  # waypoint node reference
        if d > 3 or not block_name or block_name.startswith("#"):
            raise ReplayError(f"implausible block {block_name!r} dir {d}")
        blocks.append(Block(block_name, d, x, y, z, flags))
    return MapBlocks(uid=uid, name=name, blocks=tuple(blocks))


class _ChunkReader:
    def __init__(self, data: bytes, pos: int, strings: list[str]):
        self.data, self.pos, self.strings = data, pos, list(strings)

    def u32(self) -> int:
        (v,) = _U32.unpack_from(self.data, self.pos)
        self.pos += 4
        return v

    def bytes(self, n: int) -> bytes:
        out = self.data[self.pos : self.pos + n]
        if len(out) != n:
            raise ReplayError("block list truncated")
        self.pos += n
        return out

    def string(self) -> str:
        n = self.u32()
        if n > 1024:
            raise ReplayError("implausible string")
        return self.bytes(n).decode("utf-8")

    def lookback(self) -> str:
        index = self.u32()
        if index == 0xFFFFFFFF:
            return ""
        if index & 0xC0000000:
            if index & 0x3FFFFFFF == 0:
                s = self.string()
                self.strings.append(s)
                return s
            k = (index & 0x3FFFFFFF) - 1
            if k >= len(self.strings):
                raise ReplayError(f"lookback string {k} not defined")
            return self.strings[k]
        return str(index)  # a well-known id (collection numbers)
