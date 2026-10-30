import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from tmnf_rl.env.centerline import Centerline
from tmnf_rl.env.replay import ReplayError, lzo1x_decompress, read_replay, strip_formatting

from .fake_game import fake_centerline

EXAMPLE = Path(__file__).resolve().parents[1] / "Example_replay.gbx"
U32 = struct.Struct("<I")


# ---------------------------------------------------------------------- builders


def lzo_literal(data: bytes) -> bytes:
    """A valid LZO1X stream that stores `data` as one literal run."""
    n = len(data)
    if 4 <= n <= 238:
        head = bytes([17 + n])
    else:
        zeros, rem = divmod(n - 18, 255)
        if rem == 0:
            zeros, rem = zeros - 1, 255
        head = b"\x00" + b"\x00" * zeros + bytes([rem])
    return head + data + b"\x11\x00\x00"


def gbx_string(s: str) -> bytes:
    b = s.encode()
    return U32.pack(len(b)) + b


def skippable(chunk_id: int, payload: bytes) -> bytes:
    return U32.pack(chunk_id) + b"PIKS" + U32.pack(len(payload)) + payload


def build_replay(positions, speeds, race_time_ms, checkpoints=(), respawns=0) -> bytes:
    header = (
        U32.pack(7) + U32.pack(3)
        + U32.pack(0x80000000) + gbx_string("ToyUid123")
        + U32.pack(0x40000000) + gbx_string("Stadium")
        + U32.pack(0x40000000) + gbx_string("me")
        + U32.pack(race_time_ms)
        + gbx_string("$f00Test$zPlayer")
        + gbx_string("login")
    )
    user = U32.pack(1) + struct.pack("<II", 0x03093000, len(header)) + header

    xml = ('<header type="challenge" version="TMc.6"><ident uid="ToyUid123" name="$oToy" author="me"/>'
           '<times bronze="40000" silver="30000" gold="25000" authortime="20000" authorscore="0"/></header>')
    embedded = b"GBX\x06\x00BUCR\x00\x30\x04\x03" + b"\x00" * 16 + xml.encode() + b"\x00" * 16

    sample_size = 61
    states = b""
    for (x, y, z), v in zip(positions, speeds):
        code = -0x8000 if v == 0 else round(1000 * math.log(v))
        states += struct.pack("<3fHhhh", x, y, z, 0, 0, 0, code) + b"\x00" * (sample_size - 20)
    record = (struct.pack("<6I", 0x0A02B000, 1, 0, 100, 9, len(states)) + states
              + struct.pack("<3I", len(positions), 0, sample_size))
    packed = zlib.compress(record)

    body = (
        U32.pack(0x03093002) + U32.pack(len(embedded)) + embedded
        + U32.pack(0x03093014) + b"\x00" * 24
        + U32.pack(0x0303F005) + struct.pack("<II", len(record), len(packed)) + packed
        + skippable(0x03092005, U32.pack(race_time_ms))
        + skippable(0x03092008, U32.pack(respawns))
        + skippable(0x0309200B, U32.pack(len(checkpoints)) + b"".join(struct.pack("<II", t, 0) for t in checkpoints))
        + U32.pack(0xFACADE01)
    )
    compressed = lzo_literal(body)
    return (b"GBX" + struct.pack("<H", 6) + b"BUCR" + struct.pack("<II", 0x03093000, len(user)) + user
            + struct.pack("<II", 2, 0) + struct.pack("<II", len(body), len(compressed)) + compressed)


SPEED = 20.0  # m/s along the fake L track
TRACK = fake_centerline()
FINISH_MS = int(TRACK.length / SPEED * 1000) // 10 * 10


@pytest.fixture
def replay_path(tmp_path):
    n = FINISH_MS // 100 + 10  # the ghost keeps recording after the finish
    positions = TRACK.point_at(np.arange(n) * SPEED * 0.1)
    path = tmp_path / "toy.Replay.Gbx"
    path.write_bytes(build_replay(positions, [SPEED] * n, FINISH_MS, checkpoints=(9000, FINISH_MS)))
    return path


# ---------------------------------------------------------------------- tests


@pytest.mark.parametrize("n", [5, 238, 239, 273, 528, 5000])
def test_lzo_literal_runs(n):
    data = bytes(range(256)) * (n // 256 + 1)
    assert lzo1x_decompress(lzo_literal(data[:n]), n) == data[:n]


def test_lzo_rejects_bad_streams():
    with pytest.raises(ReplayError):
        lzo1x_decompress(lzo_literal(b"hello world")[:-3], 11)  # no end marker
    with pytest.raises(ReplayError):
        lzo1x_decompress(lzo_literal(b"hello world"), 12)  # wrong size


def test_strip_formatting():
    assert strip_formatting("$f00Red$z $$5 $oBold$l[http://x]link") == "Red $5 Boldlink"


def test_reads_replay_fields(replay_path):
    r = read_replay(replay_path)
    assert (r.map_uid, r.map_name, r.environment, r.player) == ("ToyUid123", "Toy", "Stadium", "TestPlayer")
    assert r.race_time_ms == FINISH_MS and r.checkpoint_times_ms == (9000, FINISH_MS) and r.respawns == 0
    assert r.medal_times_ms == {"bronze": 40000, "silver": 30000, "gold": 25000, "author": 20000}
    assert r.sample_period_ms == 100 and len(r.positions) == FINISH_MS // 100 + 10
    assert np.allclose(r.speeds, SPEED, rtol=1e-3)


def test_trajectory_ends_at_the_finish(replay_path):
    traj = read_replay(replay_path).trajectory(step_ms=10)
    assert len(traj) == FINISH_MS // 10 + 1
    assert np.allclose(traj[-1], TRACK.point_at(SPEED * FINISH_MS / 1000), atol=0.05)


def test_centerline_from_replay(replay_path):
    line = Centerline.from_replay(replay_path)
    assert line.meta["map_uid"] == "ToyUid123" and line.meta["recorded_finish_ms"] == FINISH_MS
    assert line.length == pytest.approx(SPEED * FINISH_MS / 1000, abs=0.5)
    # The spline follows the 90 degree turn between samples 2 m apart.
    probe = line.points[:: 10]
    assert max(TRACK.project(p).distance for p in probe) < 0.05


def test_respawn_is_rejected(tmp_path):
    positions = TRACK.point_at(np.arange(50) * SPEED * 0.1)
    positions[30:] += [0.0, 0.0, -60.0]  # teleported back
    path = tmp_path / "respawn.Replay.Gbx"
    path.write_bytes(build_replay(positions, [SPEED] * 50, 4900))
    with pytest.raises(ReplayError, match="respawn"):
        read_replay(path).trajectory()


def test_rejects_files_that_are_not_replays(tmp_path):
    path = tmp_path / "map.Challenge.Gbx"
    path.write_bytes(b"GBX\x06\x00BUCR" + struct.pack("<II", 0x03043000, 0) + b"\x00" * 16)
    with pytest.raises(ReplayError, match="not a replay"):
        read_replay(path)
    path.write_bytes(b"not a gbx")
    with pytest.raises(ReplayError, match="not a Gbx"):
        read_replay(path)


def test_tool_writes_named_centerline(replay_path, tmp_path, monkeypatch, capsys):
    from tmnf_rl.tools import centerline_from_replay

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["centerline_from_replay", str(replay_path)])
    centerline_from_replay.main()
    assert "saved to" in capsys.readouterr().out
    assert Centerline.load(tmp_path / "maps" / "Toy.npy").meta["map_name"] == "Toy"


@pytest.mark.skipif(not EXAMPLE.exists(), reason="Example_replay.gbx not present")
def test_example_replay():
    r = read_replay(EXAMPLE)
    assert (r.map_name, r.map_uid) == ("A01-Race", "BeySZdnfuSh4nHY5xztiXLmlrXe")
    assert r.race_time_ms == 23770 and r.respawns == 0 and len(r.positions) == 268
    traj = r.trajectory()
    arc = np.linalg.norm(np.diff(traj, axis=0), axis=1).sum()
    t = np.arange(len(r.speeds)) * 0.1
    inside = t <= r.race_time_ms / 1000
    travelled = np.trapezoid(r.speeds[inside], t[inside]) + r.speeds[inside][-1] * (r.race_time_ms / 1000 - t[inside][-1])
    assert arc == pytest.approx(travelled, rel=0.005)  # the spline matches the recorded speed
