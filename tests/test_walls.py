"""Block reading and the wall model behind the env's rays, without a game."""

from pathlib import Path

import numpy as np
import pytest

from tmnf_rl.env.blocks import Block, read_blocks
from tmnf_rl.env.centerline import Centerline
from tmnf_rl.env.geometry import xz
from tmnf_rl.env.walls import WallMap

REPLAY = Path(__file__).resolve().parents[1] / "Example_replay.gbx"
A01_LINE = Path(__file__).resolve().parents[1] / "maps" / "A01-Race-ground.npy"


def line_through(*points) -> Centerline:
    p = np.array(points, dtype=float)
    return Centerline.from_trajectory(np.stack([p[:, 0], np.zeros(len(p)), p[:, 1]], axis=1))


def straight_band() -> WallMap:
    """Five blocks along +x: border (z=0), base (z=1), border (z=2), plus an unconnected base far away."""
    blocks = [Block("StadiumCircuitBase", 0, x, 2, 1, 0) for x in range(5)]
    blocks += [Block("StadiumCircuitBorderStraight", 0, x, 2, 0, 0) for x in range(5)]
    blocks += [Block("StadiumCircuitBorderStraight", 2, x, 2, 2, 0) for x in range(5)]
    blocks.append(Block("StadiumCircuitBase", 0, 20, 2, 20, 0))
    return WallMap.from_blocks(blocks, line_through((10, 48), (150, 48)), border_floor_m=4.0)


def test_straight_band_has_a_strip_of_floor_along_each_border():
    walls = straight_band()
    assert walls.meta["line_points_off_floor"] == 0
    z = np.arange(20.25, 76, 0.5)
    on = walls.is_floor(np.stack([np.full_like(z, 80.0), z], axis=1))
    assert z[on].min() == pytest.approx(28.25) and z[on].max() == pytest.approx(67.75)  # 4 m into each border
    assert not walls.is_floor(np.array([[20 * 32 + 16, 20 * 32 + 16]]))[0]  # not connected to the line

    d = walls.cast(np.array([[80.0, 48.0], [80.0, 48.0]]), np.array([[0.0, 1.0], [np.sqrt(0.5), np.sqrt(0.5)]]), 50.0)
    assert d[0] == pytest.approx(20.0, abs=0.5)
    assert d[1] == pytest.approx(20.0 * np.sqrt(2), abs=0.75)
    assert walls.cast(np.array([80.0, 48.0]), np.array([1.0, 0.0]), 50.0)[0] == 50.0  # capped
    assert walls.cast(np.array([80.0, 10.0]), np.array([0.0, 1.0]), 50.0)[0] == 0.0  # starts in the wall


def test_wheel_rays_point_45_degrees_outward():
    walls = straight_band()
    heading = np.array([1.0, 0.0])  # +x; left is -z (right-handed world)
    rays = walls.wheel_rays(np.array([80.0, 9.0, 48.0]), heading, 50.0)
    # front-left wheel (81.5, 47.1) toward (+x, -z): the z = 28 wall after (47.1 - 28) / sin 45 = 27.0 m
    assert rays == pytest.approx([27.0] * 4, abs=0.75)
    off = walls.wheel_rays(np.array([80.0, 9.0, 58.0]), heading, 50.0)  # 10 m toward +z (the right)
    assert off[[1, 3]] == pytest.approx([12.9] * 2, abs=0.75) and off[[0, 2]] == pytest.approx([41.1] * 2, abs=0.75)


def test_curve_pieces():
    # GTCurve2Out dir 1 at (2, 2): floor within 32 m of its corner (64, 64), plus the 4 m strip
    out = [Block("StadiumCircuitBorderGTCurve2Out", 1, 2, 2, 2, 0), Block("StadiumCircuitBase", 0, 1, 2, 2, 0)]
    walls = WallMap.from_blocks(out, line_through((40, 80), (64 + 20, 64 + 10)), border_floor_m=4.0)
    r = np.array([30.0, 35.0, 39.0])
    on = walls.is_floor(np.stack([64 + r * np.cos(0.4), 64 + r * np.sin(0.4)], axis=1))
    assert on.tolist() == [True, True, False]  # the outer wall is a 36 m arc

    # BorderCornerIn dir 0 at (1, 1): floor beyond 32 m of its corner (32, 32), minus the strip: a 28 m arc
    inner = [Block("StadiumCircuitBorderCornerIn", 0, 1, 2, 1, 0), Block("StadiumCircuitBase", 0, 2, 2, 1, 0)]
    walls = WallMap.from_blocks(inner, line_through((60, 60), (90, 48)), border_floor_m=4.0)
    r = np.array([24.0, 30.0])
    on = walls.is_floor(np.stack([32 + r * np.sqrt(0.5), 32 + r * np.sqrt(0.5)], axis=1))
    assert on.tolist() == [False, True]


def test_save_and_load(tmp_path):
    walls = straight_band()
    walls.save(tmp_path / "w.npz")
    loaded = WallMap.load(tmp_path / "w.npz")
    assert np.array_equal(loaded.floor, walls.floor) and np.array_equal(loaded.origin, walls.origin)
    assert loaded.resolution == walls.resolution and loaded.meta == walls.meta


@pytest.mark.skipif(not REPLAY.exists(), reason="Example_replay.gbx not present")
def test_a01_blocks_and_walls():
    a01 = read_blocks(REPLAY)
    assert (a01.name, a01.uid, len(a01.blocks)) == ("A01-Race", "BeySZdnfuSh4nHY5xztiXLmlrXe", 397)
    ring = [b for b in a01.blocks if b.name == "StadiumCheckpointRingV"]
    assert [(b.dir, b.x, b.y, b.z) for b in ring] == [(1, 15, 10, 5)]

    line = Centerline.load(A01_LINE)
    walls = WallMap.from_blocks(a01.blocks, line)
    assert walls.meta["line_points_off_floor"] == 0  # the WR ghost never drives through a modeled wall
    ij = np.floor((xz(line.points) - walls.origin) / walls.resolution).astype(int)
    assert 0.5 <= walls.clearance()[ij[:, 0], ij[:, 1]].min() <= 1.5  # and touches them at apexes
