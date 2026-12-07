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


def test_floor_from_a_top_view(tmp_path):
    """A synthetic screenshot: an 18 m strip along a path with several corners (they pin the scale)
    on grass, drawn rotated and mirrored, a light 'stand' at the image's edge and a light block away
    from the track."""
    import matplotlib.image as mpimg

    from tmnf_rl.env.topview import ORIENTATIONS, Registration, wall_map_from_image

    line = line_through((100, 100), (100, 250), (160, 250), (160, 180), (240, 180), (240, 300))
    truth = Registration(orientation=6, scale=1.3, angle=0.02, offset=(40.0, 420.0), score=0, inside=0)
    h, w = 480, 520
    vv, uu = np.mgrid[0:h, 0:w]
    world = truth.to_world(np.stack([uu.ravel(), vv.ravel()], axis=1) + 0.5)
    ij = np.floor((world - [60, 60]) / 0.5).astype(int)
    band = np.zeros((560, 560), dtype=bool)  # 0.5 m raster of the strip, by distance to the line
    gx, gz = np.mgrid[0:560, 0:560] * 0.5 + 60.25
    pts = xz(line.points)
    for k in range(0, len(pts), 4):
        band |= np.hypot(gx - pts[k, 0], gz - pts[k, 1]) <= 9.0
    ok = np.all((ij >= 0) & (ij < 560), axis=1)
    strip = np.zeros(len(world), dtype=bool)
    strip[ok] = band[ij[ok, 0], ij[ok, 1]]
    rgb = np.empty((h * w, 3), dtype=np.uint8)
    rgb[:] = (67, 91, 54)  # grass
    rgb[strip] = (215, 215, 218)
    rgb = rgb.reshape(h, w, 3)
    rgb[:, -6:] = (230, 230, 230)  # a stand reaching the edge
    rgb[20:60, 20:60] = (220, 220, 220)  # a light block off the track
    path = tmp_path / "top.png"
    mpimg.imsave(path, rgb)

    walls = wall_map_from_image(path, line)
    reg = walls.meta["registration"]
    assert reg["pixels_per_m"] == pytest.approx(1.3, rel=0.01)
    assert reg["angle_deg"] == pytest.approx(np.degrees(0.02), abs=0.3)
    assert np.allclose(ORIENTATIONS[reg["orientation"]], ORIENTATIONS[6])
    assert walls.meta["line_points_off_floor"] == 0
    p = line.points[len(line.points) // 4]  # on the first arm, which runs along +z: offsets in x
    assert walls.is_floor(np.array([[p[0] + 7.5, p[2]], [p[0] - 7.5, p[2]]])).all()
    assert not walls.is_floor(np.array([[p[0] + 10.5, p[2]], [p[0] - 10.5, p[2]]])).any()
    off = truth.to_world(np.array([[40.0, 40.0]]))  # the light block off the track is not floor
    assert not walls.is_floor(off).any()
