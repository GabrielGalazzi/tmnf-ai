import numpy as np
import pytest

from tmnf_rl.env.centerline import Centerline
from tmnf_rl.env.geometry import left_of, to_car_2d

from .fake_game import STRAIGHT_1, STRAIGHT_2, TURN_RADIUS, fake_centerline


def test_resample_is_evenly_spaced():
    raw = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 3.0], [0, 0, 10.0], [4.0, 0, 10.0]])  # with a standstill
    line = Centerline.from_trajectory(raw, spacing=0.5)
    gaps = np.linalg.norm(np.diff(line.points, axis=0), axis=1)
    assert line.length == pytest.approx(14.0, abs=0.5)
    assert gaps.max() - gaps.min() < 0.1  # the corner cuts the chord a little


def test_smoothing_keeps_spacing():
    rng = np.random.default_rng(0)
    raw = np.stack([rng.normal(0, 0.3, 400), np.zeros(400), np.linspace(0, 200, 400)], axis=1)
    line = Centerline.from_trajectory(raw, spacing=1.0, smooth_m=10.0)
    assert np.abs(line.points[:, 0]).max() < 0.3
    gaps = np.linalg.norm(np.diff(line.points, axis=0), axis=1)
    assert np.allclose(gaps, gaps.mean(), rtol=0.05)


def test_projection_progress_and_side():
    line = fake_centerline()
    expected_length = STRAIGHT_1 + np.pi / 2 * TURN_RADIUS + STRAIGHT_2
    assert line.length == pytest.approx(expected_length, rel=1e-3)

    # 3 m to the +x side on the first straight, which heads +z: +x is the left.
    p = line.project(np.array([3.0, 0.0, 50.0]))
    assert p.s == pytest.approx(50.0, abs=0.1)
    assert p.lateral == pytest.approx(3.0, abs=0.01)
    assert p.distance == pytest.approx(3.0, abs=0.01)


def test_windowed_projection_ignores_far_parts_of_the_track():
    # A hairpin: two parallel straights 10 m apart.
    up = np.stack([np.zeros(100), np.zeros(100), np.linspace(0, 100, 100)], axis=1)
    down = np.stack([np.full(100, 10.0), np.zeros(100), np.linspace(100, 0, 100)], axis=1)
    line = Centerline.from_trajectory(np.concatenate([up, down]), spacing=0.5)
    car = np.array([6.0, 0.0, 20.0])  # closer to the return straight
    assert line.project(car).s > 100
    assert line.project(car, hint_s=20.0).s == pytest.approx(20.0, abs=0.5)


def test_projection_hint_past_the_end():
    line = fake_centerline()
    p = line.project(line.points[-1] + [1.0, 0, 0], hint_s=line.length + 50)
    assert p.s == pytest.approx(line.length, abs=0.5)


def test_point_at_extrapolates_beyond_the_ends():
    line = fake_centerline()
    end = line.points[-1]
    assert np.allclose(line.point_at(line.length + 10.0), end + [10.0, 0, 0], atol=0.05)
    assert np.allclose(line.point_at(-5.0), [0, 0, -5.0], atol=0.05)
    assert line.point_at(np.array([1.0, 2.0])).shape == (2, 3)


def test_save_load_round_trip(tmp_path):
    line = fake_centerline()
    path = tmp_path / "track.npy"
    line.save(path)
    loaded = Centerline.load(path)
    assert loaded.meta["map_uid"] == "fake-uid"
    assert np.allclose(loaded.points, line.points, atol=1e-4)


def test_car_frame():
    heading = np.array([0.0, 1.0])  # facing +z
    assert np.allclose(left_of(heading), [1.0, 0.0])
    local = to_car_2d(np.array([[0.0, 10.0], [2.0, 0.0]]), np.zeros(2), heading)
    assert np.allclose(local, [[10.0, 0.0], [0.0, 2.0]])  # ahead, then to the left
