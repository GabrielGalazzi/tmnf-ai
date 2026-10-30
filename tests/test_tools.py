"""Smoke tests: the command-line tools against the fake game."""

import sys

import pytest
import yaml

from tmnf_rl.tools import benchmark, check_determinism, drive_baseline, probe

from .fake_game import FakeGame, fake_centerline


@pytest.fixture
def game():
    with FakeGame() as g:
        yield g


@pytest.fixture
def config(tmp_path, game):
    centerline = tmp_path / "fake.npy"
    fake_centerline().save(centerline)
    path = tmp_path / "fake.yaml"
    path.write_text(yaml.safe_dump({"centerline": str(centerline), "port": game.port}))
    return str(path)


def run_main(module, monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    try:
        module.main()
    except SystemExit as exit_:
        return exit_.code or 0
    return 0


def test_probe_passes_on_consistent_conventions(game, monkeypatch, capsys):
    probe.failures = 0
    assert run_main(probe, monkeypatch, "--port", str(game.port)) == 0
    out = capsys.readouterr().out
    assert "FAIL" not in out and "all checks passed" in out


def test_check_determinism(config, monkeypatch, capsys):
    assert run_main(check_determinism, monkeypatch, "--config", config, "--steps", "120", "--runs", "2") == 0
    assert "deterministic" in capsys.readouterr().out


def test_drive_baseline_finishes(config, monkeypatch, capsys):
    assert run_main(drive_baseline, monkeypatch, "--config", config, "--episodes", "1") == 0
    assert "1/1 laps finished" in capsys.readouterr().out


def test_benchmark_single_instance(config, monkeypatch, capsys):
    assert run_main(benchmark, monkeypatch, "--config", config, "--speeds", "1", "--steps", "100") == 0
    out = capsys.readouterr().out
    assert "steps/s" in out and "anomalies 0.0" in out
