"""Phase 1 against the fake game: evaluation pools, training, resuming and the evaluation tool."""

import csv
import socket
import threading

import numpy as np
import pytest
import yaml

from tmnf_rl.env import EnvConfig
from tmnf_rl.es import ESConfig, MLPPolicy, MLPSpec, ParallelEvaluator, SerialEvaluator, start_run, train
from tmnf_rl.es.trainer import check_instances_agree, episode_seed
from tmnf_rl.tools import evaluate, train_es

from .fake_game import FakeGame, fake_centerline
from .test_tools import run_main


@pytest.fixture
def centerline_path(tmp_path):
    path = tmp_path / "fake.npy"
    fake_centerline().save(path)
    return str(path)


def random_params(spec: MLPSpec, n: int, seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [spec.init_params(rng, output_scale=1.0) for _ in range(n)]


def read_log(run_dir) -> list[dict]:
    return list(csv.DictReader((run_dir / "log.csv").read_text().splitlines()))


def write_configs(tmp_path, centerline_path, port, env: dict | None = None, **es) -> str:
    env_path = tmp_path / "env.yaml"
    env_path.write_text(
        yaml.safe_dump({"centerline": centerline_path, "port": port, "max_episode_ms": 3000, **(env or {})})
    )
    es_path = tmp_path / "es.yaml"
    es_path.write_text(yaml.safe_dump({"env": str(env_path), "population": 4, "checkpoint_every": 1, **es}))
    return str(es_path)


def test_scores_are_deterministic(centerline_path):
    spec = MLPSpec(obs_size=45)
    a, b = random_params(spec, 2)
    with FakeGame() as game:
        with SerialEvaluator(EnvConfig(centerline=centerline_path, port=game.port, max_episode_ms=5000), spec) as ev:
            results = ev.evaluate([a, b, a])
    assert results[0] == results[2]
    assert results[0].steps == len(results[0].actions) > 0


def test_parallel_evaluator_matches_serial(centerline_path):
    spec = MLPSpec(obs_size=45)
    params = random_params(spec, 5)
    cfg = EnvConfig(centerline=centerline_path, max_episode_ms=5000)
    with FakeGame() as g1, FakeGame() as g2:
        with ParallelEvaluator(cfg, [g1.port, g2.port], spec) as pool:
            parallel = pool.evaluate(params)
            assert check_instances_agree(pool, params[0])
        with SerialEvaluator(cfg.replace(port=g1.port), spec) as ev:
            serial = ev.evaluate(params)
    assert parallel == serial


def test_seeded_episodes_with_steering_noise(centerline_path):
    spec = MLPSpec(obs_size=45)
    params = random_params(spec, 2)
    cfg = EnvConfig(centerline=centerline_path, max_episode_ms=5000, first_steer_noise=0.00009)
    jobs, seeds = [params[0]] * 3, [1, 2, 1]
    with FakeGame() as g1, FakeGame() as g2:
        with ParallelEvaluator(cfg, [g1.port, g2.port], spec) as pool:
            parallel = pool.evaluate(jobs, seeds)
            assert check_instances_agree(pool, params[1], seed=5)
        with SerialEvaluator(cfg.replace(port=g1.port), spec) as ev:
            serial = ev.evaluate(jobs, seeds)
            with pytest.raises(ValueError, match="seeds"):
                ev.evaluate(jobs, seeds[:2])
    assert parallel == serial
    assert parallel[0] == parallel[2] and parallel[0].seed == 1


@pytest.fixture
def hang_up_port():
    """A port that accepts connections and closes them at once."""
    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(0.05)
    stop = threading.Event()

    def serve():
        while not stop.is_set():
            try:
                server.accept()[0].close()
            except OSError:
                pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield server.getsockname()[1]
    stop.set()
    thread.join()
    server.close()


def test_episode_errors_reach_the_parent(centerline_path, hang_up_port):
    spec = MLPSpec(obs_size=45)
    cfg = EnvConfig(centerline=centerline_path, connect_timeout_s=0.5)
    with ParallelEvaluator(cfg, [hang_up_port, hang_up_port], spec) as pool:
        with pytest.raises(RuntimeError, match=f"(?s)episode on port {hang_up_port} failed.*TMIError"):
            pool.evaluate(random_params(spec, 2))


def test_a_dead_worker_is_noticed(tmp_path):
    spec = MLPSpec(obs_size=45)
    cfg = EnvConfig(centerline=str(tmp_path / "missing.npy"))  # the worker fails to build its env
    with ParallelEvaluator(cfg, [1, 2], spec) as pool:
        with pytest.raises(RuntimeError, match="exited|died"):
            pool.evaluate(random_params(spec, 2))


def test_train_tool_writes_the_run_and_resumes_exactly(tmp_path, centerline_path, monkeypatch, capsys):
    with FakeGame() as game:
        es_path = write_configs(tmp_path, centerline_path, game.port, generations=3)
        straight, split = tmp_path / "straight", tmp_path / "split"
        assert run_main(train_es, monkeypatch, "--config", es_path, "--run-dir", str(straight)) == 0
        assert run_main(train_es, monkeypatch, "--config", es_path, "--run-dir", str(split), "--generations", "2") == 0
        assert len(read_log(split)) == 2
        assert run_main(train_es, monkeypatch, "--resume", str(split), "--generations", "3") == 0
    assert "resuming" in capsys.readouterr().out

    for name in ("es_config.yaml", "env_config.yaml", "state.pkl", "best.npz", "center.npz", "center_g0002.npz"):
        assert (straight / name).exists(), name
    rows = read_log(straight)
    assert [r["generation"] for r in rows] == ["0", "1", "2"]
    assert rows[-1]["episodes"] == "15"  # 4 candidates + the center, per generation

    # Stopping and resuming changes nothing: same scores, same final policy.
    timing = {"wall_s", "gen_s", "steps_per_s", "timing_anomalies"}
    assert [{k: v for k, v in r.items() if k not in timing} for r in read_log(split)] == [
        {k: v for k, v in r.items() if k not in timing} for r in rows
    ]
    assert np.array_equal(MLPPolicy.load(split / "center.npz").params, MLPPolicy.load(straight / "center.npz").params)


def test_steering_noise_and_mutation_boost_in_training(tmp_path, centerline_path, monkeypatch, capsys):
    with FakeGame() as game:
        es_path = write_configs(
            tmp_path, centerline_path, game.port, env={"first_steer_noise": 0.00009},
            generations=3, sigma_max=0.04, stall_fraction=0.01,  # every generation counts as stalled
        )
        straight, split = tmp_path / "straight", tmp_path / "split"
        assert run_main(train_es, monkeypatch, "--config", es_path, "--run-dir", str(straight)) == 0
        assert run_main(train_es, monkeypatch, "--config", es_path, "--run-dir", str(split), "--generations", "2") == 0
        assert run_main(train_es, monkeypatch, "--resume", str(split), "--generations", "3") == 0
        capsys.readouterr()
        assert run_main(evaluate, monkeypatch, str(straight / "center.npz")) in (0, 1)
    assert "identical to the episode recorded in training" in capsys.readouterr().out

    rows = read_log(straight)
    assert [float(r["sigma"]) for r in rows] == pytest.approx([0.02, 0.03, 0.04])  # grows 1.5x, capped
    assert all(0 < float(r["same_actions"]) <= 1 for r in rows)
    result = MLPPolicy.load(straight / "center.npz").meta["result"]
    assert result["seed"] == episode_seed(ESConfig.from_yaml(es_path), 2)
    timing = {"wall_s", "gen_s", "steps_per_s", "timing_anomalies"}
    assert [{k: v for k, v in r.items() if k not in timing} for r in read_log(split)] == [
        {k: v for k, v in r.items() if k not in timing} for r in rows
    ]


def test_resuming_an_older_run_keeps_its_log_columns(tmp_path):
    from tmnf_rl.es.trainer import _append_csv

    path = tmp_path / "log.csv"
    path.write_text("generation,return_max\n0,1.5\n")
    _append_csv(path, {"generation": 1, "same_actions": 0.5, "return_max": 2.5})
    assert read_log(tmp_path) == [{"generation": "0", "return_max": "1.5"}, {"generation": "1", "return_max": "2.5"}]


def test_sep_cmaes_run(tmp_path, centerline_path, monkeypatch):
    with FakeGame() as game:
        es_path = write_configs(tmp_path, centerline_path, game.port, generations=2, algorithm="sep_cmaes")
        assert run_main(train_es, monkeypatch, "--config", es_path, "--run-dir", str(tmp_path / "run")) == 0
    rows = read_log(tmp_path / "run")
    assert len(rows) == 2 and float(rows[-1]["sigma"]) > 0


def test_evaluate_tool_replays_the_training_episode(tmp_path, centerline_path, monkeypatch, capsys):
    with FakeGame() as game:
        es_path = write_configs(tmp_path, centerline_path, game.port, generations=1)
        run_dir = tmp_path / "run"
        assert run_main(train_es, monkeypatch, "--config", es_path, "--run-dir", str(run_dir)) == 0
        capsys.readouterr()
        inputs = tmp_path / "inputs.txt"
        code = run_main(evaluate, monkeypatch, str(run_dir / "best.npz"), "--perturbed", "2",
                        "--export-inputs", str(inputs))
    out = capsys.readouterr().out
    assert code in (0, 1)  # 0 only if the clean run finished
    assert "identical to the episode recorded in training" in out
    assert "perturbed starts:" in out
    assert "press" in inputs.read_text()


@pytest.mark.slow
def test_openai_es_learns_to_finish_the_fake_track(tmp_path, centerline_path):
    """About a minute: python -m pytest -m slow"""
    with FakeGame() as game:
        env_path = tmp_path / "env.yaml"
        env_path.write_text(yaml.safe_dump({"centerline": centerline_path, "port": game.port, "max_episode_ms": 30000}))
        cfg = ESConfig(env=str(env_path), generations=60, population=32, stop_after_finishes=3)
        env_cfg = cfg.env_config()
        state = start_run(cfg, env_cfg, tmp_path / "run")
        with SerialEvaluator(env_cfg, state.spec) as ev:
            train(cfg, tmp_path / "run", state, ev)
    assert state.finish_streak >= 3, f"no stable finish after {state.generation} generations"
    assert MLPPolicy.load(tmp_path / "run" / "center.npz").meta["result"]["finished"]
