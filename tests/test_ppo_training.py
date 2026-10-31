"""Phase 2 against the fake game: rollout workers, collectors, training, resuming and the comparison tool."""

import csv
import dataclasses

import numpy as np
import pytest
import yaml

from tmnf_rl.env import EnvConfig, TMIError, TMNFEnv
from tmnf_rl.es import MLPPolicy, MLPSpec
from tmnf_rl.es.trainer import check_instances_agree
from tmnf_rl.ppo import ParallelCollector, PPOConfig, RolloutWorker, SerialCollector
from tmnf_rl.ppo.trainer import start_run, train
from tmnf_rl.tools import compare_runs, evaluate, train_es, train_ppo

from .fake_game import FakeGame, fake_centerline
from .test_tools import run_main

SPEC = MLPSpec(obs_size=45)
TIMING = {"wall_s", "iter_s", "steps_per_s", "timing_anomalies"}


@pytest.fixture
def centerline_path(tmp_path):
    path = tmp_path / "fake.npy"
    fake_centerline().save(path)
    return str(path)


def random_params(seed: int = 0) -> np.ndarray:
    return SPEC.init_params(np.random.default_rng(seed), output_scale=1.0)


def read_log(run_dir) -> list[dict]:
    return list(csv.DictReader((run_dir / "log.csv").read_text().splitlines()))


def without_timing(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in TIMING} for r in rows]


def write_configs(tmp_path, centerline_path, port, env: dict | None = None, **ppo) -> str:
    env_path = tmp_path / "env.yaml"
    env_path.write_text(
        yaml.safe_dump({"centerline": centerline_path, "port": port, "max_episode_ms": 3000, **(env or {})})
    )
    ppo_path = tmp_path / "ppo.yaml"
    defaults = {"n_steps": 64, "epochs": 2, "minibatches": 2, "eval_every": 2, "checkpoint_every": 2}
    ppo_path.write_text(yaml.safe_dump({"env": str(env_path), **defaults, **ppo}))
    return str(ppo_path)


def assert_same_segments(a, b):
    for x, y in zip(a, b):
        for f in dataclasses.fields(x):
            u, v = getattr(x, f.name), getattr(y, f.name)
            if isinstance(u, np.ndarray):
                assert np.array_equal(u, v), f.name
        assert x.episodes == y.episodes


def test_rollouts_continue_the_episode_in_progress(centerline_path):
    params = random_params()
    with FakeGame() as game:
        env = TMNFEnv(EnvConfig(centerline=centerline_path, port=game.port, max_episode_ms=3000))
        worker = RolloutWorker(env, SPEC)
        a = worker.rollout(params, 25, seed=1)  # shorter than any episode: no_progress takes 2 s = 41 steps
        b = worker.rollout(params, 100, seed=2)
        worker.evaluate(params, seed=None)
        c = worker.rollout(params, 5, seed=3)
        worker.close()

    assert a.obs.shape == a.next_obs.shape == (25, 45) and len(a) == 25
    assert not (a.terminated.any() or a.truncated.any()) and a.episodes == []
    assert np.array_equal(b.obs[0], a.next_obs[-1])  # same episode, next policy
    ends = b.terminated | b.truncated
    assert ends.any() and len(b.episodes) == ends.sum()
    within = ~ends[:-1]
    assert np.array_equal(b.next_obs[:-1][within], b.obs[1:][within])

    first_end = int(np.argmax(ends))
    first = b.episodes[0]
    assert first.steps == 25 + first_end + 1
    assert first.total_reward == pytest.approx(a.rewards.sum() + b.rewards[: first_end + 1].sum())
    assert first.actions == tuple(a.actions) + tuple(b.actions[: first_end + 1])
    assert np.array_equal(c.obs[0], a.obs[0])  # the greedy episode abandoned b's episode: c starts afresh


def test_parallel_collector_matches_serial(centerline_path):
    params = random_params()
    cfg = EnvConfig(centerline=centerline_path, max_episode_ms=3000, first_steer_noise=0.00009)
    with FakeGame() as g1, FakeGame() as g2:
        with ParallelCollector(cfg, [g1.port, g2.port], SPEC) as pool:
            parallel = pool.collect(params, 50, [1, 2]) + pool.collect(params, 50, [3, 4])
            greedy = pool.evaluate(params, [5, 6])
            assert check_instances_agree(pool, params, seed=7)
        with SerialCollector(cfg, [g1.port, g2.port], SPEC) as serial_pool:
            serial = serial_pool.collect(params, 50, [1, 2]) + serial_pool.collect(params, 50, [3, 4])
            assert serial_pool.evaluate(params, [5, 6]) == greedy
            with pytest.raises(ValueError, match="seeds"):
                serial_pool.collect(params, 50, [1])
    assert_same_segments(parallel, serial)
    assert [r.seed for r in greedy] == [5, 6]


def test_a_lost_connection_cuts_the_episode(centerline_path):
    with FakeGame() as game:
        env = TMNFEnv(EnvConfig(centerline=centerline_path, port=game.port, max_episode_ms=3000))
        worker = RolloutWorker(env, SPEC)
        real_step, calls = env.step, []

        def flaky_step(action):
            calls.append(action)
            if len(calls) in (10, 20, 40, 45, 50):
                raise TMIError("simulated")
            return real_step(action)

        env.step = flaky_step
        seg = worker.rollout(random_params(), 30, seed=0)  # fails twice: within the retries
        with pytest.raises(TMIError):
            worker.rollout(random_params(), 30, seed=0)  # fails three times
        worker.close()

    assert seg.truncated[8] and seg.truncated[17] and not seg.terminated[:18].any()
    assert np.array_equal(seg.obs[9], seg.obs[0])  # a new episode after the cut
    assert seg.episodes == []  # cut episodes are not reported


def test_a_dead_worker_is_noticed(tmp_path):
    cfg = EnvConfig(centerline=str(tmp_path / "missing.npy"))  # the worker fails to build its env
    with ParallelCollector(cfg, [1, 2], SPEC) as pool:
        with pytest.raises(RuntimeError, match="exited|died"):
            pool.collect(random_params(), 10, [0, 1])


def test_train_tool_writes_the_run_and_resumes(tmp_path, centerline_path, monkeypatch, capsys):
    with FakeGame() as g1, FakeGame() as g2:
        ppo_path = write_configs(tmp_path, centerline_path, g1.port, env={"first_steer_noise": 0.00009})
        run = tmp_path / "run"
        ports = ["--ports", str(g1.port), str(g2.port)]
        assert run_main(train_ppo, monkeypatch, "--config", ppo_path, "--run-dir", str(run), "--total-steps", "384",
                        *ports) == 0
        assert "128 per iteration" in capsys.readouterr().out
        assert run_main(train_ppo, monkeypatch, "--resume", str(run), "--total-steps", "512", *ports) == 0
        assert "resuming" in capsys.readouterr().out
        assert run_main(evaluate, monkeypatch, str(run / "best.npz"), "--port", str(g2.port)) in (0, 1)
    assert "identical to the episode recorded in training" in capsys.readouterr().out

    for name in ("ppo_config.yaml", "env_config.yaml", "state.pt", "policy.npz", "policy_i0002.npz", "best.npz"):
        assert (run / name).exists(), name
    rows = read_log(run)
    assert [r["iteration"] for r in rows] == ["1", "2", "3", "4"]
    assert [r["train_steps"] for r in rows] == ["128", "256", "384", "512"]
    assert [r["eval_runs"] for r in rows] == ["0", "2", "2", "2"]  # every 2nd iteration and the last
    assert rows[0]["env_steps"] == "128" and int(rows[1]["env_steps"]) > 256  # plus the greedy episodes' steps
    for r in rows:  # every training episode that ended is counted under exactly one reason
        ends = sum(int(r[f"ends_{reason}"]) for reason in ("off_track", "no_progress", "left_race", "time_limit"))
        assert ends + int(r["finished"]) == int(r["train_episodes"])
        assert r["landing_bonuses"] == "0"
    assert sum(int(r["train_episodes"]) for r in rows) > 0
    assert PPOConfig.from_yaml(run / "ppo_config.yaml").total_steps == 512
    policy = MLPPolicy.load(run / "policy.npz")
    assert policy.meta["source"] == "ppo" and policy.meta["iteration"] == 4
    assert policy.meta["result"]["seed"] is not None


def test_runs_are_reproducible(tmp_path, centerline_path):
    def run(name):
        with FakeGame() as game:
            cfg = PPOConfig.from_yaml(write_configs(tmp_path, centerline_path, game.port), total_steps=192)
            env_cfg = cfg.env_config()
            state = start_run(cfg, env_cfg, tmp_path / name)
            with SerialCollector(env_cfg, [game.port], state.spec) as collector:
                train(cfg, tmp_path / name, state, collector)
        return read_log(tmp_path / name), MLPPolicy.load(tmp_path / name / "policy.npz").params

    (log_a, params_a), (log_b, params_b) = run("a"), run("b")
    assert len(log_a) == 3
    assert without_timing(log_a) == without_timing(log_b)
    assert np.array_equal(params_a, params_b)


def test_training_with_analog_steering(tmp_path, centerline_path):
    with FakeGame() as game:
        path = write_configs(tmp_path, centerline_path, game.port, env={"analog_steer_step": 0.1}, total_steps=128)
        cfg = PPOConfig.from_yaml(path)
        env_cfg = cfg.env_config()
        state = start_run(cfg, env_cfg, tmp_path / "run")
        assert (state.spec.obs_size, state.spec.n_actions) == (45 - 9 + 4, 63)
        with SerialCollector(env_cfg, [game.port], state.spec) as collector:
            train(cfg, tmp_path / "run", state, collector)
        assert len(set(game.steer_commands)) > 5  # many steering levels tried
    assert MLPPolicy.load(tmp_path / "run" / "policy.npz").spec.n_actions == 63
    assert len(read_log(tmp_path / "run")) == 2


def test_compare_runs_tool(tmp_path, centerline_path, monkeypatch, capsys):
    pytest.importorskip("matplotlib")
    with FakeGame() as game:
        ppo_path = write_configs(tmp_path, centerline_path, game.port)
        es_path = tmp_path / "es.yaml"
        es_path.write_text(yaml.safe_dump({"env": str(tmp_path / "env.yaml"), "population": 4, "generations": 2}))
        assert run_main(train_ppo, monkeypatch, "--config", ppo_path, "--run-dir", str(tmp_path / "ppo"),
                        "--total-steps", "128") == 0
        assert run_main(train_es, monkeypatch, "--config", str(es_path), "--run-dir", str(tmp_path / "es")) == 0
    capsys.readouterr()
    plot = tmp_path / "compare.png"
    assert run_main(compare_runs, monkeypatch, str(tmp_path / "es"), str(tmp_path / "ppo"), "--plot", str(plot)) == 0
    out = capsys.readouterr().out
    assert "openai_es" in out and "ppo" in out and "first deployed finish" in out
    assert plot.stat().st_size > 0

    assert run_main(compare_runs, monkeypatch, str(tmp_path)) != 0  # not a run directory


@pytest.mark.slow
def test_ppo_learns_to_finish_the_fake_track(tmp_path, centerline_path):
    """About 15 s: python -m pytest -m slow"""
    with FakeGame() as g1, FakeGame() as g2:
        env_path = tmp_path / "env.yaml"
        env_path.write_text(yaml.safe_dump({"centerline": centerline_path, "port": g1.port, "max_episode_ms": 30000}))
        cfg = PPOConfig(env=str(env_path), total_steps=150_000, stop_after_finishes=3)
        env_cfg = cfg.env_config()
        state = start_run(cfg, env_cfg, tmp_path / "run")
        with SerialCollector(env_cfg, [g1.port, g2.port], state.spec) as collector:
            train(cfg, tmp_path / "run", state, collector)
    assert state.finish_streak >= 3, f"no stable finish after {state.train_steps} steps"
    assert MLPPolicy.load(tmp_path / "run" / "policy.npz").meta["result"]["finished"]
