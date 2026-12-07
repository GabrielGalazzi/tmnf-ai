"""A3C and TD3 (tmnf_rl.asyncrl) against the fake game: the continuous policy, the shared weights, the replay buffer,
the asynchronous collectors, both learners, their tools, resuming, and the files the other tools read."""

import csv
import multiprocessing as mp

import numpy as np
import pytest
import torch
import yaml

from tmnf_rl.asyncrl import (
    A3CConfig, AsyncCollector, ContinuousRolloutWorker, InlineCollector, ReplayBuffer, SharedWeights, TD3Config,
)
from tmnf_rl.asyncrl import a3c, td3
from tmnf_rl.env import EnvConfig, TMNFEnv
from tmnf_rl.env.actions import THROTTLES, ActionSet
from tmnf_rl.es.policy import MLPSpec
from tmnf_rl.eval.compare import check_fits
from tmnf_rl.nets.continuous import ACTION_DIM, ContinuousPolicy, ContinuousSpec
from tmnf_rl.nets.normalization import ObsNorm
from tmnf_rl.nets.policies import describe_spec, load_policy, spec_from_dict, spec_to_dict
from tmnf_rl.nets.simba import SimbaPolicy, SimbaSpec
from tmnf_rl.ppo.collector import Segment
from tmnf_rl.tools import compare_runs, evaluate, train_a3c, train_td3

from .fake_game import FakeGame, fake_centerline, walls_around
from .test_tools import run_main

TIMING = {"wall_s", "iter_s", "steps_per_s", "timing_anomalies", "learner_busy"}
SMALL = {"network": "simba", "width": 32, "blocks": 1, "expansion": 2, "road_channels": 8}
TINY_TD3 = {"learning_starts": 64, "batch_size": 32, "buffer_size": 4096, "updates_per_step": 0.25}


@pytest.fixture
def envs(tmp_path):
    """Writes an env config for the fake track: the legacy observation by default, or the road one."""
    line = fake_centerline()
    line.save(tmp_path / "fake.npy")
    walls_around(line).save(tmp_path / "walls.npz")

    def write(port, road: bool = False, **fields):
        data = {"centerline": str(tmp_path / "fake.npy"), "port": port, "max_episode_ms": 3000}
        if road:
            data.update(walls=str(tmp_path / "walls.npz"), observation="road", include_progress=False, road_points=8,
                        steer_levels=13)
        path = tmp_path / "env.yaml"
        path.write_text(yaml.safe_dump({**data, **fields}))
        return str(path)

    return write


def write_config(tmp_path, env_path, name, **fields) -> str:
    path = tmp_path / f"{name}.yaml"
    defaults = {"total_steps": 256, "n_steps": 32, "iteration_steps": 128, "eval_every": 1, "checkpoint_every": 1,
                "hidden": [32, 32], "torch_threads": 1}
    path.write_text(yaml.safe_dump({"env": env_path, **defaults, **fields}))
    return str(path)


def read_log(run_dir) -> list[dict]:
    return list(csv.DictReader((run_dir / "log.csv").read_text().splitlines()))


def without_timing(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in TIMING} for r in rows]


def run_inline(module, cfg, run_dir, ports):
    """start_run + one in-process collector over `ports`; returns the learner after training."""
    learner = module.start_run(cfg, cfg.env_config(), run_dir)
    return train_inline(learner, cfg.env_config(), ports)


def train_inline(learner, env_cfg, ports):
    norm = learner.policy_norm()
    weights = SharedWeights.for_params(learner.policy_params(), norm.size if norm is not None else 0)
    with InlineCollector(env_cfg, ports, learner.worker_spec(), learner.mode, weights) as collector:
        learner.attach(collector, weights)
        learner.run()
    weights.close()
    return learner


# ---------------------------------------------------------------------- the continuous policy


def test_continuous_actions_map_onto_the_env_actions():
    actions = ActionSet.analog_steps(0.1)
    spec = ContinuousSpec(MLPSpec(45, ACTION_DIM), actions.steer_levels)
    assert spec.n_actions == 63 and spec.obs_size == 45
    cases = [((-1.0, 1.0), -1.0, "accelerate"), ((0.04, 0.0), 0.0, "coast"), ((0.06, -0.34), 0.1, "brake"),
             ((0.96, 0.34), 1.0, "accelerate"), ((-0.33, -0.33), -0.3, "coast"), ((0.54, 0.9), 0.5, "accelerate")]
    for action, steer, throttle in cases:
        a = spec.to_index(np.array(action))
        assert actions.steer(a) == pytest.approx(steer) and actions.throttle(a) == throttle
    binary = ContinuousSpec(MLPSpec(45, ACTION_DIM), ActionSet.binary().steer_levels)
    assert binary.n_actions == 9
    assert ActionSet.binary().inputs(binary.to_index(np.array([-0.7, 0.5]))) == (True, False, True, False)
    assert ActionSet.binary().inputs(binary.to_index(np.array([0.2, -0.5]))) == (False, False, False, True)
    with pytest.raises(ValueError, match="outputs"):
        ContinuousSpec(MLPSpec(45, 9), actions.steer_levels)
    with pytest.raises(ValueError, match="ascending"):
        ContinuousSpec(MLPSpec(45, 2), (1.0, 0.0, -1.0))
    assert THROTTLES == ("accelerate", "coast", "brake")  # to_index's order


@pytest.mark.parametrize("net", [MLPSpec(40, ACTION_DIM, (16, 16)),  # legacy observation, analog steering
                                 SimbaSpec(obs_size=40 + 8 * 8, n_actions=2, car_size=40, road_points=8, width=16,
                                           blocks=1, expansion=2, road_channels=4)])
def test_continuous_policy_files(tmp_path, net, envs):
    levels = ActionSet.analog_count(13).steer_levels
    spec = ContinuousSpec(net, levels)
    rng = np.random.default_rng(0)
    params = rng.normal(0, 0.3, net.n_params).astype(np.float32 if isinstance(net, SimbaSpec) else np.float64)
    norm = ObsNorm(rng.normal(size=net.obs_size), rng.uniform(0.5, 2, net.obs_size))
    policy = ContinuousPolicy(spec, params, {"source": "td3"}, norm)
    policy.save(tmp_path / "p.npz")
    loaded = load_policy(tmp_path / "p.npz")
    assert isinstance(loaded, ContinuousPolicy) and loaded.spec == spec and loaded.meta == {"source": "td3"}
    assert spec_from_dict(spec_to_dict(spec)) == spec and "steering levels" in describe_spec(spec)
    for obs in rng.normal(size=(20, net.obs_size)):
        a = policy.action(obs)
        assert np.all(np.abs(a) <= 1) and np.allclose(loaded.action(obs), a)
        assert loaded(obs) == spec.to_index(a)

    if isinstance(net, MLPSpec):  # check_fits: the env must have the same steering levels
        env13 = TMNFEnv(EnvConfig.from_yaml(envs(8478, steer_levels=13)))
        check_fits(loaded, env13, tmp_path / "p.npz", tmp_path / "env.yaml")
        env21 = TMNFEnv(EnvConfig.from_yaml(envs(8478, steer_levels=None, steer_values=[-1, -0.5, -0.2, 0, 0.2, 0.5,
                                                                                         1, 0.9, -0.9, 0.7, -0.7, 0.4,
                                                                                         -0.4])))
        assert env21.action_space.n == 39
        with pytest.raises(ValueError, match="steers by the levels"):
            check_fits(loaded, env21, tmp_path / "p.npz", tmp_path / "env.yaml")


@pytest.mark.parametrize("road", [False, True])
def test_the_numpy_actor_matches_torch(envs, road):
    cfg = TD3Config.from_yaml(write_config_dict(envs(8478, road=road), obs_norm=True, **(SMALL if road else {})))
    env = TMNFEnv(cfg.env_config())
    agent = td3.initial_agent(cfg, env)
    torch.manual_seed(0)
    with torch.no_grad():
        for p in agent.actor.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    agent.update_obs_norm(torch.randn(256, env.observation_space.shape[0], dtype=torch.float64) * 2 + 0.5)
    obs = np.random.default_rng(1).normal(size=(50, env.observation_space.shape[0])).astype(np.float32)
    with torch.no_grad():
        expected = agent.act(torch.as_tensor(obs)).double().numpy()
    policy = ContinuousPolicy(ContinuousSpec(agent.spec, env.actions.steer_levels), agent.policy_params(),
                              norm=agent.policy_norm())
    assert np.allclose(policy.action(obs), expected, atol=1e-5)
    assert agent.critic_obs_size == env.observation_space.shape[0] + ACTION_DIM
    assert np.array_equal(agent.norm_slots[-ACTION_DIM:].numpy(), [-1, -1])  # the action is never normalized


def write_config_dict(env_path, **fields):
    """A TD3/A3C YAML next to the env config, for from_yaml."""
    from pathlib import Path

    path = Path(env_path).with_name("algo.yaml")
    path.write_text(yaml.safe_dump({"env": env_path, "hidden": [32, 32], **fields}))
    return path


# ---------------------------------------------------------------------- shared weights, replay buffer


def _read_in_child(handle, queue):
    weights = handle.attach()
    version, params, norm = weights.read()
    queue.put((version, params.sum(), None if norm is None else (norm.mean.sum(), norm.std.sum(), norm.clip)))
    weights.close()


def test_shared_weights_reach_another_process():
    weights = SharedWeights(1000, np.float32, 7)
    with pytest.raises(RuntimeError, match="no weights"):
        weights.read()
    params = np.arange(1000, dtype=np.float32) / 7
    norm = ObsNorm(np.arange(7.0), np.full(7, 2.0), 3.0)
    weights.write(params, norm, version=5)
    version, read, read_norm = weights.read()
    assert version == 5 and np.array_equal(read, params)
    assert np.array_equal(read_norm.mean, norm.mean) and np.array_equal(read_norm.std, norm.std) and read_norm.clip == 3.0

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_read_in_child, args=(weights.handle(), queue))
    proc.start()
    version, total, norm_sums = queue.get(timeout=60)
    proc.join(timeout=30)
    assert version == 5 and total == pytest.approx(float(params.sum()))
    assert norm_sums == (21.0, 14.0, 3.0)
    weights.write(params * 2, None, version=6)
    assert weights.read()[0] == 6 and weights.read()[2] is None
    with pytest.raises(ValueError):
        weights.write(params[:10], None, 1)
    weights.close()
    weights.close()  # twice is fine


def segment(start: int, n: int, size: int = 3) -> Segment:
    t = np.arange(start, start + n)
    return Segment(np.repeat(t[:, None], size, 1).astype(np.float32), np.stack([t, -t], 1).astype(np.float32),
                   t.astype(np.float64), np.repeat(t[:, None] + 1, size, 1).astype(np.float32), t % 5 == 0,
                   np.zeros(n, dtype=bool))


def test_replay_buffer_keeps_the_latest_transitions(tmp_path):
    buf = ReplayBuffer(10, 3, 2)
    buf.add(segment(0, 4))
    assert len(buf) == 4 and buf.pos == 4
    buf.add(segment(4, 9))  # wraps around
    assert len(buf) == 10 and buf.pos == 3
    assert sorted(buf.rewards) == list(range(3, 13))  # the oldest three are gone
    sample = buf.sample(50, np.random.default_rng(0))
    assert sample["obs"].shape == (50, 3) and sample["actions"].shape == (50, 2)
    assert np.array_equal(sample["next_obs"][:, 0], sample["obs"][:, 0] + 1)
    assert np.array_equal(sample["actions"][:, 0], sample["rewards"])
    assert np.array_equal(sample["terminated"], sample["rewards"] % 5 == 0)

    buf.save(tmp_path / "replay.npz")
    other = ReplayBuffer(10, 3, 2)
    assert other.load(tmp_path / "replay.npz") == 10
    assert np.array_equal(other.rewards, np.arange(3, 13))  # oldest first
    small = ReplayBuffer(4, 3, 2)
    assert small.load(tmp_path / "replay.npz") == 4 and sorted(small.rewards) == [9, 10, 11, 12]
    small.add(segment(100, 6))  # longer than the buffer
    assert sorted(small.rewards) == [102, 103, 104, 105]
    with pytest.raises(ValueError, match="inputs"):
        ReplayBuffer(10, 4, 2).load(tmp_path / "replay.npz")


def test_n_step_transitions():
    from tmnf_rl.asyncrl.replay import n_step_segment

    # Steps 0..7 of one instance: an episode ends terminated after step 2, one truncated after step 5, and the
    # segment's last step (7) is a cut.
    seg = segment(0, 8)
    seg.terminated[:] = False
    seg.terminated[2] = True
    seg.truncated[5] = True
    g = 0.5
    multi, horizon = n_step_segment(seg, 3, g)
    assert list(horizon) == [3, 2, 1, 3, 2, 1, 2, 1]
    r = seg.rewards
    assert multi.rewards[0] == r[0] + g * r[1] + g * g * r[2]
    assert multi.rewards[3] == r[3] + g * r[4] + g * g * r[5]
    assert multi.rewards[6] == r[6] + g * r[7]
    boot = [2, 2, 2, 5, 5, 5, 7, 7]  # the step whose next_obs each one bootstraps from
    assert np.array_equal(multi.next_obs, seg.next_obs[boot])
    assert list(multi.terminated) == [True, True, True, False, False, False, False, False]
    assert np.array_equal(multi.obs, seg.obs) and np.array_equal(multi.actions, seg.actions)
    same, ones = n_step_segment(seg, 1, g)
    assert same is seg and np.all(ones == 1)


def test_the_replay_buffer_keeps_horizons(tmp_path):
    from tmnf_rl.asyncrl.replay import n_step_segment

    buf = ReplayBuffer(10, 3, 2)
    buf.add(*n_step_segment(segment(1, 4), 3, 0.9))  # no episode end inside: horizons 3, 3, 2, 1
    buf.add(segment(5, 2))
    assert list(buf.horizon[:6]) == [3, 3, 2, 1, 1, 1]
    assert set(buf.sample(20, np.random.default_rng(0))["horizon"]) <= {1, 2, 3}
    buf.save(tmp_path / "replay.npz")
    other = ReplayBuffer(10, 3, 2)
    other.load(tmp_path / "replay.npz")
    assert list(other.horizon[:6]) == [3, 3, 2, 1, 1, 1]
    # A file saved before horizons existed loads as 1-step transitions.
    with np.load(tmp_path / "replay.npz") as data:
        np.savez(tmp_path / "old.npz", **{k: data[k] for k in data.files if k != "horizon"})
    old = ReplayBuffer(10, 3, 2)
    assert old.load(tmp_path / "old.npz") == 6 and np.all(old.horizon[:6] == 1)


def test_td3_bootstraps_with_gamma_to_the_horizon(envs):
    cfg = TD3Config.from_yaml(write_config_dict(envs(8478), gamma=0.9))
    env = TMNFEnv(cfg.env_config())
    agent = td3.initial_agent(cfg, env)
    rng = np.random.default_rng(0)
    n, size = 32, env.observation_space.shape[0]
    batch = {"obs": rng.normal(size=(n, size)).astype(np.float32),
             "actions": rng.uniform(-1, 1, (n, 2)).astype(np.float32), "rewards": np.zeros(n, dtype=np.float32),
             "next_obs": rng.normal(size=(n, size)).astype(np.float32), "terminated": np.zeros(n, dtype=bool)}
    targets = {}
    for k in (1, 3):
        copy_ = td3.TD3Agent.from_saved(agent.spec, agent.saved_config(), agent.state_dict())
        opts = td3.make_optimizers(cfg, copy_)
        stats = td3.td3_update(copy_, *opts, {**batch, "horizon": np.full(n, k, dtype=np.int16)}, cfg, False,
                               torch.Generator().manual_seed(0))
        targets[k] = stats["target_q"]
    assert targets[3] == pytest.approx(targets[1] * 0.9 ** 2, rel=1e-5)


# ---------------------------------------------------------------------- the players


def test_exploring_with_noise_and_random_actions(envs):
    with FakeGame() as game:
        env = TMNFEnv(EnvConfig.from_yaml(envs(game.port, analog_steer_step=0.1)))
        spec = ContinuousSpec(MLPSpec(env.actor_size, ACTION_DIM, (16, 16)), env.actions.steer_levels)
        params = spec.net.init_params(np.random.default_rng(0), output_scale=1.0)
        worker = ContinuousRolloutWorker(env, spec)
        rand = worker.explore(None, 400, seed=1, random_actions=True, steer_beta=0.5)
        assert rand.actions.shape == (400, ACTION_DIM) and rand.actions.dtype == np.float32
        assert np.all(np.abs(rand.actions) <= 1)
        assert np.mean(np.abs(rand.actions[:, 0]) > 0.8) > 0.35  # U-shaped: Beta(0.5, 0.5) puts 41% there
        for ep in rand.episodes:  # the episodes record the env actions the continuous ones mapped to
            assert all(0 <= a < 63 for a in ep.actions)

        worker._obs = None
        clean = worker.explore(params, 30, seed=2, noise=0.0)
        policy = ContinuousPolicy(spec, params)
        for obs, action in zip(clean.obs, clean.actions):
            assert np.allclose(action, policy.action(obs), atol=1e-6)
        worker._obs = None
        noisy = worker.explore(params, 30, seed=2, noise=0.3)
        assert np.array_equal(noisy.obs[0], clean.obs[0]) and not np.allclose(noisy.actions, clean.actions)
        worker.close()


def lag1_correlation(x: np.ndarray, starts: np.ndarray) -> float:
    """Between consecutive steps of the same episode."""
    same = ~starts[1:]
    return float(np.corrcoef(x[:-1][same], x[1:][same])[0, 1])


def test_correlated_exploration(envs):
    """exploration_noise_corr: AR(1) noise with the same std, random actions held, both restarted per episode."""
    with FakeGame() as game:
        env = TMNFEnv(EnvConfig.from_yaml(envs(game.port, analog_steer_step=0.1, max_episode_ms=30000)))
        spec = ContinuousSpec(MLPSpec(env.actor_size, ACTION_DIM, (16, 16)), env.actions.steer_levels)
        params = spec.net.init_params(np.random.default_rng(0), output_scale=0.01)  # actions ~0: little clipping
        policy = ContinuousPolicy(spec, params)
        worker = ContinuousRolloutWorker(env, spec)
        noise, starts = {}, {}
        for corr in (0.0, 0.95):
            worker._obs = None
            seg = worker.explore(params, 600, seed=4, noise=0.3, noise_corr=corr)
            noise[corr], starts[corr] = seg.actions - policy.action(seg.obs), seg.starts
        for j in range(ACTION_DIM):
            assert abs(lag1_correlation(noise[0.0][:, j], starts[0.0])) < 0.2
            assert lag1_correlation(noise[0.95][:, j], starts[0.95]) > 0.85
            assert 0.2 < noise[0.95][:, j].std() < 0.4  # the stationary std stays exploration_noise

        # The noise restarts with the episode: a leftover from the last one changes nothing.
        actions = []
        for leftover in (None, np.array([5.0, -5.0])):
            worker._obs, worker._noise = None, leftover
            actions.append(worker.explore(params, 1, seed=5, noise=0.3, noise_corr=0.95).actions[0])
        assert np.array_equal(actions[0], actions[1])

        held = {}
        for corr in (0.0, 0.9):
            worker._obs = None
            rand = worker.explore(None, 400, seed=6, random_actions=True, steer_beta=0.5, noise_corr=corr)
            same = np.all(rand.actions[1:] == rand.actions[:-1], axis=1) & ~rand.starts[1:]
            held[corr] = same.mean()
        assert held[0.0] == 0 and 0.8 < held[0.9] < 0.97
        worker.close()


def test_the_async_collector_hands_out_jobs_and_returns_them(envs):
    with FakeGame() as g1, FakeGame() as g2:
        cfg = EnvConfig.from_yaml(envs(g1.port))
        spec = MLPSpec(45, 9, (16, 16))
        params = spec.init_params(np.random.default_rng(0), output_scale=1.0)
        weights = SharedWeights.for_params(params, 0)
        weights.write(params, None, version=3)
        with AsyncCollector(cfg, [g1.port, g2.port], spec, "discrete", weights) as pool:
            pool.submit(0, "rollout", n_steps=20, seed=1)
            with pytest.raises(RuntimeError, match="already has a job"):
                pool.submit(0, "rollout", n_steps=20, seed=1)
            pool.submit(1, "evaluate", params=params, seed=None, norm=None)
            results = {}
            while len(results) < 2:
                for k, kind, result, version in pool.poll(5.0):
                    results[k] = (kind, result, version)
            assert results[0][0] == "rollout" and len(results[0][1]) == 20 and results[0][2] == 3
            assert results[1][0] == "evaluate" and results[1][2] is None and results[1][1].steps > 0
            assert pool.busy == [False, False] and pool.poll(0.1) == []
            pool.submit(0, "rollout", n_steps=500, seed=2)  # still running when the collector closes: drained
        weights.close()


# ---------------------------------------------------------------------- the learners


def test_a3c_tool_runs_resumes_and_writes_ppo_files(tmp_path, envs, monkeypatch, capsys):
    with FakeGame() as g1, FakeGame() as g2:
        path = write_config(tmp_path, envs(g1.port), "a3c", obs_norm=True, reward_scaling=True, init_steer_beta=0.5,
                            max_segments_per_update=1)
        run = tmp_path / "run"
        ports = ["--ports", str(g1.port), str(g2.port)]
        assert run_main(train_a3c, monkeypatch, "--config", path, "--run-dir", str(run), *ports) == 0
        out = capsys.readouterr().out
        assert "a3c: actor" in out and "2 instance(s)" in out
        rows = read_log(run)
        assert int(rows[-1]["train_steps"]) == 256 and rows[-1]["updates"] == "8"
        assert {"policy_loss", "entropy", "policy_lag", "segments_per_update", "learner_busy"} <= set(rows[0])
        assert int(rows[-1]["eval_runs"]) == 2  # the last greedy round
        assert run_main(train_a3c, monkeypatch, "--resume", str(run), "--total-steps", "384", *ports) == 0
        assert int(read_log(run)[-1]["train_steps"]) == 384
        assert "total_steps: 384" in (run / "a3c_config.yaml").read_text()
        capsys.readouterr()
        assert run_main(evaluate, monkeypatch, str(run / "best.npz"), "--port", str(g2.port)) in (0, 1)
        assert "identical to the episode recorded in training" in capsys.readouterr().out
        assert run_main(compare_runs, monkeypatch, str(run)) == 0
        assert "a3c" in capsys.readouterr().out
    learner = a3c.load_run(run)
    assert learner.state.train_steps == 384 and learner.state.updates == 12
    policy = load_policy(run / "policy.npz")
    assert policy.meta["source"] == "a3c" and policy.norm is not None and policy.spec.n_actions == 9
    assert np.array_equal(policy.params, learner.agent.policy_params())
    assert (run / "policy_i0001.npz").exists()


def test_td3_tool_runs_and_resumes_with_its_replay_buffer(tmp_path, envs, monkeypatch, capsys):
    with FakeGame() as g1, FakeGame() as g2:
        path = write_config(tmp_path, envs(g1.port, analog_steer_step=0.25), "td3", obs_norm=True,
                            reward_scaling=True, init_steer_beta=0.5, **TINY_TD3)
        run = tmp_path / "run"
        ports = ["--ports", str(g1.port), str(g2.port)]
        assert run_main(train_td3, monkeypatch, "--config", path, "--run-dir", str(run), *ports) == 0
        out = capsys.readouterr().out
        assert "td3: actor" in out and "2 critics" in out
        rows = read_log(run)
        assert int(rows[-1]["train_steps"]) == 256 and float(rows[-1]["replay_size"]) == 256
        updates = int(rows[-1]["updates"])
        assert updates == pytest.approx(0.25 * (256 - 64), abs=1)  # the ratio, after learning_starts
        assert float(rows[0]["random_actions"]) > 0 and float(rows[1]["random_actions"]) == 0  # until learning_starts
        assert (run / "replay.npz").exists()
        assert run_main(train_td3, monkeypatch, "--resume", str(run), "--total-steps", "384", *ports) == 0
        assert float(read_log(run)[-1]["replay_size"]) == 384  # the saved buffer was loaded, then grew
        capsys.readouterr()
        assert run_main(evaluate, monkeypatch, str(run / "best.npz"), "--port", str(g2.port)) in (0, 1)
        assert "identical to the episode recorded in training" in capsys.readouterr().out
        assert run_main(compare_runs, monkeypatch, str(run)) == 0
        assert "td3" in capsys.readouterr().out
    learner = td3.load_run(run)
    assert len(learner.buffer) == 384 and learner.state.train_steps == 384
    policy = load_policy(run / "best.npz")
    assert isinstance(policy, ContinuousPolicy) and policy.spec.n_actions == 27 and policy.norm is not None


@pytest.mark.parametrize("module,cls,extra", [(a3c, A3CConfig, {}), (td3, TD3Config, TINY_TD3)])
def test_one_instance_runs_are_reproducible(tmp_path, envs, module, cls, extra):
    with FakeGame() as game:
        cfg = cls.from_yaml(write_config(tmp_path, envs(game.port, first_steer_noise=0.00009), "algo",
                                         obs_norm=True, reward_scaling=True, **extra))
        a = run_inline(module, cfg, tmp_path / "a", [game.port])
        b = run_inline(module, cfg, tmp_path / "b", [game.port])
    assert without_timing(read_log(tmp_path / "a")) == without_timing(read_log(tmp_path / "b"))
    assert np.array_equal(a.policy_params(), b.policy_params())
    assert a.state.updates > 0


@pytest.mark.parametrize("module,cls,extra", [(a3c, A3CConfig, {}), (td3, TD3Config, TINY_TD3)])
def test_the_road_and_car_network(tmp_path, envs, module, cls, extra):
    with FakeGame() as game:
        cfg = cls.from_yaml(write_config(tmp_path, envs(game.port, road=True), "algo", obs_norm=True,
                                         **SMALL, **extra))
        learner = run_inline(module, cfg, tmp_path / "run", [game.port])
    policy = load_policy(tmp_path / "run" / "policy.npz")
    if module is a3c:
        assert isinstance(policy, SimbaPolicy) and policy.spec.n_actions == 39
        assert learner.agent.critic_obs_size == learner.agent.value_spec.obs_size  # progress + map one-hot
    else:
        assert isinstance(policy, ContinuousPolicy) and isinstance(policy.spec.net, SimbaSpec)
        assert policy.spec.net.n_actions == ACTION_DIM and policy.spec.n_actions == 39
        q_spec = learner.agent.value_spec
        assert q_spec.extra_size == q_spec.obs_size - q_spec.car_size - q_spec.road_size >= ACTION_DIM
    assert np.array_equal(policy.params, learner.policy_params())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_the_td3_learner_on_the_gpu(tmp_path, envs, monkeypatch, capsys):
    """--device cuda trains on the GPU, saves and resumes there; --device cpu moves the run back."""
    with FakeGame() as game:
        path = write_config(tmp_path, envs(game.port, road=True), "td3", obs_norm=True, reward_scaling=True,
                            **SMALL, **TINY_TD3)
        run, port = tmp_path / "run", ["--ports", str(game.port)]
        assert run_main(train_td3, monkeypatch, "--config", path, "--run-dir", str(run), "--device", "cuda",
                        *port) == 0
        assert "on cuda" in capsys.readouterr().out
        learner = td3.load_run(run)
        assert learner.cfg.device == "cuda" and learner.agent.device.type == "cuda"
        assert learner.state.updates > 0 and np.isfinite(learner.policy_params()).all()
        assert np.array_equal(load_policy(run / "policy.npz").params, learner.policy_params())
        assert run_main(train_td3, monkeypatch, "--resume", str(run), "--device", "cpu", "--total-steps", "384",
                        *port) == 0
        assert "on cpu" in capsys.readouterr().out
    learner = td3.load_run(run)
    assert learner.cfg.device == "cpu" and learner.agent.device.type == "cpu" and learner.state.train_steps == 384


def test_a3c_trains_each_segment_once_and_waits_for_its_update(tmp_path, envs):
    with FakeGame() as g1, FakeGame() as g2:
        cfg = A3CConfig.from_yaml(write_config(tmp_path, envs(g1.port), "a3c", max_segments_per_update=1,
                                               eval_every=0))
        learner = run_inline(a3c, cfg, tmp_path / "run", [g1.port, g2.port])
    rows = read_log(tmp_path / "run")
    assert learner.state.updates == 256 // 32  # one gradient step per segment
    assert all(float(r["segments_per_update"]) == 1 for r in rows if r["segments_per_update"])
    # In process the second instance's segment was played with the weights before the first one's update.
    assert 0 < float(rows[0]["policy_lag"]) <= 1


def test_td3_update_delays_the_actor_and_moves_the_targets(envs):
    cfg = TD3Config.from_yaml(write_config_dict(envs(8478), policy_delay=2, tau=0.1))
    env = TMNFEnv(cfg.env_config())
    agent = td3.initial_agent(cfg, env)
    actor_opt, critic_opt = td3.make_optimizers(cfg, agent)
    rng = np.random.default_rng(0)
    n, size = 64, env.observation_space.shape[0]
    batch = {"obs": rng.normal(size=(n, size)).astype(np.float32),
             "actions": rng.uniform(-1, 1, (n, 2)).astype(np.float32), "rewards": rng.normal(size=n).astype(np.float32),
             "next_obs": rng.normal(size=(n, size)).astype(np.float32), "terminated": rng.random(n) < 0.1}
    gen = torch.Generator().manual_seed(0)
    actor0, critic0 = agent.policy_params(), [p.detach().clone() for p in agent.critic.parameters()]
    target0 = [p.detach().clone() for p in agent.critic_target.parameters()]
    stats = td3.td3_update(agent, actor_opt, critic_opt, batch, cfg, False, gen)
    assert "actor_loss" not in stats and np.array_equal(agent.policy_params(), actor0)
    assert all(torch.equal(p, q) for p, q in zip(agent.critic_target.parameters(), target0))  # targets wait too
    online = [p.detach().clone() for p in agent.critic.parameters()]
    assert not all(torch.equal(p, q) for p, q in zip(online, critic0))
    stats = td3.td3_update(agent, actor_opt, critic_opt, batch, cfg, True, gen)
    assert "actor_loss" in stats and not np.array_equal(agent.policy_params(), actor0)
    for p, t0, t in zip(agent.critic.parameters(), target0, agent.critic_target.parameters()):
        assert torch.allclose(t, t0 + 0.1 * (p.detach() - t0), atol=1e-6)  # Polyak, tau 0.1
    assert all(not p.requires_grad for p in agent.actor_target.parameters())
    assert all(p.requires_grad for p in agent.critic.parameters())  # unfrozen after the actor's step
    with pytest.raises(TypeError):
        agent.value(torch.zeros(1, size))


def test_the_preact_penalty_pulls_a_saturated_actor_back(envs):
    """An actor whose outputs sit deep in tanh's tails (as runs/a01_fresh/td3_line's did) comes back toward
    +-preact_limit with the penalty, and stays there without it."""
    from tmnf_rl.ppo.agent import _linears

    rng = np.random.default_rng(0)
    results = {}
    for penalty in (0.0, 1.0):
        cfg = TD3Config.from_yaml(write_config_dict(envs(8478), policy_delay=1, learning_rate=1e-3,
                                                    preact_penalty=penalty, preact_limit=2.0))
        env = TMNFEnv(cfg.env_config())
        agent = td3.initial_agent(cfg, env)
        with torch.no_grad():
            _linears(agent.actor)[-1].bias.copy_(torch.tensor([-6.0, 6.0]))  # full left, accelerate
        actor_opt, critic_opt = td3.make_optimizers(cfg, agent)
        n, size = 64, env.observation_space.shape[0]
        batch = {"obs": rng.normal(size=(n, size)).astype(np.float32),
                 "actions": rng.uniform(-1, 1, (n, 2)).astype(np.float32),
                 "rewards": rng.normal(size=n).astype(np.float32),
                 "next_obs": rng.normal(size=(n, size)).astype(np.float32), "terminated": np.zeros(n, dtype=bool)}
        gen = torch.Generator().manual_seed(0)
        first = td3.td3_update(agent, actor_opt, critic_opt, batch, cfg, True, gen)
        assert first["actor_saturated"] == 1.0 and first["actor_preact"] > 5
        assert ("preact_penalty" in first) == bool(penalty)
        for _ in range(100):
            last = td3.td3_update(agent, actor_opt, critic_opt, batch, cfg, True, gen)
        results[penalty] = last["actor_preact"]
    assert results[1.0] < 3.0 < results[0.0]


def test_config_checks(tmp_path, envs):
    env = envs(8478)
    with pytest.raises(ValueError, match="unknown config keys"):
        A3CConfig.from_yaml(write_config(tmp_path, env, "x", clip_coef=0.1))
    with pytest.raises(ValueError, match="optimizer"):
        A3CConfig.from_yaml(write_config(tmp_path, env, "x", optimizer="sgd"))
    with pytest.raises(ValueError, match="updates_per_step"):
        TD3Config.from_yaml(write_config(tmp_path, env, "x", updates_per_step=0))
    with pytest.raises(ValueError, match="buffer_size"):
        TD3Config.from_yaml(write_config(tmp_path, env, "x", batch_size=64, buffer_size=32))
    with pytest.raises(ValueError, match="group"):
        TD3Config.from_yaml(write_config(tmp_path, env, "x", group="a/b"))
    with pytest.raises(ValueError, match="exploration_noise_corr"):
        TD3Config.from_yaml(write_config(tmp_path, env, "x", exploration_noise_corr=1.0))
    with pytest.raises(ValueError, match="preact_limit"):
        TD3Config.from_yaml(write_config(tmp_path, env, "x", preact_penalty=1.0, preact_limit=0.0))
    with pytest.raises(ValueError, match="n_step"):
        TD3Config.from_yaml(write_config(tmp_path, env, "x", n_step=0))
    assert TD3Config.from_yaml(write_config(tmp_path, env, "x", updates_per_step=None)).updates_per_step is None


@pytest.mark.parametrize("variant, algorithms", [("speedslide", ("a3c", "td3")), ("line", ("td3",))])
def test_the_a01_configs_match_the_ppo_config(variant, algorithms):
    """configs/<a3c|td3>_a01_fresh_<variant>.yaml: PPO's env, rewards, network and normalization."""
    ppo = yaml.safe_load(open(f"configs/ppo_a01_fresh_{variant}.yaml"))
    for name in algorithms:
        cls = {"a3c": A3CConfig, "td3": TD3Config}[name]
        cfg = cls.from_yaml(f"configs/{name}_a01_fresh_{variant}.yaml")
        for key in ("env", "env_overrides", "group", "total_steps", "network", "width", "blocks", "expansion",
                    "road_channels", "obs_norm", "obs_norm_clip", "obs_norm_share_road", "reward_scaling", "gamma",
                    "seed", "init_steer_beta", "eval_every", "checkpoint_every", "learning_rate"):
            assert getattr(cfg, key) == ppo[key], (name, key)
        assert list(cfg.ports) == ppo["ports"]
        assert cfg.iteration_steps == ppo["n_steps"] * len(ppo["ports"])


# ---------------------------------------------------------------------- learning


def learning_run(tmp_path, module, cls, ports, **fields):
    env = tmp_path / "env.yaml"
    fake_centerline().save(tmp_path / "fake.npy")
    env.write_text(yaml.safe_dump({"centerline": str(tmp_path / "fake.npy"), "port": ports[0],
                                   "max_episode_ms": 30000}))
    cfg = cls(env=str(env), iteration_steps=2048, eval_every=1, checkpoint_every=0, stop_after_finishes=3,
              hidden=(64, 64), torch_threads=4, **fields)
    return run_inline(module, cfg, tmp_path / "run", ports)


@pytest.mark.slow
def test_a3c_learns_to_finish_the_fake_track(tmp_path):
    """About 25 s: python -m pytest -m slow"""
    with FakeGame() as g1, FakeGame() as g2:
        learner = learning_run(tmp_path, a3c, A3CConfig, [g1.port, g2.port], total_steps=150_000,
                               learning_rate=7e-4)
    assert learner.state.finish_streak >= 3, f"no stable finish after {learner.state.train_steps} steps"
    assert load_policy(tmp_path / "run" / "best.npz").meta["result"]["finished"]


@pytest.mark.slow
def test_td3_learns_to_finish_the_fake_track(tmp_path):
    """About 2 min: python -m pytest -m slow"""
    with FakeGame() as g1, FakeGame() as g2:
        learner = learning_run(tmp_path, td3, TD3Config, [g1.port, g2.port], total_steps=100_000,
                               learning_rate=1e-3, learning_starts=5000, batch_size=128, buffer_size=100_000,
                               updates_per_step=0.25)
    assert learner.state.finish_streak >= 3, f"no stable finish after {learner.state.train_steps} steps"
    assert load_policy(tmp_path / "run" / "best.npz").meta["result"]["finished"]
