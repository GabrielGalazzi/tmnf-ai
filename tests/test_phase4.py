"""Phase 4 (ES-seeded PPO by distillation): seed checks, distillation, actor freezing, KL anchor, collapse guard
and rollback, budgets, and the tools on the fake game."""

import csv
import json
import math
import shutil

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from tmnf_rl.env import EnvConfig
from tmnf_rl.es import ESConfig, MLPPolicy, MLPSpec, SerialEvaluator
from tmnf_rl.es import start_run as es_start_run
from tmnf_rl.es import train as es_train
from tmnf_rl.ppo import Phase4Config, RolloutWorker, SeedMismatchError, SerialCollector, load_seed
from tmnf_rl.ppo import seeded as seeded_module
from tmnf_rl.ppo.agent import ActorCritic, frozen_policy
from tmnf_rl.ppo.seed import entropy, label_smoothing_for_entropy, smoothed_entropy
from tmnf_rl.ppo.seeded import (
    CompletionGuard,
    critic_update,
    distill_actor,
    load_run,
    make_ppo_optimizer,
    make_warmup_optimizer,
    start_run,
    train,
)
from tmnf_rl.ppo.trainer import Batch, ppo_update
from tmnf_rl.tools import (
    compare_policies,
    compare_runs,
    evaluate,
    plot_group,
    throughput,
    train_es,
    train_seeded,
)

from .fake_game import FakeGame, fake_centerline
from .test_tools import run_main

SEED_SPEC = MLPSpec(obs_size=45)  # the fake track's default observation, binary steering: 45 -> 64 -> 64 -> 9


@pytest.fixture
def centerline_path(tmp_path):
    path = tmp_path / "fake.npy"
    fake_centerline().save(path)
    return str(path)


def write_env(path, centerline_path, port=8478, **fields) -> str:
    path.write_text(yaml.safe_dump({"centerline": centerline_path, "port": port, "max_episode_ms": 3000, **fields}))
    return str(path)


def make_seed(directory, env_path: str, spec: MLPSpec = SEED_SPEC, seed: int = 0):
    """An ES-style checkpoint: center.npz plus the env config it was 'trained' with, next to it."""
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(env_path, directory / "env_config.yaml")
    params = spec.init_params(np.random.default_rng(seed), output_scale=1.0)
    MLPPolicy(spec, params, {"source": "es", "generation": 7, "env_config": "env_config.yaml"}).save(
        directory / "center.npz"
    )
    return directory / "center.npz"


def write_phase4(path, env_path: str, **fields) -> str:
    defaults = {"n_steps": 64, "epochs": 2, "minibatches": 2, "eval_every": 1, "checkpoint_every": 1,
                "baseline_episodes": 2, "total_steps": 640, "hidden": [32, 32], "torch_threads": 1,
                "distill_epochs": 3}
    path.write_text(yaml.safe_dump({"env": env_path, **defaults, **fields}))
    return str(path)


def seeded_fields(seed, **fields) -> dict:
    return {"seed_checkpoint": str(seed), "distill_steps": 128, "critic_warmup_steps": 128, **fields}


def scratch_fields(**fields) -> dict:
    return {"distill_steps": 0, "critic_warmup_steps": 0, **fields}


def read_log(run_dir) -> list[dict]:
    return list(csv.DictReader((run_dir / "log.csv").read_text().splitlines()))


# ---------------------------------------------------------------------- seed checks


def test_seed_must_share_the_observation_not_the_network(tmp_path, centerline_path, caplog):
    env_path = write_env(tmp_path / "env.yaml", centerline_path)
    path = make_seed(tmp_path / "es", env_path)
    env = EnvConfig.from_yaml(env_path)
    assert load_seed(path, env).spec == SEED_SPEC  # whatever the PPO actor's hidden layers

    with pytest.raises(SeedMismatchError, match="45 -> 64 -> 64 -> 9 .* 40 observations and 63 actions"):
        load_seed(path, env.replace(analog_steer_step=0.1))  # another action space
    # Same sizes, but the inputs scaled or placed differently
    for change in ({"lookahead_m": (5, 10, 15, 20, 30, 40, 50, 60, 80, 120)}, {"max_center_distance_m": 30.0},
                   {"step_ms": 100}):
        with pytest.raises(SeedMismatchError, match=next(iter(change))):
            load_seed(path, env.replace(**change))
    other_line = tmp_path / "other.npy"
    np.save(other_line, np.load(centerline_path) + [1.0, 0.0, 0.0])
    with pytest.raises(SeedMismatchError, match="centerline"):
        load_seed(path, env.replace(centerline=str(other_line)))
    with pytest.raises(SeedMismatchError, match="no env config"):
        load_seed(path, env, seed_env_config=tmp_path / "missing.yaml")
    with pytest.raises(SeedMismatchError, match="does not exist"):
        load_seed(tmp_path / "nope.npz", env)

    # Allowed: a copy of the same center line, other rewards (logged), another port or speed
    copy = tmp_path / "copy.npy"
    shutil.copyfile(centerline_path, copy)
    allowed = env.replace(centerline=str(copy), finish_bonus=50.0, port=9000, game_speed=20.0)
    assert load_seed(path, allowed).spec == SEED_SPEC
    assert "finish_bonus" in caplog.text


# ---------------------------------------------------------------------- distillation


def test_label_smoothing_hits_the_target_entropy():
    for n in (9, 63):
        assert smoothed_entropy(n, 0.0) == 0.0 and smoothed_entropy(n, 1.0) == pytest.approx(math.log(n))
        for share in (0.01, 0.05, 0.3):
            smoothing = label_smoothing_for_entropy(n, share * math.log(n))
            assert smoothed_entropy(n, smoothing) == pytest.approx(share * math.log(n), rel=1e-9)
    with pytest.raises(ValueError):
        label_smoothing_for_entropy(9, 3.0)

    # torch's label smoothing is the target the solver assumes: 1 - s + s/n on the label, s/n elsewhere
    smoothing, logits = 0.2, torch.randn(1, 9)
    target = torch.full((9,), smoothing / 9)
    target[4] += 1 - smoothing
    manual = -(target * torch.log_softmax(logits, -1)[0]).sum()
    assert F.cross_entropy(logits, torch.tensor([4]), label_smoothing=smoothing).item() == pytest.approx(manual.item())


def test_distillation_learns_the_seed_actions():
    teacher_spec, student_spec = MLPSpec(obs_size=6, hidden=(16,)), MLPSpec(obs_size=6, hidden=(64, 64))
    teacher = MLPPolicy(teacher_spec, teacher_spec.init_params(np.random.default_rng(0), output_scale=1.0))
    obs = np.random.default_rng(1).uniform(-1, 1, (4000, 6)).astype(np.float32)
    labels = teacher.logits(obs).argmax(axis=1)
    cfg = Phase4Config(env="e", seed_checkpoint="s", distill_epochs=40, distill_lr=3e-3, distill_target_entropy=0.1,
                       distill_batch_size=256)
    agent = ActorCritic.initial(student_spec, seed=0)
    critic_before = [p.detach().clone() for p in agent.critic.parameters()]
    report = distill_actor(agent, obs, labels, cfg, np.random.default_rng(2))

    assert report["samples"] == 4000 and report["val_samples"] == 400
    assert report["val_accuracy"] > 0.85 and report["train_accuracy"] >= report["val_accuracy"] - 0.05
    assert report["target_entropy"] == pytest.approx(0.1 * math.log(9), abs=1e-4)
    assert 0 < report["val_entropy"] < 0.5 * math.log(9)  # smoothed, but far from uniform
    assert report["loss_by_epoch"][-1] < report["loss_by_epoch"][0]
    assert all(p.grad is None for p in agent.actor.parameters())
    assert all(torch.equal(a, b) for a, b in zip(critic_before, agent.critic.parameters()))  # actor only


def test_epsilon_greedy_rollouts_of_another_network(tmp_path, centerline_path):
    with FakeGame() as game:
        env_path = write_env(tmp_path / "env.yaml", centerline_path, game.port)
        seed = MLPPolicy.load(make_seed(tmp_path / "es", env_path))
        from tmnf_rl.env import TMNFEnv

        worker = RolloutWorker(TMNFEnv(EnvConfig.from_yaml(env_path)), MLPSpec(obs_size=45, hidden=(32, 32)))
        greedy = worker.rollout(seed.params, 50, seed=1, spec=seed.spec, epsilon=0.0)
        noisy = worker.rollout(seed.params, 50, seed=2, spec=seed.spec, epsilon=1.0)
        worker.close()
    assert np.array_equal(greedy.actions, seed.logits(greedy.obs).argmax(axis=1))
    assert (noisy.actions != seed.logits(noisy.obs).argmax(axis=1)).mean() > 0.5


# ---------------------------------------------------------------------- config and schedules


def test_phase4_defaults_and_validation(tmp_path):
    cfg = Phase4Config(env="env.yaml", seed_checkpoint="seed.npz")
    assert (cfg.learning_rate, cfg.clip_coef, cfg.ent_coef, cfg.hidden) == (1e-4, 0.1, 0.001, (256, 256))
    assert (cfg.distill_steps, cfg.critic_warmup_steps) == (50_000, 75_000)
    assert not Phase4Config(env="env.yaml", distill_steps=0, critic_warmup_steps=0).seeded
    with pytest.raises(ValueError, match="seed_checkpoint"):
        Phase4Config(env="env.yaml", critic_warmup_steps=0)  # distillation without a seed
    with pytest.raises(ValueError, match="needs distill_steps"):
        cfg.replace(distill_steps=0)
    with pytest.raises(ValueError, match="control runs"):
        cfg.replace(match_total_budget=True)
    with pytest.raises(ValueError, match="no PPO steps"):
        cfg.replace(total_steps=100_000)
    with pytest.raises(ValueError, match="kl_anchor_schedule"):
        cfg.replace(kl_anchor_schedule="cosine")
    with pytest.raises(ValueError, match="rollback_factor"):
        cfg.replace(rollback_factor=0.0)
    path = tmp_path / "p4.yaml"
    path.write_text("env: env.yaml\nseed_checkpoint: s.npz\nhidden: [32, 32]\nseed_temperature: 0.5\n")
    with pytest.raises(ValueError, match="seed_temperature"):  # gone: the actor runs at temperature 1
        Phase4Config.from_yaml(path)


def test_kl_anchor_and_rollback_schedules():
    cfg = Phase4Config(env="env.yaml", seed_checkpoint="s.npz", kl_anchor_coef=0.4, kl_anchor_decay_steps=1000)
    assert [cfg.kl_anchor_coef_at(s) for s in (0, 250, 500, 1000, 5000)] == pytest.approx([0.4, 0.3, 0.2, 0.0, 0.0])
    exp = cfg.replace(kl_anchor_schedule="exponential")
    values = [exp.kl_anchor_coef_at(s) for s in range(0, 1201, 100)]
    assert values[0] == pytest.approx(0.4) and values[10] == 0.0 and values[12] == 0.0
    assert all(a > b for a, b in zip(values[:10], values[1:11]))  # strictly falling until it reaches 0
    assert values[5] == pytest.approx(0.4 * (np.exp(-2.5) - np.exp(-5)) / (1 - np.exp(-5)))
    assert cfg.replace(kl_anchor_coef=0.0).kl_anchor_coef_at(0) == 0.0
    assert [cfg.rollback_scale(k) for k in range(4)] == [1.0, 0.5, 0.25, 0.125]


# ---------------------------------------------------------------------- actor freezing and the KL anchor


def synthetic_batch(spec: MLPSpec, n: int = 128, seed: int = 0) -> Batch:
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, spec.obs_size, generator=g)
    actions = torch.randint(0, spec.n_actions, (n,), generator=g)
    returns = obs[:, 0] * 3.0 + 1.0  # a value the critic can learn
    return Batch(obs, actions, torch.zeros(n), torch.randn(n, generator=g), returns, 0.0)


def test_warmup_trains_the_critic_only():
    spec = MLPSpec(obs_size=6, hidden=(16, 16))
    cfg = Phase4Config(env="env.yaml", seed_checkpoint="s.npz", epochs=20, minibatches=4, critic_warmup_lr=1e-2)
    agent = ActorCritic.initial(spec, seed=0)
    optimizer = make_warmup_optimizer(cfg, agent)
    critic_ids = {id(p) for p in agent.critic.parameters()}
    assert {id(p) for group in optimizer.param_groups for p in group["params"]} == critic_ids
    assert not any(p.requires_grad for p in agent.actor.parameters())

    actor_before = agent.policy_params()
    critic_before = [p.detach().clone() for p in agent.critic.parameters()]
    batch = synthetic_batch(spec)
    first = critic_update(agent, optimizer, batch, cfg.replace(epochs=1), np.random.default_rng(0))
    stats = critic_update(agent, optimizer, batch, cfg, np.random.default_rng(1))
    assert np.array_equal(agent.policy_params(), actor_before)
    assert all(p.grad is None for p in agent.actor.parameters())
    assert any(not torch.equal(a, b) for a, b in zip(critic_before, agent.critic.parameters()))
    assert stats["value_loss"] < 0.5 * first["value_loss"]
    assert 0 < stats["entropy"] <= np.log(spec.n_actions) + 1e-6

    optimizer = make_ppo_optimizer(cfg, agent)  # PPO: both networks again
    assert all(p.requires_grad for p in agent.actor.parameters())
    assert len([p for group in optimizer.param_groups for p in group["params"]]) == len(list(agent.parameters()))


def test_kl_anchor_holds_the_policy_near_the_anchor():
    spec = MLPSpec(obs_size=6, hidden=(16,))
    cfg = Phase4Config(env="env.yaml", seed_checkpoint="s.npz", epochs=8, minibatches=4, clip_coef=0.2)

    def update(kl_coef: float | None) -> tuple[float, dict]:
        agent = ActorCritic.initial(spec, seed=0)
        anchor = frozen_policy(agent.policy())
        optimizer = torch.optim.Adam(agent.parameters(), lr=3e-2)
        batch = synthetic_batch(spec)
        with torch.no_grad():
            batch.log_probs = torch.log_softmax(agent.logits(batch.obs), -1).gather(1, batch.actions[:, None])[:, 0]
            if kl_coef is not None:
                batch.anchor_log_probs = torch.log_softmax(anchor(batch.obs), -1)
        stats = ppo_update(agent, optimizer, batch, cfg, 0.0, np.random.default_rng(0), kl_coef or 0.0)
        with torch.no_grad():
            anchor_lp = torch.log_softmax(anchor(batch.obs), -1)
            kl = (anchor_lp.exp() * (anchor_lp - torch.log_softmax(agent.logits(batch.obs), -1))).sum(-1).mean()
        assert not any(p.requires_grad for p in anchor.parameters())
        return kl.item(), stats

    free_kl, free_stats = update(None)
    logged_kl, logged_stats = update(0.0)
    held_kl, held_stats = update(10.0)
    assert "kl_anchor" not in free_stats  # Phase 2 and 3 updates are unchanged
    assert logged_kl == pytest.approx(free_kl)  # coefficient 0: only logged
    assert logged_stats["kl_anchor"] > 0
    assert held_kl < 0.5 * free_kl
    assert held_stats["kl_anchor"] < logged_stats["kl_anchor"]


def test_completion_guard():
    history: list = []
    guard = CompletionGuard(baseline=0.8, threshold=0.5, window=3, history=history)
    assert guard.limit == pytest.approx(0.4)
    guard.add(4, 4)
    guard.add(3, 4)
    assert guard.rate is None and guard.collapsed() is None  # window not full yet
    guard.add(0, 0)
    assert guard.rate == pytest.approx(7 / 8) and not guard.collapsed()
    guard.add(0, 4)
    guard.add(0, 4)
    assert history == [[0, 0], [0, 4], [0, 4]]  # the state's list holds the window
    assert guard.rate == 0.0 and guard.collapsed()
    guard.reset()
    assert history == [] and guard.rate is None
    for _ in range(3):
        guard.add(0, 0)
    assert guard.rate is None  # no episode ended in the window

    scratch = CompletionGuard(baseline=None, threshold=0.5, window=1, history=[])  # no seed: measures only
    scratch.add(0, 3)
    assert scratch.rate == 0.0 and scratch.limit is None and scratch.collapsed() is None


# ---------------------------------------------------------------------- the runs, on the fake game


def test_seeded_run_and_both_controls(tmp_path, centerline_path, monkeypatch, capsys):
    group = tmp_path / "runs" / "phase4"
    with FakeGame() as g1, FakeGame() as g2:
        ports = ["--ports", str(g1.port), str(g2.port)]
        env_path = write_env(tmp_path / "env.yaml", centerline_path, g1.port, first_steer_noise=0.00009)
        es_path = tmp_path / "es.yaml"
        es_path.write_text(yaml.safe_dump({"env": env_path, "population": 4, "generations": 1}))
        assert run_main(train_es, monkeypatch, "--config", str(es_path), "--run-dir", str(group / "es")) == 0
        es_steps = int(read_log(group / "es")[-1]["env_steps"])

        # Distillation: 256 states (2 rounds of 128), baselines, 1 warm-up iteration, then PPO to 640
        seeded_cfg = write_phase4(
            tmp_path / "phase4_seeded.yaml", env_path, **seeded_fields(
                group / "es" / "center.npz", distill_steps=256, critic_warmup_ev=None, kl_anchor_coef=0.5,
                kl_anchor_decay_steps=256, collapse_check_iterations=10, collapse_window=1,
            ),
        )
        seeded = group / "seeded"
        assert run_main(train_seeded, monkeypatch, "--config", seeded_cfg, "--run-dir", str(seeded), *ports) == 0
        assert "seeded by distilling" in capsys.readouterr().out

        # Control 1: no seed, the same total_steps, the default run directory under runs/<group>/
        monkeypatch.chdir(tmp_path)
        scratch_cfg = write_phase4(tmp_path / "phase4_scratch.yaml", env_path, **scratch_fields(collapse_window=1))
        assert run_main(train_seeded, monkeypatch, "--config", scratch_cfg, *ports) == 0
        (scratch,) = group.glob("phase4_scratch-*")
        # Control 2: other settings, the whole budget (b) from group.json
        phase3_cfg = write_phase4(tmp_path / "phase4_scratch_phase3.yaml", env_path, **scratch_fields(
            match_total_budget=True, learning_rate=3e-4, clip_coef=0.2, ent_coef=0.02, ent_coef_final=0.002,
            ent_anneal_steps=500))
        assert run_main(train_seeded, monkeypatch, "--config", phase3_cfg, *ports) == 0
        (phase3,) = group.glob("phase4_scratch_phase3-*")

        assert run_main(train_seeded, monkeypatch, "--resume", str(seeded), "--total-steps", "768", *ports) == 0
        assert "resuming" in capsys.readouterr().out
        assert run_main(evaluate, monkeypatch, str(seeded / "best.npz"), "--port", str(g2.port)) in (0, 1)
        assert "identical to the episode recorded in training" in capsys.readouterr().out

        assert run_main(compare_policies, monkeypatch, str(group / "es" / "center.npz"), str(seeded / "distilled.npz"),
                        str(seeded), str(scratch), "--episodes", "2", *ports) == 0
        table = capsys.readouterr().out
        assert "es, generation 0" in table and "distilled" in table
        assert "ppo seeded, iteration 3" in table and "ppo scratch, iteration 5" in table

    for name in ("phase4_config.yaml", "env_config.yaml", "metadata.json", "seed.npz", "distill_data.npz",
                 "distilled.npz", "log.csv", "policy.npz", "policy_i0001.npz", "best.npz", "last_good.pt", "state.pt"):
        assert (seeded / name).exists(), name
    with np.load(seeded / "distill_data.npz") as data:
        seed = MLPPolicy.load(group / "es" / "center.npz")
        assert data["obs"].shape == (256, 45) and np.array_equal(data["labels"], seed.logits(data["obs"]).argmax(1))
    assert MLPPolicy.load(seeded / "distilled.npz").spec.hidden == (32, 32)  # the actor's size, not the seed's

    metadata = json.loads((seeded / "metadata.json").read_text())
    assert metadata["run"] == "seeded" and metadata["seed"]["checkpoint"] == str(group / "es" / "center.npz")
    assert metadata["seed"]["es_run"]["env_steps"] == es_steps and len(metadata["seed"]["sha256"]) == 64
    report = metadata["distillation"]
    assert report["samples"] == 256 and 0 <= report["val_accuracy"] <= 1 and report["label_smoothing"] > 0
    assert metadata["seed_baseline"]["episodes"] == 2 and metadata["baseline"]["episodes"] == 2
    group_record = json.loads((group / "group.json").read_text())
    assert group_record["es"]["env_steps"] == es_steps and group_record["seeded_total_steps"] == 640
    assert group_record["total_budget"] == es_steps + 640

    rows = read_log(seeded)
    # Distillation data counts in the budget: 2 x 128, the baselines, 1 warm-up iteration, PPO to 640, resumed to 768
    assert [r["phase"] for r in rows] == ["distill", "distill", "baseline", "warmup", "ppo", "ppo", "ppo"]
    assert [int(r["train_steps"]) for r in rows] == [128, 256, 256, 384, 512, 640, 768]
    assert rows[2]["distill_accuracy"] != "" and rows[2]["eval_runs"] == "2"
    ppo = [r for r in rows if r["phase"] == "ppo"]
    assert [float(r["kl_anchor_coef"]) for r in ppo] == pytest.approx([0.5, 0.25, 0.0])
    assert all(float(r["learning_rate"]) == 1e-4 and float(r["clip_coef"]) == 0.1 for r in ppo)

    scratch_rows = read_log(scratch)
    assert [r["phase"] for r in scratch_rows] == ["ppo"] * 5 and scratch_rows[-1]["train_steps"] == "640"
    assert list(scratch_rows[0]) == list(rows[0])  # the same columns
    assert all(r["completion_window"] != "" and r["collapse"] == "" for r in scratch_rows)  # measured, no guard
    phase3_cfg_saved = Phase4Config.from_yaml(phase3 / "phase4_config.yaml")
    assert phase3_cfg_saved.total_steps == es_steps + 640
    assert int(read_log(phase3)[-1]["train_steps"]) >= es_steps + 640
    assert json.loads((phase3 / "metadata.json").read_text())["budget"]["es_steps"] == es_steps

    plot = tmp_path / "curves.png"
    assert run_main(compare_runs, monkeypatch, "--group", str(group), "--plot", str(plot)) == 0
    out = capsys.readouterr().out
    assert "openai_es" in out and "ppo seeded" in out and "ppo scratch" in out
    assert "(a) equal PPO-phase steps" in out and "(b) equal total steps" in out and f"({es_steps:,} ES)" in out
    for flags in ([], ["--es-offset"]):
        assert run_main(plot_group, monkeypatch, str(group), "--out", str(tmp_path / "overlay.png"), *flags) == 0
        assert (tmp_path / "overlay.png").stat().st_size > 0
    assert f"shifted by {es_steps:,} ES steps" in capsys.readouterr().out


def test_match_total_budget_needs_the_seeded_run_first(tmp_path, centerline_path, monkeypatch):
    env_path = write_env(tmp_path / "env.yaml", centerline_path)
    path = write_phase4(tmp_path / "p4.yaml", env_path, **scratch_fields(match_total_budget=True))
    message = run_main(train_seeded, monkeypatch, "--config", path, "--run-dir", str(tmp_path / "group" / "run"))
    assert "start the seeded run first" in str(message)
    assert not (tmp_path / "group" / "run").exists()


def test_a_seed_that_does_not_fit_stops_the_run(tmp_path, centerline_path, monkeypatch):
    seed = make_seed(tmp_path / "es", write_env(tmp_path / "seed_env.yaml", centerline_path, lookahead_m=[5, 10]))
    env_path = write_env(tmp_path / "env.yaml", centerline_path)
    path = write_phase4(tmp_path / "p4.yaml", env_path, **seeded_fields(seed))
    assert "lookahead_m" in str(run_main(train_seeded, monkeypatch, "--config", path, "--run-dir", str(tmp_path / "run")))
    assert not (tmp_path / "run").exists()


def test_warmup_ends_early_on_explained_variance(tmp_path, centerline_path):
    with FakeGame() as game:
        env_path = write_env(tmp_path / "env.yaml", centerline_path, game.port)
        cfg = Phase4Config.from_yaml(write_phase4(tmp_path / "p4.yaml", env_path, **seeded_fields(
            make_seed(tmp_path / "es", env_path), distill_steps=64, critic_warmup_steps=256, critic_warmup_ev=-1e9,
            total_steps=448, baseline_episodes=0)))
        cfg, state = start_run(cfg, cfg.env_config(), tmp_path / "run")
        with SerialCollector(cfg.env_config(), [game.port], state.spec) as collector:
            train(cfg, tmp_path / "run", state, collector)
    rows = read_log(tmp_path / "run")
    assert [r["phase"] for r in rows] == ["distill", "warmup"] + ["ppo"] * 5  # one warm-up iteration of 64 steps
    assert (state.distill_steps, state.warmup_steps, state.train_steps) == (64, 64, 448)
    _, _, loaded = load_run(tmp_path / "run")
    assert loaded.phase == "ppo" and loaded.distillation["samples"] == 64


def test_collapse_rolls_back_and_halves_the_learning_rate_and_clip(tmp_path, centerline_path, monkeypatch, caplog):
    arm = seeded_module._arm_guard

    def demanding_guard(cfg, run_dir, state):  # the distilled policy "finished" everything: any miss collapses
        arm(cfg, run_dir, state)
        state.guard_baseline = 1.0

    monkeypatch.setattr(seeded_module, "_arm_guard", demanding_guard)
    with FakeGame() as game:
        env_path = write_env(tmp_path / "env.yaml", centerline_path, game.port)  # 3 s episodes: never finish
        cfg = Phase4Config.from_yaml(write_phase4(tmp_path / "p4.yaml", env_path, **seeded_fields(
            make_seed(tmp_path / "es", env_path), n_steps=128, total_steps=896, collapse_window=1,
            collapse_rollback=True, max_rollbacks=3, baseline_episodes=0, distill_epochs=1)))
        cfg, state = start_run(cfg, cfg.env_config(), tmp_path / "run")
        with SerialCollector(cfg.env_config(), [game.port], state.spec) as collector:
            train(cfg, tmp_path / "run", state, collector)
    ppo_start = torch.load(tmp_path / "run" / "last_good.pt", weights_only=True)

    ppo = [r for r in read_log(tmp_path / "run") if r["phase"] == "ppo"]
    assert [r["collapse"] for r in ppo] == ["1"] * 5
    assert [r["rollbacks"] for r in ppo] == ["1", "2", "3", "3", "3"]
    # The learning rate and clip range each update used: halved after every rollback, until the cap
    assert [float(r["learning_rate"]) for r in ppo] == pytest.approx([1e-4, 5e-5, 2.5e-5, 1.25e-5, 1.25e-5])
    assert [float(r["clip_coef"]) for r in ppo] == pytest.approx([0.1, 0.05, 0.025, 0.0125, 0.0125])
    assert state.rollbacks == 3 and "COLLAPSE" in caplog.text and "max_rollbacks" in caplog.text
    assert "learning rate 1.25e-05, clip range 0.0125" in caplog.text
    assert ppo_start["ppo_iteration"] == 0  # never replaced: no iteration was above the limit
    restored = ActorCritic(state.spec)
    restored.load_state_dict(ppo_start["agent"])
    assert not np.array_equal(state.agent.policy_params(), restored.policy_params())  # updates after the last rollback


# ---------------------------------------------------------------------- ES cap, throughput


def test_es_stops_at_the_wall_clock_cap(tmp_path, centerline_path):
    with FakeGame() as game:
        env_path = write_env(tmp_path / "env.yaml", centerline_path, game.port)
        cfg = ESConfig(env=env_path, population=4, generations=50, max_wall_hours=1e-9)
        env_cfg = cfg.env_config()
        state = es_start_run(cfg, env_cfg, tmp_path / "es")
        with SerialEvaluator(env_cfg, state.spec) as evaluator:
            es_train(cfg, tmp_path / "es", state, evaluator)
    assert state.generation == 1  # one generation, then over the cap
    with pytest.raises(ValueError, match="max_wall_hours"):
        cfg.replace(max_wall_hours=0.0)


def test_throughput_tool(tmp_path, centerline_path, monkeypatch, capsys):
    with FakeGame() as g1, FakeGame() as g2:
        env_path = write_env(tmp_path / "env.yaml", centerline_path, g1.port)
        assert run_main(throughput, monkeypatch, "--config", env_path, "--ports", str(g1.port), str(g2.port),
                        "--counts", "1", "2", "--seconds", "0.5") == 0
    out = capsys.readouterr().out
    lines = {line.split("   ")[0].strip(): line for line in out.splitlines() if "   " in line}
    assert lines["instances"].split()[-2:] == ["1", "2"]
    assert "steps/s, all" in lines and "tick anomalies" in lines and "step wall ms p50/p95/p99" in lines
