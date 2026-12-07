"""Phase 5, Stage 3: several maps in one run (allocation, map slots, mixed batches, per-map reward scaling and logs,
refusing the wrong map), transfer between map sets, critic warm-up and frozen encoders, start states, sections,
zone penalties, the savestate check and unmodeled blocks."""

import csv
import dataclasses

import numpy as np
import pytest
import torch
import yaml

from tmnf_rl.env import EnvConfig, MapMismatchError, PursuitController, TMIClient, TMNFEnv
from tmnf_rl.env.blocks import Block
from tmnf_rl.env.walls import WallMap
from tmnf_rl.es import MLPSpec
from tmnf_rl.eval import run_episode
from tmnf_rl.nets.policies import load_policy
from tmnf_rl.ppo import Phase4Config, RolloutWorker, SerialCollector
from tmnf_rl.ppo.collector import Segment
from tmnf_rl.ppo.maps import RewardScaler, allocate, assign_slots, build_plan
from tmnf_rl.ppo.seeded import load_run, make_plan, start_run, train
from tmnf_rl.tools import check_savestate

from .fake_game import FakeGame, fake_centerline, walls_around
from .test_tools import run_main

SMALL = {"network": "simba", "width": 32, "blocks": 1, "expansion": 2, "road_channels": 8}


@pytest.fixture
def maps(tmp_path):
    """Env configs of the two fake tracks with the road observation: write(track, port, **fields) -> path."""
    for track in ("L", "R"):
        line = fake_centerline(track)
        line.save(tmp_path / f"{track}.npy")
        walls_around(line).save(tmp_path / f"{track}-walls.npz")

    def write(track, port=8478, **fields):
        path = tmp_path / f"env_{track}.yaml"
        path.write_text(yaml.safe_dump({
            "centerline": str(tmp_path / f"{track}.npy"), "walls": str(tmp_path / f"{track}-walls.npz"),
            "port": port, "max_episode_ms": 3000, "observation": "road", "include_progress": False,
            "road_points": 8, "analog_steer_step": 0.5, **fields,
        }))
        return str(path)

    return write


def write_ppo(tmp_path, name="ppo.yaml", **fields) -> str:
    path = tmp_path / name
    defaults = {"n_steps": 64, "epochs": 2, "minibatches": 2, "eval_every": 1, "checkpoint_every": 1,
                "total_steps": 192, "torch_threads": 1, "obs_norm": True, "distill_steps": 0,
                "critic_warmup_steps": 0, **SMALL}
    path.write_text(yaml.safe_dump({**defaults, **fields}))
    return str(path)


def read_csv(path) -> list[dict]:
    return list(csv.DictReader(path.read_text().splitlines()))


def run_on(run_dir, cfg, state, games, plan=None):
    plan = plan or make_plan(cfg, run_dir, state, len(games))
    ports = [g.port for g in games]
    with SerialCollector(plan.configs(ports), ports, state.spec) as collector:
        train(cfg, run_dir, state, collector, plan)
    return plan


# ---------------------------------------------------------------------- maps and instances


def test_the_second_fake_track(maps):
    with FakeGame(track="R") as game:
        env = TMNFEnv(EnvConfig.from_yaml(maps("R", game.port, max_episode_ms=30000)),
                      client=TMIClient(port=game.port, timeout_s=10))
        assert env.map_key == "FakeMapRight" and env.centerline.length == pytest.approx(120 + 15 * np.pi + 120, abs=1)
        result = run_episode(env, PursuitController(env.obs_builder))
        assert result.finished  # a right turn this time
        env.close()


def test_instances_are_allocated_by_weight_and_maps_keep_their_slots():
    assert allocate(["A01", "slide"], {"A01": 6, "slide": 2}, 8) == ["A01"] * 6 + ["slide"] * 2
    assert allocate(["A01", "slide"], {"A01": 3, "slide": 1}, 8) == ["A01"] * 6 + ["slide"] * 2
    assert allocate(["a", "b", "c"], {"a": 10}, 4) == ["a", "a", "b", "c"]  # at least one each
    assert allocate(["a", "b"], {}, 3) == ["a", "a", "b"]
    with pytest.raises(ValueError, match="at least as many"):
        allocate(["a", "b"], {}, 1)
    assert assign_slots(["X", "Y", "Z"], {"Y": 0, "W": 1}, 8) == {"Y": 0, "W": 1, "X": 2, "Z": 3}
    with pytest.raises(ValueError, match="no free map slot"):
        assign_slots(["X", "Y"], {"W": 0}, 2)


def test_every_map_must_give_the_same_schema(maps):
    configs = {"L": EnvConfig.from_yaml(maps("L")), "R": EnvConfig.from_yaml(maps("R", road_points=9))}
    with pytest.raises(ValueError, match="observation schema"):
        build_plan(configs, {}, 2, {})
    configs["R"] = EnvConfig.from_yaml(maps("R"))
    plan, slots = build_plan(configs, {"R": 3}, 4, {"FakeMapRight": 5})
    assert slots == {"FakeMapRight": 5, "FakeMap": 0} and plan.instances == ("L", "R", "R", "R")
    assert [m.config.map_slot for m in plan.maps] == [0, 5]
    assert all(c.strict_map for c in plan.configs([1, 2, 3, 4]))


def test_an_instance_on_another_map_is_refused(maps):
    with FakeGame(track="R") as game:
        cfg = EnvConfig.from_yaml(maps("L", game.port))
        lenient = TMNFEnv(cfg, client=TMIClient(port=game.port, timeout_s=10))
        lenient.reset()  # warns only, as before
        lenient.close()
        strict = TMNFEnv(cfg.replace(strict_map=True), client=TMIClient(port=game.port, timeout_s=10))
        with pytest.raises(MapMismatchError, match="FakeMapRight"):
            strict.reset()
        strict.close()


def test_reward_scaling_per_map():
    rng = np.random.default_rng(0)

    def segment(scale, n=300):
        ends = np.zeros(n, dtype=bool)
        ends[99::100] = True
        return Segment(np.zeros((n, 1)), np.zeros(n, int), rng.normal(1.0, 1.0, n) * scale, np.zeros((n, 1)),
                       ends, np.zeros(n, dtype=bool), starts=np.roll(ends, 1))

    stats = {}
    scaler = RewardScaler(0.9, stats)
    for _ in range(20):
        scaled, scales = scaler.scale([segment(10.0), segment(1.0), segment(1.0)], ["big", "small", "small"])
    assert set(stats) == {"big", "small"} and stats["small"][0] == 2 * stats["big"][0]
    assert scales["big"] == pytest.approx(scales["small"] / 10, rel=0.15)  # the big map's rewards shrink 10x more

    def discounted(rewards):
        out, ret = [], 0.0
        for t, r in enumerate(rewards):
            ret = 0.0 if t % 100 == 0 else ret
            ret = 0.9 * ret + r
            out.append(ret)
        return np.array(out)

    for seg in scaled[:2]:
        assert discounted(seg.rewards).std() == pytest.approx(1.0, abs=0.25)
    assert RewardScaler(0.9, stats).scale_of("big") == scales["big"]  # saved with the run: the same afterwards


# ---------------------------------------------------------------------- training on several maps


def test_training_on_two_maps(tmp_path, maps):
    with FakeGame(track="L") as gl, FakeGame(track="R") as gr:
        path = write_ppo(tmp_path, maps={"L": maps("L", gl.port), "R": maps("R", gr.port)}, reward_scaling=True)
        cfg = Phase4Config.from_yaml(path)
        run = tmp_path / "run"
        cfg, state = start_run(cfg, cfg.env_config(), run)
        assert state.map_slots == {"FakeMap": 0, "FakeMapRight": 1}
        plan = make_plan(cfg, run, state, 2)
        assert plan.instances == ("L", "R")

        # every instance sees its own map slot in the critic's inputs
        configs = plan.configs([gl.port, gr.port])
        with SerialCollector(configs, [gl.port, gr.port], state.spec) as collector:
            segments = collector.collect(state.agent.policy_params(), 5, [1, 2], norm=state.agent.policy_norm())
        layout = TMNFEnv(configs[0]).layout
        assert segments[0].obs[0, layout["map"]].tolist()[:2] == [1, 0]
        assert segments[1].obs[0, layout["map"]].tolist()[:2] == [0, 1]

        run_on(run, cfg, state, [gl, gr], plan)  # 2 iterations of 2 x 64 steps
        assert state.train_steps == 256

        # the instances swapped: refused
        swapped = dataclasses.replace(plan, instances=("R", "L"))
        with pytest.raises(MapMismatchError):
            run_on(run, cfg.replace(total_steps=512), state, [gl, gr], swapped)

    assert set(state.reward_stats) == {"FakeMap", "FakeMapRight"}
    rows = read_csv(run / "map_log.csv")
    assert [r["map"] for r in rows[:2]] == ["L", "R"] and len(rows) == 2 * 2
    assert {r["slot"] for r in rows} == {"0", "1"} and all(r["reward_scale"] for r in rows)
    assert all(r["eval_runs"] == "1" for r in rows)
    for label in ("L", "R"):
        policy = load_policy(run / f"best_{label}.npz")
        assert (run / policy.meta["env_config"]).exists() and policy.meta["env_config"] == f"env_{label}.yaml"
    assert EnvConfig.from_yaml(run / "env_R.yaml").map_slot == 1
    _, _, loaded = load_run(run)
    assert loaded.reward_stats == state.reward_stats and loaded.map_slots == state.map_slots


# ---------------------------------------------------------------------- transfer


def test_transfer_between_map_sets(tmp_path, maps):
    with FakeGame(track="L") as gl, FakeGame(track="R") as gr:
        # 1. one map
        cfg1 = Phase4Config.from_yaml(write_ppo(tmp_path, "one.yaml", env=maps("L", gl.port), reward_scaling=True,
                                                total_steps=128))
        cfg1, s1 = start_run(cfg1, cfg1.env_config(), tmp_path / "one")
        run_on(tmp_path / "one", cfg1, s1, [gl])

        # 2. both maps, everything carried over
        two = write_ppo(tmp_path, "two.yaml", maps={"L": maps("L", gl.port), "R": maps("R", gr.port)},
                        reward_scaling=True, init_from=str(tmp_path / "one"), total_steps=128)
        cfg2 = Phase4Config.from_yaml(two)
        cfg2, s2 = start_run(cfg2, cfg2.env_config(), tmp_path / "two")
        assert np.array_equal(s2.agent.policy_params(), s1.agent.policy_params())
        assert torch.equal(s2.agent.norm_mean, s1.agent.norm_mean) and s2.agent.norm_count[0] == 128
        assert s2.map_slots == {"FakeMap": 0, "FakeMapRight": 1}  # the known map keeps its slot
        assert s2.reward_stats == s1.reward_stats  # the new map's scale starts afresh
        assert s2.transferred_from.endswith("state.pt")
        a, b = s1.optimizer.state_dict()["state"], s2.optimizer.state_dict()["state"]
        assert a.keys() == b.keys() and all(torch.equal(a[k]["exp_avg"], b[k]["exp_avg"]) for k in a)
        run_on(tmp_path / "two", cfg2, s2, [gl, gr])
        assert s2.train_steps == 128 and set(s2.reward_stats) == {"FakeMap", "FakeMapRight"}

        # 3. a fresh optimizer and fresh normalization statistics
        cfg3 = Phase4Config.from_yaml(two, reset_optimizer=True, reset_obs_norm=True)
        _, s3 = start_run(cfg3, cfg3.env_config(), tmp_path / "three")
        assert s3.optimizer.state_dict()["state"] == {} and s3.agent.norm_count.sum() == 0
        assert np.array_equal(s3.agent.policy_params(), s1.agent.policy_params())

        # 4. a critic warm-up first, then PPO with the encoders frozen for its first 128 steps (an iteration of
        # 2 instances x 64 steps)
        cfg4 = Phase4Config.from_yaml(two, critic_warmup_steps=128, critic_warmup_ev=None, freeze_encoders_steps=128,
                                      total_steps=512)
        cfg4, s4 = start_run(cfg4, cfg4.env_config(), tmp_path / "four")
        assert s4.phase == "warmup" and s4.ppo_optimizer_state is not None
        actor0 = s4.agent.policy_params()
        encoders = [p.detach().clone() for p in s4.agent.actor.encoder_parameters()]
        trunk = s4.agent.actor.blocks[0].fc1.weight.detach().clone()
        # the warm-up (critic alone), then one PPO iteration with the encoders frozen
        run_on(tmp_path / "four", cfg4.replace(total_steps=256), s4, [gl, gr])
        assert s4.phase == "ppo" and s4.warmup_steps == 128 and s4.ppo_steps == 128 and s4.ppo_optimizer_state is None
        assert all(torch.equal(p, q) for p, q in zip(s4.agent.actor.encoder_parameters(), encoders))
        assert not torch.equal(s4.agent.actor.blocks[0].fc1.weight, trunk)  # the trunk learned
        run_on(tmp_path / "four", cfg4, s4, [gl, gr])  # past freeze_encoders_steps
        assert not all(torch.equal(p, q) for p, q in zip(s4.agent.actor.encoder_parameters(), encoders))
    phases = [r["phase"] for r in read_csv(tmp_path / "four" / "log.csv")]
    assert phases == ["warmup", "ppo", "ppo", "ppo"]
    assert [r["encoders_frozen"] for r in read_csv(tmp_path / "four" / "log.csv")[1:]] == ["1.0", "0.0", "0.0"]
    assert not np.array_equal(actor0, s4.agent.policy_params())

    with pytest.raises(ValueError, match="network"):
        cfg = Phase4Config.from_yaml(two, width=64)
        start_run(cfg, cfg.env_config(), tmp_path / "five")


def test_critic_warmup_on_resume_and_transfer_from_the_command_line(tmp_path, maps, monkeypatch, capsys):
    from tmnf_rl.tools import train_seeded

    with FakeGame() as game, FakeGame(track="R") as other:
        path = write_ppo(tmp_path, env=maps("L", game.port), total_steps=64)
        run = tmp_path / "run"
        assert run_main(train_seeded, monkeypatch, "--config", path, "--run-dir", str(run)) == 0
        actor = load_policy(run / "policy.npz").params
        assert run_main(train_seeded, monkeypatch, "--resume", str(run), "--critic-warmup", "64",
                        "--total-steps", "128") == 0
        capsys.readouterr()
        # the next map, on this run's network
        next_map = write_ppo(tmp_path, "next.yaml", env=maps("R", other.port), total_steps=64)
        assert run_main(train_seeded, monkeypatch, "--config", next_map, "--init-from", str(run), "--run-dir",
                        str(tmp_path / "next")) == 0
        out = capsys.readouterr().out
        assert "transferred from" in out and "FakeMapRight" in out
    _, _, moved = load_run(tmp_path / "next")
    assert moved.map_slots == {"FakeMap": 0, "FakeMapRight": 1} and moved.train_steps == 64
    phases = [r["phase"] for r in read_csv(run / "log.csv")]
    assert phases == ["ppo", "warmup"]
    _, _, state = load_run(run)
    assert state.phase == "ppo" and state.warmup_steps == 64 and state.ppo_optimizer_state is None
    assert np.array_equal(state.agent.policy_params(), actor)  # the actor stayed frozen


# ---------------------------------------------------------------------- per-map settings


def test_start_states_sections_and_zone_penalties(tmp_path, maps):
    with FakeGame() as game:
        cfg = EnvConfig.from_yaml(maps("L", game.port, max_episode_ms=20000))
        env = TMNFEnv(cfg, client=TMIClient(port=game.port, timeout_s=10))
        controller = PursuitController(env.obs_builder)
        obs, _ = env.reset()
        for _ in range(60):
            obs, _, _, _, info = env.step(controller(obs))
        (tmp_path / "state0.bin").write_bytes(env.save_state())
        saved_progress = info["progress_m"]
        env.close()

        cfg = cfg.replace(start_states=(str(tmp_path / "state0.bin"),), start_state_prob=1.0,
                          section_marks_m=(50.0, 150.0, 250.0), center_distance_zones_m=((0.0, 400.0, 0.5),))
        env = TMNFEnv(cfg, client=TMIClient(port=game.port, timeout_s=10))
        _, info = env.reset(seed=1, options={"random_start": True})
        assert info["start_index"] == 0 and info["progress_m"] == pytest.approx(saved_progress, abs=0.5)
        _, info = env.reset(seed=1)  # evaluations: always the race start
        assert info["start_index"] is None and info["progress_m"] < 1

        result = run_episode(env, PursuitController(env.obs_builder))
        assert result.finished and result.start_index is None
        assert len(result.section_times_ms) == 3 and list(result.section_times_ms) == sorted(result.section_times_ms)

        # training rollouts start from the saved state, and those episodes never count as laps
        spec = MLPSpec(env.actor_size, int(env.action_space.n))
        worker = RolloutWorker(env, spec)
        segment = worker.rollout(spec.init_params(np.random.default_rng(0), output_scale=1.0), 120, seed=3)
        assert segment.starts[0] and segment.episodes
        assert all(e.start_index == 0 and e.section_times_ms[0] is None for e in segment.episodes)
        env.close()

    with pytest.raises(ValueError, match="start_state_prob"):
        cfg.replace(start_states=(), start_state_prob=0.5)
    with pytest.raises(ValueError, match="center_distance_zones_m"):
        cfg.replace(center_distance_zones_m=((10.0, 5.0, 1.0),))


def test_zone_penalty_replaces_the_center_distance_penalty(tmp_path, maps):
    def rewards(**fields):
        with FakeGame() as game:
            env = TMNFEnv(EnvConfig.from_yaml(maps("L", game.port, **fields)), client=TMIClient(port=game.port, timeout_s=10))
            env.reset()
            out = []
            for t in range(30):  # straight on, then off to the left: away from the line
                _, r, _, _, info = env.step(env.actions.index(-1.0 if t > 10 else 0.0, "accelerate"))
                out.append((r, info["center_distance_m"], info["progress_m"]))
            env.close()
            return out

    plain = rewards(center_distance_penalty=0.0)
    zoned = rewards(center_distance_penalty=0.0, center_distance_zones_m=[[0, 1000, 0.5]])
    for (r0, d, _), (r1, _, _) in zip(plain, zoned):
        assert r0 - r1 == pytest.approx(0.5 * min(1.0, d / 20.0), abs=1e-6)  # max_center_distance_m 20
    assert max(d for _, d, _ in plain) > 1


def test_check_savestate_tool(maps, monkeypatch, capsys):
    for protocol, slot in ((2, True), (1, False)):
        with FakeGame(protocol=protocol) as game:
            code = run_main(check_savestate, monkeypatch, "--config", maps("L", game.port), "--steps", "60",
                            "--replay", "10")
        out = capsys.readouterr().out
        assert code == 0 and "A (bytes): PASS" in out
        assert ("B (slot): PASS" in out) == slot


def test_build_walls_names_blocks_it_cannot_model():
    from tmnf_rl.env.centerline import Centerline

    blocks = [Block("StadiumCircuitBase", 0, x, 2, 1, 0) for x in range(3)]
    blocks += [Block("StadiumDirtRoad", 0, 3, 1, 1, 0), Block("StadiumDirtRoad", 0, 4, 1, 1, 0)]
    blocks += [Block("StadiumCircuitBorderStraight", 0, x, 2, 0, 0) for x in range(5)]
    line = Centerline.from_trajectory(np.array([[10.0, 17, 48], [150.0, 17, 48]]))
    walls = WallMap.from_blocks(blocks, line)
    assert walls.meta["unmodeled_blocks"] == {"StadiumDirtRoad": 2}
    assert walls.meta["line_points_off_floor"] > 0
