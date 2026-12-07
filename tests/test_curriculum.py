"""The three-map curriculum (train_control.md): Level 3 -> TAS Training - SpeedSlide -> A01, one network."""

import json
from pathlib import Path

import numpy as np
import pytest

from tmnf_rl.env.compat import observation_differences
from tmnf_rl.env.config import EnvConfig
from tmnf_rl.env.schema import schema_for
from tmnf_rl.env.walls import WallMap
from tmnf_rl.ppo.config import Phase4Config

ROOT = Path(__file__).resolve().parents[1]
MAPS = {  # env config: (center line, map uid)
    "configs/level3.yaml": ("maps/Level3.npy", "bhsf57IDnCYuydt8QxFfPAMzXGj"),
    "configs/speedslide.yaml": ("maps/SpeedSlide.npy", "oDzBJpqT6CJlfPgsT0JhpmYmQ8d"),
    "configs/a01_road.yaml": ("maps/A01-Race-ground.npy", "BeySZdnfuSh4nHY5xztiXLmlrXe"),
}
RUNS = [  # training config, its env config, the run it starts from
    ("configs/ppo_curriculum_level3.yaml", "configs/level3.yaml", None),
    ("configs/ppo_curriculum_speedslide.yaml", "configs/speedslide.yaml", "runs/curriculum/1_level3"),
    ("configs/ppo_curriculum_a01.yaml", "configs/a01_road.yaml", "runs/curriculum/2_speedslide"),
    ("configs/ppo_curriculum_a01_slide.yaml", "configs/a01_road.yaml", "runs/curriculum/2_speedslide"),
    ("configs/ppo_curriculum_a01_walls.yaml", "configs/a01_road.yaml", "runs/curriculum/2_speedslide"),
    ("configs/ppo_curriculum_a01_wall_end.yaml", "configs/a01_road.yaml", "runs/curriculum/2_speedslide"),
]


@pytest.fixture(autouse=True)
def repo_root(monkeypatch):
    monkeypatch.chdir(ROOT)  # the configs' paths are relative to the repo root


def test_the_three_maps_build_the_same_inputs():
    configs = {path: EnvConfig.from_yaml(path) for path in MAPS}
    schemas = {path: schema_for(cfg).as_list() for path, cfg in configs.items()}
    first = next(iter(configs))
    for path, cfg in configs.items():
        assert schemas[path] == schemas[first], path
        # Only the map files differ; max_center_distance_m, ray_max_m, the steering levels, ... match.
        assert [d.split(":")[0] for d in observation_differences(configs[first], cfg)] in (
            [], ["centerline", "walls"]), path


def test_the_map_files_belong_to_their_maps():
    for path, (line, uid) in MAPS.items():
        cfg = EnvConfig.from_yaml(path)
        assert cfg.centerline == line
        assert json.loads(Path(line).with_suffix(".json").read_text())["map_uid"] == uid
        assert WallMap.load(cfg.walls).meta["map_uid"] == uid


def test_the_rewards_per_map():
    level3, speedslide, a01 = (EnvConfig.from_yaml(path) for path in MAPS)
    assert level3.drift_reward_per_s > 0 and level3.drift_min_speed_kmh == 100.0 and not level3.slide_zones_m
    assert speedslide.slide_zones_m and not speedslide.drift_reward_per_s
    assert a01.slide_zones_xz and not a01.drift_reward_per_s and a01.fall_drop_m is None
    assert level3.fall_drop_m and level3.fall_penalty > 0 and speedslide.fall_drop_m and speedslide.fall_penalty > 0
    # loaded by command on a fresh instance (the env then wakes the window); A01 is a campaign map, put on by hand
    assert level3.map and speedslide.map and a01.map is None


def test_each_training_config_starts_from_the_previous_map():
    network = ("network", "width", "blocks", "expansion", "road_channels", "obs_norm", "obs_norm_clip",
               "obs_norm_share_road")
    configs = [Phase4Config.from_yaml(path) for path, _, _ in RUNS]
    for cfg, (path, env, source) in zip(configs, RUNS):
        assert (cfg.env or next(iter(cfg.maps.values()))) == env, path  # the run's (primary) map
        assert cfg.init_from == source and cfg.group == "curriculum", path
        assert [getattr(cfg, k) for k in network] == [getattr(configs[0], k) for k in network], path
        assert cfg.reward_scaling and cfg.seed_checkpoint is None
    assert all(cfg.critic_warmup_steps > 0 for cfg in configs[1:])


def test_the_a01_run_keeps_the_earlier_maps():
    from tmnf_rl.ppo.maps import allocate

    cfg = Phase4Config.from_yaml("configs/ppo_curriculum_a01.yaml")
    assert list(cfg.maps.values()) == list(MAPS)[::-1]  # A01 first: it gets the first ports
    assert allocate(list(cfg.maps), cfg.map_weights, 8) == ["a01"] * 6 + ["speedslide", "level3"]


def test_the_a01_only_run_pays_more_for_sliding():
    cfg = Phase4Config.from_yaml("configs/ppo_curriculum_a01_slide.yaml")
    base, env = EnvConfig.from_yaml("configs/a01_road.yaml"), cfg.env_config()
    assert not cfg.maps and env.slide_reward_per_kmh == 5 * base.slide_reward_per_kmh and env.strict_map
    # the finish pays for the final jump's time in the air instead of a landing at the line
    assert base.landing_bonus and not env.landing_bonus and env.finish_air_bonus_per_s > 0
    assert env.final_jump_from_m == base.final_jump_from_m
    assert observation_differences(base, env) == []  # same inputs as map 2's network


def test_the_a01_walls_run_adds_a_wall_penalty_on_the_descent():
    slide = Phase4Config.from_yaml("configs/ppo_curriculum_a01_slide.yaml").env_config()
    cfg = Phase4Config.from_yaml("configs/ppo_curriculum_a01_walls.yaml")
    env = cfg.env_config()
    assert not slide.wall_contact_penalty and env.wall_contact_penalty > 0 and env.strict_map
    assert env.wall_contact_zones_m == ((405, 605),)  # the descent, marked by the user at 406-604 m
    assert env.replace(wall_contact_penalty=0.0, wall_contact_zones_m=()) == slide  # every other setting kept
    # the zone is the descent: the line drops from ~83 m to 24 m high in it
    line = np.load(env.centerline)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    lo, hi = np.searchsorted(s, env.wall_contact_zones_m[0])
    assert line[lo, 1] - line[hi, 1] > 50


def test_the_a01_wall_end_run_ends_episodes_at_the_wall():
    walls = Phase4Config.from_yaml("configs/ppo_curriculum_a01_walls.yaml").env_config()
    env = Phase4Config.from_yaml("configs/ppo_curriculum_a01_wall_end.yaml").env_config()
    assert env.wall_contact_ends and env.wall_contact_refund_penalties and env.wall_contact_penalty == 5.0
    assert env.replace(wall_contact_ends=False, wall_contact_refund_penalties=False) == walls  # nothing else changed
    assert observation_differences(walls, env) == []


def test_the_fresh_a01_run_pays_four_times_more_for_sliding():
    wall_end = Phase4Config.from_yaml("configs/ppo_curriculum_a01_wall_end.yaml")
    cfg = Phase4Config.from_yaml("configs/ppo_a01_fresh_slide.yaml")
    old, env = wall_end.env_config(), cfg.env_config()
    assert env.slide_reward_per_kmh == 4 * old.slide_reward_per_kmh
    assert env.replace(slide_reward_per_kmh=old.slide_reward_per_kmh) == old  # every other reward kept
    # a fresh network on A01 alone: no transfer, no warm-up, the curriculum's network otherwise
    assert not cfg.maps and cfg.init_from is None and cfg.critic_warmup_steps == 0
    assert cfg.replace(env_overrides=wall_end.env_overrides, group=wall_end.group, init_from=wall_end.init_from,
                       critic_warmup_steps=wall_end.critic_warmup_steps, critic_warmup_lr=wall_end.critic_warmup_lr,
                       critic_warmup_ev=wall_end.critic_warmup_ev) == wall_end  # (the warm-up's settings are unused)


def test_a01_slide_zones_are_the_drawn_areas():
    from tmnf_rl.env.geometry import in_polygon

    a01 = EnvConfig.from_yaml("configs/a01_road.yaml")
    assert len(a01.slide_zones_xz) == 2 and not a01.slide_zones_m
    line = np.load(a01.centerline)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    for polygon, (lo, hi) in zip(a01.slide_zones_xz, [(717, 982), (1107, 1492)]):
        inside = np.array([in_polygon(p, np.array(polygon, float)) for p in line[:, [0, 2]]])
        assert s[inside].min() == pytest.approx(lo, abs=2) and s[inside].max() == pytest.approx(hi, abs=2)
        assert inside[(s > lo + 2) & (s < hi - 2)].all()  # one stretch of the line per zone


def test_the_fresh_a01_speedslide_run():
    fresh = Phase4Config.from_yaml("configs/ppo_a01_fresh_slide.yaml")
    cfg = Phase4Config.from_yaml("configs/ppo_a01_fresh_speedslide.yaml")
    old, env = fresh.env_config(), cfg.env_config()
    assert env.speedslide_reward_per_m == 0.4 and env.speedslide_min_kmh == 400 and env.speedslide_tolerance == 1.0
    assert env.slide_reward_per_kmh == 0.0 and env.slide_zones_xz == old.slide_zones_xz
    same = dict(speedslide_reward_per_m=0.0, slide_reward_per_kmh=old.slide_reward_per_kmh)
    assert env.replace(**same) == old  # every other reward kept
    assert observation_differences(old, env) == []
    assert cfg.init_steer_beta == 0.5 and fresh.init_steer_beta is None  # U-shaped starting steering
    # the same fresh network and PPO settings otherwise
    assert cfg.replace(env_overrides=fresh.env_overrides, init_steer_beta=None) == fresh
