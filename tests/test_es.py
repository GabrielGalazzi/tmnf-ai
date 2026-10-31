"""Phase 1 building blocks without a game: policy, optimizers, config, input export."""

import numpy as np
import pytest

from tmnf_rl.env import N_ACTIONS, action_index
from tmnf_rl.env.actions import ActionSet
from tmnf_rl.es import ESConfig, MLPPolicy, MLPSpec, OpenAIES, SepCMAES, centered_ranks
from tmnf_rl.es.trainer import adapt_sigma, episode_seed, same_actions_fraction
from tmnf_rl.eval import EpisodeResult, tmi_input_script


def test_policy_size_matches_the_plan():
    spec = MLPSpec(obs_size=45)
    assert spec.shapes == [(45, 64), (64, 64), (64, N_ACTIONS)]
    assert spec.n_params == 7689  # plan: about 5k-10k
    params = spec.init_params(np.random.default_rng(0))
    assert params.shape == (spec.n_params,)
    policy = MLPPolicy(spec, params)
    obs = np.random.default_rng(1).uniform(-1, 1, 45)
    assert policy.logits(obs).shape == (N_ACTIONS,)
    assert 0 <= policy(obs) < N_ACTIONS


def test_policy_parameter_layout():
    spec = MLPSpec(obs_size=2, n_actions=2, hidden=(3,), activation="relu")
    params = np.arange(spec.n_params, dtype=float)
    policy = MLPPolicy(spec, params)
    w1, b1 = policy.layers[0]
    assert w1.tolist() == [[0, 1, 2], [3, 4, 5]] and b1.tolist() == [6, 7, 8]
    expected = np.maximum(np.array([1.0, -1.0]) @ w1 + b1, 0) @ policy.layers[1][0] + policy.layers[1][1]
    assert np.allclose(policy.logits([1.0, -1.0]), expected)
    with pytest.raises(ValueError):
        MLPPolicy(spec, params[:-1])


def test_policy_save_load_round_trip(tmp_path):
    spec = MLPSpec(obs_size=10, hidden=(8, 8))
    policy = MLPPolicy(spec, spec.init_params(np.random.default_rng(0)), {"generation": 3, "actions": [1, 2]})
    policy.save(tmp_path / "p.npz")
    loaded = MLPPolicy.load(tmp_path / "p.npz")
    assert loaded.spec == spec
    assert np.array_equal(loaded.params, policy.params)
    assert loaded.meta == {"generation": 3, "actions": [1, 2]}


def test_centered_ranks_average_ties():
    assert centered_ranks([3, 1, 2]).tolist() == [0.5, -0.5, 0.0]
    assert centered_ranks([1, 1, 2, 0]).tolist() == [0.0, 0.0, 0.5, -0.5]
    assert centered_ranks([5, 5, 5]).tolist() == [0.0, 0.0, 0.0]


def test_openai_es_samples_mirrored_pairs():
    es = OpenAIES(np.zeros(5), population=6, sigma=0.1, learning_rate=0.01, seed=0)
    x = es.ask()
    assert x.shape == (6, 5)
    assert np.allclose(x[:3], -x[3:])
    with pytest.raises(ValueError):
        OpenAIES(np.zeros(5), population=5, sigma=0.1, learning_rate=0.01)


def test_openai_es_ignores_ties():
    es = OpenAIES(np.ones(5), population=8, sigma=0.1, learning_rate=0.01, seed=0)
    es.ask()
    stats = es.tell(np.zeros(8))  # every candidate stalled the same way
    assert stats["grad_norm"] == 0.0
    assert np.allclose(es.center, 1.0)


def test_openai_es_climbs_a_quadratic():
    es = OpenAIES(np.ones(20), population=20, sigma=0.05, learning_rate=0.05, seed=0)
    for _ in range(300):
        x = es.ask()
        es.tell(-np.sum(x**2, axis=1))
    assert np.sum(es.center**2) < 0.05  # from 20


def test_sep_cmaes_solves_an_ellipsoid():
    n = 10
    scales = 10 ** (2 * np.arange(n) / (n - 1))  # condition number 100
    cma = SepCMAES(np.ones(n), population=12, sigma=0.5, seed=0)
    for _ in range(400):
        x = cma.ask()
        cma.tell(-np.sum(scales * x**2, axis=1))
    assert np.sum(scales * cma.center**2) < 1e-8


@pytest.mark.parametrize("cls, kwargs", [(OpenAIES, {"learning_rate": 0.01}), (SepCMAES, {})])
def test_optimizers_are_reproducible(cls, kwargs):
    runs = []
    for _ in range(2):
        opt = cls(np.zeros(6), population=8, sigma=0.1, seed=42, **kwargs)
        x = opt.ask()
        opt.tell(-np.sum(x**2, axis=1))
        runs.append((x, opt.center.copy()))
    assert np.array_equal(runs[0][0], runs[1][0]) and np.array_equal(runs[0][1], runs[1][1])


def test_es_config_from_yaml(tmp_path):
    path = tmp_path / "es.yaml"
    path.write_text("env: configs/toy90.yaml\nhidden: [32, 32]\nports: [8478, 8479]\nenv_overrides:\n")
    cfg = ESConfig.from_yaml(path, population=10)
    assert cfg.hidden == (32, 32) and cfg.ports == (8478, 8479) and cfg.population == 10
    assert cfg.env_overrides == {}
    path.write_text("env: x.yaml\npopulaton: 10\n")
    with pytest.raises(ValueError, match="populaton"):
        ESConfig.from_yaml(path)
    with pytest.raises(ValueError, match="even"):
        ESConfig(env="x.yaml", population=11)
    assert ESConfig(env="x.yaml", algorithm="sep_cmaes", population=11).population == 11


def test_mutation_boost():
    cfg = ESConfig(env="x.yaml", sigma=0.02, sigma_max=0.1, stall_fraction=0.5, sigma_growth=2.0)
    sigma, history = cfg.sigma, []
    for same in (0.9, 0.5, 0.75, 1.0, 0.25, 0.1, 0.1, 0.1):
        sigma = adapt_sigma(cfg, sigma, same)
        history.append(sigma)
    assert history == pytest.approx([0.04, 0.08, 0.1, 0.1, 0.05, 0.025, 0.02, 0.02])
    with pytest.raises(ValueError, match="sigma_max"):
        ESConfig(env="x.yaml", sigma=0.02, sigma_max=0.01)
    with pytest.raises(ValueError, match="sigma_growth"):
        ESConfig(env="x.yaml", sigma_max=0.1, sigma_growth=1.0)


def test_same_actions_fraction():
    def result(*actions):
        return EpisodeResult(0.0, len(actions), False, None, 0.0, "no_progress", actions)

    assert same_actions_fraction([result(1, 2), result(1, 2), result(1, 3), result(4)]) == 0.5
    assert same_actions_fraction([result(1), result(2)]) == 0.5
    assert same_actions_fraction([result(1)] * 3) == 1.0


def test_episode_seeds_change_every_generation():
    cfg = ESConfig(env="x.yaml", seed=0)
    seeds = [episode_seed(cfg, g) for g in range(50)]
    assert len(set(seeds)) == 50
    assert seeds == [episode_seed(cfg, g) for g in range(50)]  # a function of (seed, generation): resumable
    assert episode_seed(cfg.replace(seed=1), 0) != seeds[0]


def test_tmi_input_script():
    up, left_up, coast, brake = (action_index("straight", "accelerate"), action_index("left", "accelerate"),
                                 action_index("straight", "coast"), action_index("straight", "brake"))
    script = tmi_input_script([up, left_up, left_up, coast, brake], step_ms=50)
    assert script.splitlines() == [
        "0.00-0.15 press up",
        "0.05-0.15 press left",
        "0.20-0.25 press down",
    ]
    assert tmi_input_script([up], step_ms=50, offset_ms=-10) == "0.00-0.04 press up\n"
    # first_steer_noise: the first step steers through the analog input, the second sets it back
    assert tmi_input_script([left_up, left_up, up], step_ms=50, first_steer_offset=3).splitlines() == [
        "0.00-0.15 press up",
        "0.00 steer -65533",
        "0.05-0.10 press left",
        "0.05 steer 0",
    ]


def test_tmi_input_script_with_analog_steering():
    actions = ActionSet.analog_steps(0.1)
    seq = [actions.index(s, t) for s, t in
           [(0.0, "accelerate"), (-0.3, "accelerate"), (-0.3, "accelerate"), (1.0, "coast"), (0.0, "brake")]]
    assert tmi_input_script(seq, step_ms=50, action_set=actions).splitlines() == [
        "0.00-0.15 press up",
        "0.05 steer -19661",
        "0.15 steer 65536",
        "0.20-0.25 press down",
        "0.20 steer 0",
    ]
    noisy = tmi_input_script(seq, step_ms=50, action_set=actions, first_steer_offset=-4)
    assert noisy.splitlines()[1:3] == ["0.00 steer -4", "0.05 steer -19661"]
