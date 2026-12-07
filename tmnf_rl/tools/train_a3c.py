"""A3C: asynchronous advantage actor-critic on PPO's environment, observation and networks.

    python -m tmnf_rl.tools.train_a3c --config configs/a3c_a01_fresh_speedslide.yaml
    python -m tmnf_rl.tools.train_a3c --config configs/a3c_a01_fresh_speedslide.yaml --run-dir runs/a01_fresh/a3c
    python -m tmnf_rl.tools.train_a3c --resume runs/a01_fresh/a3c --total-steps 20000000

Every game instance plays the stochastic policy for n_steps steps and sends
the segment; the learner makes one gradient step on it as soon as it
arrives, and that instance plays the new weights next. No instance waits for
another (see tmnf_rl/asyncrl/a3c.py). The networks, the observation
normalization, reward scaling and init_steer_beta are PPO's, and so are the
files: evaluate, compare_policies, compare_runs and plot_group read the run
like a PPO run. The state is saved with every iteration (iteration_steps
training steps), so a run stopped by Ctrl+C continues with --resume; the
episodes in progress start over. With several instances a run is not
reproducible (segments arrive in the games' order).
"""

from tmnf_rl.asyncrl.cli import main as _main


def main() -> None:
    _main("a3c", __doc__)


if __name__ == "__main__":
    main()
