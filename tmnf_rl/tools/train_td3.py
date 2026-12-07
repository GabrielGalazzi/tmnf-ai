"""TD3: twin delayed deep deterministic policy gradient on PPO's environment, observation and networks.

    python -m tmnf_rl.tools.train_td3 --config configs/td3_a01_fresh_speedslide.yaml
    python -m tmnf_rl.tools.train_td3 --config configs/td3_a01_fresh_speedslide.yaml --run-dir runs/a01_fresh/td3
    python -m tmnf_rl.tools.train_td3 --resume runs/a01_fresh/td3 --total-steps 20000000

The actor outputs steering and throttle in [-1, 1], mapped onto the env's
discrete actions (the nearest steering level; accelerate, coast or brake by
thirds of the throttle range), so the env and the observation are PPO's.
The instances play the actor with Gaussian exploration noise (random
actions for the first learning_starts steps) while the learner trains from
the replay buffer, at updates_per_step updates per training step (see
tmnf_rl/asyncrl/td3.py). The policy files play in evaluate and
compare_policies like any other; compare_runs and plot_group read the run.
The replay buffer is saved to replay.npz when the run stops (also on Ctrl+C)
and loaded by --resume.
"""

from tmnf_rl.asyncrl.cli import main as _main


def main() -> None:
    _main("td3", __doc__)


if __name__ == "__main__":
    main()
