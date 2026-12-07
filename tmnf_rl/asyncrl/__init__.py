"""Asynchronous actor-learner training: A3C and TD3, on PPO's environment, observations and networks.

The game instances play on their own (one worker process each) while one
learner trains on what they send: A3C makes a gradient step per segment as
it arrives (tmnf_rl.asyncrl.a3c), TD3 fills a replay buffer and trains from
it in parallel with the playing (tmnf_rl.asyncrl.td3). The shared loop is
tmnf_rl.asyncrl.loop; the tools are tmnf_rl.tools.train_a3c and train_td3.

Only the torch-free parts are imported here (the configs, the collectors,
the shared weights, the replay buffer): the worker processes import this
package.
"""

from .collector import AsyncCollector, ContinuousRolloutWorker, InlineCollector, make_async_collector
from .config import A3CConfig, AsyncConfig, TD3Config
from .replay import ReplayBuffer
from .shared import SharedWeights

__all__ = [
    "A3CConfig",
    "AsyncCollector",
    "AsyncConfig",
    "ContinuousRolloutWorker",
    "InlineCollector",
    "ReplayBuffer",
    "SharedWeights",
    "TD3Config",
    "make_async_collector",
]
