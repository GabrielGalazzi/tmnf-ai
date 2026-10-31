"""Phase 2: PPO on the same observations, actions and network as Phase 1; Phase 4: PPO seeded by ES (distillation).

Only the torch-free parts are imported here: the rollout workers import this
package, and loading torch in every worker process would cost seconds and
hundreds of MB each. The learners live in tmnf_rl.ppo.agent,
tmnf_rl.ppo.trainer and tmnf_rl.ppo.seeded (torch).
"""

from .collector import Collector, ParallelCollector, RolloutWorker, Segment, SerialCollector, make_collector
from .config import Phase4Config, PPOConfig
from .seed import Seed, SeedMismatchError, load_seed

__all__ = [
    "Collector",
    "PPOConfig",
    "ParallelCollector",
    "Phase4Config",
    "RolloutWorker",
    "Seed",
    "SeedMismatchError",
    "Segment",
    "SerialCollector",
    "load_seed",
    "make_collector",
]
