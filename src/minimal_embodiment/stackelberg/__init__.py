"""Residual-Corrected Stackelberg PPO (Track 2A — Paper Sec. 4.1 & Sec. 5.2)."""

from minimal_embodiment.stackelberg.dice import (
    cg_solve_pytree,
    exact_prop2_hvp,
    fisher_mvp,
    loaded_dice_hvp,
    loaded_dice_loss,
    magic_box,
)
from minimal_embodiment.stackelberg.policies import (
    DualCritic,
    GaussianFollowerPolicy,
    GaussianLeaderPolicy,
    LeaderParams,
)
from minimal_embodiment.stackelberg.rollout import (
    RolloutBatch,
    TwoLinkStackelbergConfig,
    collect_two_link_rollouts,
    slice_rollout_batch,
)
from minimal_embodiment.stackelberg.trainer import (
    LeaderGradDiagnostics,
    StackelbergConfig,
    compute_stackelberg_leader_gradient,
    ppo_update_follower,
    retrain_fresh_follower,
    run_stackelberg_codesign,
)

__all__ = [
    "DualCritic",
    "GaussianFollowerPolicy",
    "GaussianLeaderPolicy",
    "LeaderGradDiagnostics",
    "LeaderParams",
    "RolloutBatch",
    "StackelbergConfig",
    "TwoLinkStackelbergConfig",
    "cg_solve_pytree",
    "collect_two_link_rollouts",
    "compute_stackelberg_leader_gradient",
    "exact_prop2_hvp",
    "fisher_mvp",
    "loaded_dice_hvp",
    "loaded_dice_loss",
    "magic_box",
    "ppo_update_follower",
    "retrain_fresh_follower",
    "run_stackelberg_codesign",
    "slice_rollout_batch",
]
