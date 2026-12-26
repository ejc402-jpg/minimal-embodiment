"""Track 2A Pilot Runner: Residual-Corrected Stackelberg PPO on two_link.

Compares vanilla Stackelberg PPO (unsplit N), single-split GHE (rho=0, rho=1, rho_mid),
2-fold cross-fitted GHE (ghe_cf), and out-of-fold empirical rho_hat (ghe_emp) under
strict total trajectory budget parity N = m + n, followed by fresh-controller PPO
retraining on each method's discovered final morphology phi*.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from minimal_embodiment.envs.morphology import (
    DEFAULT_TWO_LINK_BOUNDS,
    build_two_link_base,
)
from minimal_embodiment.stackelberg import (
    StackelbergConfig,
    TwoLinkStackelbergConfig,
    retrain_fresh_follower,
    run_stackelberg_codesign,
)
from minimal_embodiment.stackelberg.trainer import LeaderMethod

ALL_METHODS: tuple[LeaderMethod, ...] = (
    "stackelberg_ppo",
    "ghe_rho0",
    "ghe_rho1",
    "ghe_mid",
    "ghe_cf",
    "ghe_emp",
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_comparison(
    histories: dict[str, list[dict[str, float]]],
    retrain_curves: dict[str, list[dict[str, float]]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0), dpi=150)

    # Panel 1: Leader return during co-design
    ax = axes[0, 0]
    for m, rows in histories.items():
        ax.plot([r["step"] for r in rows], [r["leader_return"] for r in rows], marker="o", markersize=3, label=m)
    ax.set_title("Co-Design Leader Return J_L (Matched Budget N)")
    ax.set_xlabel("Outer Step")
    ax.set_ylabel("Mean Discounted Leader Return")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Fresh-controller PPO retraining curves on discovered phi*
    ax = axes[0, 1]
    for m, rows in retrain_curves.items():
        ax.plot([r["retrain_step"] for r in rows], [r["leader_return"] for r in rows], marker="o", markersize=3, label=m)
    ax.set_title("Fresh-Controller PPO Retraining on Final phi*")
    ax.set_xlabel("Retraining PPO Iteration")
    ax.set_ylabel("Leader Return (Fresh Policy)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Stage 4 relative residual ||r|| / ||b_hat||
    ax = axes[1, 0]
    for m, rows in histories.items():
        ax.plot([r["step"] for r in rows], [r["rel_residual"] for r in rows], marker="o", markersize=3, label=m)
    ax.set_yscale("log")
    ax.set_title("Stage 4 Diagnostic: Relative Residual ||r|| / ||b_hat||")
    ax.set_xlabel("Outer Step")
    ax.set_ylabel("||b_hat - A_hat u|| / ||b_hat||")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 4: Adaptation / Direct and Correction / Adaptation ratios
    ax = axes[1, 1]
    for m, rows in histories.items():
        ax.plot([r["step"] for r in rows], [r["adapt_to_direct_ratio"] for r in rows], marker="o", markersize=3, label=f"{m} (||Bu||/||a||)")
    ax.set_yscale("log")
    ax.set_title("Stage 4 Diagnostic: ||B_hat u|| / ||a_hat||")
    ax.set_xlabel("Outer Step")
    ax.set_ylabel("Adaptation-to-Direct Ratio")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    fig.suptitle("Track 2A Pilot — Residual-Corrected Stackelberg PPO on two_link", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 2A Stackelberg PPO pilot on two_link.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(ALL_METHODS),
        default=list(ALL_METHODS),
    )
    parser.add_argument("--outer-steps", type=int, default=10)
    parser.add_argument("--follower-ppo-iters", type=int, default=3)
    parser.add_argument("--leader-batch-size", type=int, default=64)
    parser.add_argument("--follower-batch-size", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--lambda-h", type=float, default=1.0)
    parser.add_argument("--damping-delta", type=float, default=1.0)
    parser.add_argument(
        "--scale-fisher-by-return",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scale pilot Fisher as s * F_tilde + delta * I using pilot return magnitude s = max(mean(|R_F|), 1).",
    )
    parser.add_argument("--guardrail-ratio", type=float, default=2.5)
    parser.add_argument("--retrain-iters", type=int, default=10)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _, base_mjx, ids = build_two_link_base()
    bounds = DEFAULT_TWO_LINK_BOUNDS
    env_cfg = TwoLinkStackelbergConfig(horizon=args.horizon, gamma=args.gamma)
    cfg = StackelbergConfig(
        outer_steps=args.outer_steps,
        follower_ppo_iters=args.follower_ppo_iters,
        follower_batch_size=args.follower_batch_size,
        leader_batch_size=args.leader_batch_size,
        damping_delta=args.damping_delta,
        scale_fisher_by_return=args.scale_fisher_by_return,
        guardrail_ratio=args.guardrail_ratio,
        lambda_h=args.lambda_h,
        retrain_iters=args.retrain_iters,
    )

    print(
        f"=== Track 2A Pilot on two_link (N={cfg.leader_batch_size}, outer={cfg.outer_steps}, "
        f"gamma={env_cfg.gamma}, lambda_h={cfg.lambda_h}, delta={cfg.damping_delta}, "
        f"scale_fisher={cfg.scale_fisher_by_return}, guard={cfg.guardrail_ratio}, seeds={args.seeds}) ==="
    )

    all_seed_rows: list[dict[str, Any]] = []
    last_histories: dict[str, list[dict[str, float]]] = {}
    last_retrains: dict[str, list[dict[str, float]]] = {}

    for method in args.methods:
        method_rows: list[dict[str, Any]] = []
        for seed in args.seeds:
            leader_params, final_phi, hist = run_stackelberg_codesign(
                method=method,
                base_mjx_model=base_mjx,
                ids=ids,
                bounds=bounds,
                env_cfg=env_cfg,
                cfg=cfg,
                seed=seed,
            )
            retrain = retrain_fresh_follower(
                fixed_z=leader_params.mean,
                base_mjx_model=base_mjx,
                ids=ids,
                bounds=bounds,
                env_cfg=env_cfg,
                cfg=cfg,
                seed=seed + 1000,
            )
            last_histories[method] = hist
            last_retrains[method] = retrain

            _write_csv(args.output_dir / f"stackelberg_two_link_{method}_seed{seed}.csv", hist)
            _write_csv(args.output_dir / f"stackelberg_two_link_{method}_retrain_seed{seed}.csv", retrain)

            row = {
                "method": method,
                "seed": seed,
                "final_leader_return": hist[-1]["leader_return"],
                "final_follower_return": hist[-1]["follower_return"],
                "retrain_final_leader": retrain[-1]["leader_return"],
                "retrain_final_follower": retrain[-1]["follower_return"],
                "final_mass": hist[-1]["mass"],
                "mean_rel_res": float(np.mean([r["rel_residual"] for r in hist])),
                "guard_rate": float(np.mean([r["guardrail_triggered"] for r in hist])),
                "mean_adapt_direct": float(np.mean([r["adapt_to_direct_ratio"] for r in hist])),
                "mean_corr_adapt": float(np.mean([r["corr_to_adapt_ratio"] for r in hist])),
                "mean_rho_eff": float(np.mean([r["rho_eff"] for r in hist])),
                "l1": final_phi[0],
                "l2": final_phi[1],
                "r1": final_phi[2],
                "r2": final_phi[3],
            }
            method_rows.append(row)
            all_seed_rows.append(row)

        def _mean(key: str, rows: list[dict[str, Any]] = method_rows) -> float:
            return float(np.mean([r[key] for r in rows]))

        def _std(key: str, rows: list[dict[str, Any]] = method_rows) -> float:
            return float(np.std([r[key] for r in rows]))

        print(
            f"  {method:<16} | J_L={_mean('final_leader_return'):7.3f}±{_std('final_leader_return'):4.2f} "
            f"retrain_J_L={_mean('retrain_final_leader'):7.3f}±{_std('retrain_final_leader'):4.2f} "
            f"mass={_mean('final_mass'):.2f} | ||r||/||b||={_mean('mean_rel_res'):.2f} "
            f"guard={_mean('guard_rate'):.0%} ||Bu||/||a||={_mean('mean_adapt_direct'):.2f} "
            f"||rhoBw||/||Bu||={_mean('mean_corr_adapt'):.2f} rho={_mean('mean_rho_eff'):.2f}"
        )

    tag = f"N{cfg.leader_batch_size}_lh{cfg.lambda_h}_d{cfg.damping_delta}"
    _write_csv(args.output_dir / f"stackelberg_two_link_summary_{tag}.csv", all_seed_rows)
    plot_path = args.output_dir / f"stackelberg_two_link_comparison_{tag}.png"
    _plot_comparison(last_histories, last_retrains, plot_path)
    print(f"\nSaved Track 2A comparison figure -> {plot_path}")


if __name__ == "__main__":
    main()
