"""Part 5: Cost-based decision threshold optimization on OOF predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import METRICS_DIR, MODELS_DIR, PROJECT_ROOT, RAW_FEATURES, TARGET_COL, TEST_DATA_PATH
from src.data import normalize_columns

DEFAULT_COST_FN = 10.0  # Approving a borrower who defaults (false negative)
DEFAULT_COST_FP = 1.0   # Rejecting a good borrower (false positive)
THRESHOLD_CONFIG_PATH = METRICS_DIR / "threshold_config.json"
OOF_PREDICTIONS_PATH = METRICS_DIR / "lgbm_oof_predictions.csv"


def _portable_path(path: Path) -> str:
    """Path relative to the project, so the committed config holds no machine-specific folders."""
    resolved = Path(path).resolve()
    return resolved.relative_to(PROJECT_ROOT).as_posix() if resolved.is_relative_to(PROJECT_ROOT) else resolved.name


def evaluate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_fn: float = DEFAULT_COST_FN,
    cost_fp: float = DEFAULT_COST_FP,
) -> dict[str, Any]:
    """Evaluate a decision cutoff where y_prob >= threshold -> REJECT (1)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tp = int(np.sum((y_true_arr == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true_arr == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred == 0)))

    n_total = len(y_true_arr)
    n_approved = tn + fn
    total_cost = float(fn * cost_fn + fp * cost_fp)
    avg_cost = total_cost / n_total if n_total > 0 else 0.0
    approval_rate = n_approved / n_total if n_total > 0 else 0.0
    default_rate_approved = fn / n_approved if n_approved > 0 else 0.0

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "total_cost": total_cost,
        "avg_cost_per_applicant": avg_cost,
        "approval_rate": approval_rate,
        "default_rate_among_approved": default_rate_approved,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = DEFAULT_COST_FN,
    cost_fp: float = DEFAULT_COST_FP,
    grid: np.ndarray | None = None,
) -> tuple[float, pd.DataFrame]:
    """Sweep candidate thresholds and return the cutoff with the lowest total cost."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    thresholds = grid if grid is not None else np.linspace(0.01, 0.99, 981)

    rows: list[dict[str, float]] = []
    for thr in thresholds:
        metrics = evaluate_threshold(y_true_arr, y_prob_arr, float(thr), cost_fn=cost_fn, cost_fp=cost_fp)
        rows.append(
            {
                "threshold": metrics["threshold"],
                "total_cost": metrics["total_cost"],
                "avg_cost_per_applicant": metrics["avg_cost_per_applicant"],
                "approval_rate": metrics["approval_rate"],
                "default_rate_among_approved": metrics["default_rate_among_approved"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            }
        )

    sweep_df = pd.DataFrame(rows)
    best_idx = int(sweep_df["total_cost"].idxmin())
    best_threshold = float(sweep_df.loc[best_idx, "threshold"])
    return best_threshold, sweep_df


def _plot_cost_curve(
    sweep_df: pd.DataFrame,
    optimal_threshold: float,
    cost_fn: float,
    cost_fp: float,
    out_path: Path,
) -> None:
    sns.set_theme(style="whitegrid")
    fig, (ax_cost, ax_rate) = plt.subplots(1, 2, figsize=(13, 5.0))

    # Panel 1: Average cost per applicant vs threshold
    ax_cost.plot(
        sweep_df["threshold"],
        sweep_df["avg_cost_per_applicant"],
        color="#2a6f97",
        lw=2.2,
        label="Expected cost / applicant",
    )
    opt_row = sweep_df.loc[(sweep_df["threshold"] - optimal_threshold).abs().idxmin()]
    naive_row = sweep_df.loc[(sweep_df["threshold"] - 0.50).abs().idxmin()]

    ax_cost.axvline(
        optimal_threshold,
        color="#d1495b",
        ls="--",
        lw=1.8,
        label=f"Optimal ({optimal_threshold:.3f}, cost={opt_row['avg_cost_per_applicant']:.3f})",
    )
    ax_cost.scatter([optimal_threshold], [opt_row["avg_cost_per_applicant"]], color="#d1495b", zorder=5, s=55)
    ax_cost.axvline(
        0.50,
        color="#6c757d",
        ls=":",
        lw=1.6,
        label=f"Naive 0.50 (cost={naive_row['avg_cost_per_applicant']:.3f})",
    )
    ax_cost.scatter([0.50], [naive_row["avg_cost_per_applicant"]], color="#6c757d", zorder=5, s=45)

    ax_cost.set_title(f"Expected Cost vs Threshold (FN={cost_fn:g}, FP={cost_fp:g})")
    ax_cost.set_xlabel("Default Probability Threshold (Reject >= threshold)")
    ax_cost.set_ylabel("Average Cost per Applicant")
    ax_cost.set_xlim(0, 1)
    ax_cost.legend(loc="lower right", fontsize=9)
    sns.despine(ax=ax_cost)

    # Panel 2: Approval rate & approved-pool default rate
    ax_rate.plot(
        sweep_df["threshold"],
        sweep_df["approval_rate"] * 100.0,
        color="#2a6f97",
        lw=2.2,
        label="Approval rate (%)",
    )
    ax_rate.set_xlabel("Default Probability Threshold")
    ax_rate.set_ylabel("Approval Rate (%)", color="#2a6f97")
    ax_rate.tick_params(axis="y", labelcolor="#2a6f97")
    ax_rate.set_xlim(0, 1)
    ax_rate.set_ylim(0, 102)

    ax_def = ax_rate.twinx()
    ax_def.plot(
        sweep_df["threshold"],
        sweep_df["default_rate_among_approved"] * 100.0,
        color="#d1495b",
        lw=2.0,
        ls="--",
        label="Default rate among approved (%)",
    )
    ax_def.set_ylabel("Default Rate Among Approved (%)", color="#d1495b")
    ax_def.tick_params(axis="y", labelcolor="#d1495b")
    ax_def.axvline(optimal_threshold, color="#d1495b", ls=":", lw=1.4, alpha=0.8)

    lines_1, labels_1 = ax_rate.get_legend_handles_labels()
    lines_2, labels_2 = ax_def.get_legend_handles_labels()
    ax_rate.legend(lines_1 + lines_2, labels_1 + labels_2, loc="center right", fontsize=9)
    ax_rate.set_title("Approval Rate vs Approved-Pool Default Rate")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_threshold_optimization(
    cost_fn: float = DEFAULT_COST_FN,
    cost_fp: float = DEFAULT_COST_FP,
    oof_path: Path = OOF_PREDICTIONS_PATH,
    model_path: Path = MODELS_DIR / "lgbm_pipeline.joblib",
    test_path: Path = TEST_DATA_PATH,
    output_path: Path = THRESHOLD_CONFIG_PATH,
) -> dict[str, Any]:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    oof_df = pd.read_csv(oof_path)
    y_oof = oof_df["y_true"].to_numpy(dtype=int)
    prob_oof = oof_df["y_prob_lgbm_tuned"].to_numpy(dtype=float)

    optimal_threshold, sweep_df = find_optimal_threshold(
        y_oof, prob_oof, cost_fn=cost_fn, cost_fp=cost_fp
    )
    theoretical_bayes = float(cost_fp / (cost_fp + cost_fn))

    oof_policies = {
        "cost_optimal": evaluate_threshold(y_oof, prob_oof, optimal_threshold, cost_fn, cost_fp),
        "naive_050": evaluate_threshold(y_oof, prob_oof, 0.50, cost_fn, cost_fp),
        "approve_all": evaluate_threshold(y_oof, prob_oof, 1.01, cost_fn, cost_fp),
    }

    # Evaluate selected threshold ONCE on held-out test set
    test_df = normalize_columns(pd.read_csv(test_path))
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)
    pipe = joblib.load(model_path)
    prob_test = pipe.predict_proba(test_df[RAW_FEATURES])[:, 1]

    test_policies = {
        "cost_optimal": evaluate_threshold(y_test, prob_test, optimal_threshold, cost_fn, cost_fp),
        "naive_050": evaluate_threshold(y_test, prob_test, 0.50, cost_fn, cost_fp),
        "approve_all": evaluate_threshold(y_test, prob_test, 1.01, cost_fn, cost_fp),
    }

    # Cost-ratio sensitivity analysis strictly on OOF validation data
    sensitivity_table: list[dict[str, Any]] = []
    for fn_val, fp_val in [(5.0, 1.0), (10.0, 1.0), (15.0, 1.0), (20.0, 1.0)]:
        thr, _ = find_optimal_threshold(y_oof, prob_oof, cost_fn=fn_val, cost_fp=fp_val)
        eval_opt = evaluate_threshold(y_oof, prob_oof, thr, cost_fn=fn_val, cost_fp=fp_val)
        eval_naive = evaluate_threshold(y_oof, prob_oof, 0.50, cost_fn=fn_val, cost_fp=fp_val)
        sensitivity_table.append(
            {
                "cost_fn": fn_val,
                "cost_fp": fp_val,
                "ratio_fn_to_fp": fn_val / fp_val,
                "theoretical_bayes_threshold": round(fp_val / (fp_val + fn_val), 4),
                "optimal_threshold": round(thr, 4),
                "avg_cost_optimal": round(eval_opt["avg_cost_per_applicant"], 4),
                "avg_cost_naive_050": round(eval_naive["avg_cost_per_applicant"], 4),
                "approval_rate": round(eval_opt["approval_rate"], 4),
                "default_rate_among_approved": round(eval_opt["default_rate_among_approved"], 4),
            }
        )

    curve_path = METRICS_DIR / "threshold_cost_curve.png"
    _plot_cost_curve(sweep_df, optimal_threshold, cost_fn, cost_fp, curve_path)

    config = {
        "model_path": _portable_path(model_path),
        "optimal_threshold": round(optimal_threshold, 4),
        "cost_fn": cost_fn,
        "cost_fp": cost_fp,
        "cost_ratio_fn_to_fp": cost_fn / cost_fp,
        "theoretical_bayes_threshold": round(theoretical_bayes, 4),
        "oof_rows": int(len(y_oof)),
        "test_rows": int(len(y_test)),
        "oof_policies": oof_policies,
        "test_policies": test_policies,
        "sensitivity_table": sensitivity_table,
        "cost_curve_path": _portable_path(curve_path),
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"Cost-based threshold optimization (FN={cost_fn:g}, FP={cost_fp:g}, Bayes={theoretical_bayes:.4f}):")
    print(f"  Optimal threshold (OOF): {optimal_threshold:.4f}\n")

    for split_name, policies in [("OOF Validation (120k)", oof_policies), ("Held-Out Test (30k)", test_policies)]:
        print(f"  {split_name}:")
        for key in ["cost_optimal", "naive_050", "approve_all"]:
            p = policies[key]
            print(
                f"    {key:13s} | thr={p['threshold']:.3f} | "
                f"total_cost={p['total_cost']:10,.0f} | "
                f"avg_cost={p['avg_cost_per_applicant']:.4f} | "
                f"approval={p['approval_rate']:.2%} | "
                f"def_in_appr={p['default_rate_among_approved']:.2%}"
            )

    print("\n  Sensitivity Table (OOF):")
    for row in sensitivity_table:
        print(
            f"    {row['ratio_fn_to_fp']:4.0f}:1 | bayes={row['theoretical_bayes_threshold']:.3f} | "
            f"opt_thr={row['optimal_threshold']:.3f} | "
            f"opt_cost={row['avg_cost_optimal']:.4f} vs 0.50={row['avg_cost_naive_050']:.4f} | "
            f"approval={row['approval_rate']:.2%}"
        )

    print(f"\nSaved threshold config to {output_path}")
    print(f"Saved cost curve to {curve_path}")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize cost-based default probability threshold on OOF predictions.")
    parser.add_argument("--cost-fn", type=float, default=DEFAULT_COST_FN, help="Cost of approving a bad loan (default: 10).")
    parser.add_argument("--cost-fp", type=float, default=DEFAULT_COST_FP, help="Cost of rejecting a good loan (default: 1).")
    args = parser.parse_args()
    run_threshold_optimization(cost_fn=args.cost_fn, cost_fp=args.cost_fp)


if __name__ == "__main__":
    main()
