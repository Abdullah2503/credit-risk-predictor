"""Part 2: Logistic Regression baseline with 5-fold Stratified CV."""

from __future__ import annotations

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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CV_FOLDS,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_FEATURES,
    TARGET_COL,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from src.data import load_train_test


def build_baseline_pipeline(class_weight: str | None = None) -> Pipeline:
    """Minimal baseline pipeline: median imputation -> scaling -> logistic regression."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                    class_weight=class_weight,
                ),
            ),
        ]
    )


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute ranking and calibration metrics suited for imbalanced credit default."""
    probs = np.clip(np.asarray(y_prob, dtype=float), 1e-15, 1.0 - 1e-15)
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "brier_score": float(brier_score_loss(y_true, probs)),
        "log_loss": float(log_loss(y_true, probs)),
    }


def _cross_validate_baseline(
    X: pd.DataFrame,
    y: np.ndarray,
    class_weight: str | None = None,
    n_splits: int = CV_FOLDS,
) -> tuple[dict[str, Any], np.ndarray]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.zeros(len(y), dtype=float)
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        pipe = build_baseline_pipeline(class_weight=class_weight)
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        va_probs = pipe.predict_proba(X.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = va_probs
        metrics = evaluate_predictions(y[va_idx], va_probs)
        metrics["fold"] = fold_idx
        fold_metrics.append(metrics)

    metric_names = ["roc_auc", "pr_auc", "brier_score", "log_loss"]
    cv_summary = {
        name: {
            "mean": float(np.mean([m[name] for m in fold_metrics])),
            "std": float(np.std([m[name] for m in fold_metrics])),
        }
        for name in metric_names
    }
    oof_metrics = evaluate_predictions(y, oof_probs)

    return (
        {
            "class_weight": class_weight,
            "n_splits": n_splits,
            "cv_summary": cv_summary,
            "oof_metrics": oof_metrics,
            "folds": fold_metrics,
        },
        oof_probs,
    )


def _plot_curves(
    y_train: np.ndarray,
    oof_probs: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    out_path: Path,
) -> None:
    sns.set_theme(style="whitegrid")
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))

    # ROC curve
    fpr_oof, tpr_oof, _ = roc_curve(y_train, oof_probs)
    fpr_te, tpr_te, _ = roc_curve(y_test, test_probs)
    auc_oof = roc_auc_score(y_train, oof_probs)
    auc_te = roc_auc_score(y_test, test_probs)

    ax_roc.plot(fpr_oof, tpr_oof, label=f"OOF Validation (AUC = {auc_oof:.4f})", color="#2a6f97", lw=2)
    ax_roc.plot(fpr_te, tpr_te, label=f"Held-out Test (AUC = {auc_te:.4f})", color="#d1495b", lw=2, ls="--")
    ax_roc.plot([0, 1], [0, 1], color="#6c757d", lw=1, ls=":", label="Random (AUC = 0.5000)")
    ax_roc.set_title("ROC Curve — Logistic Regression Baseline")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right")
    sns.despine(ax=ax_roc)

    # Precision-Recall curve
    prec_oof, rec_oof, _ = precision_recall_curve(y_train, oof_probs)
    prec_te, rec_te, _ = precision_recall_curve(y_test, test_probs)
    ap_oof = average_precision_score(y_train, oof_probs)
    ap_te = average_precision_score(y_test, test_probs)
    baseline_rate = float(y_train.mean())

    ax_pr.plot(rec_oof, prec_oof, label=f"OOF Validation (PR-AUC = {ap_oof:.4f})", color="#2a6f97", lw=2)
    ax_pr.plot(rec_te, prec_te, label=f"Held-out Test (PR-AUC = {ap_te:.4f})", color="#d1495b", lw=2, ls="--")
    ax_pr.axhline(
        baseline_rate,
        color="#6c757d",
        lw=1,
        ls=":",
        label=f"No-skill baseline ({baseline_rate:.4f})",
    )
    ax_pr.set_title("Precision-Recall Curve — Logistic Regression Baseline")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_ylim(0, 1.02)
    ax_pr.legend(loc="upper right")
    sns.despine(ax=ax_pr)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_baseline(
    train_path: Path = TRAIN_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = METRICS_DIR,
) -> dict[str, Any]:
    models_dir = Path(models_dir)
    metrics_dir = Path(metrics_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_train_test(train_path, test_path)
    X_train = train_df[RAW_FEATURES]
    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    X_test = test_df[RAW_FEATURES]
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)

    primary_cv, primary_oof = _cross_validate_baseline(X_train, y_train, class_weight=None)
    balanced_cv, _ = _cross_validate_baseline(X_train, y_train, class_weight="balanced")

    # Fit primary baseline on full training split and evaluate ONCE on held-out test split
    primary_model = build_baseline_pipeline(class_weight=None)
    primary_model.fit(X_train, y_train)
    test_probs = primary_model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_predictions(y_test, test_probs)

    coefs = primary_model.named_steps["model"].coef_[0]
    intercept = float(primary_model.named_steps["model"].intercept_[0])
    coefficients = sorted(
        [{"feature": feat, "coef": float(c)} for feat, c in zip(RAW_FEATURES, coefs)],
        key=lambda item: abs(item["coef"]),
        reverse=True,
    )

    model_path = models_dir / "baseline_logreg.joblib"
    joblib.dump(primary_model, model_path)

    results = {
        "model_name": "LogisticRegression (baseline)",
        "features": RAW_FEATURES,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_default_rate": float(y_train.mean()),
        "test_default_rate": float(y_test.mean()),
        "primary_unweighted": {
            **primary_cv,
            "test_metrics": test_metrics,
            "intercept": intercept,
            "coefficients": coefficients,
        },
        "comparison_balanced": balanced_cv,
        "artifacts": {
            "model_path": str(model_path),
            "curves_path": str(metrics_dir / "baseline_curves.png"),
        },
    }

    (metrics_dir / "baseline_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    _plot_curves(y_train, primary_oof, y_test, test_probs, metrics_dir / "baseline_curves.png")

    print("Baseline Logistic Regression (unweighted — calibrated probabilities):")
    for metric in ["roc_auc", "pr_auc", "brier_score", "log_loss"]:
        s = primary_cv["cv_summary"][metric]
        oof = primary_cv["oof_metrics"][metric]
        te = test_metrics[metric]
        print(f"  {metric:11s} | CV: {s['mean']:.4f} +/- {s['std']:.4f} | OOF: {oof:.4f} | Test: {te:.4f}")

    print("\nComparison — Logistic Regression (class_weight='balanced', CV only):")
    for metric in ["roc_auc", "pr_auc", "brier_score", "log_loss"]:
        s = balanced_cv["cv_summary"][metric]
        print(f"  {metric:11s} | CV: {s['mean']:.4f} +/- {s['std']:.4f}")

    print(f"\nSaved model to {model_path}")
    print(f"Saved metrics & curves to {metrics_dir}")
    return results


def main() -> None:
    run_baseline()


if __name__ == "__main__":
    main()
