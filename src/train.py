"""Part 4: Stratified CV comparison and Optuna-tuned LightGBM training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

from src.baseline import evaluate_predictions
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
from src.features import (
    CreditRiskFeatureEngineer,
    build_lgbm_pipeline,
    build_logreg_engineered_pipeline,
)


def _summarize_folds(fold_metrics: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    metric_names = ["roc_auc", "pr_auc", "brier_score", "log_loss"]
    return {
        name: {
            "mean": float(np.mean([m[name] for m in fold_metrics])),
            "std": float(np.std([m[name] for m in fold_metrics])),
        }
        for name in metric_names
    }


def _evaluate_logreg_engineered(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    oof_probs = np.zeros(len(y_train), dtype=float)
    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        pipe = build_logreg_engineered_pipeline(class_weight=None)
        pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        va_probs = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = va_probs
        m = evaluate_predictions(y_train[va_idx], va_probs)
        m["fold"] = fold_idx
        fold_metrics.append(m)

    full_pipe = build_logreg_engineered_pipeline(class_weight=None)
    full_pipe.fit(X_train, y_train)
    test_probs = full_pipe.predict_proba(X_test)[:, 1]
    joblib.dump(full_pipe, MODELS_DIR / "logreg_engineered_pipeline.joblib")

    summary = {
        "n_splits": len(folds),
        "cv_summary": _summarize_folds(fold_metrics),
        "oof_metrics": evaluate_predictions(y_train, oof_probs),
        "test_metrics": evaluate_predictions(y_test, test_probs),
        "folds": fold_metrics,
    }
    return summary, oof_probs, test_probs


def _cv_lgbm_pretransformed(
    fold_data: list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]],
    n_samples: int,
    y_train: np.ndarray,
    params: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray, list[int]]:
    oof_probs = np.zeros(n_samples, dtype=float)
    fold_metrics: list[dict[str, float]] = []
    best_iters: list[int] = []

    base_params = {
        "objective": "binary",
        "n_estimators": 1500,
        "subsample_for_bin": 200_000,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }
    merged = {**base_params, **params}

    for fold_idx, (X_tr, y_tr, X_va, y_va, va_idx) in enumerate(fold_data, start=1):
        model = LGBMClassifier(**merged)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        best_iter = int(model.best_iteration_) if model.best_iteration_ else int(merged["n_estimators"])
        best_iters.append(best_iter)
        va_probs = model.predict_proba(X_va)[:, 1]
        oof_probs[va_idx] = va_probs
        m = evaluate_predictions(y_va, va_probs)
        m["fold"] = fold_idx
        m["best_iteration"] = best_iter
        fold_metrics.append(m)

    result = {
        "n_splits": len(fold_data),
        "mean_best_iteration": float(np.mean(best_iters)),
        "cv_summary": _summarize_folds(fold_metrics),
        "oof_metrics": evaluate_predictions(y_train, oof_probs),
        "folds": fold_metrics,
    }
    return result, oof_probs, best_iters


def _plot_model_comparison(
    y_test: np.ndarray,
    curves: list[tuple[str, np.ndarray, str, str]],
    out_path: Path,
) -> None:
    sns.set_theme(style="whitegrid")
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    for label, probs, color, ls in curves:
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        ax_roc.plot(fpr, tpr, label=f"{label} (AUC = {auc:.4f})", color=color, lw=2, ls=ls)

        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        ax_pr.plot(rec, prec, label=f"{label} (PR-AUC = {ap:.4f})", color=color, lw=2, ls=ls)

    ax_roc.plot([0, 1], [0, 1], color="#6c757d", lw=1, ls=":", label="Random (0.5000)")
    ax_roc.set_title("ROC Curves — Held-Out Test Set")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", fontsize=9)
    sns.despine(ax=ax_roc)

    baseline_rate = float(y_test.mean())
    ax_pr.axhline(baseline_rate, color="#6c757d", lw=1, ls=":", label=f"No-skill ({baseline_rate:.4f})")
    ax_pr.set_title("Precision-Recall Curves — Held-Out Test Set")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_ylim(0, 1.02)
    ax_pr.legend(loc="upper right", fontsize=9)
    sns.despine(ax=ax_pr)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_optuna_history(study: optuna.Study, out_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    if completed:
        xs = [t.number for t in completed]
        ys = [float(t.value) for t in completed]
        best_so_far = np.maximum.accumulate(ys)
        ax.scatter(xs, ys, color="#2a6f97", alpha=0.85, s=42, label="Completed trial")
        ax.plot(xs, best_so_far, color="#d1495b", lw=2, label="Best ROC-AUC so far")
    if pruned:
        px = [t.number for t in pruned]
        py = [float(max(t.intermediate_values.values())) for t in pruned if t.intermediate_values]
        if py and len(px) == len(py):
            ax.scatter(px, py, color="#adb5bd", marker="x", s=38, label="Pruned trial")

    ax.set_title("Optuna Hyperparameter Optimization History (5-Fold CV ROC-AUC)")
    ax.set_xlabel("Trial Number")
    ax.set_ylabel("Mean CV ROC-AUC")
    ax.legend(loc="lower right")
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _print_comparison_row(label: str, metrics_block: dict[str, Any]) -> None:
    cv = metrics_block["cv_summary"]
    oof = metrics_block["oof_metrics"]
    te = metrics_block["test_metrics"]
    print(
        f"  {label:28s} | "
        f"CV AUC: {cv['roc_auc']['mean']:.4f}±{cv['roc_auc']['std']:.4f} | "
        f"Test AUC: {te['roc_auc']:.4f} | "
        f"CV PR: {cv['pr_auc']['mean']:.4f} | "
        f"Test PR: {te['pr_auc']:.4f} | "
        f"Test Brier: {te['brier_score']:.4f} | "
        f"OOF LL: {oof['log_loss']:.4f}"
    )


def run_training(n_trials: int = 30) -> dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_train_test(TRAIN_DATA_PATH, TEST_DATA_PATH)
    X_train = train_df[RAW_FEATURES]
    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    X_test = test_df[RAW_FEATURES]
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)

    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(skf.split(X_train, y_train))

    # Pre-fit feature engineer strictly inside each training fold for fast, leak-free CV
    print(f"Preparing {CV_FOLDS}-fold leak-free engineered features on {len(train_df):,} train rows...")
    fold_data: list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in folds:
        fe = CreditRiskFeatureEngineer()
        X_tr = fe.fit_transform(X_train.iloc[tr_idx])
        X_va = fe.transform(X_train.iloc[va_idx])
        fold_data.append((X_tr, y_train[tr_idx], X_va, y_train[va_idx], va_idx))

    # 1. Engineered Logistic Regression
    print("Training Engineered Logistic Regression (5-fold CV)...")
    logreg_eng_res, oof_logreg_eng, test_logreg_eng = _evaluate_logreg_engineered(
        X_train, y_train, X_test, y_test, folds
    )

    # 2. Default LightGBM (calibrated — no scale_pos_weight / is_unbalance)
    print("Training Default LightGBM (5-fold CV)...")
    default_lgbm_params = {"learning_rate": 0.03, "num_leaves": 31}
    lgbm_def_res, oof_lgbm_def, def_iters = _cv_lgbm_pretransformed(
        fold_data, len(y_train), y_train, default_lgbm_params
    )
    def_n_estimators = int(np.clip(round(float(np.mean(def_iters)) * 1.1), 50, 1500))
    def_full_pipe = build_lgbm_pipeline({**default_lgbm_params, "n_estimators": def_n_estimators})
    def_full_pipe.fit(X_train, y_train)
    test_lgbm_def = def_full_pipe.predict_proba(X_test)[:, 1]
    lgbm_def_res["final_n_estimators"] = def_n_estimators
    lgbm_def_res["test_metrics"] = evaluate_predictions(y_test, test_lgbm_def)

    # 3. Optuna-Tuned LightGBM
    print(f"Running Optuna study ({n_trials} trials, TPE + MedianPruner, optimizing mean CV ROC-AUC)...")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "n_estimators": 1500,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_samples": trial.suggest_int("min_child_samples", 30, 250),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.2),
            "subsample_for_bin": 200_000,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        }

        fold_aucs: list[float] = []
        fold_prs: list[float] = []
        fold_iters: list[int] = []

        for step_idx, (X_tr, y_tr, X_va, y_va, _) in enumerate(fold_data):
            model = LGBMClassifier(**params)
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            va_probs = model.predict_proba(X_va)[:, 1]
            fold_aucs.append(float(roc_auc_score(y_va, va_probs)))
            fold_prs.append(float(average_precision_score(y_va, va_probs)))
            fold_iters.append(int(model.best_iteration_) if model.best_iteration_ else 1500)

            trial.report(float(np.mean(fold_aucs)), step=step_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr("mean_pr_auc", float(np.mean(fold_prs)))
        trial.set_user_attr("mean_best_iteration", float(np.mean(fold_iters)))
        return float(np.mean(fold_aucs))

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = {**study.best_trial.params, "subsample_freq": 1}
    print(f"Best Optuna trial #{study.best_trial.number}: mean CV ROC-AUC = {study.best_value:.5f}")

    # Re-run 5-fold CV with best params to save full OOF predictions & metrics
    lgbm_tuned_res, oof_lgbm_tuned, tuned_iters = _cv_lgbm_pretransformed(
        fold_data, len(y_train), y_train, best_params
    )
    final_n_estimators = int(np.clip(round(float(np.mean(tuned_iters)) * 1.1), 50, 1500))
    final_params = {**best_params, "n_estimators": final_n_estimators}

    final_pipeline = build_lgbm_pipeline(final_params)
    final_pipeline.fit(X_train, y_train)
    test_lgbm_tuned = final_pipeline.predict_proba(X_test)[:, 1]

    lgbm_tuned_res["best_trial_number"] = int(study.best_trial.number)
    lgbm_tuned_res["n_trials_total"] = int(len(study.trials))
    lgbm_tuned_res["n_trials_completed"] = int(
        sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    )
    lgbm_tuned_res["n_trials_pruned"] = int(
        sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)
    )
    lgbm_tuned_res["best_params"] = final_params
    lgbm_tuned_res["final_n_estimators"] = final_n_estimators
    lgbm_tuned_res["test_metrics"] = evaluate_predictions(y_test, test_lgbm_tuned)

    # Gain feature importances paired with clean engineered feature names
    feat_names = final_pipeline.named_steps["features"].get_feature_names_out()
    gain_importances = final_pipeline.named_steps["model"].booster_.feature_importance(importance_type="gain")
    total_gain = float(np.sum(gain_importances)) or 1.0
    feature_importances = sorted(
        [
            {
                "feature": str(name),
                "gain": float(val),
                "gain_pct": round(float(val) / total_gain * 100.0, 3),
            }
            for name, val in zip(feat_names, gain_importances)
        ],
        key=lambda item: item["gain"],
        reverse=True,
    )
    lgbm_tuned_res["feature_importances"] = feature_importances

    # Persist final unified LightGBM pipeline
    lgbm_model_path = MODELS_DIR / "lgbm_pipeline.joblib"
    joblib.dump(final_pipeline, lgbm_model_path)

    # Save OOF predictions for Part 5 cost-based threshold optimization
    oof_path = METRICS_DIR / "lgbm_oof_predictions.csv"
    pd.DataFrame(
        {
            "y_true": y_train,
            "y_prob_logreg_eng": oof_logreg_eng,
            "y_prob_lgbm_default": oof_lgbm_def,
            "y_prob_lgbm_tuned": oof_lgbm_tuned,
        }
    ).to_csv(oof_path, index=False)

    # Load Part 2 raw LR baseline for side-by-side comparison & plotting
    raw_lr_block: dict[str, Any] | None = None
    baseline_json_path = METRICS_DIR / "baseline_metrics.json"
    if baseline_json_path.exists():
        raw_lr_block = json.loads(baseline_json_path.read_text(encoding="utf-8"))["primary_unweighted"]

    curves_to_plot: list[tuple[str, np.ndarray, str, str]] = []
    baseline_model_path = MODELS_DIR / "baseline_logreg.joblib"
    if baseline_model_path.exists():
        raw_lr_pipe = joblib.load(baseline_model_path)
        test_raw_lr = raw_lr_pipe.predict_proba(X_test)[:, 1]
        curves_to_plot.append(("Raw LogReg (Part 2)", test_raw_lr, "#6c757d", ":"))
    curves_to_plot.append(("Engineered LogReg (Part 3)", test_logreg_eng, "#2a6f97", "--"))
    curves_to_plot.append(("Tuned LightGBM (Part 4)", test_lgbm_tuned, "#d1495b", "-"))

    curves_path = METRICS_DIR / "model_comparison_curves.png"
    optuna_plot_path = METRICS_DIR / "optuna_history.png"
    _plot_model_comparison(y_test, curves_to_plot, curves_path)
    _plot_optuna_history(study, optuna_plot_path)

    comparison = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "n_engineered_features": int(len(feat_names)),
        "engineered_features": [str(f) for f in feat_names],
        "models": {
            "logreg_raw_baseline": raw_lr_block,
            "logreg_engineered": logreg_eng_res,
            "lgbm_default": lgbm_def_res,
            "lgbm_optuna_tuned": lgbm_tuned_res,
        },
        "artifacts": {
            "lgbm_pipeline_path": str(lgbm_model_path),
            "logreg_engineered_path": str(MODELS_DIR / "logreg_engineered_pipeline.joblib"),
            "oof_predictions_path": str(oof_path),
            "comparison_curves_path": str(curves_path),
            "optuna_history_path": str(optuna_plot_path),
        },
    }
    comparison_path = METRICS_DIR / "model_comparison.json"
    comparison_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    print("\nModel Comparison Summary:")
    if raw_lr_block is not None:
        _print_comparison_row("Raw LogReg (Part 2)", raw_lr_block)
    _print_comparison_row("Engineered LogReg (Part 3)", logreg_eng_res)
    _print_comparison_row("Default LightGBM (Part 4)", lgbm_def_res)
    _print_comparison_row("Tuned LightGBM (Part 4)", lgbm_tuned_res)

    print("\nTop 8 Features by Gain (Tuned LightGBM):")
    for item in feature_importances[:8]:
        print(f"  {item['feature']:32s} {item['gain_pct']:6.2f}%")

    print(f"\nSaved pipeline to {lgbm_model_path}")
    print(f"Saved comparison JSON & plots to {METRICS_DIR}")
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Train engineered Logistic Regression & Optuna-tuned LightGBM.")
    parser.add_argument("--n-trials", type=int, default=30, help="Number of Optuna trials (default: 30).")
    args = parser.parse_args()
    run_training(n_trials=args.n_trials)


if __name__ == "__main__":
    main()
