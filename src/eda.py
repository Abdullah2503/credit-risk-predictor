"""Part 1: Exploratory Data Analysis strictly on the training split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    EDA_ARTIFACTS_DIR,
    PAST_DUE_COLUMNS,
    RAW_FEATURES,
    TARGET_COL,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from src.data import normalize_columns


def _count_csv_rows(path: Path) -> int:
    """Count data rows without inspecting test feature values."""
    with path.open("r", encoding="utf-8") as fh:
        return max(sum(1 for _ in fh) - 1, 0)


def _float_or_none(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return float(value)


def compute_eda_report(train_df: pd.DataFrame, test_rows: int | None = None) -> dict[str, Any]:
    """Compute structured EDA statistics exclusively on training data."""
    n_rows, n_cols = train_df.shape
    y = train_df[TARGET_COL]
    n_pos = int(y.sum())
    n_neg = int(n_rows - n_pos)
    default_rate = float(y.mean())
    imbalance_ratio = float(n_neg / n_pos) if n_pos > 0 else float("inf")

    missing_summary: list[dict[str, Any]] = []
    for col in RAW_FEATURES:
        n_miss = int(train_df[col].isna().sum())
        pct_miss = float(n_miss / n_rows * 100.0)
        entry: dict[str, Any] = {
            "feature": col,
            "missing_count": n_miss,
            "missing_pct": round(pct_miss, 4),
        }
        if n_miss > 0:
            miss_mask = train_df[col].isna()
            entry["default_rate_when_missing"] = round(float(y[miss_mask].mean()), 6)
            entry["default_rate_when_present"] = round(float(y[~miss_mask].mean()), 6)
        missing_summary.append(entry)

    quantiles_table: list[dict[str, Any]] = []
    for col in RAW_FEATURES:
        s = train_df[col].dropna()
        qs = s.quantile([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
        quantiles_table.append(
            {
                "feature": col,
                "count": int(s.count()),
                "mean": _float_or_none(s.mean()),
                "std": _float_or_none(s.std()),
                "min": _float_or_none(s.min()),
                "p01": _float_or_none(qs.loc[0.01]),
                "p05": _float_or_none(qs.loc[0.05]),
                "p25": _float_or_none(qs.loc[0.25]),
                "p50": _float_or_none(qs.loc[0.50]),
                "p75": _float_or_none(qs.loc[0.75]),
                "p95": _float_or_none(qs.loc[0.95]),
                "p99": _float_or_none(qs.loc[0.99]),
                "max": _float_or_none(s.max()),
            }
        )

    # Domain anomaly & outlier audit
    age = train_df["age"]
    rev = train_df["RevolvingUtilizationOfUnsecuredLines"]
    debt = train_df["DebtRatio"]
    income_missing = train_df["MonthlyIncome"].isna()

    past_due_sentinels: dict[str, Any] = {}
    for col in PAST_DUE_COLUMNS:
        mask_96 = train_df[col] == 96
        mask_98 = train_df[col] == 98
        mask_both = mask_96 | mask_98
        past_due_sentinels[col] = {
            "count_96": int(mask_96.sum()),
            "count_98": int(mask_98.sum()),
            "count_96_or_98": int(mask_both.sum()),
            "default_rate_96_or_98": (
                round(float(y[mask_both].mean()), 6) if mask_both.any() else None
            ),
            "default_rate_other": (
                round(float(y[~mask_both].mean()), 6) if (~mask_both).any() else None
            ),
        }

    anomalies = {
        "age_eq_0": int((age == 0).sum()),
        "age_lt_18": int((age < 18).sum()),
        "age_gt_100": int((age > 100).sum()),
        "revolving_util_gt_1": int((rev > 1.0).sum()),
        "revolving_util_gt_10": int((rev > 10.0).sum()),
        "revolving_util_max": _float_or_none(rev.max()),
        "debt_ratio_gt_1": int((debt > 1.0).sum()),
        "debt_ratio_gt_10": int((debt > 10.0).sum()),
        "debt_ratio_max": _float_or_none(debt.max()),
        "debt_ratio_median_income_missing": _float_or_none(debt[income_missing].median()),
        "debt_ratio_median_income_present": _float_or_none(debt[~income_missing].median()),
        "past_due_sentinels": past_due_sentinels,
    }

    spearman_corr = (
        train_df[RAW_FEATURES]
        .corrwith(y, method="spearman")
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    correlations = [
        {"feature": feat, "spearman_with_target": round(float(val), 6)}
        for feat, val in spearman_corr.items()
    ]

    return {
        "dataset": {
            "train_rows": n_rows,
            "train_cols": n_cols,
            "test_rows": test_rows,
            "duplicate_rows_in_train": int(train_df.duplicated().sum()),
            "dtypes": {col: str(dtype) for col, dtype in train_df.dtypes.items()},
        },
        "target": {
            "column": TARGET_COL,
            "non_default_count": n_neg,
            "default_count": n_pos,
            "default_rate": round(default_rate, 6),
            "imbalance_ratio_neg_to_pos": round(imbalance_ratio, 4),
        },
        "missing_values": missing_summary,
        "quantiles": quantiles_table,
        "anomalies": anomalies,
        "spearman_correlations": correlations,
    }


def _plot_target_distribution(train_df: pd.DataFrame, out_path: Path) -> None:
    counts = train_df[TARGET_COL].value_counts().sort_index()
    total = counts.sum()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(
        ["No Default (0)", "Default (1)"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=["#2a6f97", "#d1495b"],
        width=0.55,
    )
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + total * 0.015,
            f"{int(h):,}\n({h / total:.2%})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Target Distribution — Training Set (SeriousDlqin2yrs)", fontsize=12, pad=12)
    ax.set_ylabel("Number of Borrowers")
    ax.set_ylim(0, total * 1.12)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_missing_values(report: dict[str, Any], out_path: Path) -> None:
    miss_df = pd.DataFrame(report["missing_values"]).sort_values("missing_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    colors = ["#d1495b" if pct > 0 else "#adb5bd" for pct in miss_df["missing_pct"]]
    bars = ax.barh(miss_df["feature"], miss_df["missing_pct"], color=colors)
    for bar, (_, row) in zip(bars, miss_df.iterrows()):
        if row["missing_count"] > 0:
            ax.text(
                bar.get_width() + 0.4,
                bar.get_y() + bar.get_height() / 2,
                f"{row['missing_pct']:.2f}% ({int(row['missing_count']):,})",
                va="center",
                fontsize=9,
            )
    ax.set_title("Missing Values by Feature — Training Set", fontsize=12, pad=12)
    ax.set_xlabel("Missing Percentage (%)")
    ax.set_xlim(0, max(float(miss_df["missing_pct"].max()) * 1.32, 5.0))
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_feature_distributions(train_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.8))
    axes = axes.flatten()
    for ax, col in zip(axes, RAW_FEATURES):
        s = train_df[col].dropna()
        upper = float(s.quantile(0.99))
        clipped = s.clip(upper=upper)
        ax.hist(clipped, bins=30, color="#2a6f97", alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.set_title(col, fontsize=8.5, fontweight="bold")
        ax.tick_params(labelsize=7.5)
        sns.despine(ax=ax)
    fig.suptitle(
        "Feature Distributions — Training Set (clipped at 99th percentile for readability)",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_correlation_heatmap(train_df: pd.DataFrame, out_path: Path) -> None:
    corr = train_df[[TARGET_COL] + RAW_FEATURES].corr(method="spearman")
    short_labels = {
        TARGET_COL: "Target",
        "RevolvingUtilizationOfUnsecuredLines": "RevolvingUtil",
        "age": "age",
        "NumberOfTime30-59DaysPastDueNotWorse": "PastDue30-59",
        "DebtRatio": "DebtRatio",
        "MonthlyIncome": "MonthlyIncome",
        "NumberOfOpenCreditLinesAndLoans": "OpenLines",
        "NumberOfTimes90DaysLate": "Late90+",
        "NumberRealEstateLoansOrLines": "RealEstate",
        "NumberOfTime60-89DaysPastDueNotWorse": "PastDue60-89",
        "NumberOfDependents": "Dependents",
    }
    corr_labeled = corr.rename(index=short_labels, columns=short_labels)
    fig, ax = plt.subplots(figsize=(9.5, 7.8))
    sns.heatmap(
        corr_labeled,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.4,
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title("Spearman Correlation Matrix — Training Set", fontsize=12, pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fmt_num(val: float | None, decimals: int = 2) -> str:
    if val is None:
        return "N/A"
    if abs(val) >= 1000:
        return f"{val:,.{decimals}f}"
    return f"{val:.{decimals}f}"


def render_markdown_summary(report: dict[str, Any]) -> str:
    ds = report["dataset"]
    tgt = report["target"]
    anom = report["anomalies"]

    lines = [
        "# EDA Summary — Give Me Some Credit (Training Set Only)",
        "",
        "> All statistics and plots are computed strictly on `data/train.csv` to avoid peeking at the held-out test set.",
        "",
        "## 1. Dataset & Target Overview",
        "",
        f"- **Training rows:** {ds['train_rows']:,} ({ds['train_cols']} columns)",
        f"- **Held-out test rows (untouched):** {ds['test_rows']:,}" if ds["test_rows"] is not None else "- **Held-out test rows:** N/A",
        f"- **Duplicate rows in train:** {ds['duplicate_rows_in_train']:,}",
        f"- **Non-default (0):** {tgt['non_default_count']:,}",
        f"- **Default (1):** {tgt['default_count']:,} (**{tgt['default_rate']:.2%}**)",
        f"- **Imbalance ratio (neg : pos):** {tgt['imbalance_ratio_neg_to_pos']:.2f} : 1",
        "",
        "## 2. Missing Values",
        "",
        "| Feature | Missing Count | Missing % | Default Rate (Missing) | Default Rate (Present) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(report["missing_values"], key=lambda r: r["missing_count"], reverse=True):
        dr_miss = f"{row['default_rate_when_missing']:.2%}" if "default_rate_when_missing" in row else "—"
        dr_pres = f"{row['default_rate_when_present']:.2%}" if "default_rate_when_present" in row else "—"
        lines.append(
            f"| `{row['feature']}` | {row['missing_count']:,} | {row['missing_pct']:.2f}% | {dr_miss} | {dr_pres} |"
        )

    lines.extend(
        [
            "",
            "## 3. Feature Quantiles (Training Set)",
            "",
            "| Feature | Min | P05 | Median | P95 | P99 | Max | Mean | Std |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["quantiles"]:
        lines.append(
            f"| `{row['feature']}` | {_fmt_num(row['min'])} | {_fmt_num(row['p05'])} | "
            f"{_fmt_num(row['p50'])} | {_fmt_num(row['p95'])} | {_fmt_num(row['p99'])} | "
            f"{_fmt_num(row['max'])} | {_fmt_num(row['mean'])} | {_fmt_num(row['std'])} |"
        )

    lines.extend(
        [
            "",
            "## 4. Domain Anomalies & Sentinel Values",
            "",
            f"- `age == 0`: **{anom['age_eq_0']:,}** | `age < 18`: **{anom['age_lt_18']:,}** | `age > 100`: **{anom['age_gt_100']:,}**",
            f"- `RevolvingUtilizationOfUnsecuredLines > 1.0`: **{anom['revolving_util_gt_1']:,}** | `> 10.0`: **{anom['revolving_util_gt_10']:,}** | max: **{_fmt_num(anom['revolving_util_max'])}**",
            f"- `DebtRatio > 1.0`: **{anom['debt_ratio_gt_1']:,}** | `> 10.0`: **{anom['debt_ratio_gt_10']:,}** | max: **{_fmt_num(anom['debt_ratio_max'])}**",
            f"- Median `DebtRatio` when `MonthlyIncome` is **missing**: **{_fmt_num(anom['debt_ratio_median_income_missing'])}** vs **present**: **{_fmt_num(anom['debt_ratio_median_income_present'])}** (strong clue that missing-income rows store dollar debt, not a ratio!)",
            "",
            "### Past-Due Sentinel Codes (`96` / `98`)",
            "",
            "| Feature | Count (96) | Count (98) | Total (96/98) | Default Rate (96/98) | Default Rate (Other) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for col, stats in anom["past_due_sentinels"].items():
        dr_s = f"{stats['default_rate_96_or_98']:.2%}" if stats["default_rate_96_or_98"] is not None else "N/A"
        dr_o = f"{stats['default_rate_other']:.2%}" if stats["default_rate_other"] is not None else "N/A"
        lines.append(
            f"| `{col}` | {stats['count_96']:,} | {stats['count_98']:,} | {stats['count_96_or_98']:,} | {dr_s} | {dr_o} |"
        )

    lines.extend(
        [
            "",
            "## 5. Spearman Correlation with Default Target",
            "",
            "| Feature | Spearman r |",
            "| --- | ---: |",
        ]
    )
    for row in report["spearman_correlations"]:
        lines.append(f"| `{row['feature']}` | {row['spearman_with_target']:+.4f} |")

    lines.extend(
        [
            "",
            "## 6. Takeaways for Part 3 (Feature Engineering)",
            "",
            "1. **Add missingness flags** for `MonthlyIncome` and `NumberOfDependents` before median imputation.",
            "2. **Flag & clean sentinel codes (`96`, `98`)** in the three past-due columns — they carry much higher default rates than ordinary rows.",
            "3. **Handle extreme ratios**: clip/winsorize or log-transform `RevolvingUtilizationOfUnsecuredLines` and `DebtRatio`; treat `DebtRatio` differently when `MonthlyIncome` is missing.",
            "4. **Fix `age == 0`** (replace with median/NaN + flag).",
            "5. **Engineer domain features**: total past-due events, weighted delinquency severity, `MonthlyIncome / (1 + NumberOfDependents)`, and estimated monthly debt.",
            "6. **Use ROC-AUC and PR-AUC** (not accuracy) because only ~6.7% of borrowers default.",
            "",
        ]
    )
    return "\n".join(lines)


def run_eda(
    train_path: Path = TRAIN_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
    output_dir: Path = EDA_ARTIFACTS_DIR,
) -> dict[str, Any]:
    sns.set_theme(style="whitegrid")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = normalize_columns(pd.read_csv(train_path))
    test_rows = _count_csv_rows(test_path) if Path(test_path).exists() else None

    report = compute_eda_report(train_df, test_rows=test_rows)

    (output_dir / "eda_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "eda_summary.md").write_text(render_markdown_summary(report), encoding="utf-8")

    _plot_target_distribution(train_df, output_dir / "target_distribution.png")
    _plot_missing_values(report, output_dir / "missing_values.png")
    _plot_feature_distributions(train_df, output_dir / "feature_distributions.png")
    _plot_correlation_heatmap(train_df, output_dir / "correlation_heatmap.png")

    tgt = report["target"]
    print(f"EDA complete on {report['dataset']['train_rows']:,} training rows (test set untouched: {test_rows:,} rows).")
    print(f"Default rate: {tgt['default_rate']:.4%} ({tgt['default_count']:,} / {report['dataset']['train_rows']:,})")
    print(f"Artifacts saved to: {output_dir}")
    return report


def main() -> None:
    run_eda()


if __name__ == "__main__":
    main()
