"""Data acquisition, schema normalization, validation, and train/test splitting."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from src.config import (
    ALL_COLUMNS,
    OPENML_CANDIDATE_IDS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RAW_FEATURES,
    TARGET_COL,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
)

EXPECTED_ROW_COUNT = 150_000
_TRUE_STRINGS = {"1", "1.0", "true", "yes", "y", "default", "positive"}
_FALSE_STRINGS = {"0", "0.0", "false", "no", "n", "non-default", "negative"}


def _canonical_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


_CANONICAL_LOOKUP = {_canonical_key(col): col for col in ALL_COLUMNS}
# Handle common aliases for the target column across mirrors
_CANONICAL_LOOKUP.setdefault("target", TARGET_COL)
_CANONICAL_LOOKUP.setdefault("class", TARGET_COL)


def _coerce_target(series: pd.Series) -> pd.Series:
    """Coerce binary target values (int, float, bool, string, category) to int {0, 1}."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.isna().any():
            raise ValueError(f"Target column {TARGET_COL!r} contains missing values.")
        unique_vals = set(numeric.unique())
        if not unique_vals.issubset({0, 1, 0.0, 1.0}):
            raise ValueError(f"Unexpected numeric target values: {sorted(unique_vals)}")
        return numeric.astype(int)

    normalized = series.astype(str).str.strip().str.lower()
    mapped = normalized.map(
        lambda v: 1 if v in _TRUE_STRINGS else (0 if v in _FALSE_STRINGS else None)
    )
    if mapped.isna().any():
        bad_vals = sorted(normalized[mapped.isna()].unique().tolist())
        raise ValueError(f"Unrecognized target values in {TARGET_COL!r}: {bad_vals}")
    return mapped.astype(int)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Kaggle/OpenML column names and dtypes to the canonical schema."""
    cleaned = df.copy()

    # Drop Kaggle's saved row index column if present
    drop_cols = [c for c in cleaned.columns if str(c).strip().lower() in {"unnamed: 0", "index", "id"}]
    if drop_cols:
        cleaned = cleaned.drop(columns=drop_cols)

    rename_map: dict[str, str] = {}
    for col in cleaned.columns:
        key = _canonical_key(col)
        if key in _CANONICAL_LOOKUP:
            rename_map[col] = _CANONICAL_LOOKUP[key]

    cleaned = cleaned.rename(columns=rename_map)

    missing_cols = [col for col in ALL_COLUMNS if col not in cleaned.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing expected columns: {missing_cols}. "
            f"Found columns: {list(cleaned.columns)}"
        )

    cleaned = cleaned[ALL_COLUMNS].copy()
    cleaned[TARGET_COL] = _coerce_target(cleaned[TARGET_COL])

    for col in RAW_FEATURES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    return cleaned


def _validate_full_dataset(df: pd.DataFrame, source: str) -> None:
    if len(df) != EXPECTED_ROW_COUNT:
        raise ValueError(f"{source}: expected {EXPECTED_ROW_COUNT:,} rows, got {len(df):,}.")
    unique_targets = set(df[TARGET_COL].unique().tolist())
    if unique_targets != {0, 1}:
        raise ValueError(f"{source}: expected target values {{0, 1}}, got {unique_targets}.")
    default_rate = float(df[TARGET_COL].mean())
    if not (0.05 < default_rate < 0.10):
        raise ValueError(
            f"{source}: expected default rate in (0.05, 0.10), got {default_rate:.4f}."
        )


def download_dataset(
    output_path: Path = RAW_DATA_PATH,
    force: bool = False,
    candidate_ids: tuple[int, ...] = OPENML_CANDIDATE_IDS,
) -> Path:
    """Download Give Me Some Credit (150k rows) from OpenML and save canonical CSV."""
    output_path = Path(output_path)
    if output_path.exists() and not force:
        df = load_raw_data(output_path)
        _validate_full_dataset(df, str(output_path))
        print(f"Using existing dataset at {output_path} ({len(df):,} rows).")
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    for data_id in candidate_ids:
        try:
            print(f"Fetching OpenML dataset ID {data_id}...")
            bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
            if bunch.frame is not None and not bunch.frame.empty:
                raw_df = bunch.frame.copy()
            else:
                raw_df = bunch.data.copy()
                if bunch.target is not None:
                    raw_df[TARGET_COL] = bunch.target

            # Ensure target column is present if OpenML placed it under another name
            if _canonical_key(TARGET_COL) not in {_canonical_key(c) for c in raw_df.columns}:
                if bunch.target is not None:
                    raw_df[TARGET_COL] = bunch.target

            df = normalize_columns(raw_df)
            _validate_full_dataset(df, f"OpenML:{data_id}")
            df.to_csv(output_path, index=False)
            print(
                f"Saved authentic dataset from OpenML ID {data_id} to {output_path} "
                f"({len(df):,} rows, default rate {df[TARGET_COL].mean():.4%})."
            )
            return output_path
        except Exception as exc:
            msg = f"OpenML ID {data_id} failed: {exc}"
            print(f"Warning: {msg}")
            errors.append(msg)

    raise RuntimeError(
        "Could not download Give Me Some Credit from any OpenML candidate ID.\n"
        + "\n".join(errors)
    )


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset CSV and apply canonical schema normalization."""
    return normalize_columns(pd.read_csv(path))


def create_train_test_split(
    raw_path: Path = RAW_DATA_PATH,
    train_path: Path = TRAIN_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a stratified train/test split and save both CSVs before any EDA or tuning."""
    df = load_raw_data(raw_path)
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[TARGET_COL],
        random_state=random_state,
    )

    train_path = Path(train_path)
    test_path = Path(test_path)
    train_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    return train_df, test_df


def load_train_test(
    train_path: Path = TRAIN_DATA_PATH,
    test_path: Path = TEST_DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load previously split train and test CSVs."""
    train_df = normalize_columns(pd.read_csv(train_path))
    test_df = normalize_columns(pd.read_csv(test_path))
    return train_df, test_df


def main() -> None:
    raw_path = download_dataset()
    full_df = load_raw_data(raw_path)
    train_df, test_df = create_train_test_split(raw_path=raw_path)

    print("\nDataset split summary:")
    for label, frame in [("Full", full_df), ("Train", train_df), ("Test", test_df)]:
        n_rows = len(frame)
        n_pos = int(frame[TARGET_COL].sum())
        rate = frame[TARGET_COL].mean()
        print(f"  {label:5s}: {n_rows:7,d} rows | defaults: {n_pos:6,d} ({rate:.4%})")


if __name__ == "__main__":
    main()
