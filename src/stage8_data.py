"""Stage 8 data contract, folds, and temporal-boundary assertions.

This module reads the approved Stage 5 feature table and Stage 6 label table,
validates their one-to-one join, and exposes the P4 cohort and B1-B4 / final
splits.  It does not modify either approved output.
"""

from __future__ import annotations

import hashlib
import os
from typing import Iterable

import pandas as pd

from feature_engineering import FEATURE_COLUMNS

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "customer_snapshot_features.csv")
LABEL_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "churn_labels_120d.csv")

KEY_COLUMNS = ["customer_id", "snapshot_timestamp"]
METADATA_COLUMNS = ["customer_id", "snapshot_timestamp", "split", "p4_eligible", "p3_eligible"]
LABEL_COLUMN = "churn_120d"
WINDOW_START_COLUMN = "window_start_180"
REQUIRED_FEATURE_COLUMNS = METADATA_COLUMNS + [WINDOW_START_COLUMN, *FEATURE_COLUMNS]
REQUIRED_LABEL_COLUMNS = METADATA_COLUMNS + [LABEL_COLUMN]

TRAIN_START = pd.Timestamp("2010-05-01")
TRAIN_END = pd.Timestamp("2010-12-01")
EMBARGO_START = pd.Timestamp("2011-01-01")
EMBARGO_END = pd.Timestamp("2011-04-01")
TEST_START = pd.Timestamp("2011-05-01")
TEST_END = pd.Timestamp("2011-08-01")
HORIZON = pd.Timedelta(days=120)
FINAL_TEST_ENDPOINT = TEST_END + HORIZON  # 2011-11-29

B_FOLDS: dict[str, dict[str, list[pd.Timestamp]]] = {
    "B1": {"train": [pd.Timestamp("2010-05-01")], "valid": [pd.Timestamp("2010-09-01")]},
    "B2": {
        "train": [pd.Timestamp("2010-05-01"), pd.Timestamp("2010-06-01")],
        "valid": [pd.Timestamp("2010-10-01")],
    },
    "B3": {
        "train": [pd.Timestamp("2010-05-01"), pd.Timestamp("2010-06-01"), pd.Timestamp("2010-07-01")],
        "valid": [pd.Timestamp("2010-11-01")],
    },
    "B4": {
        "train": [
            pd.Timestamp("2010-05-01"),
            pd.Timestamp("2010-06-01"),
            pd.Timestamp("2010-07-01"),
            pd.Timestamp("2010-08-01"),
        ],
        "valid": [pd.Timestamp("2010-12-01")],
    },
}

EXPECTED_ROWS = 63_932
EXPECTED_CUSTOMERS = 5_117
EXPECTED_P4_ROWS = 24_637
EXPECTED_P4_CUSTOMERS = 3_146
EXPECTED_P4_CHURN = 7_071
EXPECTED_P3_ROWS = 47_594
EXPECTED_SPLIT_ROWS = {"train": 26_189, "purged": 17_905, "test": 19_838}
EXPECTED_P4_SPLIT_ROWS = {"train": 11_999, "purged": 7_067, "test": 5_571}
EXPECTED_P4_CHURN_BY_SPLIT = {"train": 3_178, "purged": 2_593, "test": 1_300}


def _require_columns(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_hashes() -> dict[str, str]:
    return {"features": sha256_file(FEATURE_PATH), "labels": sha256_file(LABEL_PATH)}


def load_stage8_data() -> pd.DataFrame:
    """Load and validate the one-to-one Stage 5/6 join.

    Returns a frame with exactly one row per customer-snapshot key and the
    columns: customer_id, snapshot_timestamp, split, p4_eligible, p3_eligible,
    the nine Stage 5 features, and churn_120d.
    """
    features = pd.read_csv(FEATURE_PATH, parse_dates=["snapshot_timestamp", "window_start_180"])
    labels = pd.read_csv(LABEL_PATH, parse_dates=["snapshot_timestamp"])

    _require_columns(features, REQUIRED_FEATURE_COLUMNS, "Stage 5 feature table")
    _require_columns(labels, REQUIRED_LABEL_COLUMNS, "Stage 6 label table")

    if features.duplicated(KEY_COLUMNS).any():
        raise ValueError("Stage 5 feature table contains duplicate customer-snapshot keys")
    if labels.duplicated(KEY_COLUMNS).any():
        raise ValueError("Stage 6 label table contains duplicate customer-snapshot keys")

    merged = features.merge(
        labels,
        on=KEY_COLUMNS,
        how="outer",
        suffixes=("_f", "_l"),
        indicator=True,
        validate="one_to_one",
    )
    if not (merged["_merge"] == "both").all():
        counts = merged["_merge"].value_counts().to_dict()
        raise ValueError(f"Stage 5/6 join is not one-to-one/complete: {counts}")

    for column in ["split", "p4_eligible", "p3_eligible"]:
        left = merged[f"{column}_f"]
        right = merged[f"{column}_l"]
        if not left.equals(right):
            raise ValueError(f"Stage 5/6 metadata mismatch in {column!r}")

    merged = merged.drop(columns=["_merge"])
    for column in ["split", "p4_eligible", "p3_eligible"]:
        merged = merged.drop(columns=[f"{column}_l"]).rename(columns={f"{column}_f": column})

    merged = merged[REQUIRED_FEATURE_COLUMNS + [LABEL_COLUMN]].copy()
    merged["snapshot_timestamp"] = pd.to_datetime(merged["snapshot_timestamp"])
    merged["window_start_180"] = pd.to_datetime(merged["window_start_180"])
    merged["churn_120d"] = merged["churn_120d"].astype("int64")
    return merged


def validate_stage8_data(df: pd.DataFrame) -> None:
    """Validate the full 63,932-row Stage 5/6 population."""
    _require_columns(df, REQUIRED_FEATURE_COLUMNS, "Stage 8 combined data")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} rows, found {len(df):,}")
    if df["customer_id"].nunique() != EXPECTED_CUSTOMERS:
        raise ValueError(
            f"Expected {EXPECTED_CUSTOMERS:,} customers, found {df['customer_id'].nunique():,}"
        )
    if df.duplicated(KEY_COLUMNS).any():
        raise ValueError("Combined data contains duplicate customer-snapshot keys")
    if df[KEY_COLUMNS].isna().any().any():
        raise ValueError("Combined data contains null key values")
    if not set(df[LABEL_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("churn_120d must be binary")
    if df["p4_eligible"].dtype != bool or df["p3_eligible"].dtype != bool:
        raise ValueError("Eligibility flags must be boolean")
    if not (df.loc[df["p4_eligible"], "p3_eligible"]).all():
        raise ValueError("P4 eligibility must imply P3 eligibility")
    if not df["snapshot_timestamp"].dt.normalize().eq(df["snapshot_timestamp"]).all():
        raise ValueError("Snapshot timestamps must be midnight-normalized")

    split_counts = df["split"].value_counts().to_dict()
    for split, expected in EXPECTED_SPLIT_ROWS.items():
        if int(split_counts.get(split, 0)) != expected:
            raise ValueError(f"Split {split!r} expected {expected:,} rows, found {int(split_counts.get(split, 0)):,}")

    p4 = df[df["p4_eligible"]]
    if len(p4) != EXPECTED_P4_ROWS:
        raise ValueError(f"Expected {EXPECTED_P4_ROWS:,} P4 rows, found {len(p4):,}")
    if p4["customer_id"].nunique() != EXPECTED_P4_CUSTOMERS:
        raise ValueError(
            f"Expected {EXPECTED_P4_CUSTOMERS:,} P4 customers, found {p4['customer_id'].nunique():,}"
        )
    if int(p4[LABEL_COLUMN].sum()) != EXPECTED_P4_CHURN:
        raise ValueError(
            f"Expected {EXPECTED_P4_CHURN:,} P4 churn rows, found {int(p4[LABEL_COLUMN].sum()):,}"
        )
    if len(df[df["p3_eligible"]]) != EXPECTED_P3_ROWS:
        raise ValueError(f"Expected {EXPECTED_P3_ROWS:,} P3 rows, found {int(df['p3_eligible'].sum()):,}")

    p4_split = p4["split"].value_counts().to_dict()
    for split, expected in EXPECTED_P4_SPLIT_ROWS.items():
        if int(p4_split.get(split, 0)) != expected:
            raise ValueError(f"P4 split {split!r} expected {expected:,} rows, found {int(p4_split.get(split, 0)):,}")
    for split, expected in EXPECTED_P4_CHURN_BY_SPLIT.items():
        observed = int(p4.loc[p4["split"] == split, LABEL_COLUMN].sum())
        if observed != expected:
            raise ValueError(f"P4 split {split!r} expected {expected:,} churn, found {observed:,}")

    latest_snapshot = df["snapshot_timestamp"].max()
    if latest_snapshot != pd.Timestamp("2011-08-01"):
        raise ValueError(f"Unexpected latest snapshot: {latest_snapshot.date()}")
    if latest_snapshot + HORIZON != FINAL_TEST_ENDPOINT:
        raise ValueError(
            f"Unexpected latest label endpoint: {(latest_snapshot + HORIZON).date()}"
        )

    # Structural missingness is allowed only for the all-row/P3 features.
    allowed_missing = {"avg_invoice_value_180", "median_gap_days"}
    actual_missing = set(df.columns[df.isna().any()]) - {"window_start_180"}
    unexpected = actual_missing - allowed_missing
    if unexpected:
        raise ValueError(f"Unexpected missing feature columns: {sorted(unexpected)}")

    # P4 is complete by construction.
    if p4[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("P4 cohort must have zero missing values in all nine features")


def p4_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return the P4 cohort with the nine-feature completeness assertion."""
    out = df[df["p4_eligible"]].copy()
    if out.empty:
        raise ValueError("P4 cohort is empty")
    if out[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("P4 cohort contains missing approved features; refusing to impute")
    return out.sort_values(KEY_COLUMNS).reset_index(drop=True)


def _snapshots(df: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(pd.Timestamp(value) for value in df["snapshot_timestamp"].unique())


def fold_frames(df: pd.DataFrame, fold: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, validation) P4 frames for a B1-B4 fold.

    Only observations with ``p4_eligible == True`` are eligible for model
    selection.  P3-only rows are excluded from every fold.
    """
    if fold not in B_FOLDS:
        raise ValueError(f"Unknown fold {fold!r}; expected one of {sorted(B_FOLDS)}")
    spec = B_FOLDS[fold]
    train_snapshots = set(spec["train"])
    valid_snapshots = set(spec["valid"])
    if train_snapshots & valid_snapshots:
        raise ValueError(f"Fold {fold} has overlapping train/validation snapshots")
    p4 = df[df["p4_eligible"]]
    train = p4[p4["snapshot_timestamp"].isin(train_snapshots)].copy()
    valid = p4[p4["snapshot_timestamp"].isin(valid_snapshots)].copy()
    if train.empty or valid.empty:
        raise ValueError(f"Fold {fold} produced an empty train or validation frame")
    return train.sort_values(KEY_COLUMNS).reset_index(drop=True), valid.sort_values(KEY_COLUMNS).reset_index(drop=True)


def final_frames(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (C train, embargo, test) P4 frames."""
    p4 = df[df["p4_eligible"]].copy()
    train = p4[p4["snapshot_timestamp"].between(TRAIN_START, TRAIN_END)].copy()
    embargo = p4[p4["snapshot_timestamp"].between(EMBARGO_START, EMBARGO_END)].copy()
    test = p4[p4["snapshot_timestamp"].between(TEST_START, TEST_END)].copy()
    if train.empty or embargo.empty or test.empty:
        raise ValueError("Final C train/embargo/test split produced an empty frame")
    if set(train["snapshot_timestamp"]) & set(embargo["snapshot_timestamp"]):
        raise ValueError("C train and embargo overlap")
    if set(embargo["snapshot_timestamp"]) & set(test["snapshot_timestamp"]):
        raise ValueError("Embargo and test overlap")
    return (
        train.sort_values(KEY_COLUMNS).reset_index(drop=True),
        embargo.sort_values(KEY_COLUMNS).reset_index(drop=True),
        test.sort_values(KEY_COLUMNS).reset_index(drop=True),
    )


def assert_temporal_boundaries(df: pd.DataFrame) -> None:
    """Assert every B fold and the C final split respects the 120-day purge."""
    p4 = df[df["p4_eligible"]]
    for fold, spec in B_FOLDS.items():
        train = p4[p4["snapshot_timestamp"].isin(spec["train"])]
        valid = p4[p4["snapshot_timestamp"].isin(spec["valid"])]
        if train.empty or valid.empty:
            raise ValueError(f"Fold {fold} has empty P4 train or validation data")
        last_train = train["snapshot_timestamp"].max()
        first_valid = valid["snapshot_timestamp"].min()
        if last_train + HORIZON >= first_valid:
            raise ValueError(
                f"Fold {fold}: last train outcome {(last_train + HORIZON).date()} "
                f"is not strictly before validation origin {first_valid.date()}"
            )
        if valid["snapshot_timestamp"].max() + HORIZON >= pd.Timestamp("2011-05-01"):
            raise ValueError(f"Fold {fold}: validation outcome overlaps the final test period")

    train, embargo, test = final_frames(df)
    if train["snapshot_timestamp"].max() + HORIZON >= TEST_START:
        raise ValueError(
            "C final train outcome overlaps the final test prediction period: "
            f"{train['snapshot_timestamp'].max().date()} + 120 = "
            f"{(train['snapshot_timestamp'].max() + HORIZON).date()}"
        )
    if set(embargo["snapshot_timestamp"]) & set(test["snapshot_timestamp"]):
        raise ValueError("Embargo and test snapshots overlap")
    if set(train["snapshot_timestamp"]) & set(embargo["snapshot_timestamp"]):
        raise ValueError("C train and embargo snapshots overlap")


def cohort_counts(df: pd.DataFrame) -> dict[str, int]:
    p4 = df[df["p4_eligible"]]
    return {
        "rows": int(len(df)),
        "customers": int(df["customer_id"].nunique()),
        "p4_rows": int(len(p4)),
        "p4_customers": int(p4["customer_id"].nunique()),
        "p4_churn": int(p4[LABEL_COLUMN].sum()),
        "p3_rows": int(df["p3_eligible"].sum()),
    }