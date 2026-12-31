"""Stage 6: 120-day operational churn labels for the Stage 5 snapshot population.

Label convention
----------------
For a snapshot S with outcome horizon T = 120 calendar days:

- Outcome interval: (S, S + 120 days].
- ``churn_120d = 1`` when the customer has no qualifying merchandise purchase
  in that interval (operational inactivity).
- ``churn_120d = 0`` when the customer has at least one qualifying merchandise
  purchase in that interval.

Qualifying purchases are valid, deduplicated, positive merchandise lines using
the same eleven-code exclusion as Stage 5, including ADJUST2.  A transaction
exactly at S is excluded; a transaction on the snapshot date after midnight is
future activity; a transaction exactly at S + 120 days is included.

This module creates a separate label dataset.  It does not modify the Stage 5
feature table, train models, select features, tune thresholds, or create
predictions.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from feature_engineering import SPECIAL_CODES, load_clean_basis, split_merchandise

REPO_ROOT = Path(__file__).resolve().parent.parent

OUTCOME_HORIZON_DAYS = 120
LABEL_COLUMN = "churn_120d"
KEY_COLUMNS = ["customer_id", "snapshot_timestamp"]
METADATA_COLUMNS = [
    "customer_id",
    "snapshot_timestamp",
    "split",
    "p4_eligible",
    "p3_eligible",
]
LABEL_COLUMNS = METADATA_COLUMNS + [LABEL_COLUMN]


def _validate_features(features: pd.DataFrame) -> None:
    required = set(METADATA_COLUMNS)
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"Feature table is missing required columns: {sorted(missing)}")
    if features.empty:
        return
    if features[KEY_COLUMNS].isna().any().any():
        raise ValueError("Feature table contains null customer_id/snapshot_timestamp values")
    if features.duplicated(KEY_COLUMNS).any():
        raise ValueError("Feature table contains duplicate customer-snapshot keys")
    snapshots = features["snapshot_timestamp"]
    if snapshots.isna().any():
        raise ValueError("Feature table contains null snapshot timestamps")
    if not (snapshots.dt.normalize() == snapshots).all():
        raise ValueError("All snapshot timestamps must be midnight (normalized)")


def _validate_merch(merch: pd.DataFrame) -> None:
    required = {"Customer ID", "InvoiceDate", "StockCode"}
    missing = required - set(merch.columns)
    if missing:
        raise ValueError(f"Merchandise basis is missing columns: {sorted(missing)}")
    if merch["InvoiceDate"].isna().any():
        raise ValueError("Merchandise basis contains null InvoiceDate values")


def validate_outcome_windows(
    features: pd.DataFrame,
    merch: pd.DataFrame,
    horizon_days: int = OUTCOME_HORIZON_DAYS,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Return (latest S, latest S+horizon, latest available merchandise date).

    Raise if the latest outcome endpoint is not observable in the merchandise
    basis.
    """
    _validate_features(features)
    _validate_merch(merch)
    if features.empty:
        raise ValueError("Cannot validate outcome windows for an empty feature table")
    latest_s = features["snapshot_timestamp"].max()
    latest_endpoint = latest_s + pd.Timedelta(days=horizon_days)
    latest_available = merch["InvoiceDate"].max()
    if pd.isna(latest_available):
        raise ValueError("Merchandise basis has no transaction dates")
    if latest_endpoint > latest_available:
        raise ValueError(
            "Incomplete outcome window: latest snapshot "
            f"{latest_s.date()} + {horizon_days} days = {latest_endpoint.date()} "
            f"exceeds merchandise date range ending {latest_available.date()}"
        )
    return latest_s, latest_endpoint, latest_available


def build_churn_labels(
    features: pd.DataFrame,
    merch: pd.DataFrame,
    horizon_days: int = OUTCOME_HORIZON_DAYS,
) -> pd.DataFrame:
    """Construct one binary 120-day churn label per Stage 5 snapshot row.

    The input feature table is treated as immutable.  The output contains only
    key/metadata columns and ``churn_120d``; it does not include raw future
    transactions or Stage 5 feature values.
    """
    _validate_features(features)
    _validate_merch(merch)
    validate_outcome_windows(features, merch, horizon_days)

    # Defensive: the caller should pass the merchandise-only basis, but never
    # allow special-code activity to create or prevent a purchase.
    merch = merch[~merch["StockCode"].isin(SPECIAL_CODES)].copy()

    frames = []
    for snapshot, group in features.groupby("snapshot_timestamp", sort=True):
        S = pd.Timestamp(snapshot)
        outcome_end = S + pd.Timedelta(days=horizon_days)
        outcome = merch[
            (merch["InvoiceDate"] > S)
            & (merch["InvoiceDate"] <= outcome_end)
        ]
        buyers = set(outcome["Customer ID"].unique())

        out = group[METADATA_COLUMNS].copy()
        # 1 = no qualifying purchase, 0 = at least one qualifying purchase.
        out[LABEL_COLUMN] = (~out["customer_id"].isin(buyers)).astype("int8")
        frames.append(out)

    labels = pd.concat(frames, ignore_index=True)
    labels = labels.sort_values(KEY_COLUMNS).reset_index(drop=True)
    validate_churn_labels(labels, features, merch, horizon_days)
    return labels


def validate_churn_labels(
    labels: pd.DataFrame,
    features: pd.DataFrame,
    merch: pd.DataFrame | None = None,
    horizon_days: int = OUTCOME_HORIZON_DAYS,
) -> None:
    """Validate one-to-one keys, binary labels, flags, splits, and completeness."""
    missing = set(LABEL_COLUMNS) - set(labels.columns)
    if missing:
        raise ValueError(f"Label dataset is missing columns: {sorted(missing)}")
    if labels.duplicated(KEY_COLUMNS).any():
        raise ValueError("Label dataset contains duplicate customer-snapshot keys")
    if len(labels) != len(features):
        raise ValueError(
            f"Label/features row count mismatch: {len(labels)} != {len(features)}"
        )

    merged = features[KEY_COLUMNS + METADATA_COLUMNS[2:]].merge(
        labels[KEY_COLUMNS + METADATA_COLUMNS[2:]],
        on=KEY_COLUMNS,
        how="outer",
        suffixes=("_feature", "_label"),
        indicator=True,
    )
    if not (merged["_merge"] == "both").all():
        raise ValueError("Label dataset does not exactly match Stage 5 keys")
    for column in METADATA_COLUMNS[2:]:
        if not (
            merged[f"{column}_feature"] == merged[f"{column}_label"]
        ).all():
            raise ValueError(f"Label dataset changed {column} relative to Stage 5")

    if labels[LABEL_COLUMN].isna().any():
        raise ValueError("Label dataset contains null churn values")
    if not labels[LABEL_COLUMN].isin([0, 1]).all():
        raise ValueError("churn_120d must be binary (0 or 1)")
    if not labels.loc[labels["p4_eligible"], "p3_eligible"].all():
        raise ValueError("p4_eligible must imply p3_eligible")

    if merch is not None:
        validate_outcome_windows(features, merch, horizon_days)


def _main(
    raw_dir: str,
    features_path: str,
    out_path: str,
) -> None:
    features = pd.read_csv(
        features_path,
        parse_dates=["snapshot_timestamp", "window_start_180"],
    )
    basis = load_clean_basis(raw_dir)
    merch = split_merchandise(basis)
    labels = build_churn_labels(features, merch)
    validate_churn_labels(labels, features, merch)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    labels.to_csv(out_path, index=False)

    print(f"Stage 5 feature rows: {len(features):,}")
    print(f"Label rows: {len(labels):,}")
    print(f"Unique customers: {labels['customer_id'].nunique():,}")
    print(f"Latest snapshot: {features['snapshot_timestamp'].max().date()}")
    print(
        "Latest outcome endpoint: "
        f"{features['snapshot_timestamp'].max().date()} + 120 days = "
        f"{(features['snapshot_timestamp'].max() + pd.Timedelta(days=120)).date()}"
    )
    print(f"Latest merchandise date: {merch['InvoiceDate'].max().date()}")
    print("\nOverall labels:")
    print(labels[LABEL_COLUMN].value_counts().sort_index().to_string())
    print(f"Churn rate: {labels[LABEL_COLUMN].mean():.6f}")
    print("\nBy split:")
    print(
        labels.groupby("split")[LABEL_COLUMN]
        .agg(["size", "sum", "mean"])
        .to_string()
    )
    print("\nBy P4/P3 cohort:")
    print(
        labels.groupby(["p4_eligible", "p3_eligible"])[LABEL_COLUMN]
        .agg(["size", "sum", "mean"])
        .to_string()
    )
    print(f"\nWrote labels to: {out_path}")


if __name__ == "__main__":
    _main(
        raw_dir=str(REPO_ROOT / "data" / "raw"),
        features_path=str(REPO_ROOT / "data" / "processed" / "customer_snapshot_features.csv"),
        out_path=str(REPO_ROOT / "data" / "processed" / "churn_labels_120d.csv"),
    )