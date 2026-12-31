"""Stage 10 customer risk and historical-value intelligence.

The module consumes the approved Stage 9 final-test predictions and approved
Stage 5/6 data.  It does not refit, score, calibrate, or rerun the holdout.
Historical revenue is reconstructed from the approved Stage 5 cleaned
merchandise basis; it is not customer lifetime value, future value, profit or
contribution margin.
"""

from __future__ import annotations

import json
import os
from typing import Iterable

import numpy as np
import pandas as pd

import stage8_data as s8
from feature_engineering import load_clean_basis, split_merchandise, SPECIAL_CODES

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "customer_snapshot_features.csv")
LABEL_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "churn_labels_120d.csv")
PREDICTIONS_PATH = os.path.join(PROJECT_ROOT, "outputs", "stage9", "final_test_predictions.csv")
RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage10")

TRAIN_SNAPSHOTS = [pd.Timestamp(f"2010-{m:02d}-01") for m in range(5, 13)]
TEST_SNAPSHOTS = [pd.Timestamp(f"2011-{m:02d}-01") for m in range(5, 9)]
TOP_CAPACITY = 0.20
HISTORICAL_WINDOW_DAYS = 180


def _require_columns(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = pd.read_csv(FEATURE_PATH, parse_dates=["snapshot_timestamp", "window_start_180"])
    labels = pd.read_csv(LABEL_PATH, parse_dates=["snapshot_timestamp"])
    predictions = pd.read_csv(PREDICTIONS_PATH, parse_dates=["snapshot_timestamp"])
    _require_columns(features, ["customer_id", "snapshot_timestamp", "p4_eligible", "revenue_180"], "feature table")
    _require_columns(labels, ["customer_id", "snapshot_timestamp", "churn_120d"], "label table")
    _require_columns(predictions, ["customer_id", "snapshot_timestamp", "predicted_probability", "top20_selected"], "prediction table")
    if features.duplicated(["customer_id", "snapshot_timestamp"]).any():
        raise ValueError("Feature table contains duplicate customer-snapshot keys")
    if labels.duplicated(["customer_id", "snapshot_timestamp"]).any():
        raise ValueError("Label table contains duplicate customer-snapshot keys")
    if predictions.duplicated(["customer_id", "snapshot_timestamp"]).any():
        raise ValueError("Prediction table contains duplicate customer-snapshot keys")
    return features, labels, predictions


def validate_prediction_population(predictions: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    expected_snapshots = set(TEST_SNAPSHOTS)
    observed_snapshots = set(pd.Timestamp(x).normalize() for x in predictions["snapshot_timestamp"])
    if observed_snapshots != expected_snapshots:
        raise ValueError(f"Prediction snapshots {sorted(observed_snapshots)} != expected {sorted(expected_snapshots)}")
    if len(predictions) != 5571:
        raise ValueError(f"Expected 5,571 prediction rows, found {len(predictions):,}")
    feature_test = features[
        (features["snapshot_timestamp"].isin(TEST_SNAPSHOTS)) & (features["p4_eligible"])
    ]
    if len(feature_test) != len(predictions):
        raise ValueError("Prediction population does not reconcile with P4 test feature population")
    keys = ["customer_id", "snapshot_timestamp"]
    merged = predictions.merge(feature_test[keys], on=keys, how="outer", indicator=True, validate="one_to_one")
    if not (merged["_merge"] == "both").all():
        raise ValueError(f"Prediction/feature population mismatch: {merged['_merge'].value_counts().to_dict()}")
    return predictions.copy()


def reconstruct_historical_revenue(raw_dir: str, snapshots: Iterable[pd.Timestamp]) -> pd.DataFrame:
    basis = load_clean_basis(raw_dir)
    merch = split_merchandise(basis)
    frames = []
    for snapshot in snapshots:
        S = pd.Timestamp(snapshot).normalize()
        start = S - pd.Timedelta(days=HISTORICAL_WINDOW_DAYS)
        window = merch[(merch["InvoiceDate"] >= start) & (merch["InvoiceDate"] < S)]
        if window.empty:
            revenue = pd.DataFrame(columns=["customer_id", "snapshot_timestamp", "historical_revenue_180"])
        else:
            revenue = (
                window.groupby("Customer ID", as_index=False)["line_revenue"]
                .sum()
                .rename(columns={"Customer ID": "customer_id", "line_revenue": "historical_revenue_180"})
            )
            revenue["snapshot_timestamp"] = S
        frames.append(revenue)
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["customer_id", "snapshot_timestamp", "historical_revenue_180"]
    )
    result["customer_id"] = result["customer_id"].astype("int64")
    result["snapshot_timestamp"] = pd.to_datetime(result["snapshot_timestamp"])
    result["historical_revenue_180"] = result["historical_revenue_180"].astype("float64")
    if result.duplicated(["customer_id", "snapshot_timestamp"]).any():
        raise ValueError("Reconstructed revenue contains duplicate customer-snapshot keys")
    return result.sort_values(["snapshot_timestamp", "customer_id"]).reset_index(drop=True)


def validate_revenue_reconstruction(features: pd.DataFrame, revenue: pd.DataFrame) -> None:
    reconstructed_snapshots = set(revenue["snapshot_timestamp"])
    p4 = features[features["p4_eligible"] & features["snapshot_timestamp"].isin(reconstructed_snapshots)].copy()
    joined = p4.merge(revenue, on=["customer_id", "snapshot_timestamp"], how="left", validate="one_to_one")
    if joined["historical_revenue_180"].isna().any():
        missing = int(joined["historical_revenue_180"].isna().sum())
        raise ValueError(f"Missing reconstructed revenue for {missing} P4 observations")
    expected = np.expm1(joined["revenue_180"].to_numpy(dtype=float))
    actual = joined["historical_revenue_180"].to_numpy(dtype=float)
    if not np.allclose(actual, expected, rtol=1e-9, atol=1e-6):
        max_diff = float(np.max(np.abs(actual - expected)))
        raise ValueError(f"Reconstructed revenue does not reconcile with Stage 5 revenue_180; max diff {max_diff}")
    if (actual <= 0).any():
        raise ValueError("P4 historical revenue must be strictly positive")


def risk_classification(predictions: pd.DataFrame) -> pd.DataFrame:
    out = predictions.copy()
    out["risk_rank"] = 0
    out["risk_category"] = ""
    for snapshot, group in out.groupby("snapshot_timestamp", sort=True):
        ordered = group.sort_values(["predicted_probability", "customer_id"], ascending=[False, True])
        k = int(np.ceil(TOP_CAPACITY * len(ordered)))
        selected_index = ordered.iloc[:k].index
        out.loc[selected_index, "risk_rank"] = np.arange(1, k + 1)
        out.loc[selected_index, "risk_category"] = "higher_risk"
        remainder = ordered.iloc[k:].index
        out.loc[remainder, "risk_rank"] = np.arange(k + 1, len(ordered) + 1)
        out.loc[remainder, "risk_category"] = "lower_risk"
    if out["risk_category"].eq("").any():
        raise ValueError("Risk classification left unassigned observations")
    if set(out["risk_category"].unique()) != {"higher_risk", "lower_risk"}:
        raise ValueError("Unexpected risk categories")
    return out


def value_threshold(train_revenue: pd.Series) -> float:
    if train_revenue.empty:
        raise ValueError("Training revenue series is empty")
    return float(train_revenue.median())


def value_classification(revenue: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = revenue.copy()
    # Equality is assigned to the higher-value group by predeclared rule.
    out["historical_value_category"] = np.where(
        out["historical_revenue_180"] >= threshold, "higher_value", "lower_value"
    )
    return out


def four_segments(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["customer_segment"] = (
        out["risk_category"].str.replace("_", " ", regex=False).str.title()
        + " / "
        + out["historical_value_category"].str.replace("_", " ", regex=False).str.title()
    )
    # Normalize to the required canonical labels.
    mapping = {
        "Higher Risk / Higher Value": "higher_risk_higher_value",
        "Higher Risk / Lower Value": "higher_risk_lower_value",
        "Lower Risk / Higher Value": "lower_risk_higher_value",
        "Lower Risk / Lower Value": "lower_risk_lower_value",
    }
    out["customer_segment"] = out["customer_segment"].map(mapping)
    if out["customer_segment"].isna().any():
        raise ValueError("Segment mapping failed")
    return out


def build_stage10(features: pd.DataFrame, labels: pd.DataFrame, predictions: pd.DataFrame, raw_dir: str = RAW_DIR) -> dict[str, object]:
    predictions = validate_prediction_population(predictions, features)
    predictions = predictions.drop(columns=["churn_120d"], errors="ignore")
    # Risk classification uses only predictions and snapshot membership.
    risk = risk_classification(predictions)

    all_snapshots = TRAIN_SNAPSHOTS + TEST_SNAPSHOTS
    revenue = reconstruct_historical_revenue(raw_dir, all_snapshots)
    validate_revenue_reconstruction(features, revenue)

    # Training-derived frozen threshold from P4 training observations only.
    stage_data = s8.load_stage8_data()
    train_p4 = s8.p4_data(stage_data)
    train_p4 = train_p4[train_p4["snapshot_timestamp"].isin(TRAIN_SNAPSHOTS)]
    train_revenue = train_p4.merge(revenue, on=["customer_id", "snapshot_timestamp"], how="left", validate="one_to_one")
    if train_revenue["historical_revenue_180"].isna().any():
        raise ValueError("Missing reconstructed revenue for P4 training observations")
    threshold = value_threshold(train_revenue["historical_revenue_180"])

    test_revenue = revenue[revenue["snapshot_timestamp"].isin(TEST_SNAPSHOTS)].copy()
    test_features = features[
        (features["snapshot_timestamp"].isin(TEST_SNAPSHOTS)) & (features["p4_eligible"])
    ].copy()

    # Join risk predictions to reconstructed revenue and selected historical features.
    base = risk.merge(test_revenue, on=["customer_id", "snapshot_timestamp"], how="inner", validate="one_to_one")
    base = base.merge(
        test_features[
            [
                "customer_id",
                "snapshot_timestamp",
                "recency_days",
                "freq_dates_180",
                "invoices_180",
                "product_breadth_180",
                "tenure_days",
                "revenue_180",
            ]
        ],
        on=["customer_id", "snapshot_timestamp"],
        how="left",
        validate="one_to_one",
    )
    if base["historical_revenue_180"].isna().any():
        raise ValueError("Missing reconstructed revenue for final-test observations")
    base = value_classification(base, threshold)
    base = four_segments(base)

    # Retrospective labels are joined only after segmentation, for aggregate reporting.
    labels_test = labels[
        (labels["snapshot_timestamp"].isin(TEST_SNAPSHOTS)) & (labels["p4_eligible"])
    ][["customer_id", "snapshot_timestamp", "churn_120d"]]
    retrospective = base.merge(labels_test, on=["customer_id", "snapshot_timestamp"], how="left", validate="one_to_one")
    if retrospective["churn_120d"].isna().any():
        raise ValueError("Missing retrospective label for a final-test observation")

    # Customer-level decision output excludes future outcome labels.
    customer_output = base[
        [
            "customer_id",
            "snapshot_timestamp",
            "predicted_probability",
            "risk_rank",
            "risk_category",
            "historical_revenue_180",
            "historical_value_category",
            "customer_segment",
            "recency_days",
            "freq_dates_180",
            "invoices_180",
            "product_breadth_180",
            "tenure_days",
        ]
    ].copy()
    customer_output = customer_output.rename(columns={"predicted_probability": "risk_score"})

    # Segment summary.
    segment_rows = []
    for segment, group in base.groupby("customer_segment", sort=True):
        rev = group["historical_revenue_180"]
        segment_rows.append(
            {
                "customer_segment": segment,
                "observations": int(len(group)),
                "percentage": float(len(group) / len(base)),
                "customers": int(group["customer_id"].nunique()),
                "historical_revenue_total": float(rev.sum()),
                "historical_revenue_median": float(rev.median()),
                "historical_revenue_mean": float(rev.mean()),
                "risk_score_median": float(group["predicted_probability"].median()),
                "risk_score_mean": float(group["predicted_probability"].mean()),
            }
        )
    segment_summary = pd.DataFrame(segment_rows).sort_values("customer_segment").reset_index(drop=True)

    risk_rows = []
    for category, group in base.groupby("risk_category", sort=True):
        rev = group["historical_revenue_180"]
        risk_rows.append(
            {
                "risk_category": category,
                "observations": int(len(group)),
                "percentage": float(len(group) / len(base)),
                "historical_revenue_median": float(rev.median()),
                "historical_revenue_mean": float(rev.mean()),
                "risk_score_median": float(group["predicted_probability"].median()),
            }
        )
    risk_summary = pd.DataFrame(risk_rows).sort_values("risk_category").reset_index(drop=True)

    # Retrospective aggregate segment metrics (labels joined after segmentation).
    retro_rows = []
    for segment, group in retrospective.groupby("customer_segment", sort=True):
        y = group["churn_120d"].to_numpy(dtype=int)
        retro_rows.append(
            {
                "customer_segment": segment,
                "observations": int(len(group)),
                "churn_count": int(y.sum()),
                "non_churn_count": int((y == 0).sum()),
                "observed_churn_rate": float(y.mean()) if len(y) else float("nan"),
            }
        )
    retrospective_summary = pd.DataFrame(retro_rows).sort_values("customer_segment").reset_index(drop=True)

    value_summary = {
        "threshold_source": "median reconstructed 180-day historical merchandise revenue among approved P4 training observations (May-December 2010)",
        "training_population": int(len(train_revenue)),
        "training_customers": int(train_revenue["customer_id"].nunique()),
        "median_threshold": threshold,
        "higher_value_observations_training": int((train_revenue["historical_revenue_180"] >= threshold).sum()),
        "lower_value_observations_training": int((train_revenue["historical_revenue_180"] < threshold).sum()),
        "equality_rule": "revenue equal to threshold is assigned to higher_value",
        "currency": "GBP (raw invoice Price * Quantity, merchandise only)",
        "revenue_definition": "sum of qualifying merchandise line revenue in [S-180 days, S)",
    }

    report = {
        "stage": "10B",
        "analytical_population": "approved Stage 9 P4 final-test predictions, May-August 2011",
        "observations": int(len(base)),
        "customers": int(base["customer_id"].nunique()),
        "snapshots": sorted(base["snapshot_timestamp"].dt.strftime("%Y-%m-%d").unique().tolist()),
        "risk_classification": {
            "method": "top 20% of predicted_probability within each snapshot; tie-break customer_id ascending; ceiling capacity",
            "higher_risk_observations": int((base["risk_category"] == "higher_risk").sum()),
            "lower_risk_observations": int((base["risk_category"] == "lower_risk").sum()),
        },
        "value_threshold": value_summary,
        "segments": segment_summary.to_dict(orient="records"),
        "risk_summary": risk_summary.to_dict(orient="records"),
        "retrospective_segments": retrospective_summary.to_dict(orient="records"),
        "historical_revenue_reconciliation_max_abs_diff": float(
            np.max(np.abs(np.expm1(test_features.merge(revenue, on=["customer_id", "snapshot_timestamp"])["revenue_180"]) - test_features.merge(revenue, on=["customer_id", "snapshot_timestamp"])["historical_revenue_180"]))
        ),
        "notes": [
            "risk_score is the uncalibrated Stage 9 ranking score; it is not a reliable individual churn probability.",
            "historical_revenue_180 is historical merchandise revenue only, not lifetime value, future value, profit or contribution margin.",
            "retrospective churn labels were joined only after segmentation and are used only for aggregate evaluation.",
        ],
    }
    return {
        "customer_output": customer_output,
        "segment_summary": segment_summary,
        "risk_summary": risk_summary,
        "retrospective_summary": retrospective_summary,
        "value_summary": value_summary,
        "report": report,
    }


def write_outputs(result: dict[str, object], output_dir: str = OUTPUT_DIR) -> None:
    os.makedirs(output_dir, exist_ok=True)
    result["customer_output"].to_csv(os.path.join(output_dir, "customer_risk_value.csv"), index=False)
    result["segment_summary"].to_csv(os.path.join(output_dir, "segment_summary.csv"), index=False)
    result["risk_summary"].to_csv(os.path.join(output_dir, "risk_summary.csv"), index=False)
    with open(os.path.join(output_dir, "historical_value_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(result["value_summary"], handle, indent=2)
    with open(os.path.join(output_dir, "stage10_report.json"), "w", encoding="utf-8") as handle:
        json.dump(result["report"], handle, indent=2)


def main() -> None:
    features, labels, predictions = load_inputs()
    result = build_stage10(features, labels, predictions)
    write_outputs(result)
    print(json.dumps(result["report"], indent=2))


if __name__ == "__main__":
    main()