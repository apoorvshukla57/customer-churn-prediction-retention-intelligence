"""Stage 12 retention decision engine.

Deterministic, auditable customer prioritisation engine that translates
approved Stage 10 customer risk/value intelligence into a structured campaign
shortlist.  This is a decision-support framework, not an uplift model or
treatment-effect predictor.

No future churn labels are used for prioritisation or included in outputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE10_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage10")
STAGE11_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage11")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage12")
CURRENCY = "GBP"

# Canonical segment priority: higher risk / higher value first.
SEGMENT_PRIORITY_ORDER = [
    "higher_risk_higher_value",
    "higher_risk_lower_value",
    "lower_risk_higher_value",
    "lower_risk_lower_value",
]

SEGMENT_PRIORITY_MAP = {
    segment: rank + 1 for rank, segment in enumerate(SEGMENT_PRIORITY_ORDER)
}

# Proposed action categories per segment (business rules, not proven actions).
ACTION_CATEGORIES = {
    "higher_risk_higher_value": "priority_personalised_retention_review",
    "higher_risk_lower_value": "lower_cost_automated_engagement",
    "lower_risk_higher_value": "loyalty_and_relationship_maintenance",
    "lower_risk_lower_value": "standard_communication_or_no_targeted_intervention",
}

# Exclusion reason codes.
EXCLUSION_INVALID_RISK = "invalid_risk_classification"
EXCLUSION_INVALID_VALUE = "invalid_historical_value_classification"
EXCLUSION_INVALID_SEGMENT = "invalid_customer_segment"
EXCLUSION_MISSING_REQUIRED_FIELD = "missing_required_field"
EXCLUSION_NOT_IN_STAGE10_POPULATION = "not_in_stage10_population"

REQUIRED_FIELDS = [
    "customer_id",
    "snapshot_timestamp",
    "risk_score",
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


def _require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_stage10_population() -> pd.DataFrame:
    path = os.path.join(STAGE10_DIR, "customer_risk_value.csv")
    df = pd.read_csv(path, parse_dates=["snapshot_timestamp"])
    _require_columns(df, REQUIRED_FIELDS, "Stage 10 customer_risk_value.csv")
    return df.copy()


def validate_stage10_population(df: pd.DataFrame) -> None:
    if df.duplicated(["customer_id", "snapshot_timestamp"]).any():
        raise ValueError("Stage 10 population contains duplicate customer-snapshot keys")
    if df.empty:
        raise ValueError("Stage 10 population is empty")
    valid_segments = set(SEGMENT_PRIORITY_ORDER)
    if not set(df["customer_segment"].unique()).issubset(valid_segments):
        raise ValueError(f"Unexpected customer segments: {set(df['customer_segment'].unique()) - valid_segments}")
    if not set(df["risk_category"].unique()).issubset({"higher_risk", "lower_risk"}):
        raise ValueError(f"Unexpected risk categories: {set(df['risk_category'].unique())}")
    if not set(df["historical_value_category"].unique()).issubset({"higher_value", "lower_value"}):
        raise ValueError(f"Unexpected value categories: {set(df['historical_value_category'].unique())}")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_hashes(paths: list[str]) -> dict[str, str]:
    return {path: sha256_file(path) for path in paths}


def classify_eligibility(row: pd.Series) -> str | None:
    """Return an exclusion reason code, or None if the customer is eligible."""
    risk = row.get("risk_category")
    value = row.get("historical_value_category")
    segment = row.get("customer_segment")

    if pd.isna(risk) or str(risk).strip() == "":
        return EXCLUSION_INVALID_RISK
    if pd.isna(value) or str(value).strip() == "":
        return EXCLUSION_INVALID_VALUE
    if pd.isna(segment) or str(segment).strip() == "":
        return EXCLUSION_INVALID_SEGMENT
    if segment not in SEGMENT_PRIORITY_ORDER:
        return EXCLUSION_INVALID_SEGMENT
    if str(risk) not in {"higher_risk", "lower_risk"}:
        return EXCLUSION_INVALID_RISK
    if str(value) not in {"higher_value", "lower_value"}:
        return EXCLUSION_INVALID_VALUE

    for field in REQUIRED_FIELDS:
        if field in row and pd.isna(row[field]):
            return EXCLUSION_MISSING_REQUIRED_FIELD
    return None


def assign_action(segment: str) -> str:
    if segment not in ACTION_CATEGORIES:
        raise ValueError(f"Unknown segment for action assignment: {segment!r}")
    return ACTION_CATEGORIES[segment]


def within_segment_rank(group: pd.DataFrame) -> pd.Series:
    """Rank within segment by risk_score descending, customer_id ascending."""
    ordered = group.sort_values(
        ["risk_score", "customer_id"], ascending=[False, True]
    )
    ranks = pd.Series(range(1, len(ordered) + 1), index=ordered.index, dtype=int)
    return ranks.sort_index()


def build_decisions(
    stage10_df: pd.DataFrame,
    capacity_scope: str = "global",
    global_capacity: int | None = None,
    per_segment_capacity: int | None = None,
    run_id: str | None = None,
) -> dict[str, object]:
    if run_id is None:
        run_id = str(uuid.uuid4())

    validate_stage10_population(stage10_df)

    # Determine eligibility.
    stage10_df = stage10_df.copy()
    stage10_df["exclusion_reason"] = stage10_df.apply(classify_eligibility, axis=1)
    eligible = stage10_df[stage10_df["exclusion_reason"].isna()].copy()
    excluded = stage10_df[stage10_df["exclusion_reason"].notna()].copy()

    if eligible.empty:
        raise ValueError("No eligible customers after applying eligibility rules")

    # Add segment priority and within-segment rank.
    eligible["segment_priority"] = eligible["customer_segment"].map(SEGMENT_PRIORITY_MAP)
    eligible = eligible.sort_values(
        ["customer_segment", "risk_score", "customer_id"],
        ascending=[True, False, True],
    )
    eligible["within_segment_rank"] = eligible.groupby("customer_segment").cumcount() + 1

    # Action assignment.
    eligible["proposed_action_category"] = eligible["customer_segment"].map(assign_action)

    # Capacity allocation.
    selected_mask = pd.Series(False, index=eligible.index)
    segment_allocation: list[dict[str, object]] = []

    if capacity_scope == "global":
        if global_capacity is None:
            raise ValueError("global_capacity is required when capacity_scope is 'global'")
        remaining = int(global_capacity)
        for segment in SEGMENT_PRIORITY_ORDER:
            seg_mask = eligible["customer_segment"] == segment
            seg_indices = eligible.index[seg_mask]
            seg_allocated = min(int(seg_mask.sum()), remaining)
            selected_indices = seg_indices[:seg_allocated]
            selected_mask.loc[selected_indices] = True
            segment_allocation.append(
                {
                    "segment": segment,
                    "eligible_in_segment": int(seg_mask.sum()),
                    "capacity_allocated": seg_allocated,
                    "capacity_scope": "global",
                }
            )
            remaining -= seg_allocated
            if remaining <= 0:
                break
    elif capacity_scope == "per_segment":
        if per_segment_capacity is None:
            raise ValueError("per_segment_capacity is required when capacity_scope is 'per_segment'")
        total_allocated = 0
        for segment in SEGMENT_PRIORITY_ORDER:
            seg_mask = eligible["customer_segment"] == segment
            seg_indices = eligible.index[seg_mask]
            seg_allocated = min(int(seg_mask.sum()), int(per_segment_capacity))
            selected_indices = seg_indices[:seg_allocated]
            selected_mask.loc[selected_indices] = True
            total_allocated += seg_allocated
            segment_allocation.append(
                {
                    "segment": segment,
                    "eligible_in_segment": int(seg_mask.sum()),
                    "capacity_allocated": seg_allocated,
                    "capacity_scope": "per_segment",
                }
            )
    else:
        raise ValueError(f"Unknown capacity_scope: {capacity_scope!r}")

    selected = eligible[selected_mask].copy()
    selected = selected.sort_values(
        ["segment_priority", "within_segment_rank", "customer_id"],
        ascending=[True, True, True],
    )

    # Add global rank and campaign selection status.
    selected["global_selection_rank"] = range(1, len(selected) + 1)
    selected["campaign_selected"] = True
    eligible["campaign_selected"] = selected_mask.loc[eligible.index]
    eligible["global_selection_rank"] = 0
    eligible.loc[selected.index, "global_selection_rank"] = selected["global_selection_rank"].values
    eligible["global_selection_rank"] = eligible["global_selection_rank"].astype(int)

    # Build decision summary.
    total_eligible = len(eligible)
    total_selected = len(selected)
    total_excluded = len(excluded)
    total_population = len(stage10_df)

    segment_allocation_df = pd.DataFrame(segment_allocation)
    if not segment_allocation_df.empty:
        segment_allocation_df = segment_allocation_df.sort_values("segment").reset_index(drop=True)

    run_timestamp = datetime.now(timezone.utc).isoformat()

    protected_paths = [
        os.path.join(PROJECT_ROOT, "data", "processed", "customer_snapshot_features.csv"),
        os.path.join(PROJECT_ROOT, "data", "processed", "churn_labels_120d.csv"),
        os.path.join(PROJECT_ROOT, "outputs", "stage9", "logistic_regression_final.joblib"),
        os.path.join(PROJECT_ROOT, "outputs", "stage9", "final_test_predictions.csv"),
        os.path.join(PROJECT_ROOT, "outputs", "stage9", "final_metrics.json"),
        os.path.join(PROJECT_ROOT, "outputs", "stage9", "calibration_deciles.png"),
        os.path.join(PROJECT_ROOT, "outputs", "stage9", "reproducibility_manifest.json"),
        os.path.join(STAGE10_DIR, "customer_risk_value.csv"),
        os.path.join(STAGE10_DIR, "segment_summary.csv"),
        os.path.join(STAGE10_DIR, "risk_summary.csv"),
        os.path.join(STAGE10_DIR, "historical_value_summary.json"),
        os.path.join(STAGE10_DIR, "stage10_report.json"),
        os.path.join(STAGE11_DIR, "scenario_summary.csv"),
        os.path.join(STAGE11_DIR, "sensitivity_analysis.csv"),
        os.path.join(STAGE11_DIR, "segment_scenarios.csv"),
        os.path.join(STAGE11_DIR, "segment_scenarios_global_capacity.csv"),
        os.path.join(STAGE11_DIR, "scenario_assumptions.json"),
        os.path.join(STAGE11_DIR, "stage11_report.json"),
    ]

    summary = {
        "run_id": run_id,
        "run_timestamp_utc": run_timestamp,
        "stage": "12",
        "purpose": "retention decision engine - deterministic customer prioritisation",
        "currency": CURRENCY,
        "capacity_scope": capacity_scope,
        "global_capacity": global_capacity,
        "per_segment_capacity": per_segment_capacity,
        "stage10_population": int(total_population),
        "eligible_population": int(total_eligible),
        "excluded_population": int(total_excluded),
        "selected_population": int(total_selected),
        "eligibility_rules": [
            "customer belongs to approved Stage 10 final-test population",
            "valid risk classification",
            "valid historical value classification",
            "valid customer segment",
            "all required fields present",
        ],
        "exclusion_reason_codes": [
            EXCLUSION_INVALID_RISK,
            EXCLUSION_INVALID_VALUE,
            EXCLUSION_INVALID_SEGMENT,
            EXCLUSION_MISSING_REQUIRED_FIELD,
            EXCLUSION_NOT_IN_STAGE10_POPULATION,
        ],
        "segment_priority_order": SEGMENT_PRIORITY_ORDER,
        "action_categories": ACTION_CATEGORIES,
        "segment_allocation": segment_allocation,
        "protected_artifact_hashes": artifact_hashes(protected_paths),
        "input_stage10_hash": sha256_file(os.path.join(STAGE10_DIR, "customer_risk_value.csv")),
    }

    return {
        "run_id": run_id,
        "customer_decisions": eligible,
        "selected_decisions": selected,
        "excluded_decisions": excluded,
        "segment_allocation": segment_allocation_df,
        "summary": summary,
    }


def write_outputs(result: dict[str, object], output_dir: str = OUTPUT_DIR) -> None:
    os.makedirs(output_dir, exist_ok=True)

    customer_decisions: pd.DataFrame = result["customer_decisions"]
    selected_decisions: pd.DataFrame = result["selected_decisions"]
    excluded_decisions: pd.DataFrame = result["excluded_decisions"]
    segment_allocation: pd.DataFrame = result["segment_allocation"]
    summary: dict[str, object] = result["summary"]

    # Full decision output (includes all eligible customers with selection status).
    customer_output_cols = [
        "customer_id",
        "snapshot_timestamp",
        "risk_score",
        "risk_category",
        "historical_value_category",
        "customer_segment",
        "segment_priority",
        "within_segment_rank",
        "global_selection_rank",
        "campaign_selected",
        "proposed_action_category",
        "exclusion_reason",
        "recency_days",
        "freq_dates_180",
        "invoices_180",
        "product_breadth_180",
        "tenure_days",
        "historical_revenue_180",
    ]
    customer_decisions[customer_output_cols].to_csv(
        os.path.join(output_dir, "customer_decisions.csv"), index=False
    )

    # Clean campaign shortlist (business-facing, no model-development fields, no future labels).
    shortlist_cols = [
        "customer_id",
        "snapshot_timestamp",
        "customer_segment",
        "segment_priority",
        "within_segment_rank",
        "global_selection_rank",
        "proposed_action_category",
    ]
    selected_decisions[shortlist_cols].to_csv(
        os.path.join(output_dir, "campaign_shortlist.csv"), index=False
    )

    # Excluded customers.
    excluded_cols = [
        "customer_id",
        "snapshot_timestamp",
        "risk_category",
        "historical_value_category",
        "customer_segment",
        "exclusion_reason",
    ]
    excluded_decisions[excluded_cols].to_csv(
        os.path.join(output_dir, "excluded_customers.csv"), index=False
    )

    # Decision summary table.
    summary_rows = [
        {"metric": "run_id", "value": str(summary["run_id"])},
        {"metric": "run_timestamp_utc", "value": str(summary["run_timestamp_utc"])},
        {"metric": "capacity_scope", "value": str(summary["capacity_scope"])},
        {"metric": "global_capacity", "value": str(summary["global_capacity"])},
        {"metric": "per_segment_capacity", "value": str(summary["per_segment_capacity"])},
        {"metric": "stage10_population", "value": int(summary["stage10_population"])},
        {"metric": "eligible_population", "value": int(summary["eligible_population"])},
        {"metric": "excluded_population", "value": int(summary["excluded_population"])},
        {"metric": "selected_population", "value": int(summary["selected_population"])},
    ]
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(output_dir, "decision_summary.csv"), index=False
    )

    # Decision rules JSON.
    rules = {
        "segment_priority_order": SEGMENT_PRIORITY_ORDER,
        "segment_priority_map": SEGMENT_PRIORITY_MAP,
        "action_categories": ACTION_CATEGORIES,
        "exclusion_reason_codes": summary["exclusion_reason_codes"],
        "eligibility_rules": summary["eligibility_rules"],
        "within_segment_sort": [
            "risk_score descending",
            "customer_id ascending",
        ],
        "capacity_scope": summary["capacity_scope"],
        "global_capacity": summary["global_capacity"],
        "per_segment_capacity": summary["per_segment_capacity"],
        "notes": [
            "proposed action categories are business rules, not proven optimal actions",
            "risk_score is an uncalibrated ranking score, not a reliable individual churn probability",
            "no future churn labels are used for prioritisation or included in outputs",
        ],
    }
    with open(os.path.join(output_dir, "decision_rules.json"), "w", encoding="utf-8") as handle:
        json.dump(rules, handle, indent=2)

    # Stage 12 report (write before audit so its hash can be recorded).
    report = {
        "stage": "12",
        "run_id": str(summary["run_id"]),
        "run_timestamp_utc": str(summary["run_timestamp_utc"]),
        "purpose": "retention decision engine - deterministic customer prioritisation",
        "capacity_scope": summary["capacity_scope"],
        "global_capacity": summary["global_capacity"],
        "per_segment_capacity": summary["per_segment_capacity"],
        "population": {
            "stage10_population": int(summary["stage10_population"]),
            "eligible_population": int(summary["eligible_population"]),
            "excluded_population": int(summary["excluded_population"]),
            "selected_population": int(summary["selected_population"]),
        },
        "segment_priority_order": SEGMENT_PRIORITY_ORDER,
        "action_categories": ACTION_CATEGORIES,
        "segment_allocation": summary["segment_allocation"],
        "notes": [
            "decision-support framework only; not an uplift model or treatment-effect predictor",
            "proposed action categories are business rules, not proven optimal actions",
            "risk_score is uncalibrated; not a reliable individual churn probability",
            "no future churn labels used for prioritisation or included in outputs",
        ],
    }
    with open(os.path.join(output_dir, "stage12_report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    # Decision audit JSON.
    audit = {
        "run_id": str(summary["run_id"]),
        "run_timestamp_utc": str(summary["run_timestamp_utc"]),
        "input_artifact_hashes": {
            "stage10_customer_risk_value.csv": summary["input_stage10_hash"],
        },
        "protected_artifact_hashes": summary["protected_artifact_hashes"],
        "capacity_configuration": {
            "capacity_scope": summary["capacity_scope"],
            "global_capacity": summary["global_capacity"],
            "per_segment_capacity": summary["per_segment_capacity"],
        },
        "population_counts": {
            "stage10_population": int(summary["stage10_population"]),
            "eligible_population": int(summary["eligible_population"]),
            "excluded_population": int(summary["excluded_population"]),
            "selected_population": int(summary["selected_population"]),
        },
        "segment_allocation": summary["segment_allocation"],
        "output_hashes": {},
    }
    output_paths = [
        os.path.join(output_dir, "customer_decisions.csv"),
        os.path.join(output_dir, "campaign_shortlist.csv"),
        os.path.join(output_dir, "excluded_customers.csv"),
        os.path.join(output_dir, "decision_summary.csv"),
        os.path.join(output_dir, "decision_rules.json"),
        os.path.join(output_dir, "stage12_report.json"),
    ]
    audit["output_hashes"] = artifact_hashes(output_paths)
    with open(os.path.join(output_dir, "decision_audit.json"), "w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)


def main() -> None:
    stage10_df = load_stage10_population()
    result = build_decisions(stage10_df, capacity_scope="global", global_capacity=200)
    write_outputs(result)
    print(json.dumps(result["summary"], indent=2, default=str))


if __name__ == "__main__":
    main()