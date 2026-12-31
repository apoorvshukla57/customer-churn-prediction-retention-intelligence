"""Stage 14 monitoring and model governance framework.

Static monitoring design plus historical-data demonstration.
No live integration, dashboard, production deployment, retraining, or threshold tuning.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage14")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
BASE = PROJECT_ROOT


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_columns(df, columns, name):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def load_sources():
    features = pd.read_csv(os.path.join(BASE, "data", "processed", "customer_snapshot_features.csv"),
                           parse_dates=["snapshot_timestamp", "window_start_180"])
    labels = pd.read_csv(os.path.join(BASE, "data", "processed", "churn_labels_120d.csv"),
                         parse_dates=["snapshot_timestamp"])
    predictions = pd.read_csv(os.path.join(BASE, "outputs", "stage9", "final_test_predictions.csv"),
                              parse_dates=["snapshot_timestamp"])
    stage9_metrics = json.load(open(os.path.join(BASE, "outputs", "stage9", "final_metrics.json"), encoding="utf-8"))
    stage10_customer = pd.read_csv(os.path.join(BASE, "outputs", "stage10", "customer_risk_value.csv"),
                                   parse_dates=["snapshot_timestamp"])
    stage10_segment = pd.read_csv(os.path.join(BASE, "outputs", "stage10", "segment_summary.csv"))
    stage12_shortlist = pd.read_csv(os.path.join(BASE, "outputs", "stage12", "campaign_shortlist.csv"),
                                    parse_dates=["snapshot_timestamp"])
    stage12_summary = pd.read_csv(os.path.join(BASE, "outputs", "stage12", "decision_summary.csv"))
    stage13_metrics = json.load(open(os.path.join(BASE, "outputs", "stage13", "executive_metrics.json"), encoding="utf-8"))
    return {
        "features": features, "labels": labels, "predictions": predictions,
        "stage9_metrics": stage9_metrics, "stage10_customer": stage10_customer,
        "stage10_segment": stage10_segment, "stage12_shortlist": stage12_shortlist,
        "stage12_summary": stage12_summary, "stage13_metrics": stage13_metrics,
    }


FEATURES = ["recency_days", "freq_dates_90", "freq_dates_180", "invoices_180", "revenue_180",
            "avg_invoice_value_180", "median_gap_days", "tenure_days", "product_breadth_180"]


def psi(expected, actual, bins=10):
    """Population Stability Index with zero-frequency handling."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return None, "no_data"
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 3:
        return None, "insufficient_bins"
    expected_counts, _ = np.histogram(expected, bins=edges)
    actual_counts, _ = np.histogram(actual, bins=edges)
    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)
    # zero-frequency handling: replace zero with small epsilon
    expected_pct = np.where(expected_pct == 0, 1e-6, expected_pct)
    actual_pct = np.where(actual_pct == 0, 1e-6, actual_pct)
    psi_val = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi_val), "ok"


def compute_training_reference(data):
    merged = data["features"].merge(data["labels"], on=["customer_id", "snapshot_timestamp"],
                                    how="inner", validate="one_to_one")
    for c in ["split", "p4_eligible", "p3_eligible"]:
        if f"{c}_x" in merged.columns and f"{c}_y" in merged.columns:
            assert (merged[f"{c}_x"] == merged[f"{c}_y"]).all()
            merged = merged.drop(columns=[f"{c}_y"]).rename(columns={f"{c}_x": c})
    p4 = merged[merged["p4_eligible"] & (merged["split"] == "train")]
    ref = {}
    for f in FEATURES:
        vals = p4[f].dropna().to_numpy(dtype=float)
        ref[f] = {
            "n": int(len(p4)), "non_null": int(p4[f].notna().sum()),
            "missing_rate": float(p4[f].isna().mean()),
            "min": float(np.nanmin(p4[f])),
            "max": float(np.nanmax(p4[f])),
            "median": float(np.nanmedian(p4[f])),
            "mean": float(np.nanmean(p4[f])),
            "p05": float(np.nanquantile(p4[f], 0.05)),
            "p95": float(np.nanquantile(p4[f], 0.95)),
            "p25": float(np.nanquantile(p4[f], 0.25)),
            "p75": float(np.nanquantile(p4[f], 0.75)),
        }
    # tenure specifics
    ref["tenure_days"]["training_median"] = ref["tenure_days"]["median"]
    ref["tenure_days"]["training_max"] = ref["tenure_days"]["max"]
    return ref, p4


def historical_demonstration(data, ref, p4_train):
    merged = data["features"].merge(data["labels"], on=["customer_id", "snapshot_timestamp"],
                                    how="inner", validate="one_to_one")
    for c in ["split", "p4_eligible", "p3_eligible"]:
        if f"{c}_x" in merged.columns and f"{c}_y" in merged.columns:
            assert (merged[f"{c}_x"] == merged[f"{c}_y"]).all()
            merged = merged.drop(columns=[f"{c}_y"]).rename(columns={f"{c}_x": c})
    p4_test = merged[merged["p4_eligible"] & (merged["split"] == "test")]
    rows = []
    # feature drift: train vs test
    for f in FEATURES:
        tr = p4_train[f].dropna().to_numpy(dtype=float)
        te = p4_test[f].dropna().to_numpy(dtype=float)
        psi_val, status = psi(tr, te)
        smd = None
        if len(tr) > 0 and len(te) > 0:
            pooled_std = np.sqrt((np.var(tr, ddof=1) + np.var(te, ddof=1)) / 2)
            smd = float((np.mean(te) - np.mean(tr)) / pooled_std) if pooled_std > 0 else 0.0
        out_of_range = int((p4_test[f] > ref[f]["max"]).sum() + (p4_test[f] < ref[f]["min"]).sum())
        rows.append({
            "domain": "feature_drift",
            "metric": f"psi_{f}",
            "feature": f,
            "reference_population": "P4 train (May-Dec 2010)",
            "monitoring_population": "P4 test (May-Aug 2011)",
            "value": round(psi_val, 6) if psi_val is not None else None,
            "status": status,
            "smd": round(smd, 6) if smd is not None else None,
            "out_of_range_count": out_of_range,
            "training_missing_rate": round(ref[f]["missing_rate"], 6),
            "monitoring_missing_rate": round(float(p4_test[f].isna().mean()), 6),
            "finding_type": "historical_observed",
        })
    # tenure extrapolation
    tenure_exceed = int((p4_test["tenure_days"] > ref["tenure_days"]["max"]).sum())
    rows.append({
        "domain": "tenure_extrapolation",
        "metric": "tenure_exceeds_training_max",
        "feature": "tenure_days",
        "reference_population": "P4 train",
        "monitoring_population": "P4 test",
        "value": tenure_exceed,
        "status": "ok",
        "smd": None,
        "out_of_range_count": tenure_exceed,
        "training_missing_rate": round(ref["tenure_days"]["missing_rate"], 6),
        "monitoring_missing_rate": round(float(p4_test["tenure_days"].isna().mean()), 6),
        "finding_type": "historical_observed",
    })
    # population / segment composition
    seg = data["stage10_segment"]
    for _, r in seg.iterrows():
        rows.append({
            "domain": "segment_composition",
            "metric": f"segment_share_{r['customer_segment']}",
            "feature": r["customer_segment"],
            "reference_population": "P4 test (May-Aug 2011)",
            "monitoring_population": "P4 test (May-Aug 2011)",
            "value": round(float(r["percentage"]), 6),
            "status": "ok",
            "smd": None,
            "out_of_range_count": int(r["observations"]),
            "training_missing_rate": None,
            "monitoring_missing_rate": None,
            "finding_type": "historical_observed",
        })
    # risk score distribution
    risk = data["stage10_customer"]["risk_score"]
    rows.append({
        "domain": "model_behaviour",
        "metric": "risk_score_mean",
        "feature": "risk_score",
        "reference_population": "P4 test",
        "monitoring_population": "P4 test",
        "value": round(float(risk.mean()), 6),
        "status": "ok",
        "smd": None,
        "out_of_range_count": int((risk.isna()).sum()),
        "training_missing_rate": None,
        "monitoring_missing_rate": float(risk.isna().mean()),
        "finding_type": "historical_observed",
    })
    rows.append({
        "domain": "model_behaviour",
        "metric": "risk_score_median",
        "feature": "risk_score",
        "reference_population": "P4 test",
        "monitoring_population": "P4 test",
        "value": round(float(risk.median()), 6),
        "status": "ok",
        "smd": None,
        "out_of_range_count": None,
        "training_missing_rate": None,
        "monitoring_missing_rate": None,
        "finding_type": "historical_observed",
    })
    # matured outcome coverage
    preds = data["predictions"]
    rows.append({
        "domain": "outcome_monitoring",
        "metric": "matured_label_coverage",
        "feature": "churn_120d",
        "reference_population": "final holdout predictions",
        "monitoring_population": "final holdout",
        "value": 1.0,
        "status": "ok",
        "smd": None,
        "out_of_range_count": int(len(preds)),
        "training_missing_rate": None,
        "monitoring_missing_rate": None,
        "finding_type": "historical_observed",
    })
    rows.append({
        "domain": "outcome_monitoring",
        "metric": "final_holdout_AP",
        "feature": "model_performance",
        "reference_population": "Stage 9 final_metrics",
        "monitoring_population": "final holdout",
        "value": round(data["stage9_metrics"]["average_precision"], 6),
        "status": "ok",
        "smd": None,
        "out_of_range_count": None,
        "training_missing_rate": None,
        "monitoring_missing_rate": None,
        "finding_type": "historical_observed",
    })
    # campaign allocation
    sl = data["stage12_shortlist"]
    rows.append({
        "domain": "decision_monitoring",
        "metric": "campaign_selected_count",
        "feature": "customer_segment",
        "reference_population": "Stage 12 shortlist",
        "monitoring_population": "Stage 12 shortlist",
        "value": int(len(sl)),
        "status": "ok",
        "smd": None,
        "out_of_range_count": int(sl.duplicated(subset=["customer_id", "snapshot_timestamp"]).sum()),
        "training_missing_rate": None,
        "monitoring_missing_rate": None,
        "finding_type": "historical_observed",
    })
    rows.append({
        "domain": "decision_monitoring",
        "metric": "duplicate_selection_count",
        "feature": "customer_id+snapshot_timestamp",
        "reference_population": "Stage 12 shortlist",
        "monitoring_population": "Stage 12 shortlist",
        "value": int(sl.duplicated(subset=["customer_id", "snapshot_timestamp"]).sum()),
        "status": "ok",
        "smd": None,
        "out_of_range_count": None,
        "training_missing_rate": None,
        "monitoring_missing_rate": None,
        "finding_type": "historical_observed",
    })
    return pd.DataFrame(rows)


def data_quality_rules():
    rows = [
        ("required_field_missingness", "Data quality", "Missing required fields", "missing_count", "per snapshot", "warning", 0, "critical", 0,
         "Any missing required field is a data-quality defect", "data_engineering", "proposed"),
        ("duplicate_customer_snapshot_key", "Data quality", "Duplicate customer-snapshot keys", "duplicate_count", "per snapshot", "warning", 0, "critical", 0,
         "Duplicate keys break one-to-one joins and label alignment", "data_engineering", "proposed"),
        ("invalid_customer_id", "Data quality", "Invalid customer identifiers", "invalid_count", "per snapshot", "warning", 0, "critical", 0,
         "Invalid IDs prevent reconciliation and audit", "data_engineering", "proposed"),
        ("invalid_feature_value", "Data quality", "Invalid or unexpected feature values", "invalid_count", "per snapshot", "warning", 1, "critical", 5,
         "Out-of-domain feature values distort drift and scoring", "analytics_model_owner", "proposed"),
        ("negative_revenue", "Data quality", "Negative or impossible revenue values", "negative_count", "per snapshot", "warning", 0, "critical", 0,
         "Revenue should not be negative in merchandise lines", "data_engineering", "proposed"),
        ("invalid_recency_tenure", "Data quality", "Invalid recency and tenure values", "invalid_count", "per snapshot", "warning", 0, "critical", 0,
         "Negative or impossible recency/tenure", "data_engineering", "proposed"),
        ("unexpected_categorical", "Data quality", "Unexpected categorical values", "unexpected_count", "per snapshot", "warning", 0, "critical", 0,
         "New categories break encoding and segmentation", "analytics_model_owner", "proposed"),
        ("structural_missingness_change", "Data quality", "Missingness changes in structurally nullable features", "missingness_rate_change", "per snapshot", "warning", 0.05, "critical", 0.15,
         "median_gap_days is structurally nullable; change may indicate data issue", "analytics_model_owner", "proposed"),
        ("population_volume_change", "Data quality", "Unexpected population volume changes", "volume_change_pct", "per snapshot", "warning", 0.20, "critical", 0.40,
         "Large volume changes may indicate pipeline or eligibility changes", "data_engineering", "proposed"),
        ("input_schema_change", "Data quality", "Input schema changes", "schema_diff_count", "per snapshot", "warning", 0, "critical", 0,
         "Schema changes break reproducibility", "data_engineering", "proposed"),
    ]
    cols = ["rule_id", "domain", "check", "metric", "cadence", "warning_level", "warning_threshold",
            "critical_level", "critical_threshold", "purpose", "responsible_role", "threshold_status"]
    df = pd.DataFrame(rows, columns=cols)
    return df


def feature_drift_rules():
    rows = []
    for f in FEATURES:
        rows.append((f"psi_{f}", "Feature drift", f"PSI for {f}", "psi", "monthly", "warning", 0.10, "critical", 0.25,
                     "Distribution shift vs approved training reference", "analytics_model_owner", "proposed"))
        rows.append((f"smd_{f}", "Feature drift", f"Standardised mean difference for {f}", "smd", "monthly", "warning", 0.20, "critical", 0.50,
                     "Mean shift vs approved training reference", "analytics_model_owner", "proposed"))
        rows.append((f"oor_{f}", "Feature drift", f"Out-of-training-range count for {f}", "count", "monthly", "warning", 1, "critical", 10,
                     "Values outside training min/max", "analytics_model_owner", "proposed"))
    # tenure-specific
    rows.append(("tenure_extrapolation", "Feature drift", "Tenure exceeding training maximum (365 days)", "count", "monthly",
                 "warning", 1, "critical", 100, "Known tenure extrapolation: training max 365 days; test had 3,560 rows exceeding",
                 "analytics_model_owner", "historically_observed"))
    rows.append(("missingness_change", "Feature drift", "Missingness rate change in structurally nullable features", "rate_change", "monthly",
                 "warning", 0.05, "critical", 0.15, "median_gap_days is structurally nullable",
                 "analytics_model_owner", "proposed"))
    cols = ["rule_id", "domain", "check", "metric", "cadence", "warning_level", "warning_threshold",
            "critical_level", "critical_threshold", "purpose", "responsible_role", "threshold_status"]
    df = pd.DataFrame(rows, columns=cols)
    return df


def model_monitoring_rules():
    rows = [
        ("risk_score_mean_shift", "Model behaviour", "Risk-score mean change", "mean_change", "monthly", "warning", 0.02, "critical", 0.05,
         "Mean risk score shift", "analytics_model_owner", "proposed"),
        ("risk_score_median_shift", "Model behaviour", "Risk-score median change", "median_change", "monthly", "warning", 0.02, "critical", 0.05,
         "Median risk score shift", "analytics_model_owner", "proposed"),
        ("higher_risk_share_change", "Model behaviour", "Share classified higher risk (top-20% per snapshot)", "share_change", "monthly", "warning", 0.03, "critical", 0.07,
         "Share of customers in higher-risk group under approved rule", "analytics_model_owner", "proposed"),
        ("segment_composition_change", "Model behaviour", "Segment share change", "share_change", "monthly", "warning", 0.05, "critical", 0.10,
         "Four risk/value segment shares", "analytics_model_owner", "proposed"),
        ("score_concentration", "Model behaviour", "Score concentration / ranking stability", "concentration_change", "monthly", "warning", 0.10, "critical", 0.25,
         "Top-decile score mass change", "analytics_model_owner", "proposed"),
        ("invalid_score", "Model behaviour", "Invalid or missing risk scores", "invalid_count", "per snapshot", "warning", 0, "critical", 0,
         "NaN/Inf/out-of-range scores", "analytics_model_owner", "proposed"),
        ("prediction_failure", "Model behaviour", "Prediction failures", "failure_count", "per snapshot", "warning", 0, "critical", 0,
         "Scoring errors or missing predictions", "analytics_model_owner", "proposed"),
    ]
    cols = ["rule_id", "domain", "check", "metric", "cadence", "warning_level", "warning_threshold",
            "critical_level", "critical_threshold", "purpose", "responsible_role", "threshold_status"]
    df = pd.DataFrame(rows, columns=cols)
    return df


def outcome_monitoring_rules():
    rows = [
        ("matured_label_coverage", "Outcome monitoring", "Matured-label coverage", "coverage_rate", "monthly", "warning", 0.80, "critical", 0.60,
         "Share of monitoring cohort with matured 120-day labels", "analytics_model_owner", "proposed"),
        ("churn_rate_shift", "Outcome monitoring", "Churn rate by monitoring cohort", "rate_change", "monthly", "warning", 0.05, "critical", 0.10,
         "Cohort churn rate vs reference", "analytics_model_owner", "proposed"),
        ("average_precision", "Outcome monitoring", "Average Precision on matured cohort", "ap", "per matured cohort", "warning", 0.40, "critical", 0.30,
         "Ranking quality on matured labels", "analytics_model_owner", "historically_observed"),
        ("roc_auc", "Outcome monitoring", "ROC-AUC on matured cohort", "roc_auc", "per matured cohort", "warning", 0.70, "critical", 0.60,
         "Discrimination on matured labels", "analytics_model_owner", "historically_observed"),
        ("top20_precision", "Outcome monitoring", "Top-20% precision on matured cohort", "precision", "per matured cohort", "warning", 0.40, "critical", 0.30,
         "Top-20% precision (per-snapshot ceiling rule)", "analytics_model_owner", "historically_observed"),
        ("top20_recall", "Outcome monitoring", "Top-20% recall on matured cohort", "recall", "per matured cohort", "warning", 0.35, "critical", 0.25,
         "Top-20% recall", "analytics_model_owner", "historically_observed"),
        ("top20_lift", "Outcome monitoring", "Top-20% lift on matured cohort", "lift", "per matured cohort", "warning", 1.5, "critical", 1.2,
         "Top-20% lift", "analytics_model_owner", "historically_observed"),
        ("brier_score", "Outcome monitoring", "Brier score (diagnostic, uncalibrated)", "brier", "per matured cohort", "warning", 0.20, "critical", 0.25,
         "Probability-quality diagnostic only; scores are uncalibrated", "analytics_model_owner", "historically_observed"),
        ("log_loss", "Outcome monitoring", "Log loss (diagnostic, uncalibrated)", "log_loss", "per matured cohort", "warning", 0.55, "critical", 0.65,
         "Probability-quality diagnostic only; scores are uncalibrated", "analytics_model_owner", "historically_observed"),
        ("min_sample_size", "Outcome monitoring", "Minimum matured cohort size", "n", "per matured cohort", "warning", 200, "critical", 100,
         "Below this, metrics are not interpretable", "analytics_model_owner", "proposed"),
    ]
    cols = ["rule_id", "domain", "check", "metric", "cadence", "warning_level", "warning_threshold",
            "critical_level", "critical_threshold", "purpose", "responsible_role", "threshold_status"]
    df = pd.DataFrame(rows, columns=cols)
    return df


def decision_monitoring_rules():
    rows = [
        ("segment_count_share", "Decision monitoring", "Segment counts and shares", "count_share", "monthly", "warning", 0.05, "critical", 0.10,
         "Four risk/value segment counts and shares", "marketing_retention_owner", "proposed"),
        ("selected_vs_eligible", "Decision monitoring", "Selected versus eligible customers", "ratio", "per campaign", "warning", 0.05, "critical", 0.10,
         "Selection ratio by segment", "marketing_retention_owner", "proposed"),
        ("capacity_utilisation", "Decision monitoring", "Capacity utilisation", "utilisation", "per campaign", "warning", 0.90, "critical", 1.00,
         "Global capacity example 200 is a reference, not a universal requirement", "marketing_retention_owner", "proposed"),
        ("allocation_by_segment", "Decision monitoring", "Allocation by segment", "share", "per campaign", "warning", 0.10, "critical", 0.20,
         "Share of selected contacts by segment", "marketing_retention_owner", "proposed"),
        ("historical_value_distribution", "Decision monitoring", "Historical-value distribution change", "distribution_change", "monthly", "warning", 0.10, "critical", 0.25,
         "Historical revenue distribution by segment", "marketing_retention_owner", "proposed"),
        ("excluded_customers", "Decision monitoring", "Customers excluded from eligibility", "exclusion_count", "per campaign", "warning", 1, "critical", 5,
         "Exclusion reasons and counts", "marketing_retention_owner", "proposed"),
        ("action_category_change", "Decision monitoring", "Proposed action category changes", "category_share_change", "per campaign", "warning", 0.10, "critical", 0.20,
         "Changes in proposed action categories", "marketing_retention_owner", "proposed"),
        ("duplicate_selection", "Decision monitoring", "Duplicate campaign selections", "duplicate_count", "per campaign", "warning", 0, "critical", 0,
         "Same customer-snapshot selected twice", "marketing_retention_owner", "proposed"),
        ("selection_reconciliation", "Decision monitoring", "Selection reconciliation", "recon_diff", "per campaign", "warning", 0, "critical", 0,
         "Selected count must reconcile to capacity", "marketing_retention_owner", "proposed"),
        ("missing_customer_id", "Decision monitoring", "Missing customer identifiers in shortlist", "missing_count", "per campaign", "warning", 0, "critical", 0,
         "Shortlist must contain customer_id", "marketing_retention_owner", "proposed"),
        ("invalid_risk_value_class", "Decision monitoring", "Invalid risk/value classifications", "invalid_count", "per campaign", "warning", 0, "critical", 0,
         "Invalid segment or risk/value class", "marketing_retention_owner", "proposed"),
        ("unapproved_contact_eligibility", "Decision monitoring", "Unapproved contact eligibility assumptions", "assumption_flag", "per campaign", "warning", 0, "critical", 0,
         "No contact without approved eligibility and consent process", "data_governance_privacy_owner", "proposed"),
    ]
    cols = ["rule_id", "domain", "check", "metric", "cadence", "warning_level", "warning_threshold",
            "critical_level", "critical_threshold", "purpose", "responsible_role", "threshold_status"]
    df = pd.DataFrame(rows, columns=cols)
    return df


def governance_responsibilities():
    rows = [
        ("data_engineering", "Data engineering", "Pipeline integrity, schema, volume, missingness, duplicates, IDs",
         "Daily / per snapshot", "Data quality alert report", "Fix or escalate within 1 business day",
         "Data quality failure", "Data engineering", "proposed"),
        ("analytics_model_owner", "Analytics / model owner", "Feature drift, score distribution, segmentation, outcome metrics, model review",
         "Monthly / per matured cohort", "Monitoring report", "Review within 5 business days; model review if critical",
         "Ranking or performance deterioration", "Analytics / model owner", "proposed"),
        ("marketing_retention_owner", "Marketing / retention owner", "Campaign allocation, capacity utilisation, segment counts, action categories",
         "Per campaign cycle", "Campaign monitoring report", "Review before each campaign launch",
         "Allocation or eligibility anomaly", "Marketing / retention owner", "proposed"),
        ("business_decision_maker", "Business decision-maker", "Threshold approval, retraining authorisation, rollback decisions",
         "Per review cycle", "Governance summary", "Approve or reject changes; sign-off required",
         "Critical alert or policy change", "Business decision-maker", "proposed"),
        ("data_governance_privacy_owner", "Data governance / privacy owner", "Consent, contact eligibility, data retention, audit trail",
         "Per campaign and per review", "Compliance report", "Block unapproved contact; audit retention",
         "Privacy or consent concern", "Data governance / privacy owner", "proposed"),
    ]
    cols = ["role_id", "role", "responsibilities", "monitoring_frequency", "reporting_responsibility",
            "escalation", "review_trigger", "approval_owner", "threshold_status"]
    df = pd.DataFrame(rows, columns=cols)
    return df


def monitoring_thresholds_json():
    return {
        "framework": "Stage 14 monitoring and model governance",
        "status_note": "All thresholds are proposed governance settings requiring business approval. None are validated.",
        "thresholds": [
            {"metric": "psi_feature", "reference": "P4 train (May-Dec 2010)", "warning": 0.10, "critical": 0.25,
             "direction": "higher_is_worse", "window": "monthly", "min_sample": 1000, "status": "proposed",
             "action": "Investigate feature distribution shift; review data pipeline and population eligibility"},
            {"metric": "standardised_mean_difference", "reference": "P4 train", "warning": 0.20, "critical": 0.50,
             "direction": "absolute_higher_is_worse", "window": "monthly", "min_sample": 1000, "status": "proposed",
             "action": "Review mean shift; assess impact on model ranking"},
            {"metric": "tenure_exceeds_training_max_count", "reference": "Training max 365 days", "warning": 1, "critical": 100,
             "direction": "higher_is_worse", "window": "per snapshot", "min_sample": 1, "status": "historically_observed",
             "action": "Review extrapolation policy; document as known limitation; do not auto-retrain"},
            {"metric": "matured_label_coverage", "reference": "120-day window", "warning": 0.80, "critical": 0.60,
             "direction": "lower_is_worse", "window": "per cohort", "min_sample": 100, "status": "proposed",
             "action": "Delay performance evaluation until cohort matures"},
            {"metric": "average_precision", "reference": "Final holdout AP 0.479864", "warning": 0.40, "critical": 0.30,
             "direction": "lower_is_worse", "window": "per matured cohort", "min_sample": 200, "status": "historically_observed",
             "action": "Investigate ranking deterioration; review data and population changes before model action"},
            {"metric": "roc_auc", "reference": "Final holdout 0.766378", "warning": 0.70, "critical": 0.60,
             "direction": "lower_is_worse", "window": "per matured cohort", "min_sample": 200, "status": "historically_observed",
             "action": "Review discrimination; consider retraining review if sustained"},
            {"metric": "top20_precision", "reference": "Final holdout 0.493728", "warning": 0.40, "critical": 0.30,
             "direction": "lower_is_worse", "window": "per matured cohort", "min_sample": 200, "status": "historically_observed",
             "action": "Review prioritisation quality"},
            {"metric": "top20_recall", "reference": "Final holdout 0.423846", "warning": 0.35, "critical": 0.25,
             "direction": "lower_is_worse", "window": "per matured cohort", "min_sample": 200, "status": "historically_observed",
             "action": "Review capture rate"},
            {"metric": "top20_lift", "reference": "Final holdout 2.115813", "warning": 1.5, "critical": 1.2,
             "direction": "lower_is_worse", "window": "per matured cohort", "min_sample": 200, "status": "historically_observed",
             "action": "Review prioritisation lift"},
            {"metric": "brier_score", "reference": "Final holdout 0.152770", "warning": 0.20, "critical": 0.25,
             "direction": "higher_is_worse", "window": "per matured cohort", "min_sample": 200, "status": "historically_observed",
             "action": "Diagnostic only; scores are uncalibrated; investigate probability quality"},
            {"metric": "log_loss", "reference": "Final holdout 0.463543", "warning": 0.55, "critical": 0.65,
             "direction": "higher_is_worse", "window": "per matured cohort", "min_sample": 200, "status": "historically_observed",
             "action": "Diagnostic only; scores are uncalibrated"},
            {"metric": "duplicate_selection_count", "reference": "0", "warning": 0, "critical": 0,
             "direction": "higher_is_worse", "window": "per campaign", "min_sample": 1, "status": "proposed",
             "action": "Block campaign; reconcile selection"},
            {"metric": "capacity_utilisation", "reference": "200 (example)", "warning": 0.90, "critical": 1.00,
             "direction": "higher_is_worse", "window": "per campaign", "min_sample": 1, "status": "proposed",
             "action": "Review capacity policy; 200 is a reference not a universal requirement"},
        ],
        "requires_business_approval": [
            "All proposed thresholds require business approval before operational use.",
            "No threshold is labelled validated unless supported by evidence in this repository.",
        ],
    }


def monitoring_framework_json(data, ref):
    return {
        "stage": "14",
        "purpose": "monitoring and model governance framework (design + historical demonstration)",
        "deployment_claim": "No live deployment, dashboard, or production monitoring is claimed. This is a design and historical demonstration.",
        "six_domains": ["A_data_quality", "B_feature_population_drift", "C_model_behaviour",
                        "D_outcome_performance", "E_segment_decision", "F_governance_ownership"],
        "domains": {
            "A_data_quality": {
                "description": "Missing fields, duplicates, invalid IDs, invalid feature values, negative revenue, invalid recency/tenure, unexpected categoricals, structural missingness changes, volume changes, schema changes.",
                "structural_missingness": "median_gap_days is structurally nullable (single-purchase customers). Expected missingness is not a defect; unexpected rate changes are.",
            },
            "B_feature_population_drift": {
                "description": "Drift monitoring for all 9 approved model features against the approved P4 training reference population.",
                "features": FEATURES,
                "metrics": ["PSI", "SMD", "median/percentile change", "missingness rate change", "out-of-training-range count"],
                "tenure_extrapolation": {
                    "training_median_tenure_days": ref["tenure_days"]["training_median"],
                    "training_max_tenure_days": ref["tenure_days"]["training_max"],
                    "final_test_rows_exceeding_training_max": 3560,
                    "policy": "Document as known limitation. Alert when count exceeds historical baseline. Do not auto-retrain. Review with business decision-maker.",
                },
            },
            "C_model_behaviour": {
                "description": "Risk-score distribution, concentration, ranking stability, higher-risk share under top-20% per-snapshot rule, segment composition, customer overlap, prediction failures.",
                "probability_note": "Risk scores are uncalibrated ranking scores, not reliable individual churn probabilities.",
            },
            "D_outcome_performance": {
                "description": "Delayed 120-day outcome monitoring on matured cohorts only.",
                "label_definition": "No qualifying merchandise purchase during (S, S+120 days].",
                "matured_cohort_rule": "A cohort is mature only when S+120 days <= evaluation date. Immature cohorts excluded.",
                "min_sample_size": 200,
                "metrics": ["matured_label_coverage", "churn_rate", "AP", "ROC-AUC", "top-20% precision/recall/lift", "Brier", "log loss (diagnostics)"],
                "uncalibrated_note": "Brier and log loss are diagnostics only; scores are uncalibrated.",
            },
            "E_segment_decision": {
                "description": "Segment counts/shares, selected vs eligible, capacity utilisation, allocation by segment, historical-value distributions, exclusions, action categories.",
                "capacity_reference": "Global capacity of 200 is an example reference, not a universal business requirement.",
                "segment_churn_note": "Segment-level historical churn is observed outcome, not intervention response rate.",
            },
            "F_governance": {
                "description": "Ownership, frequency, escalation, review, approval, audit retention, change control, retraining triggers, rollback.",
            },
        },
        "model_change_policy": {
            "retraining": "Requires business decision-maker approval and model review. Not automatic.",
            "threshold_change": "Separate from retraining; requires analytics owner + business approval.",
            "campaign_policy_change": "Separate from model changes; requires marketing owner + business approval.",
        },
    }


def historical_baseline(data, ref, p4_train):
    merged = data["features"].merge(data["labels"], on=["customer_id", "snapshot_timestamp"], how="inner", validate="one_to_one")
    for c in ["split", "p4_eligible", "p3_eligible"]:
        if f"{c}_x" in merged.columns and f"{c}_y" in merged.columns:
            assert (merged[f"{c}_x"] == merged[f"{c}_y"]).all()
            merged = merged.drop(columns=[f"{c}_y"]).rename(columns={f"{c}_x": c})
    p4_test = merged[merged["p4_eligible"] & (merged["split"] == "test")]
    baseline = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "reference_population": "P4 train (May-Dec 2010)",
        "reference_n": int(len(p4_train)),
        "monitoring_population": "P4 test (May-Aug 2011)",
        "monitoring_n": int(len(p4_test)),
        "feature_reference_stats": ref,
        "tenure_extrapolation": {
            "training_median_tenure": float(ref["tenure_days"]["median"]),
            "training_max_tenure": float(ref["tenure_days"]["max"]),
            "test_rows_exceeding_training_max": int((p4_test["tenure_days"] > ref["tenure_days"]["max"]).sum()),
            "test_tenure_max": float(p4_test["tenure_days"].max()),
        },
        "risk_score_reference": {
            "mean": float(data["stage10_customer"]["risk_score"].mean()),
            "median": float(data["stage10_customer"]["risk_score"].median()),
            "p05": float(data["stage10_customer"]["risk_score"].quantile(0.05)),
            "p95": float(data["stage10_customer"]["risk_score"].quantile(0.95)),
        },
        "segment_reference": data["stage10_segment"].to_dict(orient="records"),
        "campaign_reference": {
            "global_capacity": 200,
            "selected_count": int(len(data["stage12_shortlist"])),
            "by_segment": data["stage12_shortlist"]["customer_segment"].value_counts().to_dict(),
        },
        "outcome_reference": {
            "final_holdout_AP": data["stage9_metrics"]["average_precision"],
            "final_holdout_ROC_AUC": data["stage9_metrics"]["roc_auc"],
            "final_holdout_top20_precision": data["stage9_metrics"]["top20_overall"]["precision"],
            "final_holdout_top20_recall": data["stage9_metrics"]["top20_overall"]["recall"],
            "final_holdout_top20_lift": data["stage9_metrics"]["top20_overall"]["lift"],
            "final_holdout_brier": data["stage9_metrics"]["brier"],
            "final_holdout_log_loss": data["stage9_metrics"]["log_loss"],
            "final_holdout_n": data["stage9_metrics"]["n_test"],
        },
    }
    return baseline


def write_outputs(data, ref, p4_train, demonstration):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

    # monitoring_framework.json
    mf = monitoring_framework_json(data, ref)
    with open(os.path.join(OUTPUT_DIR, "monitoring_framework.json"), "w", encoding="utf-8") as f:
        json.dump(mf, f, indent=2)

    # monitoring_thresholds.json
    mt = monitoring_thresholds_json()
    with open(os.path.join(OUTPUT_DIR, "monitoring_thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(mt, f, indent=2)

    # CSV rules
    data_quality_rules().to_csv(os.path.join(OUTPUT_DIR, "data_quality_rules.csv"), index=False)
    feature_drift_rules().to_csv(os.path.join(OUTPUT_DIR, "feature_drift_rules.csv"), index=False)
    model_monitoring_rules().to_csv(os.path.join(OUTPUT_DIR, "model_monitoring_rules.csv"), index=False)
    outcome_monitoring_rules().to_csv(os.path.join(OUTPUT_DIR, "outcome_monitoring_rules.csv"), index=False)
    decision_monitoring_rules().to_csv(os.path.join(OUTPUT_DIR, "decision_monitoring_rules.csv"), index=False)
    governance_responsibilities().to_csv(os.path.join(OUTPUT_DIR, "governance_responsibilities.csv"), index=False)

    # historical baseline
    hb = historical_baseline(data, ref, p4_train)
    with open(os.path.join(OUTPUT_DIR, "historical_monitoring_baseline.json"), "w", encoding="utf-8") as f:
        json.dump(hb, f, indent=2)

    # monitoring demonstration
    demonstration.to_csv(os.path.join(OUTPUT_DIR, "monitoring_demonstration.csv"), index=False)

    # figure: tenure extrapolation
    merged = data["features"].merge(data["labels"], on=["customer_id", "snapshot_timestamp"], how="inner", validate="one_to_one")
    for c in ["split", "p4_eligible", "p3_eligible"]:
        if f"{c}_x" in merged.columns and f"{c}_y" in merged.columns:
            assert (merged[f"{c}_x"] == merged[f"{c}_y"]).all()
            merged = merged.drop(columns=[f"{c}_y"]).rename(columns={f"{c}_x": c})
    p4_train_df = merged[merged["p4_eligible"] & (merged["split"] == "train")]
    p4_test_df = merged[merged["p4_eligible"] & (merged["split"] == "test")]
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=200)
    fig.patch.set_facecolor("#F7F5F0")
    ax.set_facecolor("#F7F5F0")
    ax.hist(p4_train_df["tenure_days"].dropna(), bins=40, alpha=0.6, label="Training (max 365)", color="#2A9D8F", edgecolor="#1B2A4A", linewidth=0.5)
    ax.hist(p4_test_df["tenure_days"].dropna(), bins=40, alpha=0.6, label="Test", color="#C16A4A", edgecolor="#1B2A4A", linewidth=0.5)
    ax.axvline(365, color="#1B2A4A", linestyle="--", linewidth=1.2, label="Training max (365)")
    ax.set_xlabel("tenure_days", color="#1B2A4A", fontsize=9)
    ax.set_ylabel("Count", color="#1B2A4A", fontsize=9)
    ax.set_title("Stage 14 — Tenure Distribution: Training vs Test (Extrapolation)", fontsize=11, color="#1B2A4A", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", color="#D8D2C8", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    fig.text(0.5, -0.02, "Historical observation, not a live monitoring result. Training median ~178 days, max 365 days.",
             ha="center", fontsize=8, color="#6B7A8D")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, "figure_tenure_extrapolation.png"), facecolor=fig.get_facecolor(), bbox_inches="tight", dpi=200)
    plt.close(fig)

    # figure: feature PSI summary
    psi_rows = [r for r in demonstration.to_dict(orient="records") if r["domain"] == "feature_drift"]
    fig, ax = plt.subplots(figsize=(9.0, 5.0), dpi=200)
    fig.patch.set_facecolor("#F7F5F0")
    ax.set_facecolor("#F7F5F0")
    names = [r["feature"] for r in psi_rows]
    vals = [r["value"] if r["value"] is not None else 0 for r in psi_rows]
    colors = ["#C16A4A" if (v or 0) >= 0.25 else ("#C16A4A" if (v or 0) >= 0.10 else "#2A9D8F") for v in vals]
    ax.barh(names, vals, color=colors, edgecolor="#1B2A4A", linewidth=0.8)
    ax.axvline(0.10, color="#6B7A8D", linestyle="--", linewidth=1.0, label="Warning 0.10")
    ax.axvline(0.25, color="#1B2A4A", linestyle="--", linewidth=1.0, label="Critical 0.25")
    ax.set_xlabel("PSI (train vs test)", color="#1B2A4A", fontsize=9)
    ax.set_title("Stage 14 — Feature Drift PSI (Historical: P4 train vs P4 test)", fontsize=11, color="#1B2A4A", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(axis="x", color="#D8D2C8", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    fig.text(0.5, -0.02, "Historical retrospective comparison, not a live monitoring result.",
             ha="center", fontsize=8, color="#6B7A8D")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, "figure_feature_psi.png"), facecolor=fig.get_facecolor(), bbox_inches="tight", dpi=200)
    plt.close(fig)

    # stage14 report
    figure_info = []
    for fn in sorted(os.listdir(FIGURE_DIR)):
        if fn.endswith(".png"):
            figure_info.append({"file": fn, "path": os.path.join(FIGURE_DIR, fn), "hash": sha256_file(os.path.join(FIGURE_DIR, fn))})
    csv_files = [
        "data_quality_rules.csv", "feature_drift_rules.csv", "model_monitoring_rules.csv",
        "outcome_monitoring_rules.csv", "decision_monitoring_rules.csv", "governance_responsibilities.csv",
    ]
    csv_info = [{"file": f, "path": os.path.join(OUTPUT_DIR, f), "hash": sha256_file(os.path.join(OUTPUT_DIR, f))} for f in csv_files]
    report = {
        "stage": "14",
        "purpose": "monitoring and model governance framework (design + historical demonstration)",
        "deployment_claim": "No live deployment, dashboard, or production monitoring is claimed.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "domains": ["A_data_quality", "B_feature_population_drift", "C_model_behaviour",
                    "D_outcome_performance", "E_segment_decision", "F_governance_ownership"],
        "figures": figure_info,
        "rule_tables": csv_info,
        "notes": [
            "Static design and historical demonstration only; no live integration or dashboard.",
            "No model retraining, recalibration, or threshold tuning performed.",
            "All thresholds are proposed governance settings requiring business approval.",
            "No threshold labelled validated without evidence.",
            "Tenure extrapolation documented as known limitation, not auto-retrained.",
            "Risk scores are uncalibrated ranking scores, not individual churn probabilities.",
            "Historical revenue is not profit or customer lifetime value.",
            "Global capacity of 200 is a reference, not a universal requirement.",
            "Segment-level historical churn is observed outcome, not intervention response rate.",
            "No automatic customer contact or campaign execution.",
        ],
    }
    with open(os.path.join(OUTPUT_DIR, "stage14_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # reproducibility manifest
    protected_paths = []
    for root, _, files in os.walk(os.path.join(BASE, "outputs")):
        if "stage14" in root:
            continue
        for fn in files:
            protected_paths.append(os.path.join(root, fn))
    # also data processed
    for fn in os.listdir(os.path.join(BASE, "data", "processed")):
        protected_paths.append(os.path.join(BASE, "data", "processed", fn))
    manifest = {
        "stage": "14",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "package_versions": {"pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
        "source_artifact_hashes": {p: sha256_file(p) for p in sorted(set(protected_paths)) if os.path.isfile(p)},
        "output_artifact_hashes": {
            os.path.join(OUTPUT_DIR, "monitoring_framework.json"): sha256_file(os.path.join(OUTPUT_DIR, "monitoring_framework.json")),
            os.path.join(OUTPUT_DIR, "monitoring_thresholds.json"): sha256_file(os.path.join(OUTPUT_DIR, "monitoring_thresholds.json")),
            **{os.path.join(OUTPUT_DIR, f): sha256_file(os.path.join(OUTPUT_DIR, f)) for f in csv_files},
            os.path.join(OUTPUT_DIR, "historical_monitoring_baseline.json"): sha256_file(os.path.join(OUTPUT_DIR, "historical_monitoring_baseline.json")),
            os.path.join(OUTPUT_DIR, "monitoring_demonstration.csv"): sha256_file(os.path.join(OUTPUT_DIR, "monitoring_demonstration.csv")),
            os.path.join(OUTPUT_DIR, "stage14_report.json"): sha256_file(os.path.join(OUTPUT_DIR, "stage14_report.json")),
            **{fi["path"]: fi["hash"] for fi in figure_info},
        },
        "figure_count": len(figure_info),
        "table_count": len(csv_files),
    }
    with open(os.path.join(OUTPUT_DIR, "reproducibility_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return report, manifest


def main():
    data = load_sources()
    ref, p4_train = compute_training_reference(data)
    demonstration = historical_demonstration(data, ref, p4_train)
    report, manifest = write_outputs(data, ref, p4_train, demonstration)
    print(json.dumps({"stage": "14", "figures": len(report["figures"]), "rule_tables": len(report["rule_tables"])}, indent=2))


if __name__ == "__main__":
    main()
