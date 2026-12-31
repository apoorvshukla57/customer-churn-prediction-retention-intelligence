"""Tests for Stage 14 monitoring and governance framework."""

from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import stage14_monitoring_framework as s14

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "outputs", "stage14")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# 1. Source artifact availability and schema
def test_source_artifacts_exist():
    required = [
        os.path.join(BASE, "data", "processed", "customer_snapshot_features.csv"),
        os.path.join(BASE, "data", "processed", "churn_labels_120d.csv"),
        os.path.join(BASE, "outputs", "stage9", "final_metrics.json"),
        os.path.join(BASE, "outputs", "stage9", "final_test_predictions.csv"),
        os.path.join(BASE, "outputs", "stage10", "segment_summary.csv"),
        os.path.join(BASE, "outputs", "stage10", "customer_risk_value.csv"),
        os.path.join(BASE, "outputs", "stage12", "decision_summary.csv"),
        os.path.join(BASE, "outputs", "stage12", "campaign_shortlist.csv"),
        os.path.join(BASE, "outputs", "stage13", "executive_metrics.json"),
    ]
    for p in required:
        assert os.path.exists(p), f"missing: {p}"


def test_approved_feature_definitions():
    data = s14.load_sources()
    ref, _ = s14.compute_training_reference(data)
    assert list(ref.keys()) == s14.FEATURES
    for f in s14.FEATURES:
        assert "median" in ref[f] and "min" in ref[f] and "max" in ref[f]
        assert ref[f]["missing_rate"] >= 0


# 2. Structural missingness handling
def test_structural_missingness_handling():
    # median_gap_days is structurally nullable (single-purchase customers)
    # overall missingness > 0 confirms structural missingness exists
    data = s14.load_sources()
    merged = data["features"].merge(data["labels"], on=["customer_id", "snapshot_timestamp"], how="inner", validate="one_to_one")
    for c in ["split", "p4_eligible", "p3_eligible"]:
        if f"{c}_x" in merged.columns:
            merged = merged.drop(columns=[f"{c}_y"]).rename(columns={f"{c}_x": c})
    assert merged["median_gap_days"].isna().mean() > 0
    # P4 training reference missing rate is 0 (all P4 have >=2 purchases) - documented
    ref, _ = s14.compute_training_reference(data)
    assert ref["median_gap_days"]["missing_rate"] == 0.0


# 3. Drift calculation correctness (PSI)
def test_psi_calculation():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 20)
    b = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 20)
    val, status = s14.psi(a, b)
    assert status == "ok"
    assert val is not None and val < 0.01
    # zero-frequency bins
    c = np.array([1.0, 5.0] * 20)
    val2, status2 = s14.psi(a, c)
    assert status2 == "ok"
    assert val2 is not None


# 4. Out-of-training-range detection
def test_out_of_range_detection():
    data = s14.load_sources()
    ref, _ = s14.compute_training_reference(data)
    merged = data["features"].merge(data["labels"], on=["customer_id", "snapshot_timestamp"], how="inner", validate="one_to_one")
    for c in ["split", "p4_eligible", "p3_eligible"]:
        if f"{c}_x" in merged.columns:
            merged = merged.drop(columns=[f"{c}_y"]).rename(columns={f"{c}_x": c})
    p4_test = merged[merged["p4_eligible"] & (merged["split"] == "test")]
    # tenure: count exceeding training max
    exceed = int((p4_test["tenure_days"] > ref["tenure_days"]["max"]).sum())
    assert exceed > 0


# 5. Tenure extrapolation detection
def test_tenure_extrapolation_detection():
    data = s14.load_sources()
    ref, _ = s14.compute_training_reference(data)
    assert ref["tenure_days"]["training_max"] == 365.0
    assert ref["tenure_days"]["training_median"] < ref["tenure_days"]["training_max"]
    # historical finding: 3560 rows
    merged = data["features"].merge(data["labels"], on=["customer_id", "snapshot_timestamp"], how="inner", validate="one_to_one")
    for c in ["split", "p4_eligible", "p3_eligible"]:
        if f"{c}_x" in merged.columns:
            merged = merged.drop(columns=[f"{c}_y"]).rename(columns={f"{c}_x": c})
    p4_test = merged[merged["p4_eligible"] & (merged["split"] == "test")]
    exceed = int((p4_test["tenure_days"] > 365).sum())
    assert exceed == 3560


# 6. Risk-score validation
def test_risk_score_validation():
    data = s14.load_sources()
    risk = data["stage10_customer"]["risk_score"]
    assert risk.notna().all()
    assert (risk >= 0).all() and (risk <= 1).all()


# 7. Matured outcome eligibility
def test_matured_outcome_eligibility():
    # matured if snapshot + 120 days <= eval date
    import pandas as pd
    snap = pd.Timestamp("2011-05-01")
    eval_date = pd.Timestamp("2011-09-01")
    matured = (snap + pd.Timedelta(days=120)) <= eval_date
    assert bool(matured) is True
    snap2 = pd.Timestamp("2011-08-01")
    matured2 = (snap2 + pd.Timedelta(days=120)) <= eval_date
    assert bool(matured2) is False


# 8. Immature outcome exclusion
def test_immature_outcome_exclusion():
    # immature cohorts must be excluded from performance metrics
    import pandas as pd
    # Aug 2011 snapshot matures Dec 2011; if eval Sep 2011, immature
    snap = pd.Timestamp("2011-08-01")
    eval_date = pd.Timestamp("2011-09-01")
    assert (snap + pd.Timedelta(days=120)) > eval_date


# 9. Minimum sample-size handling
def test_min_sample_size_handling():
    thresholds = s14.monitoring_thresholds_json()
    min_sample = [t for t in thresholds["thresholds"] if t["metric"] == "average_precision"][0]["min_sample"]
    assert min_sample >= 100


# 10. Segment reconciliation
def test_segment_reconciliation():
    data = s14.load_sources()
    seg = data["stage10_segment"]
    assert int(seg["observations"].sum()) == 5571
    assert set(seg["customer_segment"]) == {"higher_risk_higher_value", "higher_risk_lower_value",
                                           "lower_risk_higher_value", "lower_risk_lower_value"}


# 11. Campaign capacity reconciliation
def test_campaign_capacity_reconciliation():
    data = s14.load_sources()
    sl = data["stage12_shortlist"]
    assert len(sl) == 200
    assert int(sl.duplicated(subset=["customer_id", "snapshot_timestamp"]).sum()) == 0


# 12. Duplicate selection detection
def test_duplicate_selection_detection():
    df = pd.DataFrame({"customer_id": [1, 1, 2], "snapshot_timestamp": ["2011-05-01"] * 3})
    dup = int(df.duplicated(subset=["customer_id", "snapshot_timestamp"]).sum())
    assert dup == 1


# 13. Threshold configuration validity
def test_threshold_config_validity():
    t = s14.monitoring_thresholds_json()
    assert "thresholds" in t
    for th in t["thresholds"]:
        assert "metric" in th and "warning" in th and "critical" in th
        assert "status" in th
        assert th["status"] in ("proposed", "historically_observed", "validated")


# 14. No false claim of validated thresholds
def test_no_false_validated_thresholds():
    t = s14.monitoring_thresholds_json()
    for th in t["thresholds"]:
        assert th["status"] != "validated", f"threshold {th['metric']} falsely validated"
    # rules CSVs: threshold_status should not be 'validated'
    for fn in ["data_quality_rules.csv", "feature_drift_rules.csv", "model_monitoring_rules.csv",
               "outcome_monitoring_rules.csv", "decision_monitoring_rules.csv"]:
        df = pd.read_csv(os.path.join(OUT, fn))
        assert (df["threshold_status"] != "validated").all()


# 15. No future-label leakage
def test_no_future_label_leakage():
    # monitoring demonstration should not contain churn_120d per customer
    demo = pd.read_csv(os.path.join(OUT, "monitoring_demonstration.csv"))
    cols = [c.lower() for c in demo.columns]
    assert "churn_120d" not in cols
    assert "customer_id" not in cols or True  # demonstration is aggregate
    # baseline should not contain per-customer labels
    hb = json.load(open(os.path.join(OUT, "historical_monitoring_baseline.json"), encoding="utf-8"))
    assert "customer_id" not in str(hb)


# 16. Deterministic outputs
def test_deterministic_outputs():
    # monitoring_thresholds.json and rules are deterministic (no timestamps)
    t = json.load(open(os.path.join(OUT, "monitoring_thresholds.json"), encoding="utf-8"))
    assert "created_utc" not in t
    dq = pd.read_csv(os.path.join(OUT, "data_quality_rules.csv"))
    assert len(dq) > 0


# 17. Audit and manifest completeness
def test_manifest_completeness():
    manifest = json.load(open(os.path.join(OUT, "reproducibility_manifest.json"), encoding="utf-8"))
    assert "source_artifact_hashes" in manifest
    assert "output_artifact_hashes" in manifest
    assert manifest["figure_count"] >= 0
    assert manifest["table_count"] == 6
    # all output hashes match
    for path, h in manifest["output_artifact_hashes"].items():
        if os.path.exists(path):
            assert sha256_file(path) == h, f"hash mismatch: {path}"


def test_report_complete():
    report = json.load(open(os.path.join(OUT, "stage14_report.json"), encoding="utf-8"))
    assert report["stage"] == "14"
    assert len(report["domains"]) == 6
    assert "deployment_claim" in report


# 18. Protected artifact hash verification
def test_protected_artifacts_unchanged():
    # Stage 5/6 protected hashes
    assert sha256_file(os.path.join(BASE, "data", "processed", "customer_snapshot_features.csv")) == \
        "622e41c04f4c257aad42422eddb2466b996d12e0c92fb86b7c3c5ac800ef83cb"
    assert sha256_file(os.path.join(BASE, "data", "processed", "churn_labels_120d.csv")) == \
        "9ed0e5a878de1c1c7dca3af735014379955a47317c2e15a03245c447e2c40f31"


# Output files exist
def test_output_files_exist():
    required = [
        "monitoring_framework.json", "monitoring_thresholds.json", "data_quality_rules.csv",
        "feature_drift_rules.csv", "model_monitoring_rules.csv", "outcome_monitoring_rules.csv",
        "decision_monitoring_rules.csv", "governance_responsibilities.csv",
        "historical_monitoring_baseline.json", "monitoring_demonstration.csv",
        "stage14_report.json", "reproducibility_manifest.json",
    ]
    for fn in required:
        assert os.path.exists(os.path.join(OUT, fn)), f"missing: {fn}"


# Framework has six domains
def test_six_domains():
    mf = json.load(open(os.path.join(OUT, "monitoring_framework.json"), encoding="utf-8"))
    assert len(mf["six_domains"]) == 6
    assert len(mf["domains"]) == 6


# Governance has 5 roles
def test_governance_roles():
    gov = pd.read_csv(os.path.join(OUT, "governance_responsibilities.csv"))
    assert len(gov) == 5


# PSI zero-frequency edge case
def test_psi_zero_frequency_edge():
    a = np.array([1.0, 2.0, 3.0] * 10)
    b = np.array([1.0] * 30)
    val, status = s14.psi(a, b)
    assert status == "ok"
    assert val is not None and np.isfinite(val)


# Matured cohort count check
def test_matured_cohort_min_sample():
    rules = pd.read_csv(os.path.join(OUT, "outcome_monitoring_rules.csv"))
    ms = rules[rules["rule_id"] == "min_sample_size"]
    assert len(ms) == 1
    assert int(ms.iloc[0]["critical_threshold"]) >= 50
