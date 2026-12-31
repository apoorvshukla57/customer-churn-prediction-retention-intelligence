"""Tests for Stage 13 executive reporting assets."""

from __future__ import annotations

import hashlib
import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import stage13_executive_reporting as s13


BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STAGE13_DIR = os.path.join(BASE, "outputs", "stage13")


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# 1. Source artifact availability
# ---------------------------------------------------------------------------
def test_source_artifacts_exist():
    required = [
        os.path.join(BASE, "data", "processed", "customer_snapshot_features.csv"),
        os.path.join(BASE, "data", "processed", "churn_labels_120d.csv"),
        os.path.join(BASE, "outputs", "stage9", "final_test_predictions.csv"),
        os.path.join(BASE, "outputs", "stage9", "final_metrics.json"),
        os.path.join(BASE, "outputs", "stage10", "customer_risk_value.csv"),
        os.path.join(BASE, "outputs", "stage10", "segment_summary.csv"),
        os.path.join(BASE, "outputs", "stage10", "historical_value_summary.json"),
        os.path.join(BASE, "outputs", "stage11", "scenario_summary.csv"),
        os.path.join(BASE, "outputs", "stage11", "sensitivity_analysis.csv"),
        os.path.join(BASE, "outputs", "stage12", "campaign_shortlist.csv"),
        os.path.join(BASE, "outputs", "stage12", "decision_summary.csv"),
    ]
    for path in required:
        assert os.path.exists(path), f"missing source artifact: {path}"


# ---------------------------------------------------------------------------
# 2. Input schema and population validation
# ---------------------------------------------------------------------------
def test_input_schemas():
    data = s13.load_source_data()
    assert "merged" in data
    assert data["merged"].shape[0] == 63932
    assert "customer_id" in data["merged"].columns
    assert "snapshot_timestamp" in data["merged"].columns
    assert "churn_120d" in data["merged"].columns
    assert "p4_eligible" in data["merged"].columns


def test_p4_population():
    data = s13.load_source_data()
    p4 = data["merged"][data["merged"]["p4_eligible"]]
    assert len(p4) == 24637
    assert p4["customer_id"].nunique() == 3146


# ---------------------------------------------------------------------------
# 3. Metric reconciliation to approved source outputs
# ---------------------------------------------------------------------------
def test_stage9_metrics_reconcile():
    data = s13.load_source_data()
    m9 = data["stage9_metrics"]
    assert abs(m9["average_precision"] - 0.479864) < 1e-4
    assert abs(m9["roc_auc"] - 0.766378) < 1e-4
    assert abs(m9["brier"] - 0.152770) < 1e-4
    assert abs(m9["log_loss"] - 0.463543) < 1e-4


def test_stage10_segment_counts_reconcile():
    data = s13.load_source_data()
    seg = data["stage10_segment"]
    assert int(seg.loc[seg.customer_segment == "higher_risk_higher_value", "observations"].iloc[0]) == 98
    assert int(seg.loc[seg.customer_segment == "higher_risk_lower_value", "observations"].iloc[0]) == 1018
    assert int(seg.loc[seg.customer_segment == "lower_risk_higher_value", "observations"].iloc[0]) == 2594
    assert int(seg.loc[seg.customer_segment == "lower_risk_lower_value", "observations"].iloc[0]) == 1861


def test_stage12_allocation_reconcile():
    data = s13.load_source_data()
    shortlist = data["stage12_shortlist"]
    assert len(shortlist) == 200
    seg_counts = shortlist["customer_segment"].value_counts().to_dict()
    assert seg_counts.get("higher_risk_higher_value", 0) == 98
    assert seg_counts.get("higher_risk_lower_value", 0) == 102
    assert seg_counts.get("lower_risk_higher_value", 0) == 0
    assert seg_counts.get("lower_risk_lower_value", 0) == 0


# ---------------------------------------------------------------------------
# 4. Correct P4 temporal split values
# ---------------------------------------------------------------------------
def test_p4_split_values():
    data = s13.load_source_data()
    split_stats = s13.compute_p4_split_stats(data["merged"])
    train = split_stats[split_stats.split == "train"].iloc[0]
    purged = split_stats[split_stats.split == "purged"].iloc[0]
    test = split_stats[split_stats.split == "test"].iloc[0]
    assert int(train.observations) == 11999
    assert int(purged.observations) == 7067
    assert int(test.observations) == 5571
    assert abs(train.churn_rate - 0.2649) < 1e-3
    assert abs(purged.churn_rate - 0.3669) < 1e-3
    assert abs(test.churn_rate - 0.2334) < 1e-3


# ---------------------------------------------------------------------------
# 5. Correct Stage 9 holdout metrics
# ---------------------------------------------------------------------------
def test_stage9_holdout_metrics():
    data = s13.load_source_data()
    m9 = data["stage9_metrics"]
    assert abs(m9["average_precision"] - 0.479864) < 1e-4
    assert abs(m9["roc_auc"] - 0.766378) < 1e-4
    assert abs(m9["top20_overall"]["precision"] - 0.493728) < 1e-4
    assert abs(m9["top20_overall"]["recall"] - 0.423846) < 1e-4
    assert abs(m9["top20_overall"]["lift"] - 2.115813) < 1e-4


# ---------------------------------------------------------------------------
# 6. Correct Stage 10 segment counts and shares
# ---------------------------------------------------------------------------
def test_stage10_segment_shares():
    data = s13.load_source_data()
    seg = data["stage10_segment"]
    total = int(seg.observations.sum())
    assert total == 5571
    shares = seg.set_index("customer_segment")["percentage"].to_dict()
    assert abs(shares["higher_risk_higher_value"] - 0.017591) < 1e-4
    assert abs(shares["higher_risk_lower_value"] - 0.182732) < 1e-4
    assert abs(shares["lower_risk_higher_value"] - 0.465626) < 1e-4
    assert abs(shares["lower_risk_lower_value"] - 0.334051) < 1e-4


# ---------------------------------------------------------------------------
# 7. Correct Stage 11 scenario and sensitivity values
# ---------------------------------------------------------------------------
def test_stage11_scenarios():
    data = s13.load_source_data()
    scen = data["stage11_scenario"]
    cons = scen[scen.scenario_name == "conservative"].iloc[0]
    base = scen[scen.scenario_name == "base"].iloc[0]
    opt = scen[scen.scenario_name == "optimistic"].iloc[0]
    assert abs(cons.expected_net_value - (-13000.0)) < 1e-6
    assert abs(base.expected_net_value - 5000.0) < 1e-6
    assert abs(opt.expected_net_value - 15000.0) < 1e-6


def test_stage11_sensitivity_range():
    data = s13.load_source_data()
    sens = data["stage11_sensitivity"]
    dr_set = set(sens["incremental_retention_improvement"].unique())
    assert 0.02 in dr_set
    assert 0.20 in dr_set
    assert 0.30 in dr_set
    conditions = set(sens["break_even_condition"].unique())
    assert "negative" in conditions
    assert "breakeven" in conditions
    assert "positive" in conditions


# ---------------------------------------------------------------------------
# 8. No leakage fields in executive outputs
# ---------------------------------------------------------------------------
def test_no_leakage_fields_in_outputs():
    for fname in [
        "executive_cohort_summary.csv",
        "executive_model_performance.csv",
        "executive_customer_segments.csv",
        "executive_campaign_allocation.csv",
        "executive_economics_scenarios.csv",
    ]:
        path = os.path.join(STAGE13_DIR, fname)
        df = pd.read_csv(path)
        cols = [c.lower() for c in df.columns]
        assert "churn_120d" not in cols
        assert "churn_label" not in cols
        assert "future" not in " ".join(cols)


# ---------------------------------------------------------------------------
# 9. Chart/table reconciliation
# ---------------------------------------------------------------------------
def test_figures_exist():
    expected = [
        "figure1_churn_overview.png",
        "figure2_churn_by_split.png",
        "figure3_model_performance.png",
        "figure4_customer_segments.png",
        "figure5_campaign_allocation.png",
        "figure6_retention_economics.png",
        "figure7_decision_framework.png",
    ]
    for fname in expected:
        path = os.path.join(STAGE13_DIR, "figures", fname)
        assert os.path.exists(path), f"missing figure: {fname}"
        assert os.path.getsize(path) > 0


def test_csv_outputs_exist():
    expected = [
        "executive_cohort_summary.csv",
        "executive_model_performance.csv",
        "executive_customer_segments.csv",
        "executive_campaign_allocation.csv",
        "executive_economics_scenarios.csv",
    ]
    for fname in expected:
        path = os.path.join(STAGE13_DIR, fname)
        assert os.path.exists(path), f"missing csv: {fname}"
        df = pd.read_csv(path)
        assert len(df) > 0


# ---------------------------------------------------------------------------
# 10. Deterministic numeric outputs
# ---------------------------------------------------------------------------
def test_executive_metrics_deterministic():
    path = os.path.join(STAGE13_DIR, "executive_metrics.json")
    m1 = json.load(open(path, encoding="utf-8"))
    # Reload source and regenerate metrics in-memory; compare key values.
    data = s13.load_source_data()
    metrics = s13.build_executive_metrics(data)
    m2_vals = {row["metric"]: row["value"] for row in metrics["executive_metrics"]}
    m1_vals = {row["metric"]: row["value"] for row in m1["executive_metrics"]}
    assert m1_vals == m2_vals


# ---------------------------------------------------------------------------
# 11. Output file hashes and manifest completeness
# ---------------------------------------------------------------------------
def test_manifest_complete():
    manifest_path = os.path.join(STAGE13_DIR, "reproducibility_manifest.json")
    assert os.path.exists(manifest_path)
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    assert "source_artifact_hashes" in manifest
    assert "output_artifact_hashes" in manifest
    assert manifest["figure_count"] == 7
    assert manifest["table_count"] == 5


def test_report_json_complete():
    report_path = os.path.join(STAGE13_DIR, "stage13_report.json")
    assert os.path.exists(report_path)
    report = json.load(open(report_path, encoding="utf-8"))
    assert report["stage"] == "13"
    assert len(report["figures"]) == 7
    assert len(report["executive_tables"]) == 5


# ---------------------------------------------------------------------------
# 12. Protected artifacts unchanged (read-only check)
# ---------------------------------------------------------------------------
def test_protected_artifacts_unchanged():
    expected = {
        os.path.join(BASE, "data", "processed", "customer_snapshot_features.csv"): "622e41c04f4c257aad42422eddb2466b996d12e0c92fb86b7c3c5ac800ef83cb",
        os.path.join(BASE, "data", "processed", "churn_labels_120d.csv"): "9ed0e5a878de1c1c7dca3af735014379955a47317c2e15a03245c447e2c40f31",
    }
    for path, expected_hash in expected.items():
        actual = sha256_file(path)
        assert actual == expected_hash, f"hash mismatch for {path}"
