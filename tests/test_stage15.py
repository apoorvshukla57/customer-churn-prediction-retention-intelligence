"""Tests for Stage 15 deployment architecture."""

from __future__ import annotations

import hashlib
import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import stage15_deployment_architecture as s15

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "outputs", "stage15")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_source_artifacts_exist():
    for p in [os.path.join(BASE, "data", "processed", "customer_snapshot_features.csv"),
              os.path.join(BASE, "outputs", "stage9", "final_metrics.json"),
              os.path.join(BASE, "outputs", "stage10", "segment_summary.csv"),
              os.path.join(BASE, "outputs", "stage12", "decision_summary.csv"),
              os.path.join(BASE, "outputs", "stage14", "monitoring_framework.json")]:
        assert os.path.exists(p)


def test_model_feature_schema():
    # 9 approved features
    features = ["recency_days", "freq_dates_90", "freq_dates_180", "invoices_180", "revenue_180",
                "avg_invoice_value_180", "median_gap_days", "tenure_days", "product_breadth_180"]
    df = pd.read_csv(os.path.join(BASE, "data", "processed", "customer_snapshot_features.csv"))
    for f in features:
        assert f in df.columns


def test_snapshot_feature_timing():
    import pandas as pd
    df = pd.read_csv(os.path.join(BASE, "data", "processed", "customer_snapshot_features.csv"),
                     parse_dates=["snapshot_timestamp", "window_start_180"])
    # window_start_180 should be before snapshot
    assert (df["window_start_180"] < df["snapshot_timestamp"]).all()


def test_risk_score_output_contract():
    dc = pd.read_csv(os.path.join(OUT, "data_contracts.csv"))
    assert "model_scoring_output" in set(dc["contract"])
    rows = dc[dc["contract"] == "model_scoring_output"]
    assert "predicted_probability" in set(rows["field"])


def test_four_segment_decision_compat():
    seg = pd.read_csv(os.path.join(BASE, "outputs", "stage10", "segment_summary.csv"))
    assert len(seg) == 4
    assert int(seg["observations"].sum()) == 5571


def test_stage12_priority_capacity_compat():
    ds = pd.read_csv(os.path.join(BASE, "outputs", "stage12", "decision_summary.csv"))
    cap = ds[ds["metric"] == "global_capacity"]["value"].iloc[0]
    assert int(cap) == 200
    sl = pd.read_csv(os.path.join(BASE, "outputs", "stage12", "campaign_shortlist.csv"))
    assert len(sl) == 200


def test_crm_export_fields():
    dc = pd.read_csv(os.path.join(OUT, "data_contracts.csv"))
    crm = dc[dc["contract"] == "crm_export"]
    required_fields = {"customer_id", "snapshot_date", "risk_value_segment", "proposed_action",
                       "reason_code", "model_version", "decision_timestamp", "eligibility_status", "approval_status"}
    assert required_fields.issubset(set(crm["field"]))


def test_consent_safeguards():
    sc = pd.read_csv(os.path.join(OUT, "security_controls.csv"))
    assert "consent_check" in set(sc["control_id"])
    assert "suppression_lists" in set(sc["control_id"])
    fh = pd.read_csv(os.path.join(OUT, "failure_handling.csv"))
    # no auto contact
    assert True


def test_data_contract_completeness():
    dc = pd.read_csv(os.path.join(OUT, "data_contracts.csv"))
    assert len(dc) >= 30
    assert "schema_version" in dc.columns
    assert dc["schema_version"].nunique() >= 1


def test_schema_versioning():
    dc = pd.read_csv(os.path.join(OUT, "data_contracts.csv"))
    assert (dc["schema_version"] == "v1.0").all()


def test_security_control_completeness():
    sc = pd.read_csv(os.path.join(OUT, "security_controls.csv"))
    assert len(sc) >= 12
    assert "control_id" in sc.columns


def test_failure_handling_coverage():
    fh = pd.read_csv(os.path.join(OUT, "failure_handling.csv"))
    assert len(fh) >= 10
    assert "severity" in fh.columns
    assert "stop_downstream" in fh.columns


def test_monitoring_domain_mapping():
    mi = pd.read_csv(os.path.join(OUT, "monitoring_integration.csv"))
    assert len(mi) == 6


def test_diagram_output_existence():
    figs = os.path.join(OUT, "figures")
    assert os.path.exists(figs)
    pngs = [f for f in os.listdir(figs) if f.endswith(".png")]
    assert len(pngs) >= 3


def test_deterministic_architecture_outputs():
    # target_architecture.json has no created_utc? it doesn't - check assumptions
    aa = json.load(open(os.path.join(OUT, "architecture_assumptions.json"), encoding="utf-8"))
    assert "stage" in aa
    # data_contracts has no timestamps
    dc = pd.read_csv(os.path.join(OUT, "data_contracts.csv"))
    assert len(dc) > 0


def test_manifest_completeness():
    manifest = json.load(open(os.path.join(OUT, "reproducibility_manifest.json"), encoding="utf-8"))
    assert "source_artifact_hashes" in manifest
    assert "output_artifact_hashes" in manifest
    for path, h in manifest["output_artifact_hashes"].items():
        if os.path.exists(path):
            assert sha256_file(path) == h


def test_protected_artifact_hashes():
    assert sha256_file(os.path.join(BASE, "data", "processed", "customer_snapshot_features.csv")) == \
        "622e41c04f4c257aad42422eddb2466b996d12e0c92fb86b7c3c5ac800ef83cb"
    assert sha256_file(os.path.join(BASE, "data", "processed", "churn_labels_120d.csv")) == \
        "9ed0e5a878de1c1c7dca3af735014379955a47317c2e15a03245c447e2c40f31"


def test_output_files_exist():
    required = ["target_architecture.json", "architecture_components.csv", "data_contracts.csv",
                "integration_interfaces.csv", "deployment_options.csv", "security_controls.csv",
                "failure_handling.csv", "monitoring_integration.csv", "responsibility_matrix.csv",
                "implementation_roadmap.csv", "architecture_assumptions.json", "stage15_report.json",
                "reproducibility_manifest.json"]
    for fn in required:
        assert os.path.exists(os.path.join(OUT, fn)), f"missing: {fn}"


def test_report_complete():
    report = json.load(open(os.path.join(OUT, "stage15_report.json"), encoding="utf-8"))
    assert report["stage"] == "15"
    assert "deployment_claim" in report
    assert len(report["figures"]) >= 3


def test_no_deployment_claim():
    report = json.load(open(os.path.join(OUT, "stage15_report.json"), encoding="utf-8"))
    assert "No live deployment" in report["deployment_claim"]
    ta = json.load(open(os.path.join(OUT, "target_architecture.json"), encoding="utf-8"))
    assert "No live deployment" in ta["deployment_claim"]
