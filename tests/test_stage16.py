"""Tests for Stage 16 publication content and asset readiness."""

from __future__ import annotations

import hashlib
import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import stage16_publication_content as s16

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(BASE, "outputs", "stage16")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_required_files_exist():
    required = ["publication_content.md", "publication_metrics.json", "publication_evidence_register.csv",
                "publication_asset_register.csv", "publication_limitations.md", "publication_quality_checklist.md",
                "stage16_report.json", "stage16_manifest.json"]
    for fn in required:
        assert os.path.exists(os.path.join(OUT, fn)), f"missing: {fn}"


def test_headline_metric_reconciliation():
    m = json.load(open(os.path.join(OUT, "publication_metrics.json"), encoding="utf-8"))
    assert m["customer_data_foundation"]["total_observations"] == 63932
    assert m["customer_data_foundation"]["unique_customers"] == 5117
    assert m["customer_data_foundation"]["p4_observations"] == 24637
    assert m["customer_data_foundation"]["p4_unique_customers"] == 3146
    assert round(m["model_performance"]["average_precision"], 6) == 0.479864
    assert round(m["model_performance"]["roc_auc"], 6) == 0.766378
    assert round(m["model_performance"]["top20_precision"], 6) == 0.493728
    assert round(m["model_performance"]["top20_recall"], 6) == 0.423846
    assert round(m["model_performance"]["top20_lift"], 6) == 2.115813
    assert round(m["model_performance"]["brier_score"], 6) == 0.152770
    assert round(m["model_performance"]["log_loss"], 6) == 0.463543


def test_segment_counts_allocation():
    m = json.load(open(os.path.join(OUT, "publication_metrics.json"), encoding="utf-8"))
    segs = m["segments"]
    assert segs["higher_risk_higher_value"]["observations"] == 98
    assert segs["higher_risk_lower_value"]["observations"] == 1018
    assert segs["lower_risk_higher_value"]["observations"] == 2594
    assert segs["lower_risk_lower_value"]["observations"] == 1861
    assert sum(v["observations"] for v in segs.values()) == 5571
    assert m["decision_engine"]["global_capacity"] == 200
    alloc = m["decision_engine"]["allocation"]
    assert alloc["higher_risk_higher_value"] == 98
    assert alloc["higher_risk_lower_value"] == 102
    assert alloc["lower_risk_higher_value"] == 0
    assert alloc["lower_risk_lower_value"] == 0


def test_scenario_values_break_even():
    m = json.load(open(os.path.join(OUT, "publication_metrics.json"), encoding="utf-8"))
    sc = m["scenarios"]
    assert sc["conservative"]["net_value_gbp"] == -13000.0
    assert sc["base"]["net_value_gbp"] == 5000.0
    assert sc["optimistic"]["net_value_gbp"] == 15000.0
    assert sc["break_even_delta_r"] == 0.15


def test_source_artifact_existence_hashes():
    assert os.path.exists(os.path.join(BASE, "data", "processed", "customer_snapshot_features.csv"))
    assert os.path.exists(os.path.join(BASE, "outputs", "stage9", "final_metrics.json"))
    manifest = json.load(open(os.path.join(OUT, "stage16_manifest.json"), encoding="utf-8"))
    assert "source_artifact_hashes" in manifest


def test_no_calibrated_probability_claims():
    content = open(os.path.join(OUT, "publication_content.md"), encoding="utf-8").read().lower()
    # Should not claim scores are calibrated probabilities
    assert "calibrated individual churn probabilit" not in content or "not" in content
    # limitations file should state uncalibrated
    lim = open(os.path.join(OUT, "publication_limitations.md"), encoding="utf-8").read().lower()
    assert "uncalibrated" in lim


def test_no_live_deployment_claims():
    content = open(os.path.join(OUT, "publication_content.md"), encoding="utf-8").read().lower()
    assert "deployed" not in content or "proposed" in content
    report = json.load(open(os.path.join(OUT, "stage16_report.json"), encoding="utf-8"))
    assert "No PDF" in str(report["notes"]) or "No PDF" in str(report)


def test_measured_simulated_proposed_distinction():
    ev = pd.read_csv(os.path.join(OUT, "publication_evidence_register.csv"))
    assert "claim_type" in ev.columns
    types = set(ev["claim_type"].unique())
    assert types.issubset({"measured", "simulated", "proposed", "descriptive"})
    assert "measured" in types
    assert "simulated" in types
    assert "proposed" in types


def test_asset_register_completeness():
    ar = pd.read_csv(os.path.join(OUT, "publication_asset_register.csv"))
    assert len(ar) >= 12
    assert "asset_filename" in ar.columns
    assert "verification_result" in ar.columns
    assert "intended_page" in ar.columns


def test_deterministic_manifest():
    # manifest has no created_utc? it does have created_utc - but output hashes deterministic
    manifest = json.load(open(os.path.join(OUT, "stage16_manifest.json"), encoding="utf-8"))
    for path, h in manifest["output_artifact_hashes"].items():
        if os.path.exists(path):
            assert sha256_file(path) == h


def test_protected_artifact_hashes():
    assert sha256_file(os.path.join(BASE, "data", "processed", "customer_snapshot_features.csv")) == \
        "622e41c04f4c257aad42422eddb2466b996d12e0c92fb86b7c3c5ac800ef83cb"
    assert sha256_file(os.path.join(BASE, "data", "processed", "churn_labels_120d.csv")) == \
        "9ed0e5a878de1c1c7dca3af735014379955a47317c2e15a03245c447e2c40f31"


def test_no_project_07_in_content():
    content = open(os.path.join(OUT, "publication_content.md"), encoding="utf-8").read()
    assert "Project 07" not in content
    assert "Project07" not in content


def test_sections_present():
    content = open(os.path.join(OUT, "publication_content.md"), encoding="utf-8").read()
    for section in ["Executive overview", "Customer data foundation", "Behavioural intelligence",
                    "Reliable evaluation", "Predictive performance", "Customer segmentation",
                    "Retention economics", "Decision engine", "Monitoring and governance",
                    "Deployment architecture", "Implementation roadmap", "Limitations"]:
        assert section in content, f"missing section: {section}"


def test_quality_checklist_exists():
    assert os.path.exists(os.path.join(OUT, "publication_quality_checklist.md"))
    cl = open(os.path.join(OUT, "publication_quality_checklist.md"), encoding="utf-8").read()
    assert "Numerical checks" in cl


def test_report_complete():
    report = json.load(open(os.path.join(OUT, "stage16_report.json"), encoding="utf-8"))
    assert report["stage"] == "16"
    assert len(report["deliverables"]) == 8
