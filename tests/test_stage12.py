"""Tests for Stage 12 retention decision engine."""

from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import stage12_decision_engine as s12


def _make_df(rows):
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Eligibility rules
# ---------------------------------------------------------------------------
def test_eligibility_accepts_valid_row():
    row = pd.Series({
        "customer_id": 1,
        "snapshot_timestamp": pd.Timestamp("2011-05-01"),
        "risk_score": 0.5,
        "risk_rank": 1,
        "risk_category": "higher_risk",
        "historical_revenue_180": 100.0,
        "historical_value_category": "higher_value",
        "customer_segment": "higher_risk_higher_value",
        "recency_days": 10,
        "freq_dates_180": 2,
        "invoices_180": 1,
        "product_breadth_180": 1,
        "tenure_days": 100,
    })
    assert s12.classify_eligibility(row) is None


def test_exclusion_invalid_risk():
    row = pd.Series({
        "customer_id": 1, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
        "risk_score": 0.5, "risk_rank": 1, "risk_category": None,
        "historical_revenue_180": 100.0, "historical_value_category": "higher_value",
        "customer_segment": "higher_risk_higher_value",
        "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
        "product_breadth_180": 1, "tenure_days": 100,
    })
    assert s12.classify_eligibility(row) == s12.EXCLUSION_INVALID_RISK


def test_exclusion_invalid_value():
    row = pd.Series({
        "customer_id": 1, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
        "risk_score": 0.5, "risk_rank": 1, "risk_category": "higher_risk",
        "historical_revenue_180": 100.0, "historical_value_category": None,
        "customer_segment": "higher_risk_higher_value",
        "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
        "product_breadth_180": 1, "tenure_days": 100,
    })
    assert s12.classify_eligibility(row) == s12.EXCLUSION_INVALID_VALUE


def test_exclusion_invalid_segment():
    row = pd.Series({
        "customer_id": 1, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
        "risk_score": 0.5, "risk_rank": 1, "risk_category": "higher_risk",
        "historical_revenue_180": 100.0, "historical_value_category": "higher_value",
        "customer_segment": "invalid_segment",
        "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
        "product_breadth_180": 1, "tenure_days": 100,
    })
    assert s12.classify_eligibility(row) == s12.EXCLUSION_INVALID_SEGMENT


def test_exclusion_missing_required_field():
    row = pd.Series({
        "customer_id": 1, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
        "risk_score": 0.5, "risk_rank": 1, "risk_category": "higher_risk",
        "historical_revenue_180": None, "historical_value_category": "higher_value",
        "customer_segment": "higher_risk_higher_value",
        "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
        "product_breadth_180": 1, "tenure_days": 100,
    })
    assert s12.classify_eligibility(row) == s12.EXCLUSION_MISSING_REQUIRED_FIELD


# ---------------------------------------------------------------------------
# Prioritisation and ranking
# ---------------------------------------------------------------------------
def test_segment_priority_order():
    assert s12.SEGMENT_PRIORITY_ORDER == [
        "higher_risk_higher_value",
        "higher_risk_lower_value",
        "lower_risk_higher_value",
        "lower_risk_lower_value",
    ]
    assert s12.SEGMENT_PRIORITY_MAP["higher_risk_higher_value"] == 1
    assert s12.SEGMENT_PRIORITY_MAP["lower_risk_lower_value"] == 4


def test_within_segment_ranking():
    df = pd.DataFrame({
        "customer_id": [3, 1, 2],
        "risk_score": [0.5, 0.5, 0.4],
    })
    ranks = s12.within_segment_rank(df)
    # 0.5 tie broken by customer_id ascending: 1 first, 3 second, then 2
    assert ranks.loc[df.index[0]] == 2  # customer_id 3
    assert ranks.loc[df.index[1]] == 1  # customer_id 1
    assert ranks.loc[df.index[2]] == 3  # customer_id 2


def test_action_assignment():
    assert s12.assign_action("higher_risk_higher_value") == "priority_personalised_retention_review"
    assert s12.assign_action("higher_risk_lower_value") == "lower_cost_automated_engagement"
    assert s12.assign_action("lower_risk_higher_value") == "loyalty_and_relationship_maintenance"
    assert s12.assign_action("lower_risk_lower_value") == "standard_communication_or_no_targeted_intervention"


# ---------------------------------------------------------------------------
# Capacity enforcement
# ---------------------------------------------------------------------------
def test_global_capacity_enforced():
    df = _make_df([
        {"customer_id": i, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
         "risk_score": 0.9 - i * 0.01, "risk_rank": i, "risk_category": "higher_risk",
         "historical_revenue_180": 100.0, "historical_value_category": "higher_value",
         "customer_segment": "higher_risk_higher_value",
         "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
         "product_breadth_180": 1, "tenure_days": 100} for i in range(10)
    ])
    result = s12.build_decisions(df, capacity_scope="global", global_capacity=4)
    assert len(result["selected_decisions"]) == 4
    assert result["selected_decisions"]["campaign_selected"].all()
    assert int(result["summary"]["selected_population"]) == 4


def test_per_segment_capacity_enforced():
    df = _make_df([
        {"customer_id": i, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
         "risk_score": 0.9 - i * 0.01, "risk_rank": i, "risk_category": "higher_risk",
         "historical_revenue_180": 100.0, "historical_value_category": "higher_value",
         "customer_segment": "higher_risk_higher_value",
         "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
         "product_breadth_180": 1, "tenure_days": 100} for i in range(10)
    ])
    result = s12.build_decisions(df, capacity_scope="per_segment", per_segment_capacity=3)
    assert len(result["selected_decisions"]) == 3


def test_zero_global_capacity_selects_none():
    df = _make_df([
        {"customer_id": 1, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
         "risk_score": 0.5, "risk_rank": 1, "risk_category": "higher_risk",
         "historical_revenue_180": 100.0, "historical_value_category": "higher_value",
         "customer_segment": "higher_risk_higher_value",
         "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
         "product_breadth_180": 1, "tenure_days": 100}
    ])
    result = s12.build_decisions(df, capacity_scope="global", global_capacity=0)
    assert len(result["selected_decisions"]) == 0


def test_capacity_above_eligible_selects_all():
    df = _make_df([
        {"customer_id": i, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
         "risk_score": 0.9 - i * 0.01, "risk_rank": i, "risk_category": "higher_risk",
         "historical_revenue_180": 100.0, "historical_value_category": "higher_value",
         "customer_segment": "higher_risk_higher_value",
         "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
         "product_breadth_180": 1, "tenure_days": 100} for i in range(3)
    ])
    result = s12.build_decisions(df, capacity_scope="global", global_capacity=100)
    assert len(result["selected_decisions"]) == 3


# ---------------------------------------------------------------------------
# No duplicates and no future-label leakage
# ---------------------------------------------------------------------------
def test_no_duplicate_customer_snapshot_keys_in_decisions():
    df = _make_df([
        {"customer_id": 1, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
         "risk_score": 0.5, "risk_rank": 1, "risk_category": "higher_risk",
         "historical_revenue_180": 100.0, "historical_value_category": "higher_value",
         "customer_segment": "higher_risk_higher_value",
         "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
         "product_breadth_180": 1, "tenure_days": 100},
        {"customer_id": 1, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
         "risk_score": 0.4, "risk_rank": 2, "risk_category": "lower_risk",
         "historical_revenue_180": 50.0, "historical_value_category": "lower_value",
         "customer_segment": "lower_risk_lower_value",
         "recency_days": 20, "freq_dates_180": 1, "invoices_180": 1,
         "product_breadth_180": 1, "tenure_days": 50},
    ])
    with pytest.raises(ValueError):
        s12.build_decisions(df, capacity_scope="global", global_capacity=10)


def test_no_future_label_columns_in_outputs(tmp_path):
    df = _make_df([
        {"customer_id": 1, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
         "risk_score": 0.5, "risk_rank": 1, "risk_category": "higher_risk",
         "historical_revenue_180": 100.0, "historical_value_category": "higher_value",
         "customer_segment": "higher_risk_higher_value",
         "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
         "product_breadth_180": 1, "tenure_days": 100}
    ])
    result = s12.build_decisions(df, capacity_scope="global", global_capacity=10)
    output_dir = str(tmp_path)
    s12.write_outputs(result, output_dir)
    shortlist = pd.read_csv(os.path.join(output_dir, "campaign_shortlist.csv"))
    assert "churn_120d" not in shortlist.columns
    assert "churn" not in [c.lower() for c in shortlist.columns]


# ---------------------------------------------------------------------------
# Audit metadata
# ---------------------------------------------------------------------------
def test_audit_metadata_contains_run_id_and_hashes():
    df = _make_df([
        {"customer_id": 1, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
         "risk_score": 0.5, "risk_rank": 1, "risk_category": "higher_risk",
         "historical_revenue_180": 100.0, "historical_value_category": "higher_value",
         "customer_segment": "higher_risk_higher_value",
         "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
         "product_breadth_180": 1, "tenure_days": 100}
    ])
    result = s12.build_decisions(df, capacity_scope="global", global_capacity=10)
    assert "run_id" in result["summary"]
    assert "protected_artifact_hashes" in result["summary"]
    assert len(result["summary"]["run_id"]) > 0


# ---------------------------------------------------------------------------
# Population reconciliation
# ---------------------------------------------------------------------------
def test_population_reconciles():
    df = _make_df([
        {"customer_id": i, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
         "risk_score": 0.9 - i * 0.01, "risk_rank": i, "risk_category": "higher_risk",
         "historical_revenue_180": 100.0, "historical_value_category": "higher_value",
         "customer_segment": "higher_risk_higher_value",
         "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
         "product_breadth_180": 1, "tenure_days": 100} for i in range(10)
    ])
    result = s12.build_decisions(df, capacity_scope="global", global_capacity=4)
    summary = result["summary"]
    assert summary["stage10_population"] == 10
    assert summary["eligible_population"] == 10
    assert summary["excluded_population"] == 0
    assert summary["selected_population"] == 4


# ---------------------------------------------------------------------------
# Outputs exist
# ---------------------------------------------------------------------------
def test_stage12_outputs_exist(tmp_path):
    df = _make_df([
        {"customer_id": 1, "snapshot_timestamp": pd.Timestamp("2011-05-01"),
         "risk_score": 0.5, "risk_rank": 1, "risk_category": "higher_risk",
         "historical_revenue_180": 100.0, "historical_value_category": "higher_value",
         "customer_segment": "higher_risk_higher_value",
         "recency_days": 10, "freq_dates_180": 2, "invoices_180": 1,
         "product_breadth_180": 1, "tenure_days": 100}
    ])
    result = s12.build_decisions(df, capacity_scope="global", global_capacity=10)
    s12.write_outputs(result, str(tmp_path))
    for f in [
        "customer_decisions.csv",
        "campaign_shortlist.csv",
        "excluded_customers.csv",
        "decision_summary.csv",
        "decision_rules.json",
        "decision_audit.json",
        "stage12_report.json",
    ]:
        assert os.path.exists(os.path.join(tmp_path, f)), f"missing {f}"
