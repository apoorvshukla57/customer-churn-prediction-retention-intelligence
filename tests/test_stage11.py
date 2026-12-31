"""Tests for Stage 11 retention economics simulator."""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import stage11_retention_economics as s11


# ---------------------------------------------------------------------------
# Core calculations: independent checks
# ---------------------------------------------------------------------------
def test_campaign_cost():
    n, c = 1000, 15.0
    result = s11.campaign_cost(n, c)
    assert result == pytest.approx(n * c)


def test_incremental_retained_customers():
    n, delta_r = 1000, 0.05
    result = s11.incremental_retained_customers(n, delta_r)
    assert result == pytest.approx(n * delta_r)


def test_incremental_contribution():
    n_retained, m = 50.0, 100.0
    result = s11.incremental_contribution(n_retained, m)
    assert result == pytest.approx(n_retained * m)


def test_expected_net_value():
    n, delta_r, m, c = 1000, 0.05, 100.0, 15.0
    result = s11.expected_net_value(n, delta_r, m, c)
    assert result == pytest.approx(n * (delta_r * m - c))


def test_break_even_delta_r():
    c, m = 15.0, 100.0
    result = s11.break_even_delta_r(c, m)
    assert result == pytest.approx(c / m)


def test_net_value_per_contacted_customer():
    n, delta_r, m, c = 1000, 0.05, 100.0, 15.0
    result = s11.net_value_per_contacted_customer(n, delta_r, m, c)
    assert result == pytest.approx((n * (delta_r * m - c)) / n)


def test_number_contacted_capacity_binding():
    eligible, capacity = 1000, 1200
    assert s11.number_contacted(eligible, capacity) == 1000
    eligible, capacity = 1500, 1200
    assert s11.number_contacted(eligible, capacity) == 1200


def test_evaluate_scenario_conservative():
    inputs = s11.ScenarioInputs(
        name="conservative",
        eligible_customers=1000,
        campaign_capacity=1200,
        intervention_cost_per_customer=15.0,
        incremental_retention_improvement=0.02,
        contribution_margin_per_retained_customer=100.0,
    )
    result = s11.evaluate_scenario(inputs)
    assert result["customers_contacted"] == 1000
    assert result["campaign_cost"] == pytest.approx(15000.0)
    assert result["expected_incremental_retained_customers"] == pytest.approx(20.0)
    assert result["expected_incremental_contribution"] == pytest.approx(2000.0)
    assert result["expected_net_value"] == pytest.approx(-13000.0)
    assert result["break_even_retention_improvement"] == pytest.approx(0.15)


# ---------------------------------------------------------------------------
# Zero and negative margin handling
# ---------------------------------------------------------------------------
def test_zero_margin_breaks_down_safely():
    # Zero margin means conventional break-even is not meaningful.
    assert s11.break_even_delta_r(15.0, 0.0) is None


def test_negative_margin_rejected():
    with pytest.raises(ValueError):
        s11.break_even_delta_r(15.0, -10.0)


def test_negative_cost_rejected():
    with pytest.raises(ValueError):
        s11.campaign_cost(1000, -5.0)


def test_negative_customers_rejected():
    with pytest.raises(ValueError):
        s11.campaign_cost(-100, 15.0)


def test_delta_r_above_one_rejected():
    with pytest.raises(ValueError):
        s11.incremental_retained_customers(1000, 1.5)


# ---------------------------------------------------------------------------
# Zero eligible customers
# ---------------------------------------------------------------------------
def test_zero_eligible_customers():
    # Zero eligible customers means nobody is contacted.
    assert s11.number_contacted(0, 1200) == 0

    inputs = s11.ScenarioInputs(
        name="empty",
        eligible_customers=0,
        campaign_capacity=1200,
        intervention_cost_per_customer=15.0,
        incremental_retention_improvement=0.05,
        contribution_margin_per_retained_customer=100.0,
    )
    result = s11.evaluate_scenario(inputs)
    assert result["customers_contacted"] == 0
    assert result["campaign_cost"] == 0.0
    assert result["expected_net_value"] == 0.0


# ---------------------------------------------------------------------------
# Sensitivity analysis
# ---------------------------------------------------------------------------
def test_sensitivity_grid_spans_negative_to_positive():
    rows = s11.sensitivity_grid([0.00, 0.05], [5.0, 30.0], 100.0, 1000)
    assert len(rows) == 4
    # rows ordered: (0.00, 5.0), (0.00, 30.0), (0.05, 5.0), (0.05, 30.0)
    assert rows[0]["expected_net_value"] == pytest.approx(-5000.0)   # negative
    assert rows[1]["expected_net_value"] == pytest.approx(-30000.0)  # negative
    assert rows[2]["expected_net_value"] == pytest.approx(0.0)       # breakeven
    assert rows[3]["expected_net_value"] == pytest.approx(-25000.0)  # negative
    assert rows[0]["break_even_condition"] == "negative"
    assert rows[2]["break_even_condition"] == "breakeven"


# ---------------------------------------------------------------------------
# Segment scenarios
# ---------------------------------------------------------------------------
def test_segment_scenario_margin_note():
    result = s11.segment_scenario("higher_risk_higher_value", 98, 200, 15.0, 0.05, 100.0)
    assert result["segment"] == "higher_risk_higher_value"
    assert "margin_source_note" in result


# ---------------------------------------------------------------------------
# Per-segment versus global capacity
# ---------------------------------------------------------------------------
def test_per_segment_capacity_scope():
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "stage11")
    seg = pd.read_csv(os.path.join(out, "segment_scenarios.csv"))
    assert (seg["capacity_scope"] == "per_segment").all()
    # First segment contacts all 98 eligible (capacity 200 not binding).
    assert int(seg.loc[seg["segment"] == "higher_risk_higher_value", "customers_contacted"].iloc[0]) == 98
    # Other three segments contact 200 each (capacity binding).
    rest = seg[seg["segment"] != "higher_risk_higher_value"]
    assert (rest["customers_contacted"] == 200).all()
    # Total contacts = 98 + 200 + 200 + 200 = 698.
    assert int(seg["customers_contacted"].sum()) == 698


def test_global_capacity_allocates_exactly_total():
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "stage11")
    glob = pd.read_csv(os.path.join(out, "segment_scenarios_global_capacity.csv"))
    assert (glob["capacity_scope"] == "global").all()
    assert int(glob["global_capacity_total"].iloc[0]) == 200
    assert int(glob["global_capacity_allocated"].sum()) == 200
    assert int(glob["customers_contacted"].sum()) == 200
    # Higher-risk segments receive capacity first.
    order = glob.sort_values("global_capacity_allocated", ascending=False)["segment"].tolist()
    assert "higher_risk_higher_value" in order[:2]


def test_global_capacity_deterministic_allocation():
    rows = [
        {"segment": "A", "eligible_customers": 100, "risk_category": "lower_risk"},
        {"segment": "B", "eligible_customers": 100, "risk_category": "higher_risk"},
    ]
    alloc = s11.allocate_global_capacity(rows, total_capacity=150, sort_key="risk_category")
    assert alloc[0]["segment"] == "B"
    assert alloc[0]["global_capacity_allocated"] == 100
    assert alloc[1]["global_capacity_allocated"] == 50
    assert alloc[1]["global_capacity_remaining_after"] == 0


# ---------------------------------------------------------------------------
# Extended sensitivity boundaries
# ---------------------------------------------------------------------------
def test_sensitivity_covers_all_headline_scenarios():
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "stage11")
    sens = pd.read_csv(os.path.join(out, "sensitivity_analysis.csv"))
    dr_set = set(sens["incremental_retention_improvement"].unique())
    # Conservative 0.02, base 0.20, optimistic 0.30 all present.
    assert 0.02 in dr_set
    assert 0.20 in dr_set
    assert 0.30 in dr_set
    # All three cost levels retained.
    cost_set = set(sens["intervention_cost_per_customer"].unique())
    assert {5.0, 10.0, 15.0, 20.0, 30.0} <= cost_set


def test_sensitivity_contains_negative_breakeven_positive():
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "stage11")
    sens = pd.read_csv(os.path.join(out, "sensitivity_analysis.csv"))
    conditions = set(sens["break_even_condition"].unique())
    assert "negative" in conditions
    assert "breakeven" in conditions
    assert "positive" in conditions
    # At delta_r=0, net value is negative for all positive costs.
    zero_rows = sens[sens["incremental_retention_improvement"] == 0.0]
    assert (zero_rows["expected_net_value"] < 0).all()


# ---------------------------------------------------------------------------
# Scenario coverage
# ---------------------------------------------------------------------------
def test_headline_scenarios_reconcile():
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "stage11")
    scen = pd.read_csv(os.path.join(out, "scenario_summary.csv"))
    assert set(scen["scenario_name"]) == {"conservative", "base", "optimistic"}
    for _, row in scen.iterrows():
        assert row["campaign_cost"] == pytest.approx(row["customers_contacted"] * row["intervention_cost_per_customer"])
        assert row["expected_incremental_retained_customers"] == pytest.approx(
            row["customers_contacted"] * row["incremental_retention_improvement"]
        )
        assert row["expected_incremental_contribution"] == pytest.approx(
            row["expected_incremental_retained_customers"] * row["contribution_margin_per_retained_customer"]
        )
        assert row["expected_net_value"] == pytest.approx(
            row["expected_incremental_contribution"] - row["campaign_cost"]
        )
        assert row["break_even_retention_improvement"] == pytest.approx(
            row["intervention_cost_per_customer"] / row["contribution_margin_per_retained_customer"]
        )


def test_segment_totals_reconcile():
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "stage11")
    seg = pd.read_csv(os.path.join(out, "segment_scenarios.csv"))
    for _, row in seg.iterrows():
        assert row["campaign_cost"] == pytest.approx(row["customers_contacted"] * row["intervention_cost_per_customer"])
        assert row["expected_net_value"] == pytest.approx(
            row["expected_incremental_contribution"] - row["campaign_cost"]
        )


def test_stage11_outputs_exist():
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "stage11")
    for f in [
        "scenario_summary.csv",
        "sensitivity_analysis.csv",
        "segment_scenarios.csv",
        "segment_scenarios_global_capacity.csv",
        "scenario_assumptions.json",
        "stage11_report.json",
    ]:
        assert os.path.exists(os.path.join(out, f)), f"missing {f}"
