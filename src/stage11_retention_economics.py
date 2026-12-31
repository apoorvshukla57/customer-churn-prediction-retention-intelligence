"""Stage 11 retention economics simulator.

This module is a scenario simulator, not an empirical campaign-effectiveness
model.  All retention-improvement and margin inputs are illustrative
assumptions; they are not derived from observed intervention response.

All monetary values are reported in GBP (Great British Pounds) as the
illustrative reporting currency.  Historical revenue is denominated in GBP
because it is reconstructed from raw Price * Quantity merchandise lines.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage11")
CURRENCY = "GBP"


def require_nonnegative(value: float, name: str) -> float:
    if value is None:
        raise ValueError(f"{name} must not be None")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise ValueError(f"{name} must not be negative: {value}")
    return value


def require_positive(value: float, name: str) -> float:
    value = require_nonnegative(value, name)
    if value == 0:
        raise ValueError(f"{name} must be positive: {value}")
    return value


def require_probability(value: float, name: str) -> float:
    value = require_nonnegative(value, name)
    if value > 1.0:
        raise ValueError(f"{name} must be a probability between 0 and 1: {value}")
    return value


@dataclass(frozen=True)
class ScenarioInputs:
    name: str
    eligible_customers: int
    campaign_capacity: int
    intervention_cost_per_customer: float
    incremental_retention_improvement: float
    contribution_margin_per_retained_customer: float


def campaign_cost(n_contacted: int, cost_per_customer: float) -> float:
    require_nonnegative(n_contacted, "n_contacted")
    require_nonnegative(cost_per_customer, "cost_per_customer")
    return n_contacted * cost_per_customer


def incremental_retained_customers(n_contacted: int, delta_r: float) -> float:
    require_nonnegative(n_contacted, "n_contacted")
    require_probability(delta_r, "delta_r")
    return n_contacted * delta_r


def incremental_contribution(n_retained: float, margin_per_customer: float) -> float:
    require_nonnegative(n_retained, "n_retained")
    require_nonnegative(margin_per_customer, "margin_per_customer")
    return n_retained * margin_per_customer


def expected_net_value(
    n_contacted: int,
    delta_r: float,
    margin_per_customer: float,
    cost_per_customer: float,
) -> float:
    require_nonnegative(n_contacted, "n_contacted")
    require_probability(delta_r, "delta_r")
    require_nonnegative(margin_per_customer, "margin_per_customer")
    require_nonnegative(cost_per_customer, "cost_per_customer")
    return n_contacted * (delta_r * margin_per_customer - cost_per_customer)


def break_even_delta_r(
    cost_per_customer: float,
    margin_per_customer: float,
) -> float | None:
    require_nonnegative(cost_per_customer, "cost_per_customer")
    require_nonnegative(margin_per_customer, "margin_per_customer")
    if margin_per_customer == 0:
        return None
    return cost_per_customer / margin_per_customer


def net_value_per_contacted_customer(
    n_contacted: int,
    delta_r: float,
    margin_per_customer: float,
    cost_per_customer: float,
) -> float:
    if n_contacted == 0:
        return 0.0
    return expected_net_value(n_contacted, delta_r, margin_per_customer, cost_per_customer) / n_contacted


def number_contacted(eligible_customers: int, campaign_capacity: int) -> int:
    require_nonnegative(eligible_customers, "eligible_customers")
    require_nonnegative(campaign_capacity, "campaign_capacity")
    return min(eligible_customers, campaign_capacity)


def evaluate_scenario(inputs: ScenarioInputs) -> dict[str, object]:
    n_contacted = number_contacted(inputs.eligible_customers, inputs.campaign_capacity)
    cost = campaign_cost(n_contacted, inputs.intervention_cost_per_customer)
    retained = incremental_retained_customers(n_contacted, inputs.incremental_retention_improvement)
    contribution = incremental_contribution(retained, inputs.contribution_margin_per_retained_customer)
    net_value = expected_net_value(
        n_contacted,
        inputs.incremental_retention_improvement,
        inputs.contribution_margin_per_retained_customer,
        inputs.intervention_cost_per_customer,
    )
    be_delta_r = break_even_delta_r(
        inputs.intervention_cost_per_customer,
        inputs.contribution_margin_per_retained_customer,
    )
    return {
        "scenario_name": inputs.name,
        "eligible_customers": int(inputs.eligible_customers),
        "campaign_capacity": int(inputs.campaign_capacity),
        "customers_contacted": int(n_contacted),
        "capacity_binding": bool(
            n_contacted == inputs.campaign_capacity and inputs.eligible_customers >= inputs.campaign_capacity
        ),
        "intervention_cost_per_customer": float(inputs.intervention_cost_per_customer),
        "campaign_cost": float(cost),
        "incremental_retention_improvement": float(inputs.incremental_retention_improvement),
        "expected_incremental_retained_customers": float(retained),
        "contribution_margin_per_retained_customer": float(inputs.contribution_margin_per_retained_customer),
        "expected_incremental_contribution": float(contribution),
        "expected_net_value": float(net_value),
        "break_even_retention_improvement": None if be_delta_r is None else float(be_delta_r),
        "break_even_undefined": be_delta_r is None,
        "net_value_per_contacted_customer": float(
            net_value_per_contacted_customer(
                n_contacted,
                inputs.incremental_retention_improvement,
                inputs.contribution_margin_per_retained_customer,
                inputs.intervention_cost_per_customer,
            )
        ),
        "currency": CURRENCY,
    }


def default_scenarios() -> list[ScenarioInputs]:
    return [
        ScenarioInputs(
            name="conservative",
            eligible_customers=1000,
            campaign_capacity=1200,
            intervention_cost_per_customer=15.00,
            incremental_retention_improvement=0.02,
            contribution_margin_per_retained_customer=100.00,
        ),
        ScenarioInputs(
            name="base",
            eligible_customers=1000,
            campaign_capacity=1200,
            intervention_cost_per_customer=15.00,
            incremental_retention_improvement=0.20,
            contribution_margin_per_retained_customer=100.00,
        ),
        ScenarioInputs(
            name="optimistic",
            eligible_customers=1000,
            campaign_capacity=1200,
            intervention_cost_per_customer=15.00,
            incremental_retention_improvement=0.30,
            contribution_margin_per_retained_customer=100.00,
        ),
    ]


def sensitivity_grid(
    delta_r_values: Iterable[float],
    cost_per_customer_values: Iterable[float],
    margin_per_customer: float,
    n_contacted: int,
) -> list[dict[str, object]]:
    require_positive(margin_per_customer, "margin_per_customer")
    rows: list[dict[str, object]] = []
    for delta_r in delta_r_values:
        delta_r = float(delta_r)
        require_probability(delta_r, "delta_r")
        for cost in cost_per_customer_values:
            cost = float(cost)
            require_positive(cost, "cost")
            net = expected_net_value(n_contacted, delta_r, margin_per_customer, cost)
            be_delta_r = break_even_delta_r(cost, margin_per_customer)
            rows.append(
                {
                    "incremental_retention_improvement": delta_r,
                    "intervention_cost_per_customer": cost,
                    "contribution_margin_per_retained_customer": margin_per_customer,
                    "customers_contacted": int(n_contacted),
                    "campaign_cost": n_contacted * cost,
                    "expected_incremental_retained_customers": n_contacted * delta_r,
                    "expected_incremental_contribution": n_contacted * delta_r * margin_per_customer,
                    "expected_net_value": net,
                    "break_even_retention_improvement": be_delta_r,
                    "break_even_condition": "breakeven" if abs(delta_r - be_delta_r) < 1e-12 else (
                        "positive" if net > 0 else "negative"
                    ),
                    "currency": CURRENCY,
                }
            )
    return rows


def segment_scenario(
    segment_name: str,
    eligible_customers: int,
    campaign_capacity: int,
    intervention_cost_per_customer: float,
    incremental_retention_improvement: float,
    contribution_margin_per_retained_customer: float,
    capacity_scope: str = "per_segment",
) -> dict[str, object]:
    inputs = ScenarioInputs(
        name=f"segment_{segment_name}",
        eligible_customers=eligible_customers,
        campaign_capacity=campaign_capacity,
        intervention_cost_per_customer=intervention_cost_per_customer,
        incremental_retention_improvement=incremental_retention_improvement,
        contribution_margin_per_retained_customer=contribution_margin_per_retained_customer,
    )
    result = evaluate_scenario(inputs)
    result["segment"] = segment_name
    result["capacity_scope"] = capacity_scope
    result["margin_source_note"] = (
        "contribution_margin_per_retained_customer is an explicitly stated illustrative assumption; "
        "it is not derived from historical revenue, segment churn rate, or observed intervention response."
    )
    return result


def allocate_global_capacity(
    segment_allocations: list[dict[str, object]],
    total_capacity: int,
    sort_key: str = "risk_category",
) -> list[dict[str, object]]:
    """Allocate a fixed total campaign capacity across segments deterministically.

    Segments are processed in sort_key order.  Within each segment, capacity is
    allocated up to the segment's eligible count.  Remaining capacity carries
    forward to the next segment.  The allocation is deterministic for a fixed
    input order and tie-breaker.
    """
    require_positive(total_capacity, "total_capacity")
    ordered = sorted(
        segment_allocations,
        key=lambda row: (str(row.get(sort_key, "")), str(row.get("segment", ""))),
    )
    remaining = int(total_capacity)
    out: list[dict[str, object]] = []
    for row in ordered:
        eligible = int(row["eligible_customers"])
        allocated = min(eligible, remaining)
        remaining -= allocated
        entry = dict(row)
        entry["global_capacity_total"] = int(total_capacity)
        entry["global_capacity_allocated"] = int(allocated)
        entry["global_capacity_remaining_after"] = int(remaining)
        out.append(entry)
    return out


def write_outputs(output_dir: str = OUTPUT_DIR) -> None:
    os.makedirs(output_dir, exist_ok=True)
    scenarios = default_scenarios()
    results = [evaluate_scenario(inputs) for inputs in scenarios]
    pd.DataFrame(results).to_csv(os.path.join(output_dir, "scenario_summary.csv"), index=False)

    # Extended sensitivity range: covers conservative (0.02), base (0.20), and optimistic (0.30).
    delta_values = [0.00, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30]
    cost_values = [5.00, 10.00, 15.00, 20.00, 30.00]
    sens = sensitivity_grid(delta_values, cost_values, 100.00, 1000)
    pd.DataFrame(sens).to_csv(os.path.join(output_dir, "sensitivity_analysis.csv"), index=False)

    # Per-segment scenarios: each segment has its own campaign_capacity of 200.
    # Total contacts across segments = 98 + 200 + 200 + 200 = 698.
    segment_rows = [
        segment_scenario("higher_risk_higher_value", 98, 200, 15.00, 0.05, 100.00, capacity_scope="per_segment"),
        segment_scenario("higher_risk_lower_value", 1018, 200, 15.00, 0.05, 100.00, capacity_scope="per_segment"),
        segment_scenario("lower_risk_higher_value", 2594, 200, 15.00, 0.05, 100.00, capacity_scope="per_segment"),
        segment_scenario("lower_risk_lower_value", 1861, 200, 15.00, 0.05, 100.00, capacity_scope="per_segment"),
    ]
    pd.DataFrame(segment_rows).to_csv(os.path.join(output_dir, "segment_scenarios.csv"), index=False)

    # Globally constrained campaign: total capacity = 200 across all segments.
    # Deterministic allocation rule: process segments in risk_category order
    # (higher_risk before lower_risk), then segment name ascending.
    # Allocate up to each segment's eligible count; remaining capacity carries forward.
    segment_meta = [
        {"segment": "higher_risk_higher_value", "eligible_customers": 98, "risk_category": "higher_risk"},
        {"segment": "higher_risk_lower_value", "eligible_customers": 1018, "risk_category": "higher_risk"},
        {"segment": "lower_risk_higher_value", "eligible_customers": 2594, "risk_category": "lower_risk"},
        {"segment": "lower_risk_lower_value", "eligible_customers": 1861, "risk_category": "lower_risk"},
    ]
    global_alloc = allocate_global_capacity(segment_meta, total_capacity=200, sort_key="risk_category")
    global_rows = []
    for entry in global_alloc:
        seg = entry["segment"]
        allocated = entry["global_capacity_allocated"]
        seg_result = segment_scenario(
            seg,
            eligible_customers=entry["eligible_customers"],
            campaign_capacity=allocated,
            intervention_cost_per_customer=15.00,
            incremental_retention_improvement=0.05,
            contribution_margin_per_retained_customer=100.00,
            capacity_scope="global",
        )
        seg_result.update(
            {
                "global_capacity_total": entry["global_capacity_total"],
                "global_capacity_allocated": entry["global_capacity_allocated"],
                "global_capacity_remaining_after": entry["global_capacity_remaining_after"],
            }
        )
        global_rows.append(seg_result)
    pd.DataFrame(global_rows).to_csv(
        os.path.join(output_dir, "segment_scenarios_global_capacity.csv"), index=False
    )

    assumptions = {
        "currency": CURRENCY,
        "campaign_cost_formula": "N x c",
        "incremental_retained_customers_formula": "N x Δr",
        "incremental_contribution_formula": "N x Δr x M",
        "expected_net_value_formula": "N x (Δr x M - c)",
        "break_even_delta_r_formula": "c / M",
        "default_scenarios": [
            {
                "name": s.name,
                "eligible_customers": s.eligible_customers,
                "campaign_capacity": s.campaign_capacity,
                "intervention_cost_per_customer": s.intervention_cost_per_customer,
                "incremental_retention_improvement": s.incremental_retention_improvement,
                "contribution_margin_per_retained_customer": s.contribution_margin_per_retained_customer,
            }
            for s in scenarios
        ],
        "margin_methodology_note": (
            "contribution margin per retained customer is an explicitly stated illustrative assumption. "
            "It is not derived from historical revenue, observed intervention response, or final-test churn labels."
        ),
        "risk_response_note": (
            "predicted churn risk is a relative ranking score; it is not interpreted as intervention responsiveness."
        ),
        "segment_capacity_scope_note": (
            "segment_scenarios.csv uses per_segment capacity_scope: each segment independently has "
            "campaign_capacity=200, producing total contacts of 698 across all four segments. "
            "segment_scenarios_global_capacity.csv uses global capacity_scope: total_capacity=200 is "
            "allocated across segments deterministically by risk_category order (higher_risk first), "
            "then segment name ascending, producing total contacts of exactly 200."
        ),
    }
    with open(os.path.join(output_dir, "scenario_assumptions.json"), "w", encoding="utf-8") as handle:
        json.dump(assumptions, handle, indent=2)

    report = {
        "stage": "11",
        "purpose": "retention economics scenario simulation only",
        "currency": CURRENCY,
        "scenarios": results,
        "sensitivity_rows": len(sens),
        "segment_rows": len(segment_rows),
        "global_capacity_rows": len(global_rows),
        "default_margin_per_retained_customer": 100.00,
        "default_intervention_cost_per_customer": 15.00,
        "notes": [
            "This simulator does not measure campaign effectiveness.",
            "Incremental retention improvement is an assumption, not a modelled treatment effect.",
            "Segment churn rates are not intervention response rates.",
        ],
    }
    with open(os.path.join(output_dir, "stage11_report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)


def main() -> None:
    write_outputs()
    import json as _json
    print(_json.dumps(json.load(open(os.path.join(OUTPUT_DIR, "stage11_report.json"))), indent=2))


if __name__ == "__main__":
    main()