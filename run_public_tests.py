"""Public-release test runner for self-contained unit and artifact tests.

Runs the 124 tests in ``tests/`` that depend only on synthetic fixtures and
published aggregate/reporting artifacts included in this repository.

The remaining 56 tests in the full 180-test development suite require raw UCI
transaction files (``data/raw/``), generated feature/label tables
(``data/processed/``), or customer-level / intermediate research artifacts
that are intentionally excluded from the public release.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent

PUBLIC_TESTS = [
    # Stage 6: churn label unit & boundary tests (21/22; excludes real-population test)
    "tests/test_churn_labels.py::test_single_purchase_is_zero_and_no_purchase_is_one",
    "tests/test_churn_labels.py::test_outcome_boundaries_and_label_convention",
    "tests/test_churn_labels.py::test_same_day_after_midnight_counts_but_exact_snapshot_does_not",
    "tests/test_churn_labels.py::test_horizon_is_inclusive_at_S_plus_120_and_exclusive_after",
    "tests/test_churn_labels.py::test_special_codes_do_not_prevent_or_create_churn[ADJUST]",
    "tests/test_churn_labels.py::test_special_codes_do_not_prevent_or_create_churn[ADJUST2]",
    "tests/test_churn_labels.py::test_special_codes_do_not_prevent_or_create_churn[BANK CHARGES]",
    "tests/test_churn_labels.py::test_special_codes_do_not_prevent_or_create_churn[C2]",
    "tests/test_churn_labels.py::test_special_codes_do_not_prevent_or_create_churn[D]",
    "tests/test_churn_labels.py::test_special_codes_do_not_prevent_or_create_churn[DOT]",
    "tests/test_churn_labels.py::test_special_codes_do_not_prevent_or_create_churn[M]",
    "tests/test_churn_labels.py::test_special_codes_do_not_prevent_or_create_churn[PADS]",
    "tests/test_churn_labels.py::test_special_codes_do_not_prevent_or_create_churn[POST]",
    "tests/test_churn_labels.py::test_special_codes_do_not_prevent_or_create_churn[TEST001]",
    "tests/test_churn_labels.py::test_special_codes_do_not_prevent_or_create_churn[TEST002]",
    "tests/test_churn_labels.py::test_adjust2_does_not_prevent_churn_label",
    "tests/test_churn_labels.py::test_labels_contain_only_metadata_and_binary_target",
    "tests/test_churn_labels.py::test_build_labels_does_not_modify_features_or_change_flags",
    "tests/test_churn_labels.py::test_duplicate_feature_keys_rejected",
    "tests/test_churn_labels.py::test_duplicate_label_keys_rejected",
    "tests/test_churn_labels.py::test_incomplete_outcome_window_rejected",
    # Stage 5: feature engineering unit & boundary tests (27/28; excludes real-basis test)
    "tests/test_feature_engineering.py::test_no_transaction_at_or_after_S",
    "tests/test_feature_engineering.py::test_window_boundaries_inclusive_left_exclusive_right",
    "tests/test_feature_engineering.py::test_window_90_boundary",
    "tests/test_feature_engineering.py::test_same_day_multi_invoice_counted_correctly",
    "tests/test_feature_engineering.py::test_special_codes_excluded_from_revenue_and_product_basis",
    "tests/test_feature_engineering.py::test_each_special_code_excluded_from_recent_merchandise_features[ADJUST]",
    "tests/test_feature_engineering.py::test_each_special_code_excluded_from_recent_merchandise_features[ADJUST2]",
    "tests/test_feature_engineering.py::test_each_special_code_excluded_from_recent_merchandise_features[BANK CHARGES]",
    "tests/test_feature_engineering.py::test_each_special_code_excluded_from_recent_merchandise_features[C2]",
    "tests/test_feature_engineering.py::test_each_special_code_excluded_from_recent_merchandise_features[D]",
    "tests/test_feature_engineering.py::test_each_special_code_excluded_from_recent_merchandise_features[DOT]",
    "tests/test_feature_engineering.py::test_each_special_code_excluded_from_recent_merchandise_features[M]",
    "tests/test_feature_engineering.py::test_each_special_code_excluded_from_recent_merchandise_features[PADS]",
    "tests/test_feature_engineering.py::test_each_special_code_excluded_from_recent_merchandise_features[POST]",
    "tests/test_feature_engineering.py::test_each_special_code_excluded_from_recent_merchandise_features[TEST001]",
    "tests/test_feature_engineering.py::test_each_special_code_excluded_from_recent_merchandise_features[TEST002]",
    "tests/test_feature_engineering.py::test_invoice_revenue_aggregated_before_averaging",
    "tests/test_feature_engineering.py::test_special_only_invoice_excluded_from_avg_invoice_value",
    "tests/test_feature_engineering.py::test_recency_tenure_calendar_days",
    "tests/test_feature_engineering.py::test_eligibility_p4_p3_snapshot_time",
    "tests/test_feature_engineering.py::test_median_gap_missing_with_single_date",
    "tests/test_feature_engineering.py::test_no_future_information_used",
    "tests/test_feature_engineering.py::test_adjust2_excluded_from_revenue_invoices_dates_and_eligibility",
    "tests/test_feature_engineering.py::test_product_breadth_distinct_stockcodes_and_special_exclusion",
    "tests/test_feature_engineering.py::test_dormant_customer_retained_with_zero_recent_features",
    "tests/test_feature_engineering.py::test_existing_eight_features_unchanged_for_fixture",
    "tests/test_feature_engineering.py::test_product_breadth_is_ninth_feature_and_integer",
    # Stage 10: risk/value segmentation unit tests (7/7)
    "tests/test_stage10.py::test_reconstruct_historical_revenue_boundaries_and_specials",
    "tests/test_stage10.py::test_reconstruct_revenue_empty_and_duplicates",
    "tests/test_stage10.py::test_value_threshold_equality_higher",
    "tests/test_stage10.py::test_risk_classification_top20_ceiling_and_tie_break",
    "tests/test_stage10.py::test_four_segments",
    "tests/test_stage10.py::test_customer_output_excludes_labels_and_has_expected_columns",
    "tests/test_stage10.py::test_population_validation_rejects_mismatch",
    # Stage 11: retention economics simulator & public output tests (24/24)
    "tests/test_stage11.py::test_campaign_cost",
    "tests/test_stage11.py::test_incremental_retained_customers",
    "tests/test_stage11.py::test_incremental_contribution",
    "tests/test_stage11.py::test_expected_net_value",
    "tests/test_stage11.py::test_break_even_delta_r",
    "tests/test_stage11.py::test_net_value_per_contacted_customer",
    "tests/test_stage11.py::test_number_contacted_capacity_binding",
    "tests/test_stage11.py::test_evaluate_scenario_conservative",
    "tests/test_stage11.py::test_zero_margin_breaks_down_safely",
    "tests/test_stage11.py::test_negative_margin_rejected",
    "tests/test_stage11.py::test_negative_cost_rejected",
    "tests/test_stage11.py::test_negative_customers_rejected",
    "tests/test_stage11.py::test_delta_r_above_one_rejected",
    "tests/test_stage11.py::test_zero_eligible_customers",
    "tests/test_stage11.py::test_sensitivity_grid_spans_negative_to_positive",
    "tests/test_stage11.py::test_segment_scenario_margin_note",
    "tests/test_stage11.py::test_per_segment_capacity_scope",
    "tests/test_stage11.py::test_global_capacity_allocates_exactly_total",
    "tests/test_stage11.py::test_global_capacity_deterministic_allocation",
    "tests/test_stage11.py::test_sensitivity_covers_all_headline_scenarios",
    "tests/test_stage11.py::test_sensitivity_contains_negative_breakeven_positive",
    "tests/test_stage11.py::test_headline_scenarios_reconcile",
    "tests/test_stage11.py::test_segment_totals_reconcile",
    "tests/test_stage11.py::test_stage11_outputs_exist",
    # Stage 12: decision engine unit tests (9/17; excludes tests hashing excluded artifacts)
    "tests/test_stage12.py::test_eligibility_accepts_valid_row",
    "tests/test_stage12.py::test_exclusion_invalid_risk",
    "tests/test_stage12.py::test_exclusion_invalid_value",
    "tests/test_stage12.py::test_exclusion_invalid_segment",
    "tests/test_stage12.py::test_exclusion_missing_required_field",
    "tests/test_stage12.py::test_segment_priority_order",
    "tests/test_stage12.py::test_within_segment_ranking",
    "tests/test_stage12.py::test_action_assignment",
    "tests/test_stage12.py::test_no_duplicate_customer_snapshot_keys_in_decisions",
    # Stage 13: executive reporting public output checks (3/18)
    "tests/test_stage13.py::test_no_leakage_fields_in_outputs",
    "tests/test_stage13.py::test_figures_exist",
    "tests/test_stage13.py::test_csv_outputs_exist",
    # Stage 14: monitoring framework logic & rule checks (13/25)
    "tests/test_stage14.py::test_psi_calculation",
    "tests/test_stage14.py::test_matured_outcome_eligibility",
    "tests/test_stage14.py::test_immature_outcome_exclusion",
    "tests/test_stage14.py::test_min_sample_size_handling",
    "tests/test_stage14.py::test_duplicate_selection_detection",
    "tests/test_stage14.py::test_threshold_config_validity",
    "tests/test_stage14.py::test_no_false_validated_thresholds",
    "tests/test_stage14.py::test_no_future_label_leakage",
    "tests/test_stage14.py::test_deterministic_outputs",
    "tests/test_stage14.py::test_six_domains",
    "tests/test_stage14.py::test_governance_roles",
    "tests/test_stage14.py::test_psi_zero_frequency_edge",
    "tests/test_stage14.py::test_matured_cohort_min_sample",
    # Stage 15: deployment architecture contract & diagram checks (11/20)
    "tests/test_stage15.py::test_risk_score_output_contract",
    "tests/test_stage15.py::test_four_segment_decision_compat",
    "tests/test_stage15.py::test_crm_export_fields",
    "tests/test_stage15.py::test_consent_safeguards",
    "tests/test_stage15.py::test_data_contract_completeness",
    "tests/test_stage15.py::test_schema_versioning",
    "tests/test_stage15.py::test_security_control_completeness",
    "tests/test_stage15.py::test_failure_handling_coverage",
    "tests/test_stage15.py::test_monitoring_domain_mapping",
    "tests/test_stage15.py::test_diagram_output_existence",
    "tests/test_stage15.py::test_deterministic_architecture_outputs",
    # Stage 16: publication content & claim discipline checks (9/15)
    "tests/test_stage16.py::test_headline_metric_reconciliation",
    "tests/test_stage16.py::test_segment_counts_allocation",
    "tests/test_stage16.py::test_scenario_values_break_even",
    "tests/test_stage16.py::test_no_calibrated_probability_claims",
    "tests/test_stage16.py::test_measured_simulated_proposed_distinction",
    "tests/test_stage16.py::test_asset_register_completeness",
    "tests/test_stage16.py::test_no_project_07_in_content",
    "tests/test_stage16.py::test_sections_present",
    "tests/test_stage16.py::test_quality_checklist_exists",
]


def main() -> int:
    return pytest.main(["-q", *sys.argv[1:], *[str(REPO_ROOT / t) for t in PUBLIC_TESTS]])


if __name__ == "__main__":
    raise SystemExit(main())
