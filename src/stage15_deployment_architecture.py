"""Stage 15 deployment and integration architecture (design only, no live deployment)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage15")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
BASE = PROJECT_ROOT


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

    # 1. target_architecture.json
    target = {
        "stage": "15",
        "purpose": "deployment and integration architecture (design only, no live deployment)",
        "deployment_claim": "No live deployment, production operation, or real integration exists. This is an architecture design.",
        "layers": ["business_data_sources", "data_ingestion", "data_preparation_feature_engineering",
                   "model_scoring", "segmentation_decision_engine", "crm_marketing_integration",
                   "monitoring_governance", "reporting"],
        "initial_recommendation": "Option A (lightweight scheduled batch) for initial deployment; migrate to Option B as data sources grow.",
        "batch_rationale": "The 120-day churn definition (S, S+120 days] requires a 120-day observation window; batch scoring on monthly snapshots is sufficient. Real-time streaming is unnecessary.",
    }
    with open(os.path.join(OUTPUT_DIR, "target_architecture.json"), "w", encoding="utf-8") as f:
        json.dump(target, f, indent=2)

    # 2. architecture_components.csv
    comps = [
        ("ecommerce_platform", "Business data source", "Mandatory", "Transaction records, order lines", "E-commerce platform", "Data ingestion"),
        ("customer_db", "Business data source", "Mandatory", "Customer identity, account records", "Customer/order DB", "Data ingestion"),
        ("product_catalogue", "Business data source", "Mandatory", "Product metadata, categories", "Product catalogue", "Data ingestion"),
        ("crm_marketing", "Business data source", "Optional", "Marketing attributes, consent flags", "CRM/marketing platform", "CRM integration"),
        ("product_analytics", "Business data source", "Optional", "Engagement events", "Analytics platform", "Data ingestion"),
        ("batch_ingestion", "Data ingestion", "Mandatory", "Scheduled extraction, incremental load, schema validation", "Data ingestion", "Data preparation"),
        ("data_quality_checks", "Data ingestion", "Mandatory", "Missing fields, duplicates, volume, schema", "Data ingestion", "Data preparation"),
        ("feature_engineering", "Data preparation", "Mandatory", "9 approved features, snapshot generation, structural missingness", "Data preparation", "Model scoring"),
        ("model_scoring", "Model scoring", "Mandatory", "Approved Stage 9 logistic regression, risk scores", "Model scoring", "Segmentation"),
        ("segmentation", "Segmentation", "Mandatory", "Stage 10 risk/value segments (4 canonical)", "Segmentation", "Decision engine"),
        ("decision_engine", "Decision engine", "Mandatory", "Stage 12 priority, capacity, action categories", "Decision engine", "CRM integration"),
        ("crm_export", "CRM integration", "Mandatory", "Controlled CSV/secure API export", "CRM integration", "Business review"),
        ("monitoring", "Monitoring", "Mandatory", "Stage 14 six-domain monitoring", "Monitoring", "Governance"),
        ("reporting", "Reporting", "Mandatory", "Stage 13 executive reporting assets", "Reporting", "Business review"),
    ]
    pd.DataFrame(comps, columns=["component_id", "layer", "requirement", "description", "source", "destination"]).to_csv(
        os.path.join(OUTPUT_DIR, "architecture_components.csv"), index=False)

    # 3. data_contracts.csv
    contracts = [
        ("raw_transaction_input", "transaction_id", "string", "Required", "Unique transaction identifier", "Data ingestion", "Data preparation", "v1.0"),
        ("raw_transaction_input", "customer_id", "integer", "Required", "Customer identifier", "Data ingestion", "Data preparation", "v1.0"),
        ("raw_transaction_input", "invoice_date", "datetime", "Required", "Transaction timestamp", "Data ingestion", "Data preparation", "v1.0"),
        ("raw_transaction_input", "quantity", "integer", "Required", "Units purchased", "Data ingestion", "Data preparation", "v1.0"),
        ("raw_transaction_input", "price", "float", "Required", "Unit price (GBP)", "Data ingestion", "Data preparation", "v1.0"),
        ("raw_transaction_input", "stock_code", "string", "Required", "Product code", "Data ingestion", "Data preparation", "v1.0"),
        ("customer_snapshot_features", "customer_id", "integer", "Required", "Customer identifier", "Feature engineering", "Model scoring", "v1.0"),
        ("customer_snapshot_features", "snapshot_timestamp", "datetime", "Required", "Snapshot origin date", "Feature engineering", "Model scoring", "v1.0"),
        ("customer_snapshot_features", "recency_days", "integer", "Required", "Days since last purchase", "Feature engineering", "Model scoring", "v1.0"),
        ("customer_snapshot_features", "freq_dates_90", "integer", "Required", "Distinct purchase dates in 90 days", "Feature engineering", "Model scoring", "v1.0"),
        ("customer_snapshot_features", "freq_dates_180", "integer", "Required", "Distinct purchase dates in 180 days", "Feature engineering", "Model scoring", "v1.0"),
        ("customer_snapshot_features", "invoices_180", "integer", "Required", "Invoice count in 180 days", "Feature engineering", "Model scoring", "v1.0"),
        ("customer_snapshot_features", "revenue_180", "float", "Required", "Merchandise revenue in 180 days (GBP)", "Feature engineering", "Model scoring", "v1.0"),
        ("customer_snapshot_features", "avg_invoice_value_180", "float", "Required", "Average invoice value", "Feature engineering", "Model scoring", "v1.0"),
        ("customer_snapshot_features", "median_gap_days", "float", "Optional", "Median gap between purchases (nullable)", "Feature engineering", "Model scoring", "v1.0"),
        ("customer_snapshot_features", "tenure_days", "integer", "Required", "Customer tenure in days", "Feature engineering", "Model scoring", "v1.0"),
        ("customer_snapshot_features", "product_breadth_180", "integer", "Required", "Distinct products in 180 days", "Feature engineering", "Model scoring", "v1.0"),
        ("model_scoring_output", "customer_id", "integer", "Required", "Customer identifier", "Model scoring", "Segmentation", "v1.0"),
        ("model_scoring_output", "snapshot_timestamp", "datetime", "Required", "Snapshot date", "Model scoring", "Segmentation", "v1.0"),
        ("model_scoring_output", "predicted_probability", "float", "Required", "Uncalibrated risk score (ranking only)", "Model scoring", "Segmentation", "v1.0"),
        ("model_scoring_output", "model_version", "string", "Required", "Model artifact version ID", "Model scoring", "Segmentation", "v1.0"),
        ("model_scoring_output", "scoring_timestamp", "datetime", "Required", "When scoring occurred", "Model scoring", "Segmentation", "v1.0"),
        ("segmentation_output", "customer_segment", "string", "Required", "One of 4 canonical segments", "Segmentation", "Decision engine", "v1.0"),
        ("segmentation_output", "risk_category", "string", "Required", "higher_risk / lower_risk", "Segmentation", "Decision engine", "v1.0"),
        ("segmentation_output", "value_category", "string", "Required", "higher_value / lower_value", "Segmentation", "Decision engine", "v1.0"),
        ("decision_output", "customer_id", "integer", "Required", "Customer identifier", "Decision engine", "CRM export", "v1.0"),
        ("decision_output", "snapshot_timestamp", "datetime", "Required", "Snapshot date", "Decision engine", "CRM export", "v1.0"),
        ("decision_output", "customer_segment", "string", "Required", "Canonical segment", "Decision engine", "CRM export", "v1.0"),
        ("decision_output", "proposed_action_category", "string", "Required", "Proposed action (not executed)", "Decision engine", "CRM export", "v1.0"),
        ("decision_output", "reason_code", "string", "Required", "Decision reason code", "Decision engine", "CRM export", "v1.0"),
        ("decision_output", "decision_timestamp", "datetime", "Required", "When decision was made", "Decision engine", "CRM export", "v1.0"),
        ("decision_output", "eligibility_status", "string", "Required", "eligible / excluded", "Decision engine", "CRM export", "v1.0"),
        ("decision_output", "approval_status", "string", "Required", "pending / approved / rejected", "Decision engine", "CRM export", "v1.0"),
        ("crm_export", "customer_id", "integer", "Required", "Customer identifier", "CRM export", "CRM system", "v1.0"),
        ("crm_export", "snapshot_date", "date", "Required", "Snapshot date", "CRM export", "CRM system", "v1.0"),
        ("crm_export", "risk_value_segment", "string", "Required", "Canonical segment", "CRM export", "CRM system", "v1.0"),
        ("crm_export", "proposed_action", "string", "Required", "Proposed action category", "CRM export", "CRM system", "v1.0"),
        ("crm_export", "reason_code", "string", "Required", "Decision reason", "CRM export", "CRM system", "v1.0"),
        ("crm_export", "model_version", "string", "Required", "Model version", "CRM export", "CRM system", "v1.0"),
        ("crm_export", "decision_timestamp", "datetime", "Required", "Decision timestamp", "CRM export", "CRM system", "v1.0"),
        ("crm_export", "eligibility_status", "string", "Required", "Eligibility status", "CRM export", "CRM system", "v1.0"),
        ("crm_export", "approval_status", "string", "Required", "Approval status", "CRM export", "CRM system", "v1.0"),
    ]
    pd.DataFrame(contracts, columns=["contract", "field", "data_type", "required_optional", "definition", "source_component", "destination_component", "schema_version"]).to_csv(
        os.path.join(OUTPUT_DIR, "data_contracts.csv"), index=False)

    # 4. integration_interfaces.csv
    interfaces = [
        ("transaction_source", "E-commerce platform", "Batch CSV/API/DB", "Daily", "Mandatory", "Raw transactions"),
        ("customer_source", "Customer DB", "Batch DB extract", "Daily", "Mandatory", "Customer identity"),
        ("product_source", "Product catalogue", "Batch file/API", "Weekly", "Mandatory", "Product metadata"),
        ("crm_export", "CRM/marketing platform", "Controlled CSV or secure API", "Per campaign cycle", "Mandatory", "Decision shortlist"),
        ("monitoring_output", "Monitoring store", "Internal file/DB", "Monthly", "Mandatory", "Monitoring metrics"),
        ("reporting_output", "Reporting store", "Internal file", "Monthly", "Mandatory", "Executive reports"),
    ]
    pd.DataFrame(interfaces, columns=["interface_id", "system", "mechanism", "cadence", "requirement", "payload"]).to_csv(
        os.path.join(OUTPUT_DIR, "integration_interfaces.csv"), index=False)

    # 5. deployment_options.csv
    options = [
        ("Option A", "Lightweight scheduled batch", "Small/growing e-commerce", "Low", "Python + cron/Task Scheduler + secure file storage", "CSV outputs, basic audit logs", "Low", "Limited (manual scaling)", "Low maturity, limited data sources"),
        ("Option B", "Managed cloud data platform", "Growing multi-source business", "Medium", "Cloud storage + warehouse + orchestration + secrets mgmt", "Centralised monitoring, secure CRM export", "Medium", "Moderate (managed scaling)", "Multiple data sources, growing volume"),
        ("Option C", "Enterprise architecture", "Large organisation", "High", "Orchestration + lakehouse + model registry + IAM", "Enterprise logging, audit, controlled APIs", "High", "High (enterprise scaling)", "High governance, high volume, complex integrations"),
    ]
    pd.DataFrame(options, columns=["option", "name", "target_business", "complexity", "infrastructure", "monitoring", "cost_driver", "scalability", "suitable_maturity"]).to_csv(
        os.path.join(OUTPUT_DIR, "deployment_options.csv"), index=False)

    # 6. security_controls.csv
    sec = [
        ("encryption_transit", "Security", "TLS for all data transfer", "All", "Data engineering", "proposed"),
        ("encryption_rest", "Security", "Encryption at rest for storage", "All", "Data engineering", "proposed"),
        ("secrets_management", "Security", "Centralised secrets manager, no hardcoded credentials", "All", "Data engineering", "proposed"),
        ("rbac", "Security", "Role-based access control", "All", "Data governance", "proposed"),
        ("least_privilege", "Security", "Least-privilege permissions", "All", "Data governance", "proposed"),
        ("pii_minimisation", "Privacy", "Minimise personal data in downstream exports", "CRM export", "Data governance", "proposed"),
        ("customer_id_protection", "Privacy", "Protect customer identifiers in exports", "CRM export", "Data governance", "proposed"),
        ("data_retention", "Privacy", "Defined retention and deletion policy", "All", "Data governance", "proposed"),
        ("audit_logging", "Governance", "Audit trail for all decisions and exports", "All", "Analytics owner", "proposed"),
        ("secure_exports", "Security", "Encrypted, access-controlled exports", "CRM export", "Data engineering", "proposed"),
        ("env_separation", "Governance", "Dev/test/prod separation", "All", "Data engineering", "proposed"),
        ("backup_recovery", "Reliability", "Backup and recovery procedures", "All", "Data engineering", "proposed"),
        ("consent_check", "Privacy", "Marketing consent verified by receiving business system", "CRM export", "Data governance", "proposed"),
        ("suppression_lists", "Privacy", "Suppression lists checked before contact", "CRM export", "Marketing owner", "proposed"),
    ]
    pd.DataFrame(sec, columns=["control_id", "category", "description", "scope", "responsible_role", "status"]).to_csv(
        os.path.join(OUTPUT_DIR, "security_controls.csv"), index=False)

    # 7. failure_handling.csv
    failures = [
        ("missing_source_data", "Data ingestion", "No source files or empty extracts", "High", "Data engineering", "Halt pipeline; alert", "Do not proceed with partial data", "Yes"),
        ("schema_change", "Data ingestion", "Unexpected columns or types", "High", "Data engineering", "Halt; schema validation failure", "Quarantine and investigate", "Yes"),
        ("duplicate_transactions", "Data preparation", "Duplicate transaction keys", "Medium", "Data engineering", "Deduplicate per rules; log", "Proceed with deduplicated data", "No"),
        ("invalid_customer_id", "Data preparation", "Null or invalid IDs", "High", "Data engineering", "Exclude invalid; alert", "Proceed with valid subset", "No"),
        ("feature_generation_failure", "Feature engineering", "Feature computation error", "High", "Analytics owner", "Halt scoring", "Use last valid features if approved", "Yes"),
        ("missing_model_artifact", "Model scoring", "Model file not found", "Critical", "Analytics owner", "Halt scoring", "No scoring; escalate", "Yes"),
        ("scoring_failure", "Model scoring", "Scoring error or invalid output", "Critical", "Analytics owner", "Halt; alert", "No downstream processing", "Yes"),
        ("invalid_risk_score", "Model scoring", "NaN/Inf/out-of-range score", "High", "Analytics owner", "Exclude invalid; alert", "Proceed with valid scores", "No"),
        ("decision_reconciliation_failure", "Decision engine", "Selected count != capacity", "High", "Analytics owner", "Halt export", "Re-run reconciliation", "Yes"),
        ("crm_export_failure", "CRM integration", "Export or transfer failure", "Medium", "Data engineering", "Retry; alert", "Hold export; do not duplicate", "No"),
        ("incomplete_monitoring", "Monitoring", "Missing monitoring records", "Medium", "Analytics owner", "Alert; log gap", "Proceed with available data", "No"),
    ]
    pd.DataFrame(failures, columns=["failure", "component", "description", "severity", "responsible_role", "detection", "safe_fallback", "stop_downstream"]).to_csv(
        os.path.join(OUTPUT_DIR, "failure_handling.csv"), index=False)

    # 8. monitoring_integration.csv
    mon = [
        ("data_quality", "Data ingestion / feature engineering", "Missing fields, duplicates, volume, schema", "Monthly / per snapshot", "Data engineering"),
        ("feature_drift", "Feature engineering / model scoring", "PSI, SMD, missingness, out-of-range", "Monthly", "Analytics owner"),
        ("model_behaviour", "Model scoring / segmentation", "Score distribution, concentration, higher-risk share", "Monthly", "Analytics owner"),
        ("outcome_performance", "Outcome monitoring", "AP, ROC-AUC, top-20% on matured 120-day cohorts", "Per matured cohort", "Analytics owner"),
        ("segment_decision", "Segmentation / decision engine", "Segment counts, allocation, capacity utilisation", "Per campaign cycle", "Marketing owner"),
        ("governance", "All components", "Ownership, escalation, audit retention, change control", "Per review cycle", "Business decision-maker"),
    ]
    pd.DataFrame(mon, columns=["monitoring_domain", "where_it_operates", "what_is_monitored", "cadence", "responsible_owner"]).to_csv(
        os.path.join(OUTPUT_DIR, "monitoring_integration.csv"), index=False)

    # 9. responsibility_matrix.csv
    resp = [
        ("data_engineering", "Pipeline, ingestion, schema, quality, storage, backup", "Data quality alerts", "Fix pipeline; escalate schema changes"),
        ("analytics_model_owner", "Model scoring, features, segmentation, monitoring", "Drift and performance alerts", "Model review; retraining proposal"),
        ("marketing_retention_owner", "Campaign allocation, CRM export, action categories", "Allocation anomalies", "Campaign approval; consent checks"),
        ("business_decision_maker", "Threshold approval, retraining authorisation, rollback", "Critical alerts", "Approve/reject changes"),
        ("data_governance_privacy", "Consent, retention, audit, access control", "Privacy/compliance alerts", "Block unapproved contact"),
    ]
    pd.DataFrame(resp, columns=["role", "responsibilities", "monitoring_review", "escalation"]).to_csv(
        os.path.join(OUTPUT_DIR, "responsibility_matrix.csv"), index=False)

    # 10. implementation_roadmap.csv
    roadmap = [
        ("Phase 1", "Data readiness and source integration", "Inventory sources, define contracts, validate schemas", "Source access, data dictionary", "Data engineering", "Schemas validated; quality checks pass", "Missing or inconsistent source data"),
        ("Phase 2", "Scheduled data and feature pipeline", "Batch ingestion, feature engineering, snapshot generation", "Phase 1 complete", "Data engineering", "Reproducible feature tables", "Pipeline failures; schema drift"),
        ("Phase 3", "Model scoring and decision outputs", "Load approved model, score, segment, decide", "Phase 2 complete", "Analytics owner", "Scored outputs and decision shortlist", "Model artifact missing; scoring errors"),
        ("Phase 4", "CRM integration and human approval", "Controlled export, approval workflow, consent checks", "Phase 3 complete", "Marketing owner", "Approved export ready for review", "Consent or eligibility gaps"),
        ("Phase 5", "Monitoring and operational handover", "Deploy Stage 14 monitoring, governance, handover", "Phase 4 complete", "Analytics owner", "Monitoring reports and runbooks", "Incomplete monitoring coverage"),
    ]
    pd.DataFrame(roadmap, columns=["phase", "name", "deliverables", "dependencies", "responsible_role", "acceptance_criteria", "key_risks"]).to_csv(
        os.path.join(OUTPUT_DIR, "implementation_roadmap.csv"), index=False)

    # 11. architecture_assumptions.json
    assumptions = {
        "stage": "15",
        "deployment_claim": "Design only; no live deployment or integration.",
        "assumptions": [
            "Batch ingestion is sufficient for the 120-day churn definition.",
            "Model scores are ranking scores, not calibrated probabilities.",
            "Global capacity of 200 is a reference example, not a universal requirement.",
            "CRM consent and suppression checks are performed by the receiving business system.",
            "No customer contact occurs without human approval.",
            "Feature definitions and historical windows are preserved from Stages 5-9.",
        ],
        "limitations": [
            "No exact cloud costs provided (cost drivers only).",
            "No live integration tested.",
            "Three deployment options compared; only Option A recommended initially.",
        ],
    }
    with open(os.path.join(OUTPUT_DIR, "architecture_assumptions.json"), "w", encoding="utf-8") as f:
        json.dump(assumptions, f, indent=2)

    # 12. Figures (3 diagrams)
    # Figure 1: End-to-end system architecture
    fig, ax = plt.subplots(figsize=(12, 7), dpi=200)
    fig.patch.set_facecolor("#F7F5F0")
    ax.set_facecolor("#F7F5F0")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    boxes = [
        ("Business\nData Sources", 1, 5.5, "#E8F4F2"),
        ("Data\nIngestion", 3, 5.5, "#E8F4F2"),
        ("Feature\nEngineering", 5, 5.5, "#E8F4F2"),
        ("Model\nScoring", 7, 5.5, "#F4E4DD"),
        ("Segmentation\n& Decision", 9, 5.5, "#F4E4DD"),
        ("CRM\nExport", 11, 5.5, "#F4E4DD"),
        ("Monitoring\n& Governance", 6, 2.5, "#F7F5F0"),
        ("Reporting", 9, 2.5, "#F7F5F0"),
    ]
    for label, x, y, color in boxes:
        ax.text(x, y, label, ha="center", va="center", fontsize=9, color="#1B2A4A", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.5", facecolor=color, edgecolor="#1B2A4A", linewidth=1.5))
    arrows = [(2, 5.5, 2.6, 5.5), (4, 5.5, 4.6, 5.5), (6, 5.5, 6.6, 5.5), (8, 5.5, 8.6, 5.5), (10, 5.5, 10.6, 5.5)]
    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#6B7A8D", lw=1.5))
    ax.annotate("", xy=(6, 3.2), xytext=(6, 4.8), arrowprops=dict(arrowstyle="->", color="#6B7A8D", lw=1.2))
    ax.annotate("", xy=(9, 3.2), xytext=(9, 4.8), arrowprops=dict(arrowstyle="->", color="#6B7A8D", lw=1.2))
    ax.text(6, 1.8, "Stage 14 monitoring operates across all layers", ha="center", fontsize=8.5, color="#6B7A8D", fontweight="bold")
    ax.set_title("Figure 1 — End-to-End System Architecture", fontsize=12, color="#1B2A4A", fontweight="bold", pad=15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, "figure1_system_architecture.png"), facecolor=fig.get_facecolor(), bbox_inches="tight", dpi=200)
    plt.close(fig)

    # Figure 2: Data and decision flow
    fig, ax = plt.subplots(figsize=(11, 6), dpi=200)
    fig.patch.set_facecolor("#F7F5F0")
    ax.set_facecolor("#F7F5F0")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6)
    ax.axis("off")
    flow = [
        ("Raw\nTransactions", 1, 4.5),
        ("Cleaned\nTransactions", 3, 4.5),
        ("Customer\nSnapshots", 5, 4.5),
        ("9 Approved\nFeatures", 7, 4.5),
        ("Risk\nScores", 9, 4.5),
        ("4 Segments", 5, 2.0),
        ("Decision\nEngine", 7, 2.0),
        ("CRM\nExport", 9, 2.0),
    ]
    for label, x, y in flow:
        ax.text(x, y, label, ha="center", va="center", fontsize=8.5, color="#1B2A4A", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#E8F4F2", edgecolor="#1B2A4A", linewidth=1.3))
    for x1, x2 in [(2, 2.6), (4, 4.6), (6, 6.6), (8, 8.6)]:
        ax.annotate("", xy=(x2, 4.5), xytext=(x1, 4.5), arrowprops=dict(arrowstyle="->", color="#6B7A8D", lw=1.3))
    ax.annotate("", xy=(5, 3.8), xytext=(9, 3.8), arrowprops=dict(arrowstyle="->", color="#6B7A8D", lw=1.2, connectionstyle="arc3,rad=0.3"))
    ax.annotate("", xy=(7, 2.7), xytext=(5, 2.7), arrowprops=dict(arrowstyle="->", color="#6B7A8D", lw=1.2))
    ax.annotate("", xy=(9, 2.7), xytext=(7, 2.7), arrowprops=dict(arrowstyle="->", color="#6B7A8D", lw=1.2))
    ax.text(5.5, 0.8, "All flows batch-scheduled. No real-time streaming required.", ha="center", fontsize=8.5, color="#6B7A8D", fontweight="bold")
    ax.set_title("Figure 2 — Data and Decision Flow", fontsize=12, color="#1B2A4A", fontweight="bold", pad=15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, "figure2_data_decision_flow.png"), facecolor=fig.get_facecolor(), bbox_inches="tight", dpi=200)
    plt.close(fig)

    # Figure 3: Security, governance and control boundaries
    fig, ax = plt.subplots(figsize=(11, 6), dpi=200)
    fig.patch.set_facecolor("#F7F5F0")
    ax.set_facecolor("#F7F5F0")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6)
    ax.axis("off")
    zones = [
        ("Technical Controls\n(encryption, RBAC, secrets)", 2.5, 4.5, "#E8F4F2"),
        ("Data Governance\n(PII minimisation, retention)", 5.5, 4.5, "#E8F4F2"),
        ("Business Controls\n(human approval, consent)", 8.5, 4.5, "#F4E4DD"),
        ("Audit & Monitoring\n(Stage 14 framework)", 5.5, 2.0, "#F7F5F0"),
    ]
    for label, x, y, color in zones:
        ax.text(x, y, label, ha="center", va="center", fontsize=9, color="#1B2A4A", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.5", facecolor=color, edgecolor="#1B2A4A", linewidth=1.5))
    ax.text(5.5, 0.6, "Technical access control ≠ legal permission to contact customers.", ha="center", fontsize=9, color="#C16A4A", fontweight="bold")
    ax.set_title("Figure 3 — Security, Governance and Control Boundaries", fontsize=12, color="#1B2A4A", fontweight="bold", pad=15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURE_DIR, "figure3_security_governance.png"), facecolor=fig.get_facecolor(), bbox_inches="tight", dpi=200)
    plt.close(fig)

    # 13. stage15_report.json
    figure_info = []
    for fn in sorted(os.listdir(FIGURE_DIR)):
        if fn.endswith(".png"):
            figure_info.append({"file": fn, "path": os.path.join(FIGURE_DIR, fn), "hash": sha256_file(os.path.join(FIGURE_DIR, fn))})
    csv_files = ["architecture_components.csv", "data_contracts.csv", "integration_interfaces.csv",
                 "deployment_options.csv", "security_controls.csv", "failure_handling.csv",
                 "monitoring_integration.csv", "responsibility_matrix.csv", "implementation_roadmap.csv"]
    csv_info = [{"file": f, "path": os.path.join(OUTPUT_DIR, f), "hash": sha256_file(os.path.join(OUTPUT_DIR, f))} for f in csv_files]
    report = {
        "stage": "15",
        "purpose": "deployment and integration architecture (design only)",
        "deployment_claim": "No live deployment, integration, dashboard, or campaign execution.",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "figures": figure_info,
        "tables": csv_info,
        "notes": [
            "Architecture design only; no live deployment or integration.",
            "Batch ingestion recommended; no real-time streaming required.",
            "Model scores are ranking scores, not calibrated probabilities.",
            "CRM consent and suppression checked by receiving business system.",
            "No automatic customer contact or campaign execution.",
        ],
    }
    with open(os.path.join(OUTPUT_DIR, "stage15_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # 14. reproducibility_manifest.json
    protected_paths = []
    for root, _, files in os.walk(os.path.join(BASE, "outputs")):
        if "stage15" in root:
            continue
        for fn in files:
            protected_paths.append(os.path.join(root, fn))
    for fn in os.listdir(os.path.join(BASE, "data", "processed")):
        protected_paths.append(os.path.join(BASE, "data", "processed", fn))
    manifest = {
        "stage": "15",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "package_versions": {"pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "source_artifact_hashes": {p: sha256_file(p) for p in sorted(set(protected_paths)) if os.path.isfile(p)},
        "output_artifact_hashes": {
            os.path.join(OUTPUT_DIR, "target_architecture.json"): sha256_file(os.path.join(OUTPUT_DIR, "target_architecture.json")),
            os.path.join(OUTPUT_DIR, "architecture_assumptions.json"): sha256_file(os.path.join(OUTPUT_DIR, "architecture_assumptions.json")),
            **{os.path.join(OUTPUT_DIR, f): sha256_file(os.path.join(OUTPUT_DIR, f)) for f in csv_files},
            os.path.join(OUTPUT_DIR, "stage15_report.json"): sha256_file(os.path.join(OUTPUT_DIR, "stage15_report.json")),
            **{fi["path"]: fi["hash"] for fi in figure_info},
        },
        "figure_count": len(figure_info),
        "table_count": len(csv_files),
    }
    with open(os.path.join(OUTPUT_DIR, "reproducibility_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps({"stage": "15", "figures": len(figure_info), "tables": len(csv_files)}, indent=2))


if __name__ == "__main__":
    main()
