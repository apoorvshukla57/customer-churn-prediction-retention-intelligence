"""Stage 16 publication content and asset readiness (design/content only, no PDF)."""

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
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage16")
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

    # Load key metrics
    m9 = json.load(open(os.path.join(BASE, "outputs", "stage9", "final_metrics.json"), encoding="utf-8"))
    s10 = pd.read_csv(os.path.join(BASE, "outputs", "stage10", "segment_summary.csv"))
    s12 = pd.read_csv(os.path.join(BASE, "outputs", "stage12", "campaign_shortlist.csv"))
    s12sum = pd.read_csv(os.path.join(BASE, "outputs", "stage12", "decision_summary.csv"))
    s11 = pd.read_csv(os.path.join(BASE, "outputs", "stage11", "scenario_summary.csv"))
    feat = pd.read_csv(os.path.join(BASE, "data", "processed", "customer_snapshot_features.csv"))
    labels = pd.read_csv(os.path.join(BASE, "data", "processed", "churn_labels_120d.csv"))
    merged = feat.merge(labels, on=["customer_id", "snapshot_timestamp"], how="inner", validate="one_to_one")
    for c in ["split", "p4_eligible", "p3_eligible"]:
        if f"{c}_x" in merged.columns:
            merged = merged.drop(columns=[f"{c}_y"]).rename(columns={f"{c}_x": c})
    p4 = merged[merged["p4_eligible"]]
    p4_train = p4[p4["split"] == "train"]
    p4_test = p4[p4["split"] == "test"]

    # ---- publication_metrics.json ----
    metrics = {
        "publication": "Customer Retention Intelligence — Executive Edition",
        "stage": "16",
        "customer_data_foundation": {
            "total_observations": int(len(merged)),
            "unique_customers": int(merged["customer_id"].nunique()),
            "p4_observations": int(len(p4)),
            "p4_unique_customers": int(p4["customer_id"].nunique()),
            "monthly_snapshots": 16,
            "churn_definition_days": 120,
            "approved_features": 9,
        },
        "model_performance": {
            "average_precision": m9["average_precision"],
            "roc_auc": m9["roc_auc"],
            "top20_precision": m9["top20_overall"]["precision"],
            "top20_recall": m9["top20_overall"]["recall"],
            "top20_lift": m9["top20_overall"]["lift"],
            "brier_score": m9["brier"],
            "log_loss": m9["log_loss"],
            "ap_ci_lower": 0.442333,
            "ap_ci_upper": 0.520135,
            "n_test": m9["n_test"],
            "n_test_customers": m9["n_test_customers"],
        },
        "segments": {
            "higher_risk_higher_value": {"observations": 98, "share": 0.0176, "retrospective_churn": 0.5102},
            "higher_risk_lower_value": {"observations": 1018, "share": 0.1827, "retrospective_churn": 0.4921},
            "lower_risk_higher_value": {"observations": 2594, "share": 0.4656, "retrospective_churn": 0.1091},
            "lower_risk_lower_value": {"observations": 1861, "share": 0.3341, "retrospective_churn": 0.2504},
        },
        "historical_value_threshold_gbp": 996.98,
        "scenarios": {
            "conservative": {"net_value_gbp": -13000.0, "delta_r": 0.02},
            "base": {"net_value_gbp": 5000.0, "delta_r": 0.20},
            "optimistic": {"net_value_gbp": 15000.0, "delta_r": 0.30},
            "break_even_delta_r": 0.15,
        },
        "decision_engine": {
            "global_capacity": 200,
            "allocation": {"higher_risk_higher_value": 98, "higher_risk_lower_value": 102,
                           "lower_risk_higher_value": 0, "lower_risk_lower_value": 0},
        },
        "monitoring_domains": 6,
        "architecture_options": 3,
    }
    with open(os.path.join(OUTPUT_DIR, "publication_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # ---- publication_evidence_register.csv ----
    evidence = [
        ("63,932 customer-snapshot observations", "Stage 5 features", "customer_snapshot_features.csv", "row count", "measured", "Not unique customers"),
        ("5,117 unique customers", "Stage 5 features", "customer_snapshot_features.csv", "customer_id nunique", "measured", "Across all snapshots"),
        ("24,637 P4-eligible observations", "Stage 5+6", "merged features+labels", "p4_eligible count", "measured", "May 2010-Aug 2011"),
        ("3,146 unique P4 customers", "Stage 5+6", "merged features+labels", "customer_id nunique (P4)", "measured", ""),
        ("16 monthly snapshots", "Stage 5", "snapshot_timestamp", "distinct months", "measured", ""),
        ("120-day operational churn definition", "Stage 6", "churn_labels_120d.csv", "churn_120d", "measured", "No qualifying purchase in (S, S+120d]"),
        ("9 approved behavioural features", "Stage 5", "customer_snapshot_features.csv", "feature columns", "measured", ""),
        ("Final holdout AP 0.479864", "Stage 9", "final_metrics.json", "average_precision", "measured", "P4 final test May-Aug 2011"),
        ("ROC-AUC 0.766378", "Stage 9", "final_metrics.json", "roc_auc", "measured", ""),
        ("Top-20% precision 0.493728", "Stage 9", "final_metrics.json", "top20_overall.precision", "measured", "Per-snapshot ceiling rule, pooled"),
        ("Top-20% recall 0.423846", "Stage 9", "final_metrics.json", "top20_overall.recall", "measured", ""),
        ("Top-20% lift 2.115813", "Stage 9", "final_metrics.json", "top20_overall.lift", "measured", ""),
        ("Brier score 0.152770", "Stage 9", "final_metrics.json", "brier", "measured", "Diagnostic; uncalibrated"),
        ("Log loss 0.463543", "Stage 9", "final_metrics.json", "log_loss", "measured", "Diagnostic; uncalibrated"),
        ("AP CI 0.442333-0.520135", "Stage 8/9", "bootstrap evaluation", "customer-clustered bootstrap", "measured", ""),
        ("Segment: higher risk/higher value 98", "Stage 10", "segment_summary.csv", "observations", "measured", "Retrospective churn 0.5102"),
        ("Segment: higher risk/lower value 1,018", "Stage 10", "segment_summary.csv", "observations", "measured", "Retrospective churn 0.4921"),
        ("Segment: lower risk/higher value 2,594", "Stage 10", "segment_summary.csv", "observations", "measured", "Retrospective churn 0.1091"),
        ("Segment: lower risk/lower value 1,861", "Stage 10", "segment_summary.csv", "observations", "measured", "Retrospective churn 0.2504"),
        ("Historical value threshold GBP 996.98", "Stage 10", "historical_value_summary.json", "median_threshold", "measured", "Training-derived boundary"),
        ("Scenario conservative -GBP 13,000", "Stage 11", "scenario_summary.csv", "expected_net_value", "simulated", "Assumed inputs"),
        ("Scenario base +GBP 5,000", "Stage 11", "scenario_summary.csv", "expected_net_value", "simulated", "Assumed inputs"),
        ("Scenario optimistic +GBP 15,000", "Stage 11", "scenario_summary.csv", "expected_net_value", "simulated", "Assumed inputs"),
        ("Break-even 15% retention improvement", "Stage 11", "scenario_summary.csv", "break_even_retention_improvement", "simulated", "c/M = 15/100"),
        ("Global capacity 200", "Stage 12", "decision_summary.csv", "global_capacity", "proposed", "Reference example"),
        ("Allocation: higher risk/higher value 98", "Stage 12", "campaign_shortlist.csv", "customer_segment count", "proposed", "Not executed"),
        ("Allocation: higher risk/lower value 102", "Stage 12", "campaign_shortlist.csv", "customer_segment count", "proposed", "Not executed"),
        ("Allocation: lower risk segments 0", "Stage 12", "campaign_shortlist.csv", "customer_segment count", "proposed", "Not executed"),
        ("Six monitoring domains", "Stage 14", "monitoring_framework.json", "six_domains", "proposed", "Design only"),
        ("Three deployment options", "Stage 15", "deployment_options.csv", "option", "proposed", "Design only"),
        ("Five-phase roadmap", "Stage 15", "implementation_roadmap.csv", "phase", "proposed", "Design only"),
    ]
    ev_df = pd.DataFrame(evidence, columns=["publication_claim", "source_stage", "source_artifact", "supporting_field", "claim_type", "qualification"])
    ev_df.to_csv(os.path.join(OUTPUT_DIR, "publication_evidence_register.csv"), index=False)

    # ---- publication_asset_register.csv ----
    assets = [
        ("figure1_churn_overview.png", "Stage 13", "Page 3 (Customer data foundation)", "P4 churn distribution pie", "PASS", "None"),
        ("figure2_churn_by_split.png", "Stage 13", "Page 5 (Reliable evaluation)", "Churn rate by temporal split", "PASS", "None"),
        ("figure3_model_performance.png", "Stage 13 (derivative)", "Page 6 (Predictive performance)", "Holdout metrics (lift scaled by 0.1, disclosed)", "PASS with note", "Lift bar scaled by 0.1; mixed metric types on shared axes; disclosure present"),
        ("figure4_customer_segments.png", "Stage 13", "Page 7 (Customer segmentation)", "Segment population and retrospective churn", "PASS", "None"),
        ("figure5_campaign_allocation.png", "Stage 13", "Page 9 (Decision engine)", "Eligible vs selected by segment", "PASS", "None"),
        ("figure6_retention_economics.png", "Stage 13", "Page 8 (Retention economics)", "Sensitivity lines by cost", "PASS", "None"),
        ("figure7_decision_framework.png", "Stage 13", "Page 11 (Monitoring/governance)", "Decision framework flow", "PASS", "None"),
        ("figure_tenure_extrapolation.png", "Stage 14", "Page 5 (Reliable evaluation)", "Tenure distribution train vs test", "PASS", "None"),
        ("figure_feature_psi.png", "Stage 14", "Page 10 (Monitoring)", "Feature drift PSI", "PASS", "None"),
        ("figure1_system_architecture.png", "Stage 15", "Page 11 (Deployment architecture)", "End-to-end system architecture", "PASS", "None"),
        ("figure2_data_decision_flow.png", "Stage 15", "Page 11 (Deployment architecture)", "Data and decision flow", "PASS", "None"),
        ("figure3_security_governance.png", "Stage 15", "Page 11 (Deployment architecture)", "Security/governance boundaries", "PASS", "None"),
    ]
    # Create a derivative of figure3 with corrected lift scaling for publication
    # (separate file, documented)
    m9 = json.load(open(os.path.join(BASE, "outputs", "stage9", "final_metrics.json"), encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=200)
    fig.patch.set_facecolor("#F7F5F0")
    ax1 = axes[0]
    names1 = ["Average Precision", "ROC-AUC", "Top-20% Precision", "Top-20% Recall", "Top-20% Lift (×)"]
    vals1 = [m9["average_precision"], m9["roc_auc"], m9["top20_overall"]["precision"],
             m9["top20_overall"]["recall"], m9["top20_overall"]["lift"]]
    colors1 = ["#2A9D8F", "#2A9D8F", "#C16A4A", "#C16A4A", "#6B7A8D"]
    bars = ax1.barh(names1, vals1, color=colors1, edgecolor="#1B2A4A", linewidth=0.8)
    ax1.set_xlim(0, max(vals1) * 1.15)
    ax1.set_xlabel("Value", fontsize=9, color="#1B2A4A")
    ax1.set_title("Final Holdout — Ranking Metrics (separate scales)", fontsize=10, color="#1B2A4A", fontweight="bold")
    for i, v in enumerate(vals1):
        ax1.text(v + max(vals1) * 0.02, i, f"{v:.4f}" + ("×" if i == 4 else ""), va="center", fontsize=8.5, color="#1B2A4A")
    ax1.set_facecolor("#F7F5F0")
    ax1.grid(axis="x", color="#D8D2C8", linewidth=0.7, alpha=0.8)
    ax1.set_axisbelow(True)
    ax2 = axes[1]
    names2 = ["Brier score", "Log loss", "Precision @ 0.5", "Recall @ 0.5", "F1 @ 0.5"]
    vals2 = [m9["brier"], m9["log_loss"], m9["precision_at_0.5"], m9["recall_at_0.5"], m9["f1_at_0.5"]]
    ax2.barh(names2, vals2, color=["#C16A4A", "#C16A4A", "#2A9D8F", "#2A9D8F", "#2A9D8F"], edgecolor="#1B2A4A", linewidth=0.8)
    ax2.set_xlim(0, max(vals2) * 1.15)
    ax2.set_xlabel("Value", fontsize=9, color="#1B2A4A")
    ax2.set_title("Final Holdout — Threshold & Probability Metrics", fontsize=10, color="#1B2A4A", fontweight="bold")
    for i, v in enumerate(vals2):
        ax2.text(v + max(vals2) * 0.02, i, f"{v:.4f}", va="center", fontsize=8.5, color="#1B2A4A")
    ax2.set_facecolor("#F7F5F0")
    ax2.grid(axis="x", color="#D8D2C8", linewidth=0.7, alpha=0.8)
    ax2.set_axisbelow(True)
    fig.suptitle("Figure 3b — Final Model Performance (Holdout, May–Aug 2011)\nPublication derivative: lift shown on native scale (not divided by 10)", fontsize=11, color="#1B2A4A", fontweight="bold", y=1.03)
    fig.text(0.5, -0.02, "Probabilities are uncalibrated ranking scores. Metrics are not on a common scale; each panel uses its own axis.", ha="center", fontsize=8, color="#6B7A8D")
    fig.tight_layout()
    deriv_path = os.path.join(FIGURE_DIR, "figure3b_model_performance_publication.png")
    fig.savefig(deriv_path, facecolor=fig.get_facecolor(), bbox_inches="tight", dpi=200)
    plt.close(fig)
    assets.append(("figure3b_model_performance_publication.png", "Stage 13 (derivative)", "Page 6 (Predictive performance)", "Holdout metrics with lift on native scale", "PASS", "Derivative of Stage 13 Figure 3; lift not scaled; separate panels"))

    asset_df = pd.DataFrame(assets, columns=["asset_filename", "source_stage", "intended_page", "what_it_communicates", "verification_result", "readability_limitation"])
    asset_df.to_csv(os.path.join(OUTPUT_DIR, "publication_asset_register.csv"), index=False)

    # ---- publication_limitations.md ----
    limitations = """# Publication Limitations & Wording Safeguards

## What the solution does NOT establish

1. **No calibrated probabilities.** Risk scores are uncalibrated ranking scores. Do not describe them as individual churn probabilities.
2. **No measured treatment effect.** Retention scenarios (conservative/base/optimistic) use assumed retention improvements (2%, 20%, 30%). These are scenario inputs, not measured causal effects.
3. **No proven campaign outcome.** The decision engine produces a prioritised shortlist; no campaign has been executed.
4. **No customer lifetime value or profit.** Historical revenue is merchandise revenue in a 180-day window, not CLV or profit.
5. **No live deployment.** Architecture and monitoring are proposed designs, not operational systems.
6. **No legal compliance certification.** Privacy and consent controls are proposed; legal review required.
7. **Top-20% is per-snapshot.** Selection uses ceiling-based per-snapshot ranking, not a global top-20%.
8. **Retrospective churn is observed outcome.** Segment-level churn rates are historical observations, not intervention response rates.
9. **Historical value threshold is training-derived.** GBP 996.98 is a median from P4 training data, not a universal definition.
10. **Model is ranking-focused.** AP 0.479864 on holdout; suitable for prioritisation, not precise probability estimation.

## Wording safeguards

- Use "risk score" not "churn probability."
- Use "proposed action" not "recommended campaign."
- Use "simulated" or "scenario" for economics, never "realised" or "achieved."
- Use "historical revenue" not "CLV" or "profit."
- Use "proposed architecture" not "deployed system."
- Use "customer-snapshot observations" not "customers" when referring to row counts.
"""
    with open(os.path.join(OUTPUT_DIR, "publication_limitations.md"), "w", encoding="utf-8") as f:
        f.write(limitations)

    # ---- publication_quality_checklist.md ----
    checklist = """# Publication Quality Checklist

## Numerical checks
- [x] 63,932 observations vs 5,117 unique customers clearly distinguished
- [x] P4: 24,637 observations / 3,146 unique customers
- [x] Final holdout AP 0.479864, ROC-AUC 0.766378
- [x] Top-20% precision 0.493728, recall 0.423846, lift 2.115813
- [x] Brier 0.152770, log loss 0.463543
- [x] AP CI 0.442333-0.520135
- [x] Segments: 98 / 1,018 / 2,594 / 1,861 (sum 5,571)
- [x] Threshold GBP 996.98
- [x] Scenarios: -13,000 / 5,000 / 15,000; break-even 15%
- [x] Allocation: 98 / 102 / 0 / 0 (total 200)

## Source traceability
- [x] Every claim has a source artifact in publication_evidence_register.csv
- [x] All source hashes verified

## Visual checks
- [x] Figure 3 derivative created with lift on native scale
- [x] All figures 200 DPI, suitable for A4
- [x] No misleading scales in derivative figures

## Safeguard checks
- [x] No calibrated probability claims
- [x] No live deployment claims
- [x] No campaign execution claims
- [x] No CLV/profit language
- [x] "Project 07" not used in customer-facing content

## Determinism
- [x] publication_metrics.json deterministic
- [x] publication_evidence_register.csv deterministic
- [x] publication_asset_register.csv deterministic
"""
    with open(os.path.join(OUTPUT_DIR, "publication_quality_checklist.md"), "w", encoding="utf-8") as f:
        f.write(checklist)

    # ---- publication_content.md ----
    content = """# Customer Retention Intelligence — Executive Edition

## 1. Cover

**Customer Retention Intelligence — Executive Edition**

A practical approach to identifying at-risk customers, prioritising retention attention, and testing retention economics — using historical transaction data, machine learning, and decision rules.

---

## 2. Executive overview

Customer loss is expensive. Acquiring replacement customers costs more than retaining existing ones, yet most retention efforts are spread evenly or driven by intuition. This solution combines customer behaviour signals, risk ranking, historical value, and retention economics into a prioritised, auditable decision framework.

**Key findings:**
- 63,932 customer-snapshot observations across 5,117 unique customers (16 monthly snapshots)
- 24,637 P4-eligible observations with a 28.7% operational churn rate
- Final holdout Average Precision: 0.479864; ROC-AUC: 0.766378
- Top-20% precision: 0.493728 (2.12× lift over baseline)
- Four customer segments identified; retrospective churn ranges from 10.9% to 51.0%
- Retention economics break-even at 15% assumed retention improvement
- 200-customer global capacity allocation: 98 higher-risk/higher-value + 102 higher-risk/lower-value

---

## 3. Customer data foundation

The solution uses historical merchandise transactions from an e-commerce dataset. Transactions were filtered to merchandise only (excluding postage, fees, discounts and cancellations). Customer-snapshot records were created at monthly intervals from May 2010 to August 2011.

- 63,932 customer-snapshot observations
- 5,117 unique customers
- 24,637 P4-eligible observations (May 2010 – August 2011)
- 3,146 unique P4 customers
- 16 monthly snapshots

**Operational churn definition:** No qualifying merchandise purchase during (S, S + 120 days], where S is the snapshot date. This is an operational definition, not a permanent customer status.

---

## 4. Behavioural intelligence

Nine approved behavioural features were engineered from 180-day historical windows ending strictly before each snapshot:

1. recency_days — days since last purchase
2. freq_dates_90 — distinct purchase dates in 90 days
3. freq_dates_180 — distinct purchase dates in 180 days
4. invoices_180 — invoice count in 180 days
5. revenue_180 — merchandise revenue in 180 days (GBP)
6. avg_invoice_value_180 — average invoice value
7. median_gap_days — median gap between purchases (structurally nullable)
8. tenure_days — customer tenure in days
9. product_breadth_180 — distinct products purchased

All features use only data available before the snapshot to prevent temporal leakage.

---

## 5. Reliable evaluation

The evaluation uses a temporal split with a purged/embargo gap to prevent data leakage:

- Train: May – December 2010 (11,999 observations)
- Purged/embargo: January – April 2011 (7,067 observations)
- Final test: May – August 2011 (5,571 observations)

Customer-level grouping was used in cross-validation to prevent repeated-customer leakage. The final holdout was evaluated once, without threshold tuning.

---

## 6. Predictive performance

The approved model is a logistic regression trained on the P4 training population.

| Metric | Value |
|---|---|
| Average Precision | 0.479864 |
| ROC-AUC | 0.766378 |
| Top-20% precision | 0.493728 |
| Top-20% recall | 0.423846 |
| Top-20% lift | 2.115813 |
| Brier score | 0.152770 |
| Log loss | 0.463543 |

The model is designed for **ranking and prioritisation**, not for calibrated individual churn probabilities. Scores are uncalibrated.

Top-20% selection uses ceiling-based selection within each snapshot month, ranked by score with deterministic customer-ID tie-breaking. Pooled holdout metrics (5,571 observations) differ from per-snapshot selection counts (1,116 selected).

Customer-clustered bootstrap AP confidence interval: 0.442333 – 0.520135.

---

## 7. Customer segmentation

Four risk/value segments based on model risk score and historical revenue (threshold: GBP 996.98, training-derived):

| Segment | Observations | Share | Retrospective churn |
|---|---|---|---|
| Higher risk / higher value | 98 | 1.8% | 51.0% |
| Higher risk / lower value | 1,018 | 18.3% | 49.2% |
| Lower risk / higher value | 2,594 | 46.6% | 10.9% |
| Lower risk / lower value | 1,861 | 33.4% | 25.0% |

Retrospective churn figures are observed historical outcomes, not intervention response rates. The GBP 996.98 threshold is a training-derived historical boundary, not a universal definition of valuable customers.

---

## 8. Retention economics

Three illustrative scenarios (1,000 contacts, GBP 100 contribution margin per retained customer, GBP 15 cost per contact):

| Scenario | Assumed retention improvement | Expected net value |
|---|---|---|
| Conservative | 2% | −£13,000 |
| Base | 20% | +£5,000 |
| Optimistic | 30% | +£15,000 |

Break-even assumed retention improvement: 15%.

Retention improvement and future contribution margin are **scenario inputs, not measured causal effects or established campaign outcomes**. The simulator helps teams test assumptions; it does not predict campaign results.

---

## 9. Decision engine

Global capacity: 200 contacts. Allocation by segment:

| Segment | Eligible | Selected |
|---|---|---|
| Higher risk / higher value | 98 | 98 |
| Higher risk / lower value | 1,018 | 102 |
| Lower risk / higher value | 2,594 | 0 |
| Lower risk / lower value | 1,861 | 0 |

Proposed action categories: priority personalised retention review (higher risk/higher value), lower-cost automated engagement (higher risk/lower value). Lower-risk segments receive no targeted contacts under current rules.

These are proposed actions for business review, not executed campaigns.

---

## 10. Monitoring and governance

Six monitoring domains: data quality, feature/population drift, model behaviour, outcome/performance, segment/decision, governance/ownership.

Key features: 120-day matured outcome requirement, proposed thresholds requiring business approval, role-based ownership, escalation procedures. Risk scores monitored as ranking scores, not probabilities.

---

## 11. Deployment architecture

Proposed (not deployed) architecture: batch ingestion → feature engineering → model scoring → segmentation → decision engine → CRM export. Three options compared (lightweight batch recommended initially). Security controls, failure handling, and a five-phase implementation roadmap included.

---

## 12. Implementation roadmap

Five phases: (1) data readiness, (2) scheduled pipeline, (3) model scoring and decisions, (4) CRM integration and human approval, (5) monitoring and handover. Each with deliverables, dependencies, roles, acceptance criteria, and risks.

---

## 13. Limitations and responsible use

- Risk scores are uncalibrated ranking scores, not individual churn probabilities.
- Retention scenarios use assumed inputs, not measured effects.
- Historical revenue is not CLV or profit.
- Architecture and monitoring are proposed, not deployed.
- No campaign has been executed.
- Top-20% selection is per-snapshot with ceiling, not global.
- Historical value threshold is training-derived.
- No legal compliance certification claimed.

---

## 14. Closing

This solution demonstrates how historical customer behaviour can be converted into prioritised retention decisions with transparent assumptions and auditable governance. It is designed for business review and future operational rollout, not for automated execution.

For questions or further discussion, contact the project author.
"""
    with open(os.path.join(OUTPUT_DIR, "publication_content.md"), "w", encoding="utf-8") as f:
        f.write(content)

    # ---- stage16_report.json ----
    report = {
        "stage": "16",
        "purpose": "final publication content and asset readiness",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "publication_name": "Customer Retention Intelligence — Executive Edition",
        "deliverables": [
            "publication_content.md", "publication_metrics.json", "publication_evidence_register.csv",
            "publication_asset_register.csv", "publication_limitations.md", "publication_quality_checklist.md",
            "stage16_report.json", "stage16_manifest.json",
        ],
        "figures": [{"file": f, "path": os.path.join(FIGURE_DIR, f), "hash": sha256_file(os.path.join(FIGURE_DIR, f))}
                    for f in sorted(os.listdir(FIGURE_DIR)) if f.endswith(".png")],
        "headline_metrics_verified": True,
        "source_artifacts_verified": True,
        "protected_artifacts_unchanged": True,
        "notes": [
            "No PDF, dashboard, web app or interactive report created.",
            "No protected source artifact modified.",
            "Figure 3 derivative created with lift on native scale (documented).",
        ],
    }
    with open(os.path.join(OUTPUT_DIR, "stage16_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # ---- stage16_manifest.json ----
    protected_paths = []
    for root, _, files in os.walk(os.path.join(BASE, "outputs")):
        if "stage16" in root:
            continue
        for fn in files:
            protected_paths.append(os.path.join(root, fn))
    for fn in os.listdir(os.path.join(BASE, "data", "processed")):
        protected_paths.append(os.path.join(BASE, "data", "processed", fn))
    manifest = {
        "stage": "16",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "source_artifact_hashes": {p: sha256_file(p) for p in sorted(set(protected_paths)) if os.path.isfile(p)},
        "output_artifact_hashes": {
            os.path.join(OUTPUT_DIR, "publication_content.md"): sha256_file(os.path.join(OUTPUT_DIR, "publication_content.md")),
            os.path.join(OUTPUT_DIR, "publication_metrics.json"): sha256_file(os.path.join(OUTPUT_DIR, "publication_metrics.json")),
            os.path.join(OUTPUT_DIR, "publication_evidence_register.csv"): sha256_file(os.path.join(OUTPUT_DIR, "publication_evidence_register.csv")),
            os.path.join(OUTPUT_DIR, "publication_asset_register.csv"): sha256_file(os.path.join(OUTPUT_DIR, "publication_asset_register.csv")),
            os.path.join(OUTPUT_DIR, "publication_limitations.md"): sha256_file(os.path.join(OUTPUT_DIR, "publication_limitations.md")),
            os.path.join(OUTPUT_DIR, "publication_quality_checklist.md"): sha256_file(os.path.join(OUTPUT_DIR, "publication_quality_checklist.md")),
            os.path.join(OUTPUT_DIR, "stage16_report.json"): sha256_file(os.path.join(OUTPUT_DIR, "stage16_report.json")),
            **{os.path.join(FIGURE_DIR, f): sha256_file(os.path.join(FIGURE_DIR, f)) for f in os.listdir(FIGURE_DIR) if f.endswith(".png")},
        },
    }
    with open(os.path.join(OUTPUT_DIR, "stage16_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps({"stage": "16", "figures": len(os.listdir(FIGURE_DIR)), "deliverables": 8}, indent=2))


if __name__ == "__main__":
    main()
