# Customer Retention Intelligence — Executive Edition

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
