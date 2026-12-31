# Customer Retention Intelligence

**Read the Executive Edition:** [Customer Retention Intelligence — Executive Report](docs/Customer_Retention_Intelligence_Executive_Edition.pdf)

An end-to-end customer retention intelligence solution for e-commerce and retail businesses. This independent portfolio case study demonstrates how historical transaction data can be converted into prioritised retention decisions, retention economics simulations, monitoring frameworks, and deployment architecture designs.

## Business problem

Customer loss is expensive. Acquiring replacement customers costs more than retaining existing ones, yet most retention efforts are spread evenly or driven by intuition. Businesses need better ways to prioritise retention attention, test retention assumptions, and govern model-based decisions responsibly.

## What this project does

This project builds a complete customer retention intelligence pipeline:

1. **Data foundation** — Customer-snapshot feature engineering from historical merchandise transactions.
2. **Churn prediction** — A logistic regression model trained on temporal data with leakage prevention.
3. **Customer segmentation** — Four risk/value segments combining model risk with historical revenue.
4. **Retention economics** — A simulator for testing retention investment assumptions and break-even points.
5. **Decision engine** — Capacity-constrained prioritisation producing a reviewable customer shortlist.
6. **Monitoring and governance** — Six monitoring domains with proposed thresholds and role ownership.
7. **Deployment architecture** — Proposed integration design with security, failure handling, and a five-phase roadmap.
8. **Publication content** — Executive narrative, evidence register, and visual assets for final reporting.

## Customer data foundation

- **63,932** customer-snapshot observations across **5,117** unique customers
- **16** monthly snapshots (May 2010 – August 2011)
- **24,637** P4-eligible observations (primary cohort)
- Operational churn definition: no qualifying merchandise purchase during (S, S + 120 days]
- Nine approved behavioural features engineered from 180-day historical windows
- Strict temporal boundaries: features use only transactions strictly before the snapshot

## Churn definition and prediction approach

Churn is defined operationally: a customer is labelled as churned if they make no qualifying merchandise purchase within 120 days after the snapshot date. This is an operational definition based on purchase inactivity, not a permanent customer status. Sensitivity analysis across 120-day, 150-day, and 180-day windows shows the 120-day horizon provides a stable operational signal while remaining actionable for retention planning.

The model is a logistic regression trained on the P4 training population (May–December 2010). It produces **ranking scores**, not calibrated individual churn probabilities. Scores are used for prioritisation, not for precise probability estimation. The model's coefficients indicate directional associations between features and churn likelihood, but multicollinearity among features (particularly revenue-related variables) limits individual coefficient interpretation.

## Temporal validation and leakage prevention

- **Train:** May – December 2010 (11,999 observations)
- **Purged/embargo:** January – April 2011 (7,067 observations)
- **Final test:** May – August 2011 (5,571 observations)

Customer-level grouping was used in cross-validation to prevent repeated-customer leakage. The final holdout was evaluated once, without threshold tuning. A purged gap prevents temporal leakage between train and test.

Validation-baseline comparison: the final model achieved Average Precision of 0.4783 on held-out validation folds, versus 0.2901 for a majority-class baseline, 0.3942 for recency-only, 0.4095 for frequency-only, and 0.4210 for combined recency-frequency. This demonstrates substantial ranking value above simple heuristics. These are validation-fold averages, not test-set results.

## Final model results

| Metric | Value |
|---|---|
| Average Precision | 0.479864 |
| ROC-AUC | 0.766378 |
| Top-20% precision | 0.493728 |
| Top-20% recall | 0.423846 |
| Top-20% lift | 2.115813 |
| Brier score | 0.152770 |
| Log loss | 0.463543 |

AP confidence interval (customer-clustered bootstrap): 0.442333 – 0.520135.

Top-20% selection uses ceiling-based selection within each snapshot month, ranked by score with deterministic customer-ID tie-breaking.

## Customer risk and value segmentation

Four segments based on model risk score and historical revenue (threshold: GBP 996.98, training-derived):

| Segment | Observations | Share | Retrospective churn |
|---|---|---|---|
| Higher risk / higher value | 98 | 1.8% | 51.0% |
| Higher risk / lower value | 1,018 | 18.3% | 49.2% |
| Lower risk / higher value | 2,594 | 46.6% | 10.9% |
| Lower risk / lower value | 1,861 | 33.4% | 25.0% |

Retrospective churn figures are observed historical outcomes, not intervention response rates. Historical revenue is used for segmentation, not as a measure of customer lifetime value or future profit.

## Retention economics simulator

Three illustrative scenarios (1,000 contacts, GBP 100 contribution margin per retained customer, GBP 15 cost per contact):

| Scenario | Assumed retention improvement | Expected net value |
|---|---|---|
| Conservative | 2% | −£13,000 |
| Base | 20% | +£5,000 |
| Optimistic | 30% | +£15,000 |

Break-even assumed retention improvement: 15%. These are scenario inputs for testing assumptions, not measured campaign results. The retention uplift is assumed, not measured from any intervention.

## Decision framework

Global capacity: 200 contacts. Allocation: higher risk/higher value 98, higher risk/lower value 102, lower risk segments 0. This allocation demonstrates risk-based capacity prioritisation, not a proven financial optimum. Proposed action categories for business review. No campaign has been executed.

## Monitoring and governance

Six monitoring domains: data quality, feature/population drift, model behaviour, outcome/performance, segment/decision, governance/ownership. Includes 120-day matured outcome requirement, proposed thresholds requiring business approval, and role-based ownership with escalation procedures. Proposed monitoring thresholds are not validated operating limits.

## Deployment architecture

Proposed (not deployed) architecture: batch ingestion → feature engineering → model scoring → segmentation → decision engine → CRM export. Three options compared (lightweight scheduled batch recommended initially). Includes security controls, failure handling, and a five-phase implementation roadmap.

## Reproducibility and testing

- The full development test suite contains **180 tests across 10 test files**.
- This public release intentionally excludes raw UCI transaction data (`data/raw/`), generated feature and label tables (`data/processed/`), and customer-level or intermediate research artifacts. As a result, 56 integration and artifact-verification tests depend on those excluded files and cannot run from the public repository alone.
- To validate the **124 self-contained tests** using only assets included in this repository, run:

```powershell
python run_public_tests.py
```

- An additional 38 revision-workspace tests (25 revision-stage + 13 synthetic fixture tests) exist in a separate workspace. These are not part of the public repository. In total, 162 distinct tests exist across both environments.
- Synthetic fixture tests verify code logic on artificial data. They do not reproduce the original model's historical performance metrics.

## Limitations and responsible interpretation

- Risk scores are uncalibrated ranking scores, not individual churn probabilities.
- Retention scenarios use assumed inputs, not measured effects.
- Historical revenue is not customer lifetime value or profit.
- Architecture and monitoring are proposed, not deployed.
- No campaign has been executed.
- Top-20% selection is per-snapshot with ceiling, not global.
- Historical value threshold is training-derived.
- No legal compliance certification claimed.
- Monitoring thresholds are proposed, not validated operating limits.

## Data

Raw data is not included in this repository. See `data/README.md` for download instructions (UCI Online Retail II dataset).

## Installation

```powershell
pip install -r requirements.txt
```

## Project structure

```
src/          Source code (pipeline stages 5-16)
tests/        Test suite (180 tests; 124 public self-contained)
outputs/      Approved stage outputs, figures, manifests
data/         Data documentation (raw data excluded)
docs/         Executive PDF and documentation
```

## License

This is an independent portfolio case study. Not client work or a commercial deployment.

## Contact

For questions or further discussion, contact the project author.
