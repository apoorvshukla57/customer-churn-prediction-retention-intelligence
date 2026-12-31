# Customer Retention Intelligence

**Understand which customers may stop buying — and where to focus retention efforts.**

[Read the Executive Report](docs/Customer_Retention_Intelligence_Executive_Edition.pdf)

Customer loss can affect revenue and make business growth harder. But businesses don't always know which customers need attention first.

This project explores how businesses can use past purchase data to identify customers who may stop buying, understand customer value, and make better decisions about retention.

It brings together customer analysis, churn prediction, customer groups, retention planning, and a practical implementation plan.

This is an independent portfolio case study using historical retail data.

## The business problem

Businesses often have thousands of customers, but limited time and budget to reach them.

The important questions are:

- Which customers may stop buying?
- Which customers should the business review first?
- How can customer groups help guide retention decisions?
- When does a retention campaign make financial sense?
- How can these decisions be monitored over time?

This project explores these questions using historical transaction data.

## What this project does

The project follows a simple process:

1. **Understand customers** — Study purchase history and buying behaviour.
2. **Identify possible churn** — Find customers who may stop purchasing.
3. **Group customers** — Combine churn risk with past spending.
4. **Plan retention efforts** — Build a way to prioritise customers when contact capacity is limited.
5. **Test business assumptions** — Explore the costs and potential returns of retention activity.
6. **Plan ongoing checks** — Define how data, model results, and decisions could be monitored.
7. **Plan implementation** — Recommend a practical way to introduce the process into a business.

## The data

The project uses the UCI Online Retail II dataset, which contains historical retail transactions.

The analysis includes:

| Data measure | Result |
|---|---:|
| Customer-month observations | 63,932 |
| Unique customers | 5,117 |
| Monthly snapshots | 16 |
| Main analysis group | 24,637 observations |
| Behaviour features | 9 |

The main analysis group, called P4 in the project files, includes customers with at least two distinct qualifying purchase dates in the 180 days before a monthly snapshot. This eligibility rule means the main group is smaller than the full dataset.

The analysis uses valid merchandise purchases. Returns, non-merchandise transactions, and records without a customer ID are excluded.

The original transaction data is not included in this public repository.

See [`data/README.md`](data/README.md) for instructions to obtain the dataset.

## How churn is defined

For this project, a customer is marked as churned when they make no qualifying merchandise purchase during the 120 days after a monthly snapshot date.

This is a working definition for the analysis. It does not mean the customer will never return.

The project also checks 150-day and 180-day definitions to understand how the results change with a longer period.

| Churn window | Monthly snapshots |
|---|---:|
| 120 days | 16 |
| 150 days | 15 |
| 180 days | 14 |

The main analysis uses the 120-day definition.

## How the prediction works

The model looks at customer behaviour before each snapshot date.

It uses information such as:

- How recently a customer purchased.
- How often they purchased.
- How many different purchase dates they had.
- How much they spent.
- How long they had been active.
- How many different products they purchased.

The model uses logistic regression to rank customers by their estimated risk.

These scores help compare and prioritise customers. They are **not calibrated probabilities** and should not be treated as certainty about what a customer will do.

## How the model was tested

The project uses a time-based split so that future information does not leak into the training data.

| Period | Purpose | Observations |
|---|---|---:|
| May–December 2010 | Model training | 11,999 |
| January–April 2011 | Time gap (embargo) | 7,067 |
| May–August 2011 | Final independent test | 5,571 |

The final test period was kept separate and evaluated once.

The model was also compared with simpler approaches using the validation periods.

### Comparison with simpler approaches

Average Precision (AP) measures how well a model ranks customers who later meet the churn definition. Higher is better.

| Approach | Average Precision |
|---|---:|
| Majority-class baseline | 0.2901 |
| Recency-only | 0.3942 |
| Frequency-only | 0.4095 |
| Recency + frequency | 0.4210 |
| Logistic regression | **0.4783** |

These are average results across validation periods, not final test results.

The logistic regression model performed better than the tested simple approaches on average.

## Final test results

The final independent test produced the following results:

| Measure | Result |
|---|---:|
| Average Precision | **0.4799** |
| ROC-AUC | **0.7664** |
| Precision among the top 20% | **49.37%** |
| Churn customers found in the top 20% | **42.38%** |
| Lift among the top 20% | **2.12×** |

In simple terms, almost half of the customers selected in the highest-risk group later met the project's churn definition.

The top 20% group had about 2.12 times the churn rate of the overall test population.

A customer-level bootstrap check gave an Average Precision range of 0.4423 to 0.5201 at the 95% confidence level.

These results describe historical test performance. They do not guarantee future campaign results.

## Customer groups

Customers are divided into four groups using two measures:

- **Risk:** The model's customer ranking score.
- **Past value:** Historical purchase revenue.

The spending threshold was £996.98, calculated from the training data.

| Customer group | Observations | Historical churn |
|---|---:|---:|
| Higher risk / Higher value | 98 | 51.0% |
| Higher risk / Lower value | 1,018 | 49.2% |
| Lower risk / Higher value | 2,594 | 10.9% |
| Lower risk / Lower value | 1,861 | 25.0% |

The higher-risk, higher-value group is relatively small because few high-value customers also receive high-risk scores. The model therefore identifies a much larger group of higher-risk, lower-value customers.

This helps show that customers do not all need the same attention.

These figures are historical results, not proof that a particular retention action will work.

Past revenue is used as a value indicator. It is not future profit or customer lifetime value.

The counts above are customer-snapshot observations, not unique customers.

## Retention planning

The project includes a simple way to prepare a customer shortlist when a business has limited contact capacity.

In one example, the available capacity is 200 contacts:

- 98 higher-risk, higher-value observations.
- 102 higher-risk, lower-value observations.
- No lower-risk observations selected.

This is a demonstration of risk-based prioritisation. It is not a proven financial optimum.

The final choice should also consider customer consent, contact preferences, business rules, and human review.

No customer campaign was executed as part of this project.

## Understanding retention economics

A retention campaign has costs. It only makes financial sense when the value of customers retained is greater than the cost of contacting them.

The project includes an example using these assumptions:

- 1,000 customer contacts.
- £15 cost per contact.
- £100 expected future contribution for each additional customer retained.

| Assumed retention improvement | Illustrative net result |
|---|---:|
| 2% | −£13,000 |
| 5% | −£10,000 |
| 10% | −£5,000 |
| 15% | £0 |
| 20% | +£5,000 |

The break-even point in this example is 15%.

These are planning scenarios, not measured campaign results. The dataset does not contain actual campaign costs, retention improvements, or future contribution margins.

The 20% scenario is an upside sensitivity example, not a measured result or recommended starting assumption.

A business would need its own campaign data and financial figures before using this calculation for a real investment decision.

## Monitoring and responsible use

A customer ranking model should be checked regularly.

The project proposes checks for:

- Data quality.
- Changes in customer behaviour.
- Changes in model performance.
- Delayed churn outcomes.
- Customer group and decision patterns.
- Ownership, review, and governance.

The monitoring thresholds are proposed starting points. They have not been tested in a live business environment.

The model should support business decisions, not make customer decisions on its own.

## Implementation approach

The recommended first step is a lightweight scheduled process:

1. Prepare recent transaction data.
2. Update customer behaviour measures.
3. Score and rank eligible customers.
4. Review the customer shortlist.
5. Record decisions and monitor later outcomes.

A larger cloud or enterprise setup can be considered if the business needs it.

This project includes a proposed design, not a live production system. It has not been connected to a CRM, and no campaigns have been launched.

## Tools used

- Python
- pandas
- NumPy
- scikit-learn
- Matplotlib
- pytest

## Run the project

Clone the repository and install the required packages:

```bash
pip install -r requirements.txt
```

The original transaction data is not included. Follow the instructions in `data/README.md` before attempting the full data workflow.

To run the self-contained public tests:

```bash
python run_public_tests.py
```

The public test suite contains 124 tests and passed in the published release environment.

### Testing notes

- The public repository includes 124 self-contained tests. All 124 passed in the published release environment.
- 56 additional tests depend on excluded private data or protected research files and cannot run from the public repository alone.

The public tests check the functionality that can be verified using the files included in this repository.

## Project structure

```text
├── data/
│   └── README.md
├── docs/
│   └── Customer_Retention_Intelligence_Executive_Edition.pdf
├── outputs/
├── src/
├── tests/
├── requirements.txt
├── run_public_tests.py
└── README.md
```

## Limitations

A few points are important when interpreting this work:

- Churn is defined using a 120-day purchase window.
- Model scores rank customers; they are not calibrated probabilities.
- Historical revenue does not represent future profit.
- Retention improvements in the financial examples are assumptions.
- The model has not been tested in a live business.
- Monitoring and deployment plans are proposed, not operational.
- No campaign or customer intervention was carried out.
- The analysis does not prove that contacting a customer will prevent churn.

## About this project

This is an independent portfolio case study built using historical retail transaction data. It is not client work or a live commercial deployment.

## Interested in working together?

I'm **Apoorv Shukla**. I work on business analytics, forecasting, and customer intelligence solutions that help businesses understand their data and make better decisions.

If you're a brand owner or agency looking to improve customer understanding, forecasting, or business decision-making, let's connect.

**LinkedIn:** [Connect with Apoorv Shukla](https://www.linkedin.com/in/apoorvshukla-data)