# Publication Quality Checklist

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
