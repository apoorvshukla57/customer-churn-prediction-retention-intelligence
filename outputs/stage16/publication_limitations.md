# Publication Limitations & Wording Safeguards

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
