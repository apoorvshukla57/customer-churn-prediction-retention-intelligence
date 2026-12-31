"""Stage 9 final model refit and one-time independent holdout evaluation.

This script implements only the approved protocol. It refits the selected
logistic regression on the May-December 2010 P4 training snapshots and evaluates
once on the May-August 2011 P4 test snapshots. It does not tune, calibrate,
select models, or reuse the holdout for decisions.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
import stage8_data as d
import stage8_models as m

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage9")
RANDOM_STATE = 42
N_BOOTSTRAP = 1000
TOP_CAPACITY = 0.20
THRESHOLD = 0.5


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def top20_by_snapshot(frame: pd.DataFrame, probabilities: np.ndarray) -> dict[str, object]:
    work = frame[["customer_id", "snapshot_timestamp"]].copy()
    work["probability"] = probabilities
    work["churn_120d"] = frame["churn_120d"].to_numpy(dtype=int)
    per_snapshot = []
    selected_indices = []
    for snapshot, group in work.groupby("snapshot_timestamp", sort=True):
        ordered = group.sort_values(["probability", "customer_id"], ascending=[False, True])
        k = int(np.ceil(TOP_CAPACITY * len(ordered)))
        selected = ordered.iloc[:k]
        selected_indices.extend(selected.index.tolist())
        y = group["churn_120d"].to_numpy(dtype=int)
        tp = int(selected["churn_120d"].sum())
        precision = tp / k
        recall = tp / int(y.sum()) if int(y.sum()) else float("nan")
        baseline = float(y.mean()) if len(y) else float("nan")
        lift = precision / baseline if baseline else float("nan")
        per_snapshot.append(
            {
                "snapshot": str(pd.Timestamp(snapshot).date()),
                "eligible_customers": int(len(group)),
                "prioritised_customers": int(k),
                "actual_churners": int(y.sum()),
                "true_positives": tp,
                "precision": float(precision),
                "recall": float(recall),
                "lift": float(lift),
            }
        )
    selected_mask = np.zeros(len(frame), dtype=bool)
    selected_mask[selected_indices] = True
    y = frame["churn_120d"].to_numpy(dtype=int)
    tp = int(y[selected_mask].sum())
    precision = tp / int(selected_mask.sum())
    recall = tp / int(y.sum()) if int(y.sum()) else float("nan")
    baseline = float(y.mean()) if len(y) else float("nan")
    lift = precision / baseline if baseline else float("nan")
    return {
        "per_snapshot": per_snapshot,
        "overall": {
            "eligible_customers": int(len(frame)),
            "prioritised_customers": int(selected_mask.sum()),
            "actual_churners": int(y.sum()),
            "true_positives": tp,
            "precision": float(precision),
            "recall": float(recall),
            "lift": float(lift),
        },
    }


def cluster_bootstrap_ci(frame: pd.DataFrame, probabilities: np.ndarray, n_bootstrap: int = N_BOOTSTRAP) -> dict[str, object]:
    y = frame["churn_120d"].to_numpy(dtype=int)
    customers = frame["customer_id"].to_numpy()
    unique_customers = np.unique(customers)
    rng = np.random.default_rng(RANDOM_STATE)
    ap_values = []
    for _ in range(n_bootstrap):
        sampled_customers = rng.choice(unique_customers, size=len(unique_customers), replace=True)
        mask = np.isin(customers, sampled_customers)
        # Preserve multiplicity by sampling customer-level rows with replacement.
        sampled_indices = []
        for customer in sampled_customers:
            sampled_indices.extend(np.where(customers == customer)[0].tolist())
        if not sampled_indices:
            continue
        sampled_y = y[sampled_indices]
        sampled_p = probabilities[sampled_indices]
        if len(np.unique(sampled_y)) < 2:
            continue
        ap_values.append(average_precision_score(sampled_y, sampled_p))
    ap_values = np.asarray(ap_values, dtype=float)
    return {
        "method": "customer-cluster bootstrap with replacement; 1000 iterations",
        "n_iterations_completed": int(len(ap_values)),
        "average_precision_mean": float(np.mean(ap_values)),
        "average_precision_ci_2.5": float(np.percentile(ap_values, 2.5)),
        "average_precision_ci_97.5": float(np.percentile(ap_values, 97.5)),
    }


def calibration_by_decile(y: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    order = np.argsort(probabilities)
    # Equal-frequency deciles.
    ranks = np.argsort(np.argsort(probabilities))
    bin_ids = np.minimum((ranks * bins) // len(probabilities), bins - 1)
    rows = []
    for bin_id in range(bins):
        mask = bin_ids == bin_id
        if not mask.any():
            continue
        rows.append(
            {
                "decile": int(bin_id + 1),
                "n": int(mask.sum()),
                "mean_predicted_probability": float(probabilities[mask].mean()),
                "observed_churn_rate": float(y[mask].mean()),
                "calibration_gap": float(probabilities[mask].mean() - y[mask].mean()),
            }
        )
    return rows


def segment_metrics(frame: pd.DataFrame, probabilities: np.ndarray, segment_mask: np.ndarray, label: str) -> dict[str, object]:
    y = frame["churn_120d"].to_numpy(dtype=int)
    subset_y = y[segment_mask]
    subset_p = probabilities[segment_mask]
    if len(subset_y) == 0 or len(np.unique(subset_y)) < 2:
        return {"segment": label, "n": int(len(subset_y)), "note": "insufficient class variation"}
    pred = (subset_p >= THRESHOLD).astype(int)
    top = top20_by_snapshot(frame.loc[segment_mask].reset_index(drop=True), subset_p)["overall"]
    return {
        "segment": label,
        "n": int(len(subset_y)),
        "customers": int(frame.loc[segment_mask, "customer_id"].nunique()),
        "churn_rate": float(subset_y.mean()),
        "average_precision": float(average_precision_score(subset_y, subset_p)),
        "roc_auc": float(roc_auc_score(subset_y, subset_p)),
        "brier": float(brier_score_loss(subset_y, subset_p)),
        "log_loss": float(log_loss(subset_y, np.clip(subset_p, 1e-6, 1 - 1e-6))),
        "precision_at_0.5": float(precision_score(subset_y, pred, zero_division=0)),
        "recall_at_0.5": float(recall_score(subset_y, pred, zero_division=0)),
        "top20_precision": float(top["precision"]),
        "top20_recall": float(top["recall"]),
        "top20_lift": float(top["lift"]),
    }


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data = d.load_stage8_data()
    d.validate_stage8_data(data)
    train, embargo, test = d.final_frames(data)
    # final_frames returns P4 frames; assert expected counts.
    assert len(train) == 11999
    assert len(embargo) == 7067
    assert len(test) == 5571

    candidate = m.get_candidate("logistic_regression")
    fitted = m.fit_candidate(candidate, train)
    probabilities = m.predict_candidate(candidate, fitted, test)
    y_test = test["churn_120d"].to_numpy(dtype=int)

    # Top-20% and threshold metrics.
    top20 = top20_by_snapshot(test.reset_index(drop=True), probabilities)
    pred_05 = (probabilities >= THRESHOLD).astype(int)
    tn = int(((y_test == 0) & (pred_05 == 0)).sum())
    fp = int(((y_test == 0) & (pred_05 == 1)).sum())
    fn = int(((y_test == 1) & (pred_05 == 0)).sum())
    tp = int(((y_test == 1) & (pred_05 == 1)).sum())

    metrics = {
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "brier": float(brier_score_loss(y_test, probabilities)),
        "log_loss": float(log_loss(y_test, np.clip(probabilities, 1e-6, 1 - 1e-6))),
        "precision_at_0.5": float(precision_score(y_test, pred_05, zero_division=0)),
        "recall_at_0.5": float(recall_score(y_test, pred_05, zero_division=0)),
        "f1_at_0.5": float((2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0),
        "specificity_at_0.5": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "predicted_positive_rate_at_0.5": float(pred_05.mean()),
        "confusion_at_0.5": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "top20_overall": top20["overall"],
        "top20_per_snapshot": top20["per_snapshot"],
        "n_test": int(len(test)),
        "n_test_customers": int(test["customer_id"].nunique()),
        "test_churn_rate": float(y_test.mean()),
        "train_n": int(len(train)),
        "train_customers": int(train["customer_id"].nunique()),
        "train_churn_rate": float(train["churn_120d"].mean()),
        "embargo_n": int(len(embargo)),
    }

    # Segment analysis: returning vs new-to-P4.
    prior_p4_customers = set(
        data.loc[
            (data["p4_eligible"]) & (data["snapshot_timestamp"] < test["snapshot_timestamp"].min()),
            "customer_id",
        ]
    )
    new_to_p4_mask = ~test["customer_id"].isin(prior_p4_customers).to_numpy()
    returning_mask = ~new_to_p4_mask
    metrics["segments"] = {
        "returning_p4": segment_metrics(test.reset_index(drop=True), probabilities, returning_mask, "returning_p4"),
        "new_to_p4": segment_metrics(test.reset_index(drop=True), probabilities, new_to_p4_mask, "new_to_p4"),
        "new_to_p4_definition": "No prior P4-eligible observation in any earlier snapshot; not necessarily a genuinely new customer.",
    }

    # Bootstrap CI.
    metrics["bootstrap"] = cluster_bootstrap_ci(test.reset_index(drop=True), probabilities)

    # Calibration diagnostics by equal-frequency decile.
    metrics["calibration_deciles"] = calibration_by_decile(y_test, probabilities)

    # Drift diagnostics.
    train_tenure = train["tenure_days"]
    test_tenure = test["tenure_days"]
    metrics["drift"] = {
        "train_median_tenure_days": float(train_tenure.median()),
        "test_median_tenure_days": float(test_tenure.median()),
        "train_max_tenure_days": int(train_tenure.max()),
        "test_rows_above_train_max_tenure": int((test_tenure > train_tenure.max()).sum()),
        "train_churn_rate": float(train["churn_120d"].mean()),
        "test_churn_rate": float(test["churn_120d"].mean()),
        "train_dormant_share": float((~train["p4_eligible"]).mean()) if False else None,
    }
    # Dormant share is an ALL-cohort quantity; report P4 selected test composition instead.
    metrics["drift"]["test_rows"] = int(len(test))

    # Save model artifact.
    model_path = os.path.join(OUTPUT_DIR, "logistic_regression_final.joblib")
    joblib.dump(fitted, model_path)

    # Save predictions.
    predictions = test[["customer_id", "snapshot_timestamp", "churn_120d"]].copy()
    predictions["predicted_probability"] = probabilities
    predictions["predicted_label_at_0.5"] = pred_05
    predictions["top20_selected"] = (np.argsort(probabilities)[::-1][: top20["overall"]["prioritised_customers"]] is not None)
    # Deterministic top-20 selection mask aligned with top20 function.
    work = test[["customer_id", "snapshot_timestamp"]].copy().reset_index(drop=True)
    work["probability"] = probabilities
    selected_indices = []
    for _, group in work.groupby("snapshot_timestamp", sort=True):
        ordered = group.sort_values(["probability", "customer_id"], ascending=[False, True])
        k = int(np.ceil(TOP_CAPACITY * len(ordered)))
        selected_indices.extend(ordered.iloc[:k].index.tolist())
    selected_mask = np.zeros(len(test), dtype=bool)
    selected_mask[selected_indices] = True
    predictions["top20_selected"] = selected_mask
    predictions_path = os.path.join(OUTPUT_DIR, "final_test_predictions.csv")
    predictions.to_csv(predictions_path, index=False)

    # Save metrics.
    metrics_path = os.path.join(OUTPUT_DIR, "final_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    # Calibration figure.
    deciles = pd.DataFrame(metrics["calibration_deciles"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(deciles["mean_predicted_probability"], deciles["observed_churn_rate"], marker="o")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Final holdout calibration by decile (descriptive only)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "calibration_deciles.png"))
    plt.close(fig)

    # Manifest.
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "selected_candidate": "logistic_regression",
        "training_snapshots": sorted(train["snapshot_timestamp"].dt.strftime("%Y-%m-%d").unique().tolist()),
        "test_snapshots": sorted(test["snapshot_timestamp"].dt.strftime("%Y-%m-%d").unique().tolist()),
        "embargo_excluded": sorted(embargo["snapshot_timestamp"].dt.strftime("%Y-%m-%d").unique().tolist()),
        "model_parameters": {
            "penalty": "l2",
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 2000,
            "class_weight": None,
            "random_state": 42,
            "standard_scaler": "fitted on final training data only",
        },
        "random_seed": RANDOM_STATE,
        "package_versions": {
            "python": sys.version.split()[0],
            "scikit_learn": __import__("sklearn").__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "hashes": {
            "customer_snapshot_features.csv": sha256_file(os.path.join(PROJECT_ROOT, "data", "processed", "customer_snapshot_features.csv")),
            "churn_labels_120d.csv": sha256_file(os.path.join(PROJECT_ROOT, "data", "processed", "churn_labels_120d.csv")),
            "logistic_regression_final.joblib": sha256_file(model_path),
            "final_test_predictions.csv": sha256_file(predictions_path),
            "final_metrics.json": sha256_file(metrics_path),
        },
        "single_use_holdout_executed": True,
    }
    manifest_path = os.path.join(OUTPUT_DIR, "reproducibility_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(json.dumps(metrics, indent=2))
    print("\nArtifacts written to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()