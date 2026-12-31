"""Stage 8 fold-level model selection and evaluation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from stage8_data import fold_frames, load_stage8_data, validate_stage8_data
from stage8_models import CANDIDATES, fit_candidate, get_candidate, predict_candidate

RANDOM_STATE = 42
THRESHOLD = 0.5
INCREMENTAL_AP = 0.01


def _clip(probabilities: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1.0 - 1e-6)


def evaluate_predictions(y_true, y_prob, threshold: float = THRESHOLD) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = _clip(y_prob)
    pred = (p >= threshold).astype(int)
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    return {
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "specificity": float(specificity),
        "npv": float(npv),
        "predicted_positive_rate": float(pred.mean()) if len(pred) else float("nan"),
        "true_positive": tp,
        "false_positive": fp,
        "true_negative": tn,
        "false_negative": fn,
        "n": int(len(y)),
        "positive_rate": float(y.mean()) if len(y) else float("nan"),
    }


def run_candidate_fold(candidate_name: str, train: pd.DataFrame, valid: pd.DataFrame) -> dict[str, object]:
    candidate = get_candidate(candidate_name)
    fitted = fit_candidate(candidate, train)
    probabilities = predict_candidate(candidate, fitted, valid)
    metrics = evaluate_predictions(valid["churn_120d"].to_numpy(dtype=int), probabilities)
    return {
        "candidate": candidate.name,
        "complexity": candidate.complexity,
        "train_rows": int(len(train)),
        "valid_rows": int(len(valid)),
        "train_customers": int(train["customer_id"].nunique()),
        "valid_customers": int(valid["customer_id"].nunique()),
        "train_positive_rate": float(train["churn_120d"].mean()),
        "valid_positive_rate": float(valid["churn_120d"].mean()),
        **metrics,
    }


def run_model_selection(data: pd.DataFrame | None = None) -> pd.DataFrame:
    if data is None:
        data = load_stage8_data()
    validate_stage8_data(data)
    rows: list[dict[str, object]] = []
    for fold in ("B1", "B2", "B3", "B4"):
        train, valid = fold_frames(data, fold)
        for candidate in CANDIDATES:
            row = run_candidate_fold(candidate.name, train, valid)
            row["fold"] = fold
            rows.append(row)
    columns = [
        "fold",
        "candidate",
        "complexity",
        "train_rows",
        "valid_rows",
        "train_customers",
        "valid_customers",
        "train_positive_rate",
        "valid_positive_rate",
        "average_precision",
        "roc_auc",
        "brier",
        "log_loss",
        "precision",
        "recall",
        "f1",
        "specificity",
        "npv",
        "predicted_positive_rate",
        "true_positive",
        "false_positive",
        "true_negative",
        "false_negative",
        "n",
        "positive_rate",
    ]
    return pd.DataFrame(rows, columns=columns)


def summarise_selection(results: pd.DataFrame) -> pd.DataFrame:
    return (
        results.groupby("candidate", sort=False)
        .agg(
            complexity=("complexity", "first"),
            folds=("fold", "nunique"),
            mean_ap=("average_precision", "mean"),
            min_ap=("average_precision", "min"),
            mean_auc=("roc_auc", "mean"),
            mean_brier=("brier", "mean"),
            mean_log_loss=("log_loss", "mean"),
        )
        .reset_index()
        .sort_values("mean_ap", ascending=False)
    )


def select_model(results: pd.DataFrame) -> dict[str, object]:
    summary = summarise_selection(results).set_index("candidate")
    majority_ap = float(summary.loc["majority_baseline", "mean_ap"])
    benchmark_ap = float(summary.loc["freq_dates_180_benchmark", "mean_ap"])
    complex_names = [
        name for name in summary.index if summary.loc[name, "complexity"] == "complex"
    ]
    qualifying = []
    for name in complex_names:
        fold_values = results.loc[results["candidate"] == name, "average_precision"].to_numpy()
        benchmark_fold_values = results.loc[
            results["candidate"] == "freq_dates_180_benchmark", "average_precision"
        ].to_numpy()
        improvements = fold_values - benchmark_fold_values
        if (
            float(summary.loc[name, "mean_ap"]) >= benchmark_ap + INCREMENTAL_AP
            and int((improvements > 0).sum()) >= 3
        ):
            qualifying.append(name)
    if qualifying:
        selected = max(qualifying, key=lambda name: float(summary.loc[name, "mean_ap"]))
        reason = "complex candidate met incremental AP criteria"
    elif benchmark_ap >= majority_ap + INCREMENTAL_AP:
        selected = "freq_dates_180_benchmark"
        reason = "no complex candidate qualified; benchmark beat majority"
    else:
        selected = "majority_baseline"
        reason = "no model demonstrated incremental AP value"
    return {
        "selected": selected,
        "reason": reason,
        "qualifying_complex": qualifying,
        "majority_mean_ap": majority_ap,
        "benchmark_mean_ap": benchmark_ap,
    }