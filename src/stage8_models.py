"""Stage 8 candidate models.

All models are fixed a priori.  There is no hyperparameter search.  The
single-feature benchmark is a deliberately simple L2-regularized logistic
regression using only ``freq_dates_180`` and the same training-only fitting
discipline as the full logistic regression.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from feature_engineering import FEATURE_COLUMNS

RANDOM_STATE = 42
LOGISTIC_PARAMS = {
    "penalty": "l2",
    "C": 1.0,
    "solver": "lbfgs",
    "max_iter": 2000,
    "class_weight": None,
    "random_state": RANDOM_STATE,
}
RF_PARAMS = {
    "n_estimators": 500,
    "min_samples_leaf": 30,
    "max_features": "sqrt",
    "bootstrap": True,
    "class_weight": None,
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}


class MajorityBaseline:
    """Constant training-prevalence probability and training-majority class."""

    def __init__(self) -> None:
        self.prior_: float | None = None
        self.majority_: int | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MajorityBaseline":
        values = np.asarray(y, dtype=int)
        if values.size == 0:
            raise ValueError("Cannot fit MajorityBaseline on an empty y")
        self.prior_ = float(values.mean())
        # Pre-declared tie-break: class 0 when the prior is exactly 0.5.
        self.majority_ = 0 if self.prior_ <= 0.5 else 1
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.prior_ is None or self.majority_ is None:
            raise RuntimeError("MajorityBaseline is not fitted")
        probability = np.full(len(X), self.prior_, dtype=float)
        return np.column_stack([1.0 - probability, probability])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.majority_ is None:
            raise RuntimeError("MajorityBaseline is not fitted")
        return np.full(len(X), self.majority_, dtype=int)


@dataclass(frozen=True)
class Candidate:
    name: str
    kind: str
    features: tuple[str, ...]
    complexity: str  # "baseline", "benchmark", or "complex"

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "features": list(self.features),
            "complexity": self.complexity,
        }


def _logistic_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    penalty="l2",
                    C=1.0,
                    solver="lbfgs",
                    max_iter=2000,
                    class_weight=None,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def make_majority() -> MajorityBaseline:
    return MajorityBaseline()


def make_benchmark() -> Pipeline:
    return _logistic_pipeline()


def make_logistic() -> Pipeline:
    return _logistic_pipeline()


def make_random_forest(
    n_estimators: int = RF_PARAMS["n_estimators"],
    min_samples_leaf: int = RF_PARAMS["min_samples_leaf"],
    max_features: str | int = RF_PARAMS["max_features"],
    random_state: int = RANDOM_STATE,
    n_jobs: int = RF_PARAMS["n_jobs"],
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        bootstrap=True,
        class_weight=None,
        n_jobs=n_jobs,
        random_state=random_state,
    )


CANDIDATES: tuple[Candidate, ...] = (
    Candidate("majority_baseline", "majority", (), "baseline"),
    Candidate("freq_dates_180_benchmark", "benchmark", ("freq_dates_180",), "benchmark"),
    Candidate("logistic_regression", "logistic", tuple(FEATURE_COLUMNS), "complex"),
    Candidate("random_forest", "random_forest", tuple(FEATURE_COLUMNS), "complex"),
)


def get_candidate(name: str) -> Candidate:
    for candidate in CANDIDATES:
        if candidate.name == name:
            return candidate
    raise ValueError(f"Unknown Stage 8 candidate: {name!r}")


def build_estimator(candidate: Candidate, *, small_random_forest: bool = False):
    if candidate.kind == "majority":
        return make_majority()
    if candidate.kind == "benchmark":
        return make_benchmark()
    if candidate.kind == "logistic":
        return make_logistic()
    if candidate.kind == "random_forest":
        if small_random_forest:
            return make_random_forest(n_estimators=20, min_samples_leaf=5, max_features="sqrt")
        return make_random_forest()
    raise ValueError(f"Unsupported candidate kind: {candidate.kind!r}")


def fit_candidate(candidate: Candidate, train: pd.DataFrame, *, small_random_forest: bool = False):
    if train.empty:
        raise ValueError(f"Cannot fit {candidate.name!r} on an empty training frame")
    y = train["churn_120d"].to_numpy(dtype=int)
    if candidate.kind == "majority":
        estimator = build_estimator(candidate, small_random_forest=small_random_forest)
        return estimator.fit(train, y)  # type: ignore[arg-type]
    estimator = build_estimator(candidate, small_random_forest=small_random_forest)
    return estimator.fit(train[list(candidate.features)], y)


def predict_candidate(candidate: Candidate, fitted, frame: pd.DataFrame) -> np.ndarray:
    if frame.empty:
        return np.empty(0, dtype=float)
    if candidate.kind == "majority":
        # The majority estimator ignores X; use the fitted constant prior.
        return np.full(len(frame), float(fitted.prior_), dtype=float)
    features = list(candidate.features)
    probabilities = fitted.predict_proba(frame[features])[:, 1]
    return np.asarray(probabilities, dtype=float)