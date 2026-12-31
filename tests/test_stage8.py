import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import stage8_data as d
import stage8_eval as e
import stage8_models as m


def test_stage8_data_load_and_counts():
    df = d.load_stage8_data()
    d.validate_stage8_data(df)
    counts = d.cohort_counts(df)
    assert counts["rows"] == 63932
    assert counts["p4_rows"] == 24637
    assert d.data_hashes()["features"] == "622e41c04f4c257aad42422eddb2466b996d12e0c92fb86b7c3c5ac800ef83cb"
    d.assert_temporal_boundaries(df)


def test_stage8_folds_are_p4_and_purged():
    df = d.load_stage8_data()
    train, valid = d.fold_frames(df, "B1")
    assert len(train) == 1173
    assert len(valid) == 1452
    assert train["p4_eligible"].all()
    assert valid["p4_eligible"].all()
    assert (train["snapshot_timestamp"].max() + pd.Timedelta(days=120)) < valid["snapshot_timestamp"].min()


def test_stage8_candidate_fit_predict():
    df = d.load_stage8_data()
    train, valid = d.fold_frames(df, "B1")
    for name in ("majority_baseline", "freq_dates_180_benchmark", "logistic_regression"):
        candidate = m.get_candidate(name)
        fitted = m.fit_candidate(candidate, train)
        probabilities = m.predict_candidate(candidate, fitted, valid)
        assert probabilities.shape == (len(valid),)
        assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_stage8_selection_runs():
    df = d.load_stage8_data()
    results = e.run_model_selection(df)
    assert len(results) == 16
    assert e.select_model(results)["selected"] == "logistic_regression"