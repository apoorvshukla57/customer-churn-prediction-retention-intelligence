"""Tests for Stage 6 120-day operational churn labels.

Run from the project root:  pytest -q
Synthetic fixtures cover boundaries, special-code/ADJUST2 exclusion, label
convention, key integrity, and feature immutability.  One integration test uses
the real Stage 5 table and raw merchandise basis.
"""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import churn_labels as cl  # noqa: E402
import feature_engineering as fe  # noqa: E402


SNAP = pd.Timestamp("2011-06-01")  # midnight
HORIZON = pd.Timedelta(days=120)
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")


def make_features(rows):
    """rows: (customer_id, split, p4_eligible, p3_eligible)."""
    df = pd.DataFrame(
        rows,
        columns=["customer_id", "split", "p4_eligible", "p3_eligible"],
    )
    df["snapshot_timestamp"] = SNAP
    return df


def make_merch(records, complete_window=True):
    """records: (customer_id, invoice, date, qty, price, stockcode).

    By default a dummy future merchandise line is added beyond the 120-day
    horizon so synthetic fixtures pass the real-world completeness guard without
    affecting any labelled customer.
    """
    df = pd.DataFrame(
        records,
        columns=["Customer ID", "Invoice", "InvoiceDate", "Quantity", "Price", "StockCode"],
    )
    if complete_window:
        dummy = pd.DataFrame(
            [(
                999_999,
                "DUMMY_FUTURE",
                SNAP + HORIZON + pd.Timedelta(days=80),
                1,
                1,
                "X999",
            )],
            columns=["Customer ID", "Invoice", "InvoiceDate", "Quantity", "Price", "StockCode"],
        )
        df = pd.concat([df, dummy], ignore_index=True)
    df["line_revenue"] = df["Quantity"] * df["Price"]
    return df


def build(features, merch):
    return cl.build_churn_labels(features, merch)


def labels_by_customer(features, merch):
    return build(features, merch).set_index("customer_id")["churn_120d"]


# ---------------------------------------------------------------------------
# Label convention and outcome boundaries
# ---------------------------------------------------------------------------

def test_single_purchase_is_zero_and_no_purchase_is_one():
    features = make_features([
        (1, "train", False, False),
        (2, "train", False, False),
    ])
    merch = make_merch([
        (1, "I1", SNAP + pd.Timedelta(days=5), 1, 10, "X1"),
    ])
    labels = labels_by_customer(features, merch)
    assert labels.loc[1] == 0  # one qualifying purchase
    assert labels.loc[2] == 1  # no qualifying purchase


def test_outcome_boundaries_and_label_convention():
    features = make_features([
        (1, "train", True, True),
        (2, "train", True, True),
        (3, "train", False, False),
        (4, "train", False, False),
        (5, "train", False, False),
        (6, "train", False, False),
    ])
    merch = make_merch([
        (1, "I1", SNAP + pd.Timedelta(seconds=1), 1, 10, "X1"),
        (2, "I2", SNAP + HORIZON, 1, 10, "X2"),
        (3, "I3", SNAP + HORIZON + pd.Timedelta(seconds=1), 1, 10, "X3"),
        (4, "I4", SNAP, 1, 10, "X4"),
        (5, "I5", SNAP + pd.Timedelta(hours=12), 1, 10, "X5"),
    ])
    labels = labels_by_customer(features, merch)
    assert labels.loc[1] == 0  # after S, same day after midnight
    assert labels.loc[2] == 0  # exactly S + 120 days included
    assert labels.loc[3] == 1  # one second past horizon excluded
    assert labels.loc[4] == 1  # exactly at S excluded
    assert labels.loc[5] == 0  # same calendar date after midnight counts
    assert labels.loc[6] == 1  # no purchase at all


def test_same_day_after_midnight_counts_but_exact_snapshot_does_not():
    features = make_features([
        (1, "train", False, False),
        (2, "train", False, False),
        (3, "train", False, False),
    ])
    merch = make_merch([
        (1, "I1", SNAP + pd.Timedelta(seconds=1), 1, 10, "X1"),
        (2, "I2", SNAP, 1, 10, "X2"),
        (3, "I3", SNAP + pd.Timedelta(hours=23, minutes=59, seconds=59), 1, 10, "X3"),
    ])
    labels = labels_by_customer(features, merch)
    assert labels.loc[1] == 0
    assert labels.loc[2] == 1
    assert labels.loc[3] == 0


def test_horizon_is_inclusive_at_S_plus_120_and_exclusive_after():
    features = make_features([
        (1, "train", False, False),
        (2, "train", False, False),
        (3, "train", False, False),
    ])
    merch = make_merch([
        (1, "I1", SNAP + HORIZON - pd.Timedelta(seconds=1), 1, 10, "X1"),
        (2, "I2", SNAP + HORIZON, 1, 10, "X2"),
        (3, "I3", SNAP + HORIZON + pd.Timedelta(seconds=1), 1, 10, "X3"),
    ])
    labels = labels_by_customer(features, merch)
    assert labels.loc[1] == 0
    assert labels.loc[2] == 0
    assert labels.loc[3] == 1


# ---------------------------------------------------------------------------
# Special-code and ADJUST2 exclusion
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("code", sorted(fe.SPECIAL_CODES))
def test_special_codes_do_not_prevent_or_create_churn(code):
    features = make_features([
        (1, "train", False, False),
        (2, "train", False, False),
        (3, "train", False, False),
    ])
    merch = make_merch([
        (1, "SPECIAL_ONLY", SNAP + pd.Timedelta(days=10), 1, 100, code),
        (2, "MERCH", SNAP + pd.Timedelta(days=10), 1, 10, "X1"),
        (2, "SPECIAL_ALONGSIDE", SNAP + pd.Timedelta(days=20), 1, 100, code),
        (3, "HISTORICAL_SPECIAL", SNAP - pd.Timedelta(days=10), 1, 100, code),
    ])
    labels = labels_by_customer(features, merch)
    assert labels.loc[1] == 1  # special-only outcome is still churn
    assert labels.loc[2] == 0  # merchandise outcome prevents churn
    assert labels.loc[3] == 1  # historical special does not create a future purchase


def test_adjust2_does_not_prevent_churn_label():
    features = make_features([
        (1, "train", False, False),
        (2, "train", False, False),
        (3, "train", False, False),
    ])
    merch = make_merch([
        (1, "ADJUST_ONLY", SNAP + pd.Timedelta(days=5), 1, 100, "ADJUST2"),
        (2, "MERCH", SNAP + pd.Timedelta(days=5), 1, 10, "X1"),
        (2, "ADJUST_ALONGSIDE", SNAP + pd.Timedelta(days=10), 1, 100, "ADJUST2"),
        (3, "ADJUST_AT_S", SNAP, 1, 100, "ADJUST2"),
    ])
    labels = labels_by_customer(features, merch)
    assert labels.loc[1] == 1
    assert labels.loc[2] == 0
    assert labels.loc[3] == 1


# ---------------------------------------------------------------------------
# Output contract, immutability, and integrity
# ---------------------------------------------------------------------------

def test_labels_contain_only_metadata_and_binary_target():
    features = make_features([
        (1, "train", True, True),
        (2, "train", False, True),
        (3, "train", False, False),
    ])
    merch = make_merch([
        (1, "I1", SNAP + pd.Timedelta(days=1), 1, 10, "X1"),
        (3, "I2", SNAP - pd.Timedelta(days=1), 1, 10, "X2"),
    ])
    labels = build(features, merch)
    assert list(labels.columns) == cl.LABEL_COLUMNS
    assert not set(labels.columns) & {
        "revenue_180", "freq_dates_180", "Invoice", "StockCode", "line_revenue",
    }
    assert labels["churn_120d"].isin([0, 1]).all()
    assert not labels["churn_120d"].isna().any()


def test_build_labels_does_not_modify_features_or_change_flags():
    features = make_features([
        (1, "train", True, True),
        (2, "train", False, True),
        (3, "train", False, False),
    ])
    features_before = features.copy(deep=True)
    merch = make_merch([
        (1, "I1", SNAP + pd.Timedelta(days=1), 1, 10, "X1"),
        (2, "I2", SNAP + pd.Timedelta(days=2), 1, 10, "X2"),
        (3, "I3", SNAP + pd.Timedelta(days=3), 1, 10, "X3"),
    ])
    labels = build(features, merch)
    pd.testing.assert_frame_equal(features, features_before)
    assert labels["p4_eligible"].equals(features["p4_eligible"])
    assert labels["p3_eligible"].equals(features["p3_eligible"])
    assert labels["split"].equals(features["split"])


def test_duplicate_feature_keys_rejected():
    features = make_features([
        (1, "train", False, False),
        (1, "train", False, False),
    ])
    merch = make_merch([
        (1, "I1", SNAP + pd.Timedelta(days=1), 1, 10, "X1"),
    ])
    with pytest.raises(ValueError, match="duplicate"):
        cl.build_churn_labels(features, merch)


def test_duplicate_label_keys_rejected():
    features = make_features([
        (1, "train", False, False),
        (2, "train", False, False),
    ])
    merch = make_merch([
        (1, "I1", SNAP + pd.Timedelta(days=1), 1, 10, "X1"),
        (2, "I2", SNAP + pd.Timedelta(days=2), 1, 10, "X2"),
    ])
    labels = build(features, merch)
    duplicated = pd.concat([labels, labels.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        cl.validate_churn_labels(duplicated, features, merch)


def test_incomplete_outcome_window_rejected():
    features = make_features([(1, "train", False, False)])
    features["snapshot_timestamp"] = pd.Timestamp("2011-12-01")
    merch = make_merch([
        (1, "I1", pd.Timestamp("2011-11-01 10:00"), 1, 10, "X1"),
    ], complete_window=False)
    with pytest.raises(ValueError, match="Incomplete outcome window"):
        cl.build_churn_labels(features, merch)


# ---------------------------------------------------------------------------
# Integration: real Stage 5 population and generated label file
# ---------------------------------------------------------------------------

def test_real_population_labels_integrity():
    raw_dir = os.path.join(PROJECT_ROOT, "data", "raw")
    feature_path = os.path.join(PROJECT_ROOT, "data", "processed", "customer_snapshot_features.csv")
    label_path = os.path.join(PROJECT_ROOT, "data", "processed", "churn_labels_120d.csv")

    features = pd.read_csv(feature_path, parse_dates=["snapshot_timestamp"])
    labels = pd.read_csv(label_path, parse_dates=["snapshot_timestamp"])
    basis = fe.load_clean_basis(raw_dir)
    merch = fe.split_merchandise(basis)

    rebuilt = cl.build_churn_labels(features, merch)
    pd.testing.assert_frame_equal(
        rebuilt.sort_values(cl.KEY_COLUMNS).reset_index(drop=True),
        labels.sort_values(cl.KEY_COLUMNS).reset_index(drop=True),
        check_dtype=False,
    )
    cl.validate_churn_labels(labels, features, merch)

    assert len(labels) == 63_932
    assert not labels.duplicated(cl.KEY_COLUMNS).any()
    assert labels["churn_120d"].isin([0, 1]).all()
    assert not labels["churn_120d"].isna().any()
    assert labels.loc[labels["p4_eligible"], "p3_eligible"].all()

    merged = features[cl.KEY_COLUMNS + ["split", "p4_eligible", "p3_eligible"]].merge(
        labels[cl.KEY_COLUMNS + ["split", "p4_eligible", "p3_eligible"]],
        on=cl.KEY_COLUMNS,
        how="outer",
        suffixes=("_feature", "_label"),
        indicator=True,
    )
    assert (merged["_merge"] == "both").all()
    for column in ("split", "p4_eligible", "p3_eligible"):
        assert (merged[f"{column}_feature"] == merged[f"{column}_label"]).all()

    latest_s, latest_endpoint, latest_available = cl.validate_outcome_windows(
        features, merch
    )
    assert latest_s == pd.Timestamp("2011-08-01")
    assert latest_endpoint == pd.Timestamp("2011-11-29")
    assert latest_endpoint <= latest_available

    assert labels["customer_id"].nunique() == 5_117
    assert labels["churn_120d"].value_counts().sort_index().to_dict() == {
        0: 29_607,
        1: 34_325,
    }
    assert labels.groupby("split")["churn_120d"].sum().to_dict() == {
        "train": 11_901,
        "purged": 10_838,
        "test": 11_586,
    }
    p4 = labels[labels["p4_eligible"]]
    assert len(p4) == 24_637
    assert int(p4["churn_120d"].sum()) == 7_071

    # Stage 5 feature table is not a label table and was not extended.
    assert len(features) == 63_932
    assert features.shape[1] == 15
    assert not any(
        column in features.columns
        for column in ("churn_120d", "target", "label")
    )