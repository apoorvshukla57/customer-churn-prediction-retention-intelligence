"""Focused tests for the Stage 5 feature pipeline.

Run from the project root:  pytest -q
Synthetic fixtures are used for precise boundary/logic checks; one integration
test validates invariants on the real cleaned basis.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import feature_engineering as fe  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_rows(records):
    """records: (customer_id, invoice, date, qty, price, stockcode)."""
    df = pd.DataFrame(
        records,
        columns=["Customer ID", "Invoice", "InvoiceDate", "Quantity", "Price", "StockCode"],
    )
    df["line_revenue"] = df["Quantity"] * df["Price"]
    return df


SNAP = pd.Timestamp("2011-06-01")  # midnight


def feats(merch, snapshot=SNAP):
    return fe.build_snapshot_features(merch, snapshot, "test").set_index("customer_id")


# ---------------------------------------------------------------------------
# 1. No transaction at or after S enters a feature
# ---------------------------------------------------------------------------
def test_no_transaction_at_or_after_S():
    # purchase 10 days before S, plus one exactly at S and one after S
    df = make_rows([
        (1, "A", pd.Timestamp("2011-05-22 10:00"), 1, 10, "X1"),
        (1, "B", SNAP, 100, 1000, "X2"),            # == S -> excluded
        (1, "C", pd.Timestamp("2011-06-02 09:00"), 100, 1000, "X3"),  # > S -> excluded
    ])
    out = feats(df)
    # recency based on 2011-05-22 -> 10 days (not 0 / not future)
    assert out.loc[1, "recency_days"] == 10
    # only the pre-S date counts once
    assert out.loc[1, "freq_dates_180"] == 1
    # product breadth and invoice count also exclude the S and future lines
    assert out.loc[1, "invoices_180"] == 1
    assert out.loc[1, "product_breadth_180"] == 1
    assert out.loc[1, "revenue_180"] == pytest.approx(np.log1p(10))


# ---------------------------------------------------------------------------
# 2. Correct [S-W, S) window boundaries
# ---------------------------------------------------------------------------
def test_window_boundaries_inclusive_left_exclusive_right():
    # S = 2011-06-01, so S-180 = 2010-12-03 00:00
    df = make_rows([
        (1, "A", pd.Timestamp("2010-12-03 00:00"), 1, 1, "X1"),  # == S-180 -> included
        (2, "B", pd.Timestamp("2011-05-25 10:00"), 1, 1, "X2"),   # pre-S in window
        (2, "B2", pd.Timestamp("2011-06-01 00:00"), 1, 1, "X3"),  # == S -> excluded
        (3, "C", pd.Timestamp("2010-12-02 23:59"), 1, 1, "X4"),   # < S-180 -> excluded
    ])
    out = feats(df)
    assert out.loc[1, "freq_dates_180"] == 1   # boundary included
    assert out.loc[2, "freq_dates_180"] == 1   # ==S excluded; only 05-25 counts
    assert out.loc[3, "freq_dates_180"] == 0   # before window excluded


def test_window_90_boundary():
    # S-90 = 2011-03-03
    df = make_rows([
        (1, "A", pd.Timestamp("2011-03-03 00:00"), 1, 1, "X1"),  # == S-90 -> included
        (2, "B", pd.Timestamp("2011-03-02 23:59"), 1, 1, "X2"),   # < S-90  -> excluded
    ])
    out = feats(df)
    assert out.loc[1, "freq_dates_90"] == 1
    assert out.loc[2, "freq_dates_90"] == 0


# ---------------------------------------------------------------------------
# 3. Same-day multiple invoices: one date, multiple invoices
# ---------------------------------------------------------------------------
def test_same_day_multi_invoice_counted_correctly():
    df = make_rows([
        (1, "A", pd.Timestamp("2011-05-20 09:00"), 1, 5, "X1"),
        (1, "B", pd.Timestamp("2011-05-20 17:00"), 1, 7, "X2"),  # same date, 2nd invoice
        (1, "C", pd.Timestamp("2011-05-21 11:00"), 1, 9, "X3"),  # next day
    ])
    out = feats(df)
    assert out.loc[1, "freq_dates_180"] == 2   # distinct dates (05-20, 05-21)
    assert out.loc[1, "invoices_180"] == 3     # distinct invoices (A, B, C)


# ---------------------------------------------------------------------------
# 4. Special StockCodes excluded from merchandise revenue (and product basis)
# ---------------------------------------------------------------------------
def test_special_codes_excluded_from_revenue_and_product_basis():
    df = make_rows([
        (1, "M1", pd.Timestamp("2011-05-20 10:00"), 2, 10, "22847"),   # merchandise rev 20
        (1, "M2", pd.Timestamp("2011-05-21 10:00"), 1, 50, "POST"),    # postage rev 50
    ])
    out = feats(df)
    # merchandise-only revenue = 20; special POST excluded
    assert out.loc[1, "revenue_180"] == pytest.approx(np.log1p(20))
    # merchandise stockcodes exclude POST (product-breadth basis)
    merch = fe.split_merchandise(df)
    assert "POST" not in set(merch["StockCode"])
    assert "22847" in set(merch["StockCode"])


@pytest.mark.parametrize("code", sorted(fe.SPECIAL_CODES))
def test_each_special_code_excluded_from_recent_merchandise_features(code):
    df = make_rows([
        (1, "MERCH", pd.Timestamp("2011-05-01 10:00"), 1, 1, "X1"),
        (1, "SPECIAL", SNAP - pd.Timedelta(days=10), 1, 1, code),
    ])
    assert code not in set(fe.split_merchandise(df)["StockCode"])

    out = feats(df).loc[1]
    assert out["freq_dates_180"] == 1
    assert out["invoices_180"] == 1
    assert out["revenue_180"] == pytest.approx(np.log1p(1))
    assert out["product_breadth_180"] == 1
    assert not bool(out["p4_eligible"])
    assert bool(out["p3_eligible"])


# ---------------------------------------------------------------------------
# 5. Invoice merchandise revenue aggregated before averaging
# ---------------------------------------------------------------------------
def test_invoice_revenue_aggregated_before_averaging():
    df = make_rows([
        (1, "I1", pd.Timestamp("2011-05-10 10:00"), 1, 10, "X1"),  # I1 rev 10
        (1, "I1", pd.Timestamp("2011-05-10 10:00"), 1, 20, "X2"),  # I1 rev +20 -> 30
        (1, "I2", pd.Timestamp("2011-05-11 10:00"), 1, 40, "X3"),  # I2 rev 40
    ])
    out = feats(df)
    # mean of invoice revenues mean(30, 40) = 35 (not line mean (10,20,40))
    assert out.loc[1, "avg_invoice_value_180"] == pytest.approx(35.0)


# ---------------------------------------------------------------------------
# 6. Special-only invoices excluded from average invoice value
# ---------------------------------------------------------------------------
def test_special_only_invoice_excluded_from_avg_invoice_value():
    df = make_rows([
        (1, "M1", pd.Timestamp("2011-05-10 10:00"), 1, 50, "X1"),  # merchandise inv rev 50
        (1, "S1", pd.Timestamp("2011-05-11 10:00"), 1, 999, "POST"),  # postage-only inv
    ])
    out = feats(df)
    # average over merchandise invoices only = 50 (not (50+999)/2)
    assert out.loc[1, "avg_invoice_value_180"] == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# 7. Calendar-day recency and tenure (not fractional elapsed time)
# ---------------------------------------------------------------------------
def test_recency_tenure_calendar_days():
    df = make_rows([
        (1, "A", pd.Timestamp("2010-01-01 15:30"), 1, 1, "X1"),
        (1, "B", pd.Timestamp("2010-06-01 08:00"), 1, 1, "X2"),
    ])
    S2 = pd.Timestamp("2010-06-15 00:00")
    out = feats(df, snapshot=S2)
    # calendar diffs: tenure = 2010-06-15 - 2010-01-01 = 165; recency = 06-15 - 06-01 = 14
    assert out.loc[1, "tenure_days"] == 165
    assert out.loc[1, "recency_days"] == 14
    # not fractional elapsed (elapsed would be ~13.67 for recency)
    assert float(out.loc[1, "recency_days"]).is_integer()


# ---------------------------------------------------------------------------
# 8. Correct P4/P3 snapshot-time eligibility
# ---------------------------------------------------------------------------
def test_eligibility_p4_p3_snapshot_time():
    df = make_rows([
        # 3 dates in window -> P4 & P3
        (1, "A", pd.Timestamp("2011-05-01 10:00"), 1, 1, "X1"),
        (1, "B", pd.Timestamp("2011-05-10 10:00"), 1, 1, "X2"),
        (1, "C", pd.Timestamp("2011-05-20 10:00"), 1, 1, "X3"),
        # 1 date in window -> P3 only
        (2, "D", pd.Timestamp("2011-05-15 10:00"), 1, 1, "X4"),
        # history before window only (dormant) -> neither
        (3, "E", pd.Timestamp("2009-12-01 10:00"), 1, 1, "X5"),
        # purchase at S must NOT count toward eligibility
        (4, "F", pd.Timestamp("2011-05-20 10:00"), 1, 1, "X6"),
        (4, "G", SNAP, 1, 1, "X7"),  # == S excluded
    ])
    out = feats(df)
    assert bool(out.loc[1, "p4_eligible"]) and bool(out.loc[1, "p3_eligible"])  # 3 dates
    assert (not bool(out.loc[2, "p4_eligible"])) and bool(out.loc[2, "p3_eligible"])  # 1 date
    assert (not bool(out.loc[3, "p4_eligible"])) and (not bool(out.loc[3, "p3_eligible"]))  # dormant
    # customer 4: only 1 pre-S date (05-20); the ==S one excluded -> P3 only
    assert (not bool(out.loc[4, "p4_eligible"])) and bool(out.loc[4, "p3_eligible"])


# ---------------------------------------------------------------------------
# 9. Missing median gap when fewer than two historical dates
# ---------------------------------------------------------------------------
def test_median_gap_missing_with_single_date():
    df = make_rows([
        (1, "A", pd.Timestamp("2011-05-01 10:00"), 1, 1, "X1"),  # single date
    ])
    out = feats(df)
    assert pd.isna(out.loc[1, "median_gap_days"])
    assert out.loc[1, "tenure_days"] >= 1  # tenure still defined


# ---------------------------------------------------------------------------
# 10. No future customer information used in any feature
# ---------------------------------------------------------------------------
def test_no_future_information_used():
    # pre-S: two dates, modest amounts; a huge future purchase after S must not leak
    df = make_rows([
        (1, "A", pd.Timestamp("2011-05-01 10:00"), 1, 10, "X1"),
        (1, "B", pd.Timestamp("2011-05-11 10:00"), 1, 20, "X2"),
        (1, "FUTURE", pd.Timestamp("2011-07-01 10:00"), 100000, 999999, "X3"),  # after S
    ])
    out = feats(df)
    assert out.loc[1, "freq_dates_180"] == 2
    assert out.loc[1, "invoices_180"] == 2
    assert out.loc[1, "recency_days"] == 21  # 2011-05-11 -> 2011-06-01
    assert out.loc[1, "revenue_180"] == pytest.approx(np.log1p(30))  # only pre-S sum
    assert out.loc[1, "avg_invoice_value_180"] == pytest.approx(15.0)  # mean(10,20)
    # median gap uses pre-S dates only (10 days), not the future date
    assert out.loc[1, "median_gap_days"] == pytest.approx(10.0)
    # product breadth also excludes the future StockCode
    assert out.loc[1, "product_breadth_180"] == 2  # X1, X2; X3 is future


def test_adjust2_excluded_from_revenue_invoices_dates_and_eligibility():
    df = make_rows([
        (1, "M1", pd.Timestamp("2011-05-10 10:00"), 2, 10, "X1"),        # merch rev 20
        (1, "A1", pd.Timestamp("2011-05-11 10:00"), 100, 100, "ADJUST2"),  # excluded
        (1, "A2", pd.Timestamp("2011-05-12 10:00"), 100, 100, "ADJUST2"),  # excluded
        (1, "M2", pd.Timestamp("2011-05-20 10:00"), 1, 5, "X1"),         # merch rev 5
        (2, "M3", pd.Timestamp("2011-05-15 10:00"), 1, 7, "X2"),         # merch rev 7
        (2, "A3", pd.Timestamp("2011-05-11 10:00"), 100, 100, "ADJUST2"),  # excluded
        (2, "A4", pd.Timestamp("2011-05-12 10:00"), 100, 100, "ADJUST2"),  # excluded
        (3, "I1", pd.Timestamp("2011-05-10 10:00"), 1, 10, "X3"),        # merch rev 10
        (3, "I1", pd.Timestamp("2011-05-10 11:00"), 100, 100, "ADJUST2"),  # same invoice
        (3, "I2", pd.Timestamp("2011-05-20 10:00"), 1, 5, "X3"),         # merch rev 5
    ])
    assert "ADJUST2" in fe.SPECIAL_CODES
    assert "ADJUST2" not in set(fe.split_merchandise(df)["StockCode"])

    c1 = feats(df).loc[1]
    assert c1["freq_dates_180"] == 2          # 05-10, 05-20 only
    assert c1["invoices_180"] == 2            # M1, M2 only
    assert c1["revenue_180"] == pytest.approx(np.log1p(25))
    assert c1["avg_invoice_value_180"] == pytest.approx(12.5)
    assert c1["product_breadth_180"] == 1     # X1 only
    assert bool(c1["p4_eligible"]) and bool(c1["p3_eligible"])

    c2 = feats(df).loc[2]
    assert c2["freq_dates_180"] == 1          # 05-15 only; ADJUST2 dates excluded
    assert c2["invoices_180"] == 1
    assert c2["revenue_180"] == pytest.approx(np.log1p(7))
    assert c2["avg_invoice_value_180"] == pytest.approx(7.0)
    assert c2["product_breadth_180"] == 1
    assert not bool(c2["p4_eligible"])
    assert bool(c2["p3_eligible"])

    c3 = feats(df).loc[3]
    assert c3["freq_dates_180"] == 2          # 05-10, 05-20; same-day ADJUST2 no extra
    assert c3["invoices_180"] == 2            # I1, I2; ADJUST2 on I1 not separate
    assert c3["revenue_180"] == pytest.approx(np.log1p(15))
    assert c3["avg_invoice_value_180"] == pytest.approx(7.5)
    assert c3["product_breadth_180"] == 1


def test_product_breadth_distinct_stockcodes_and_special_exclusion():
    df = make_rows([
        (1, "I1", pd.Timestamp("2011-05-01 10:00"), 1, 1, "X1"),
        (1, "I2", pd.Timestamp("2011-05-02 10:00"), 1, 1, "X1"),
        (1, "I3", pd.Timestamp("2011-05-03 10:00"), 1, 1, "X1"),
        (1, "I4", pd.Timestamp("2011-05-04 10:00"), 1, 1, "X2"),
        (1, "I5", pd.Timestamp("2011-05-05 10:00"), 1, 1, "POST"),  # special
    ])
    out = feats(df)
    assert out.loc[1, "product_breadth_180"] == 2  # X1, X2; POST excluded
    assert out.loc[1, "freq_dates_180"] == 4       # four merch dates
    assert out.loc[1, "invoices_180"] == 4         # four merch invoices
    assert out.loc[1, "revenue_180"] == pytest.approx(np.log1p(4))
    assert out.loc[1, "avg_invoice_value_180"] == pytest.approx(1.0)


def test_dormant_customer_retained_with_zero_recent_features():
    df = make_rows([
        (1, "OLD1", pd.Timestamp("2010-01-01 10:00"), 1, 1, "X1"),
        (1, "OLD2", pd.Timestamp("2010-02-01 10:00"), 1, 1, "X1"),
        (2, "OLD3", pd.Timestamp("2010-01-15 10:00"), 1, 1, "X2"),
        (2, "S1", pd.Timestamp("2011-05-01 10:00"), 1, 100, "POST"),  # special only
        (2, "S2", pd.Timestamp("2011-05-02 10:00"), 1, 100, "M"),     # special only
    ])
    out = feats(df)
    assert 1 in out.index and 2 in out.index  # dormant customers are retained

    for cid in (1, 2):
        row = out.loc[cid]
        assert row["freq_dates_180"] == 0
        assert row["freq_dates_90"] == 0
        assert row["invoices_180"] == 0
        assert row["revenue_180"] == 0.0
        assert pd.isna(row["avg_invoice_value_180"])
        assert row["product_breadth_180"] == 0
        assert not bool(row["p4_eligible"])
        assert not bool(row["p3_eligible"])
        assert row["recency_days"] > 180
        assert row["tenure_days"] >= 1

    assert out.loc[1, "median_gap_days"] == pytest.approx(31.0)  # old history still used
    assert pd.isna(out.loc[2, "median_gap_days"])  # one old date only


def test_existing_eight_features_unchanged_for_fixture():
    df = make_rows([
        (1, "A", pd.Timestamp("2011-05-01 09:00"), 2, 10, "X1"),
        (1, "B", pd.Timestamp("2011-05-01 17:00"), 1, 5, "X2"),
        (1, "C", pd.Timestamp("2011-05-10 10:00"), 1, 7, "X1"),
    ])
    out = feats(df).loc[1]
    assert out["recency_days"] == 22
    assert out["tenure_days"] == 31
    assert out["freq_dates_180"] == 2
    assert out["freq_dates_90"] == 2
    assert out["invoices_180"] == 3
    assert out["revenue_180"] == pytest.approx(np.log1p(32))
    assert out["avg_invoice_value_180"] == pytest.approx(32 / 3)
    assert out["median_gap_days"] == pytest.approx(9.0)
    assert out["product_breadth_180"] == 2
    assert bool(out["p4_eligible"]) and bool(out["p3_eligible"])


def test_product_breadth_is_ninth_feature_and_integer():
    df = make_rows([
        (1, "A", SNAP - pd.Timedelta(days=10), 1, 1, "X1"),
    ])
    out = feats(df)
    expected_columns = [
        "split", "snapshot_timestamp", "window_start_180",
        *fe.FEATURE_COLUMNS, "p4_eligible", "p3_eligible",
    ]
    assert list(out.columns) == expected_columns
    assert str(out["product_breadth_180"].dtype) == "int64"
    assert out["product_breadth_180"].notna().all()


# ---------------------------------------------------------------------------
# Integration: real cleaned basis invariants
# ---------------------------------------------------------------------------
def test_real_basis_counts_and_invariants():
    raw_dir = str(REPO_ROOT / "data" / "raw")
    basis = fe.load_clean_basis(raw_dir)
    assert len(basis) == 779_425
    merch = fe.split_merchandise(basis)
    # no special codes remain in merchandise, including ADJUST2
    assert "ADJUST2" not in set(merch["StockCode"])
    assert set(merch["StockCode"]).isdisjoint(fe.SPECIAL_CODES)
    assert len(merch) == 776_579
    # every feature row uses only pre-S data and eligibility matches freq_180
    table = fe.build_feature_table(merch)
    assert len(table) == 63_932
    assert not table.duplicated(["customer_id", "snapshot_timestamp"]).any()
    assert str(table["product_breadth_180"].dtype) == "int64"
    assert table["product_breadth_180"].notna().all()
    assert (table["product_breadth_180"] >= 0).all()
    # zero recent merch implies zero breadth and no merchandise invoice value
    assert (table["product_breadth_180"] == 0).equals(
        table["freq_dates_180"] == 0
    )
    assert table["avg_invoice_value_180"].isna().equals(
        table["freq_dates_180"] == 0
    )
    assert int((table["freq_dates_180"] == 0).sum()) == 16_338
    # recency/tenure integer and >= 1 (snapshot is midnight; same-day excluded)
    assert (table["recency_days"] >= 1).all()
    assert (table["tenure_days"] >= 1).all()
    assert table["recency_days"].dtype.kind in "iu"
    assert table["tenure_days"].dtype.kind in "iu"
    # revenue_180 is log1p -> >= 0
    assert (table["revenue_180"] >= 0).all()
    # p4 implies p3
    assert (table.loc[table["p4_eligible"], "p3_eligible"]).all()
    assert table["p4_eligible"].equals(table["freq_dates_180"] >= 2)
    assert table["p3_eligible"].equals(table["freq_dates_180"] >= 1)

    expected_counts = {
        "train": (11_999, 23_013),
        "purged": (7_067, 13_388),
        "test": (5_571, 11_193),
    }
    actual_counts = {
        split: (int(grp["p4_eligible"].sum()), int(grp["p3_eligible"].sum()))
        for split, grp in table.groupby("split")
    }
    assert actual_counts == expected_counts
    assert int(table["p4_eligible"].sum()) == 24_637
    assert int(table["p3_eligible"].sum()) == 47_594
