"""Feature engineering for the approved churn prediction design (Stage 5).

As-of rule
----------
Snapshot S is midnight (00:00) at the start of the snapshot date.  All
historical feature and eligibility transactions must satisfy
``InvoiceDate < S`` (strictly before snapshot midnight).  Trailing windows use
``[S - W, S)``.  A transaction on the snapshot date (>= S) belongs to the
outcome window and never enters a feature.

Cleaned basis (Stage 2)
----------------------
779,425 valid deduplicated positive purchase lines: non-null Customer ID,
Quantity > 0, Price > 0, exact duplicates removed.  The nine approved
features are computed on the *merchandise* subset that excludes the eleven
special / non-product StockCodes (POST, M, C2, ADJUST, BANK CHARGES, PADS,
DOT, TEST001, D, TEST002, ADJUST2).  ADJUST2 is excluded from merchandise
revenue, invoice values, product breadth, purchase dates, and eligibility.

No churn labels are created in this stage.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SPECIAL_CODES = frozenset(
    {"POST", "M", "C2", "ADJUST", "BANK CHARGES", "PADS", "DOT",
     "TEST001", "D", "TEST002", "ADJUST2"}
)

FEATURE_COLUMNS = [
    "recency_days",
    "freq_dates_90",
    "freq_dates_180",
    "invoices_180",
    "revenue_180",
    "avg_invoice_value_180",
    "median_gap_days",
    "tenure_days",
    "product_breadth_180",
]

OUTPUT_COLUMNS = [
    "customer_id",
    "split",
    "snapshot_timestamp",
    "window_start_180",
    *FEATURE_COLUMNS,
    "p4_eligible",
    "p3_eligible",
]

# (snapshot date, split) — approved monthly snapshots
TRAIN_SNAPSHOTS = [pd.Timestamp(f"2010-{m:02d}-01") for m in range(5, 13)]   # May-Dec 2010
PURGED_SNAPSHOTS = [pd.Timestamp(f"2011-{m:02d}-01") for m in range(1, 5)]   # Jan-Apr 2011
TEST_SNAPSHOTS = [pd.Timestamp(f"2011-{m:02d}-01") for m in range(5, 9)]     # May-Aug 2011

SNAPSHOTS = (
    [(s, "train") for s in TRAIN_SNAPSHOTS]
    + [(s, "purged") for s in PURGED_SNAPSHOTS]
    + [(s, "test") for s in TEST_SNAPSHOTS]
)


# ---------------------------------------------------------------------------
# Data loading / cleaning
# ---------------------------------------------------------------------------
def load_clean_basis(raw_dir: str) -> pd.DataFrame:
    """Stage-2 cleaned basis: valid dedup positive purchase lines (779,425)."""
    f1 = os.path.join(raw_dir, "online_retail_sheet_1.csv")
    f2 = os.path.join(raw_dir, "online_retail_sheet_2.csv")
    df = pd.concat([pd.read_csv(f1), pd.read_csv(f2)], ignore_index=True)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df[df["Customer ID"].notna()].copy()
    df["Customer ID"] = df["Customer ID"].astype("int64")
    df = df[df["Quantity"] > 0]
    df = df[df["Price"] > 0]
    df = df.drop_duplicates()
    df["line_revenue"] = df["Quantity"] * df["Price"]
    return df


def split_merchandise(basis: pd.DataFrame) -> pd.DataFrame:
    """Exclude the eleven special / non-product StockCodes (merchandise only).

    This includes ADJUST2, which must not contribute revenue, invoice values,
    product breadth, purchase dates, or eligibility.
    """
    return basis[~basis["StockCode"].isin(SPECIAL_CODES)].copy()


# ---------------------------------------------------------------------------
# Per-snapshot feature construction
# ---------------------------------------------------------------------------
def _median_gap(sorted_dates: np.ndarray) -> float:
    """Median calendar-day gap between consecutive distinct dates (NaN if <2)."""
    if len(sorted_dates) < 2:
        return np.nan
    diffs = np.diff(sorted_dates).astype("timedelta64[D]").astype(float)
    return float(np.median(diffs))


def _empty_snapshot_features() -> pd.DataFrame:
    feature_dtypes = {c: "float64" for c in FEATURE_COLUMNS}
    for c in ("recency_days", "freq_dates_90", "freq_dates_180",
              "invoices_180", "tenure_days", "product_breadth_180"):
        feature_dtypes[c] = "int64"
    return pd.DataFrame({
        "customer_id": pd.Series(dtype="int64"),
        "split": pd.Series(dtype="object"),
        "snapshot_timestamp": pd.Series(dtype="datetime64[ns]"),
        "window_start_180": pd.Series(dtype="datetime64[ns]"),
        **{c: pd.Series(dtype=dt) for c, dt in feature_dtypes.items()},
        "p4_eligible": pd.Series(dtype="bool"),
        "p3_eligible": pd.Series(dtype="bool"),
    })


def build_snapshot_features(merch: pd.DataFrame, snapshot: pd.Timestamp,
                           split: str) -> pd.DataFrame:
    """Compute the nine features + P4/P3 eligibility for one snapshot S.

    Uses only merchandise lines with InvoiceDate < S.  Windows are [S-W, S).
    Same-day multiple invoices: one date for date-frequency features, multiple
    invoices for invoice-frequency.  Invoice value aggregates to invoice level
    (merchandise only) before averaging; special-only invoices are absent.
    product_breadth_180 is the count of distinct non-special StockCodes in
    [S-180, S) and is 0 (never NaN) when there are none.
    """
    S = pd.Timestamp(snapshot).normalize()
    # Defensive: features always operate on merchandise only (exclude specials).
    merch = merch[~merch["StockCode"].isin(SPECIAL_CODES)]
    hist = merch[merch["InvoiceDate"] < S]
    if hist.empty:
        return _empty_snapshot_features()

    hist = hist.copy()
    if "line_revenue" not in hist.columns:
        hist["line_revenue"] = hist["Quantity"] * hist["Price"]
    hist["date"] = hist["InvoiceDate"].dt.normalize()
    w180_start = S - pd.Timedelta(days=180)
    w90_start = S - pd.Timedelta(days=90)

    # --- per-customer distinct purchase dates (full history < S) ---
    dates_u = (hist[["Customer ID", "date"]]
               .drop_duplicates()
               .sort_values(["Customer ID", "date"]))
    agg = dates_u.groupby("Customer ID")["date"].agg(["min", "max", "nunique"])
    agg.columns = ["first_date", "last_date", "n_dates_hist"]

    # median gap from consecutive distinct dates (full history < S)
    def _gap_series(dates: pd.Series) -> float:
        return _median_gap(np.sort(dates.unique()))
    median_gap = dates_u.groupby("Customer ID")["date"].apply(_gap_series)

    # --- trailing windows [S-W, S) ---
    d180 = hist[hist["date"] >= w180_start]
    d90 = hist[hist["date"] >= w90_start]
    freq_180 = d180.groupby("Customer ID")["date"].nunique()
    freq_90 = d90.groupby("Customer ID")["date"].nunique()
    rev_180 = d180.groupby("Customer ID")["line_revenue"].sum()

    # --- invoice-level merchandise aggregation (merchandise lines only) ---
    inv = (hist.groupby("Invoice")
           .agg(invoice_date=("InvoiceDate", "min"),
                customer_id=("Customer ID", "first"),
                invoice_merch_revenue=("line_revenue", "sum"))
           .reset_index())
    inv["invoice_date"] = inv["invoice_date"].dt.normalize()
    inv180 = inv[(inv["invoice_date"] >= w180_start) & (inv["invoice_date"] < S)]
    invoices_180 = inv180.groupby("customer_id")["Invoice"].nunique()
    avg_inv_180 = inv180.groupby("customer_id")["invoice_merch_revenue"].mean()

    # --- distinct non-special merchandise StockCodes in the trailing 180 days ---
    pb180 = d180.groupby("Customer ID")["StockCode"].nunique()

    # --- assemble per-customer frame ---
    df = pd.DataFrame(index=agg.index)
    df.index.name = "customer_id"
    df["recency_days"] = (S - agg["last_date"]).dt.days
    df["tenure_days"] = (S - agg["first_date"]).dt.days
    df["median_gap_days"] = median_gap.reindex(df.index)
    df["freq_dates_180"] = freq_180.reindex(df.index).fillna(0).astype("int64")
    df["freq_dates_90"] = freq_90.reindex(df.index).fillna(0).astype("int64")
    df["invoices_180"] = invoices_180.reindex(df.index).fillna(0).astype("int64")
    df["revenue_180"] = np.log1p(rev_180.reindex(df.index).fillna(0.0))
    df["avg_invoice_value_180"] = avg_inv_180.reindex(df.index)
    df["product_breadth_180"] = (
        pb180.reindex(df.index).fillna(0).astype("int64")
    )
    df["p4_eligible"] = df["freq_dates_180"] >= 2
    df["p3_eligible"] = df["freq_dates_180"] >= 1

    df = df.reset_index()
    df["split"] = split
    df["snapshot_timestamp"] = S
    df["window_start_180"] = w180_start
    df = df[OUTPUT_COLUMNS]
    return df


def build_feature_table(merch: pd.DataFrame,
                       snapshots=SNAPSHOTS) -> pd.DataFrame:
    """Build the full customer-snapshot feature table across all snapshots."""
    frames = [build_snapshot_features(merch, s, split) for s, split in snapshots]
    table = pd.concat(frames, ignore_index=True)
    return table.sort_values(["snapshot_timestamp", "customer_id"]).reset_index(
        drop=True)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def _main(raw_dir: str, out_path: str) -> None:
    basis = load_clean_basis(raw_dir)
    merch = split_merchandise(basis)
    table = build_feature_table(merch)

    print(f"Clean basis lines: {len(basis):,}")
    print(f"Merchandise lines (special excluded): {len(merch):,}")
    print(f"Special lines excluded: {len(basis) - len(merch):,}")
    print(f"\nFeature table shape: {table.shape[0]:,} rows x {table.shape[1]} cols")
    print("\nColumns / dtypes:")
    print(table.dtypes.to_string())
    print("\nPer-split counts:")
    for split_name, grp in table.groupby("split"):
        print(f"  {split_name:<7} rows={len(grp):>6,}  "
              f"P4 eligible={int(grp['p4_eligible'].sum()):>6,}  "
              f"P3 eligible={int(grp['p3_eligible'].sum()):>6,}")
    print("\nMissing values per column:")
    print(table.isna().sum().to_string())
    print(f"\nTotal P4-eligible rows: {int(table['p4_eligible'].sum()):,}")
    print(f"Total P3-eligible rows: {int(table['p3_eligible'].sum()):,}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    table.to_csv(out_path, index=False)
    print(f"\nWrote feature table to: {out_path}")


if __name__ == "__main__":
    _main(
        raw_dir=str(REPO_ROOT / "data" / "raw"),
        out_path=str(REPO_ROOT / "data" / "processed" / "customer_snapshot_features.csv"),
    )
