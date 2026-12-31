"""Stage 13 static executive reporting assets.

Creates publication-ready charts, tables and supporting data for the
"Customer Retention Intelligence — Executive Edition" report.

This is a static reporting stage only. No dashboard, web application,
interactive report, API or user interface is created. No model retraining,
no holdout reevaluation, no changes to Stage 5-12 approved outputs.

All monetary values are reported in GBP (Great British Pounds) as the
illustrative reporting currency.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE5_FEATURES = os.path.join(PROJECT_ROOT, "data", "processed", "customer_snapshot_features.csv")
STAGE6_LABELS = os.path.join(PROJECT_ROOT, "data", "processed", "churn_labels_120d.csv")
STAGE9_PREDICTIONS = os.path.join(PROJECT_ROOT, "outputs", "stage9", "final_test_predictions.csv")
STAGE9_METRICS = os.path.join(PROJECT_ROOT, "outputs", "stage9", "final_metrics.json")
STAGE10_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage10")
STAGE11_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage11")
STAGE12_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage12")

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "stage13")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")

CURRENCY = "GBP"

# Premium consulting colour palette
NAVY = "#1B2A4A"
IVORY = "#F7F5F0"
TEAL = "#2A9D8F"
COPPER = "#C16A4A"
SLATE = "#6B7A8D"
LIGHT_TEAL = "#E8F4F2"
LIGHT_COPPER = "#F4E4DD"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(IVORY)
    for spine in ax.spines.values():
        spine.set_color(SLATE)
        spine.set_linewidth(0.8)
    ax.tick_params(colors=NAVY, labelsize=9)
    ax.grid(axis="y", color="#D8D2C8", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def _new_figure(figsize=(8.5, 5.5)):
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    fig.patch.set_facecolor(IVORY)
    return fig, ax


def _save_figure(fig, name: str) -> str:
    path = os.path.join(FIGURE_DIR, name)
    fig.savefig(path, facecolor=fig.get_facecolor(), bbox_inches="tight", dpi=200)
    plt.close(fig)
    return path


def load_source_data() -> dict[str, object]:
    """Load and validate all source artifacts for Stage 13."""
    features = pd.read_csv(STAGE5_FEATURES, parse_dates=["snapshot_timestamp", "window_start_180"])
    labels = pd.read_csv(STAGE6_LABELS, parse_dates=["snapshot_timestamp"])
    predictions = pd.read_csv(STAGE9_PREDICTIONS, parse_dates=["snapshot_timestamp"])
    stage9_metrics = json.load(open(STAGE9_METRICS, encoding="utf-8"))
    stage10_customer = pd.read_csv(
        os.path.join(STAGE10_DIR, "customer_risk_value.csv"),
        parse_dates=["snapshot_timestamp"],
    )
    stage10_segment = pd.read_csv(os.path.join(STAGE10_DIR, "segment_summary.csv"))
    stage10_value = json.load(
        open(os.path.join(STAGE10_DIR, "historical_value_summary.json"), encoding="utf-8")
    )
    stage11_scenario = pd.read_csv(os.path.join(STAGE11_DIR, "scenario_summary.csv"))
    stage11_sensitivity = pd.read_csv(os.path.join(STAGE11_DIR, "sensitivity_analysis.csv"))
    stage12_summary = pd.read_csv(os.path.join(STAGE12_DIR, "decision_summary.csv"))
    stage12_shortlist = pd.read_csv(os.path.join(STAGE12_DIR, "campaign_shortlist.csv"))

    # Merge features and labels on keys
    merged = features.merge(
        labels, on=["customer_id", "snapshot_timestamp"], how="inner", validate="one_to_one"
    )
    for c in ["split", "p4_eligible", "p3_eligible"]:
        assert (merged[f"{c}_x"] == merged[f"{c}_y"]).all(), f"{c} mismatch"
    merged = merged.drop(columns=[f"{c}_y" for c in ["split", "p4_eligible", "p3_eligible"]])
    merged = merged.rename(columns={f"{c}_x": c for c in ["split", "p4_eligible", "p3_eligible"]})

    return {
        "features": features,
        "labels": labels,
        "merged": merged,
        "predictions": predictions,
        "stage9_metrics": stage9_metrics,
        "stage10_customer": stage10_customer,
        "stage10_segment": stage10_segment,
        "stage10_value": stage10_value,
        "stage11_scenario": stage11_scenario,
        "stage11_sensitivity": stage11_sensitivity,
        "stage12_summary": stage12_summary,
        "stage12_shortlist": stage12_shortlist,
    }


def compute_p4_split_stats(merged: pd.DataFrame) -> pd.DataFrame:
    p4 = merged[merged["p4_eligible"]].copy()
    rows = []
    for split in ["train", "purged", "test"]:
        s = p4[p4["split"] == split]
        rows.append(
            {
                "split": split,
                "observations": int(len(s)),
                "customers": int(s["customer_id"].nunique()),
                "churn_count": int(s["churn_120d"].sum()),
                "churn_rate": float(s["churn_120d"].mean()),
            }
        )
    return pd.DataFrame(rows)


def compute_overall_churn(merged: pd.DataFrame) -> dict[str, object]:
    p4 = merged[merged["p4_eligible"]]
    return {
        "total_observations": int(len(merged)),
        "total_customers": int(merged["customer_id"].nunique()),
        "p4_observations": int(len(p4)),
        "p4_customers": int(p4["customer_id"].nunique()),
        "p4_churn_count": int(p4["churn_120d"].sum()),
        "p4_churn_rate": float(p4["churn_120d"].mean()),
        "all_churn_rate": float(merged["churn_120d"].mean()),
    }


def compute_retrospective_churn_by_segment(stage10_customer: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    m = stage10_customer.merge(
        labels[["customer_id", "snapshot_timestamp", "churn_120d"]],
        on=["customer_id", "snapshot_timestamp"],
        how="inner",
        validate="one_to_one",
    )
    rows = []
    for seg in [
        "higher_risk_higher_value",
        "higher_risk_lower_value",
        "lower_risk_higher_value",
        "lower_risk_lower_value",
    ]:
        g = m[m["customer_segment"] == seg]
        rows.append(
            {
                "customer_segment": seg,
                "observations": int(len(g)),
                "churn_count": int(g["churn_120d"].sum()),
                "churn_rate": float(g["churn_120d"].mean()),
            }
        )
    return pd.DataFrame(rows)


def figure1_churn_overview(data: dict[str, object]) -> str:
    merged = data["merged"]
    overall = compute_overall_churn(merged)
    fig, ax = _new_figure((7.5, 5.0))
    labels_ = ["Not churned (operational definition)", "Churned (operational definition)"]
    values = [overall["p4_observations"] - overall["p4_churn_count"], overall["p4_churn_count"]]
    colors = [TEAL, COPPER]
    wedges, texts, autotexts = ax.pie(
        values,
        labels=labels_,
        colors=colors,
        autopct=lambda p: f"{p:.1f}%\n({int(p * overall['p4_observations'] / 100):,})",
        startangle=90,
        counterclock=False,
        textprops={"color": NAVY, "fontsize": 9},
        wedgeprops={"edgecolor": IVORY, "linewidth": 1.5},
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontweight("bold")
        autotext.set_fontsize(9)
    ax.set_title(
        "Figure 1 — 120-Day Operational Churn Distribution\nP4 Primary Cohort (customer-snapshot observations)",
        fontsize=11,
        color=NAVY,
        fontweight="bold",
        pad=15,
    )
    ax.text(
        0, -1.35,
        f"Total observations: {overall['p4_observations']:,}  |  "
        f"Churned: {overall['p4_churn_count']:,}  ({overall['p4_churn_rate']*100:.1f}%)  |  "
        "Customer-snapshot records, not unique customers",
        ha="center",
        va="center",
        fontsize=8.5,
        color=SLATE,
    )
    return _save_figure(fig, "figure1_churn_overview.png")


def figure2_churn_by_split(data: dict[str, object]) -> str:
    p4_split = compute_p4_split_stats(data["merged"])
    fig, ax = _new_figure((8.0, 5.0))
    x = np.arange(len(p4_split))
    rates = p4_split["churn_rate"].to_numpy() * 100
    counts = p4_split["observations"].to_numpy()
    bars = ax.bar(x, rates, color=[TEAL, COPPER, SLATE], width=0.6, edgecolor=NAVY, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "Train\nMay–Dec 2010",
            "Purged / Embargo\nJan–Apr 2011",
            "Final Test\nMay–Aug 2011",
        ],
        fontsize=9,
        color=NAVY,
    )
    ax.set_ylabel("Churn rate (%)", fontsize=10, color=NAVY)
    ax.set_ylim(0, max(rates) * 1.25)
    for i, (rate, count) in enumerate(zip(rates, counts)):
        ax.text(
            i, rate + max(rates) * 0.03,
            f"{rate:.1f}%\n({count:,} obs)",
            ha="center",
            va="bottom",
            fontsize=9,
            color=NAVY,
            fontweight="bold",
        )
    ax.set_title(
        "Figure 2 — P4 Churn Rate by Temporal Split",
        fontsize=11,
        color=NAVY,
        fontweight="bold",
        pad=15,
    )
    _style_axes(ax)
    return _save_figure(fig, "figure2_churn_by_split.png")


def figure3_model_performance(data: dict[str, object]) -> str:
    m = data["stage9_metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=200)
    fig.patch.set_facecolor(IVORY)

    # Left: ranking metrics
    ax1 = axes[0]
    metrics1 = {
        "Average Precision": m["average_precision"],
        "ROC-AUC": m["roc_auc"],
        "Top-20% Precision": m["top20_overall"]["precision"],
        "Top-20% Recall": m["top20_overall"]["recall"],
        "Top-20% Lift": m["top20_overall"]["lift"] / 10,  # scale for visual comparability
    }
    names1 = list(metrics1.keys())
    vals1 = list(metrics1.values())
    bars1 = ax1.barh(names1, vals1, color=[TEAL, TEAL, COPPER, COPPER, SLATE], edgecolor=NAVY, linewidth=0.8)
    ax1.set_xlim(0, max(vals1) * 1.25)
    ax1.set_xlabel("Value", fontsize=9, color=NAVY)
    ax1.set_title("Final Holdout — Ranking Metrics", fontsize=10, color=NAVY, fontweight="bold")
    for i, v in enumerate(vals1):
        label = f"{v:.3f}" if names1[i] != "Top-20% Lift" else f"{m['top20_overall']['lift']:.2f}×"
        ax1.text(v + max(vals1) * 0.02, i, label, va="center", fontsize=8.5, color=NAVY)
    ax1.tick_params(colors=NAVY, labelsize=8.5)
    for spine in ax1.spines.values():
        spine.set_color(SLATE)
        spine.set_linewidth(0.8)
    ax1.set_facecolor(IVORY)
    ax1.grid(axis="x", color="#D8D2C8", linewidth=0.7, alpha=0.8)
    ax1.set_axisbelow(True)

    # Right: threshold and probability-quality metrics
    ax2 = axes[1]
    metrics2 = {
        "Brier score": m["brier"],
        "Log loss": m["log_loss"],
        "Precision @ 0.5": m["precision_at_0.5"],
        "Recall @ 0.5": m["recall_at_0.5"],
        "F1 @ 0.5": m["f1_at_0.5"],
    }
    names2 = list(metrics2.keys())
    vals2 = list(metrics2.values())
    bars2 = ax2.barh(names2, vals2, color=[COPPER, COPPER, TEAL, TEAL, TEAL], edgecolor=NAVY, linewidth=0.8)
    ax2.set_xlim(0, max(vals2) * 1.25)
    ax2.set_xlabel("Value", fontsize=9, color=NAVY)
    ax2.set_title("Final Holdout — Threshold & Probability Metrics", fontsize=10, color=NAVY, fontweight="bold")
    for i, v in enumerate(vals2):
        ax2.text(v + max(vals2) * 0.02, i, f"{v:.3f}", va="center", fontsize=8.5, color=NAVY)
    ax2.tick_params(colors=NAVY, labelsize=8.5)
    for spine in ax2.spines.values():
        spine.set_color(SLATE)
        spine.set_linewidth(0.8)
    ax2.set_facecolor(IVORY)
    ax2.grid(axis="x", color="#D8D2C8", linewidth=0.7, alpha=0.8)
    ax2.set_axisbelow(True)

    fig.suptitle(
        "Figure 3 — Final Stage 9 Model Performance (May–August 2011 Holdout)",
        fontsize=11,
        color=NAVY,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5, -0.02,
        "Top-20% lift scaled by 0.1 for visual comparability. Metrics are not on a common scale; "
        "each panel uses its own axis. Probabilities are uncalibrated ranking scores.",
        ha="center",
        fontsize=8,
        color=SLATE,
    )
    plt.tight_layout()
    return _save_figure(fig, "figure3_model_performance.png")


def figure4_customer_segments(data: dict[str, object]) -> str:
    seg = data["stage10_segment"].copy()
    retro = compute_retrospective_churn_by_segment(data["stage10_customer"], data["labels"])
    seg = seg.merge(retro, on="customer_segment", how="left", suffixes=("", "_retro"))
    seg = seg.set_index("customer_segment").loc[
        ["higher_risk_higher_value", "higher_risk_lower_value",
         "lower_risk_higher_value", "lower_risk_lower_value"]
    ].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=200)
    fig.patch.set_facecolor(IVORY)

    # Left: segment population
    ax1 = axes[0]
    names = [
        "Higher risk /\nHigher value",
        "Higher risk /\nLower value",
        "Lower risk /\nHigher value",
        "Lower risk /\nLower value",
    ]
    counts = seg["observations"].to_numpy()
    shares = seg["percentage"].to_numpy() * 100
    colors = [COPPER, COPPER, TEAL, TEAL]
    bars = ax1.bar(names, counts, color=colors, edgecolor=NAVY, linewidth=0.8, width=0.6)
    ax1.set_ylabel("Customer-snapshot observations", fontsize=9, color=NAVY)
    ax1.set_title("Segment Population (Final Test)", fontsize=10, color=NAVY, fontweight="bold")
    ax1.set_ylim(0, max(counts) * 1.25)
    for i, (c, s) in enumerate(zip(counts, shares)):
        ax1.text(i, c + max(counts) * 0.03, f"{c:,}\n({s:.1f}%)", ha="center", va="bottom", fontsize=8.5, color=NAVY, fontweight="bold")
    ax1.tick_params(colors=NAVY, labelsize=8.5)
    for spine in ax1.spines.values():
        spine.set_color(SLATE)
        spine.set_linewidth(0.8)
    ax1.set_facecolor(IVORY)
    ax1.grid(axis="y", color="#D8D2C8", linewidth=0.7, alpha=0.8)
    ax1.set_axisbelow(True)

    # Right: retrospective churn rate by segment
    ax2 = axes[1]
    rates = seg["churn_rate"].to_numpy() * 100
    bars2 = ax2.bar(names, rates, color=[COPPER, COPPER, TEAL, TEAL], edgecolor=NAVY, linewidth=0.8, width=0.6)
    ax2.set_ylabel("Observed churn rate (%)", fontsize=9, color=NAVY)
    ax2.set_title("Retrospective Churn Rate by Segment", fontsize=10, color=NAVY, fontweight="bold")
    ax2.set_ylim(0, max(rates) * 1.25)
    for i, r in enumerate(rates):
        ax2.text(i, r + max(rates) * 0.03, f"{r:.1f}%", ha="center", va="bottom", fontsize=8.5, color=NAVY, fontweight="bold")
    ax2.tick_params(colors=NAVY, labelsize=8.5)
    for spine in ax2.spines.values():
        spine.set_color(SLATE)
        spine.set_linewidth(0.8)
    ax2.set_facecolor(IVORY)
    ax2.grid(axis="y", color="#D8D2C8", linewidth=0.7, alpha=0.8)
    ax2.set_axisbelow(True)

    fig.suptitle(
        "Figure 4 — Customer Risk / Historical Value Segmentation (Final Test)",
        fontsize=11,
        color=NAVY,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5, -0.02,
        "Churn rates are retrospective observed outcomes, not predicted probabilities or "
        "intervention response rates. Higher risk / lower value = 1,018 obs (18.3%).",
        ha="center",
        fontsize=8,
        color=SLATE,
    )
    plt.tight_layout()
    return _save_figure(fig, "figure4_customer_segments.png")


def figure5_campaign_allocation(data: dict[str, object]) -> str:
    shortlist = data["stage12_shortlist"]
    seg_counts = shortlist["customer_segment"].value_counts()
    eligible_by_seg = data["stage10_segment"].set_index("customer_segment")["observations"].to_dict()
    order = ["higher_risk_higher_value", "higher_risk_lower_value",
             "lower_risk_higher_value", "lower_risk_lower_value"]
    names = [
        "Higher risk /\nHigher value",
        "Higher risk /\nLower value",
        "Lower risk /\nHigher value",
        "Lower risk /\nLower value",
    ]
    eligible = [int(eligible_by_seg.get(s, 0)) for s in order]
    selected = [int(seg_counts.get(s, 0)) for s in order]
    x = np.arange(len(order))
    width = 0.35
    fig, ax = _new_figure((8.5, 5.0))
    b1 = ax.bar(x - width / 2, eligible, width, label="Eligible", color=SLATE, edgecolor=NAVY, linewidth=0.8)
    b2 = ax.bar(x + width / 2, selected, width, label="Selected (capacity = 200)", color=TEAL, edgecolor=NAVY, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5, color=NAVY)
    ax.set_ylabel("Customer-snapshot observations", fontsize=9, color=NAVY)
    ax.set_title("Figure 5 — Stage 12 Global Campaign Capacity Allocation (200 contacts)", fontsize=10, color=NAVY, fontweight="bold")
    ax.set_ylim(0, max(max(eligible), max(selected)) * 1.25)
    ax.legend(fontsize=8.5, loc="upper right")
    for i, (e, s) in enumerate(zip(eligible, selected)):
        ax.text(i - width / 2, e + max(eligible) * 0.02, f"{e:,}", ha="center", fontsize=8, color=NAVY)
        ax.text(i + width / 2, s + max(selected) * 0.02, f"{s:,}", ha="center", fontsize=8, color=NAVY, fontweight="bold")
    ax.text(
        1, max(eligible) * 1.08,
        "Lower-risk segments receive zero contacts under current prioritisation rules",
        ha="center",
        fontsize=8.5,
        color=COPPER,
        fontweight="bold",
    )
    _style_axes(ax)
    return _save_figure(fig, "figure5_campaign_allocation.png")


def figure6_retention_economics(data: dict[str, object]) -> str:
    sens = data["stage11_sensitivity"]
    fig, ax = _new_figure((9.0, 5.5))
    # Pivot: delta_r on x, separate lines for cost
    pivot = sens.pivot(index="incremental_retention_improvement", columns="intervention_cost_per_customer", values="expected_net_value")
    x = pivot.index.to_numpy() * 100  # percent
    for cost in pivot.columns:
        ax.plot(x, pivot[cost].to_numpy(), marker="o", linewidth=2, markersize=5,
                label=f"Cost £{cost:g}/contact", color=TEAL if cost == 15 else (COPPER if cost == 30 else SLATE))
    # Break-even line at net=0
    ax.axhline(0, color=NAVY, linewidth=1.0, linestyle="--")
    ax.fill_between(x, 0, pivot.iloc[:, 0].to_numpy(), where=pivot.iloc[:, 0].to_numpy() < 0, color=COPPER, alpha=0.25)
    ax.fill_between(x, 0, pivot.iloc[:, 0].to_numpy(), where=pivot.iloc[:, 0].to_numpy() > 0, color=TEAL, alpha=0.25)
    ax.set_xlabel("Assumed incremental retention improvement (%)", fontsize=9, color=NAVY)
    ax.set_ylabel("Expected net value (GBP)", fontsize=9, color=NAVY)
    ax.set_title("Figure 6 — Retention Economics Sensitivity (1,000 contacts, £100 margin)", fontsize=10, color=NAVY, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.tick_params(colors=NAVY, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(SLATE)
        spine.set_linewidth(0.8)
    ax.set_facecolor(IVORY)
    ax.grid(color="#D8D2C8", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.text(
        0.02, 0.98,
        "Assumptions: 1,000 contacts | £100 margin per retained customer | "
        "Retention improvement is hypothetical, not measured",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        color=SLATE,
    )
    return _save_figure(fig, "figure6_retention_economics.png")


def figure7_decision_framework(data: dict[str, object]) -> str:
    fig, ax = _new_figure((9.5, 5.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    steps = [
        ("1. Historical\ntransaction data", 1, 6, TEAL),
        ("2. Customer snapshots &\noperational churn labels", 3, 6, TEAL),
        ("3. Leakage-controlled\nmodel validation", 5, 6, TEAL),
        ("4. Customer risk &\nhistorical value segments", 7, 6, COPPER),
        ("5. Retention economics\nscenarios", 9, 6, COPPER),
        ("6. Capacity-constrained\ncustomer prioritisation", 5, 3, SLATE),
        ("7. Proposed retention\nactions", 5, 1, SLATE),
    ]
    for label, x, y, color in steps:
        ax.text(x, y, label, ha="center", va="center", fontsize=8.5, color=NAVY, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.4", facecolor=IVORY, edgecolor=color, linewidth=1.5))

    # Arrows
    for x1, y1, x2, y2 in [(2, 6, 2.8, 6), (4, 6, 4.8, 6), (6, 6, 6.8, 6), (8, 6, 8.8, 6)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.2))
    ax.annotate("", xy=(8, 4.6), xytext=(8, 5.4), arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.2))
    ax.annotate("", xy=(5, 3.4), xytext=(6.5, 4.4), arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.2))
    ax.annotate("", xy=(5, 2), xytext=(5, 2.6), arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.2))

    ax.text(5, 0.4, "Decision support framework — not an automated proven intervention system",
            ha="center", va="center", fontsize=9, color=SLATE, fontweight="bold")
    ax.set_title("Figure 7 — Executive Decision Framework", fontsize=11, color=NAVY, fontweight="bold", pad=20)
    return _save_figure(fig, "figure7_decision_framework.png")


def generate_figures(data: dict[str, object]) -> list[str]:
    os.makedirs(FIGURE_DIR, exist_ok=True)
    paths = []
    paths.append(figure1_churn_overview(data))
    paths.append(figure2_churn_by_split(data))
    paths.append(figure3_model_performance(data))
    paths.append(figure4_customer_segments(data))
    paths.append(figure5_campaign_allocation(data))
    paths.append(figure6_retention_economics(data))
    paths.append(figure7_decision_framework(data))
    return paths


def build_executive_metrics(data: dict[str, object]) -> dict[str, object]:
    merged = data["merged"]
    overall = compute_overall_churn(merged)
    p4_split = compute_p4_split_stats(merged)
    m9 = data["stage9_metrics"]
    s10_val = data["stage10_value"]
    s10_seg = data["stage10_segment"]
    s11_scenario = data["stage11_scenario"]
    s12_summary = data["stage12_summary"]
    s12_shortlist = data["stage12_shortlist"]

    def row(name, value, unit, population, period, source, kind):
        return {
            "metric": name,
            "value": value,
            "unit": unit,
            "population": population,
            "time_period": period,
            "source_artifact": source,
            "metric_type": kind,  # observed, predicted, assumed
        }

    metrics = []
    # Cohort
    metrics.append(row("Total observations", overall["total_observations"], "observations", "All population", "All snapshots", "Stage 5 features + Stage 6 labels", "observed"))
    metrics.append(row("Unique customers", overall["total_customers"], "customers", "All population", "All snapshots", "Stage 5 features + Stage 6 labels", "observed"))
    metrics.append(row("P4 observations", overall["p4_observations"], "observations", "P4 primary cohort", "May 2010–Aug 2011", "Stage 5 + Stage 6", "observed"))
    metrics.append(row("P4 churn rate", round(overall["p4_churn_rate"], 4), "rate", "P4 primary cohort", "May 2010–Aug 2011", "Stage 5 + Stage 6", "observed"))

    # Split rates
    for _, r in p4_split.iterrows():
        period_map = {"train": "May–Dec 2010", "purged": "Jan–Apr 2011", "test": "May–Aug 2011"}
        metrics.append(row(f"P4 churn rate — {r['split']}", round(r["churn_rate"], 4), "rate", f"P4 {r['split']}", period_map[r["split"]], "Stage 5 + Stage 6", "observed"))
        metrics.append(row(f"P4 observations — {r['split']}", int(r["observations"]), "observations", f"P4 {r['split']}", period_map[r["split"]], "Stage 5 + Stage 6", "observed"))

    # Holdout
    metrics.append(row("Final holdout AP", round(m9["average_precision"], 6), "score", "P4 final test", "May–Aug 2011", "Stage 9 final_metrics.json", "predicted"))
    metrics.append(row("Final holdout ROC-AUC", round(m9["roc_auc"], 6), "score", "P4 final test", "May–Aug 2011", "Stage 9 final_metrics.json", "predicted"))
    metrics.append(row("Final holdout top-20% precision", round(m9["top20_overall"]["precision"], 6), "rate", "P4 final test", "May–Aug 2011", "Stage 9 final_metrics.json", "predicted"))
    metrics.append(row("Final holdout top-20% recall", round(m9["top20_overall"]["recall"], 6), "rate", "P4 final test", "May–Aug 2011", "Stage 9 final_metrics.json", "predicted"))
    metrics.append(row("Final holdout top-20% lift", round(m9["top20_overall"]["lift"], 4), "lift multiple", "P4 final test", "May–Aug 2011", "Stage 9 final_metrics.json", "predicted"))

    # Value threshold
    metrics.append(row("Historical value threshold", s10_val["median_threshold"], CURRENCY, "P4 training", "May–Dec 2010", "Stage 10 historical_value_summary.json", "observed"))
    metrics.append(row("Value threshold derivation", s10_val["revenue_definition"], "definition", "P4 training", "May–Dec 2010", "Stage 10 historical_value_summary.json", "observed"))

    # Segments
    for _, r in s10_seg.iterrows():
        metrics.append(row(f"Segment — {r['customer_segment']}", int(r["observations"]), "observations", "P4 final test", "May–Aug 2011", "Stage 10 segment_summary.csv", "observed"))
        metrics.append(row(f"Segment share — {r['customer_segment']}", round(r["percentage"], 4), "share", "P4 final test", "May–Aug 2011", "Stage 10 segment_summary.csv", "observed"))

    # Retrospective churn by segment
    retro = compute_retrospective_churn_by_segment(data["stage10_customer"], data["labels"])
    for _, r in retro.iterrows():
        metrics.append(row(f"Retrospective churn — {r['customer_segment']}", round(r["churn_rate"], 4), "rate", f"P4 final test — {r['customer_segment']}", "May–Aug 2011", "Stage 10 + Stage 6 labels", "observed"))

    # Campaign
    metrics.append(row("Global campaign capacity", int(s12_summary.loc[s12_summary.metric == "global_capacity", "value"].iloc[0]), "contacts", "P4 final test", "May–Aug 2011", "Stage 12 decision_summary.csv", "assumed"))
    metrics.append(row("Customers selected", int(s12_summary.loc[s12_summary.metric == "selected_population", "value"].iloc[0]), "customers", "P4 final test", "May–Aug 2011", "Stage 12 decision_summary.csv", "observed"))

    # Economics scenarios
    for _, r in s11_scenario.iterrows():
        metrics.append(row(f"Scenario — {r['scenario_name']} net value", round(r["expected_net_value"], 2), CURRENCY, "1,000 contacts", "Illustrative", "Stage 11 scenario_summary.csv", "assumed"))
    metrics.append(row("Break-even retention improvement", round(s11_scenario["break_even_retention_improvement"].iloc[0], 4), "rate", "Illustrative", "Illustrative", "Stage 11 scenario_summary.csv", "assumed"))

    return {"executive_metrics": metrics}


def write_executive_csvs(data: dict[str, object]) -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Cohort summary
    p4_split = compute_p4_split_stats(data["merged"])
    overall = compute_overall_churn(data["merged"])
    cohort_rows = []
    for _, r in p4_split.iterrows():
        cohort_rows.append({
            "temporal_split": r["split"],
            "period": {"train": "May–Dec 2010", "purged": "Jan–Apr 2011", "test": "May–Aug 2011"}[r["split"]],
            "observations": int(r["observations"]),
            "unique_customers": int(r["customers"]),
            "churn_count": int(r["churn_count"]),
            "churn_rate": round(float(r["churn_rate"]), 4),
            "cohort": "P4 primary",
        })
    cohort_rows.append({
        "temporal_split": "all_p4",
        "period": "May 2010–Aug 2011",
        "observations": overall["p4_observations"],
        "unique_customers": overall["p4_customers"],
        "churn_count": overall["p4_churn_count"],
        "churn_rate": round(overall["p4_churn_rate"], 4),
        "cohort": "P4 primary",
    })
    pd.DataFrame(cohort_rows).to_csv(os.path.join(OUTPUT_DIR, "executive_cohort_summary.csv"), index=False)

    # Model performance
    m9 = data["stage9_metrics"]
    perf_rows = [
        {"metric_group": "ranking", "metric": "Average Precision", "value": round(m9["average_precision"], 6), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "predicted"},
        {"metric_group": "ranking", "metric": "ROC-AUC", "value": round(m9["roc_auc"], 6), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "predicted"},
        {"metric_group": "ranking", "metric": "Top-20% Precision", "value": round(m9["top20_overall"]["precision"], 6), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "predicted"},
        {"metric_group": "ranking", "metric": "Top-20% Recall", "value": round(m9["top20_overall"]["recall"], 6), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "predicted"},
        {"metric_group": "ranking", "metric": "Top-20% Lift", "value": round(m9["top20_overall"]["lift"], 4), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "predicted"},
        {"metric_group": "threshold", "metric": "Precision @ 0.5", "value": round(m9["precision_at_0.5"], 6), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "predicted"},
        {"metric_group": "threshold", "metric": "Recall @ 0.5", "value": round(m9["recall_at_0.5"], 6), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "predicted"},
        {"metric_group": "threshold", "metric": "F1 @ 0.5", "value": round(m9["f1_at_0.5"], 6), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "predicted"},
        {"metric_group": "probability_quality", "metric": "Brier score", "value": round(m9["brier"], 6), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "predicted"},
        {"metric_group": "probability_quality", "metric": "Log loss", "value": round(m9["log_loss"], 6), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "predicted"},
        {"metric_group": "sample", "metric": "Test observations", "value": int(m9["n_test"]), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "observed"},
        {"metric_group": "sample", "metric": "Test customers", "value": int(m9["n_test_customers"]), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "observed"},
        {"metric_group": "sample", "metric": "Test churn rate", "value": round(m9["test_churn_rate"], 6), "population": "P4 final test", "period": "May–Aug 2011", "metric_type": "observed"},
    ]
    pd.DataFrame(perf_rows).to_csv(os.path.join(OUTPUT_DIR, "executive_model_performance.csv"), index=False)

    # Customer segments
    seg = data["stage10_segment"].copy()
    retro = compute_retrospective_churn_by_segment(data["stage10_customer"], data["labels"])
    seg = seg.merge(retro, on="customer_segment", how="left", suffixes=("", "_retro"))
    seg = seg.set_index("customer_segment").loc[
        ["higher_risk_higher_value", "higher_risk_lower_value",
         "lower_risk_higher_value", "lower_risk_lower_value"]
    ].reset_index()
    seg_rows = []
    for _, r in seg.iterrows():
        seg_rows.append({
            "customer_segment": r["customer_segment"],
            "segment_label": r["customer_segment"].replace("_", " ").title(),
            "observations": int(r["observations"]),
            "share_of_population": round(float(r["percentage"]), 4),
            "unique_customers": int(r["customers"]),
            "historical_revenue_total": round(float(r["historical_revenue_total"]), 2),
            "historical_revenue_median": round(float(r["historical_revenue_median"]), 2),
            "historical_revenue_mean": round(float(r["historical_revenue_mean"]), 2),
            "risk_score_median": round(float(r["risk_score_median"]), 6),
            "retrospective_churn_rate": round(float(r["churn_rate"]), 6),
        })
    pd.DataFrame(seg_rows).to_csv(os.path.join(OUTPUT_DIR, "executive_customer_segments.csv"), index=False)

    # Campaign allocation
    shortlist = data["stage12_shortlist"]
    seg_counts = shortlist["customer_segment"].value_counts()
    eligible_by_seg = data["stage10_segment"].set_index("customer_segment")["observations"].to_dict()
    order = ["higher_risk_higher_value", "higher_risk_lower_value",
             "lower_risk_higher_value", "lower_risk_lower_value"]
    alloc_rows = []
    total_eligible = 0
    total_selected = 0
    for s in order:
        e = int(eligible_by_seg.get(s, 0))
        s_ = int(seg_counts.get(s, 0))
        total_eligible += e
        total_selected += s_
        alloc_rows.append({
            "customer_segment": s,
            "segment_label": s.replace("_", " ").title(),
            "eligible_observations": e,
            "selected_contacts": s_,
            "selection_rate": round(s_ / e, 6) if e > 0 else 0.0,
            "capacity_scope": "global",
            "total_capacity": 200,
        })
    alloc_rows.append({
        "customer_segment": "TOTAL",
        "segment_label": "Total",
        "eligible_observations": total_eligible,
        "selected_contacts": total_selected,
        "selection_rate": round(total_selected / total_eligible, 6),
        "capacity_scope": "global",
        "total_capacity": 200,
    })
    pd.DataFrame(alloc_rows).to_csv(os.path.join(OUTPUT_DIR, "executive_campaign_allocation.csv"), index=False)

    # Economics scenarios
    scen = data["stage11_scenario"]
    econ_rows = []
    for _, r in scen.iterrows():
        econ_rows.append({
            "scenario_name": r["scenario_name"],
            "eligible_customers": int(r["eligible_customers"]),
            "customers_contacted": int(r["customers_contacted"]),
            "intervention_cost_per_customer": round(float(r["intervention_cost_per_customer"]), 2),
            "campaign_cost": round(float(r["campaign_cost"]), 2),
            "incremental_retention_improvement": round(float(r["incremental_retention_improvement"]), 4),
            "expected_incremental_retained_customers": round(float(r["expected_incremental_retained_customers"]), 2),
            "contribution_margin_per_retained_customer": round(float(r["contribution_margin_per_retained_customer"]), 2),
            "expected_incremental_contribution": round(float(r["expected_incremental_contribution"]), 2),
            "expected_net_value": round(float(r["expected_net_value"]), 2),
            "break_even_retention_improvement": round(float(r["break_even_retention_improvement"]), 4),
            "net_value_per_contacted_customer": round(float(r["net_value_per_contacted_customer"]), 2),
            "currency": CURRENCY,
            "metric_type": "assumed",
        })
    pd.DataFrame(econ_rows).to_csv(os.path.join(OUTPUT_DIR, "executive_economics_scenarios.csv"), index=False)


def write_outputs(data: dict[str, object], figure_paths: list[str]) -> dict[str, object]:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Executive metrics JSON
    metrics = build_executive_metrics(data)
    with open(os.path.join(OUTPUT_DIR, "executive_metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    # Executive CSVs
    write_executive_csvs(data)

    # Stage 13 report
    figure_info = []
    for path in figure_paths:
        figure_info.append({
            "file": os.path.basename(path),
            "path": path,
            "hash": sha256_file(path),
        })
    csv_files = [
        "executive_cohort_summary.csv",
        "executive_model_performance.csv",
        "executive_customer_segments.csv",
        "executive_campaign_allocation.csv",
        "executive_economics_scenarios.csv",
    ]
    csv_info = []
    for fname in csv_files:
        path = os.path.join(OUTPUT_DIR, fname)
        csv_info.append({
            "file": fname,
            "path": path,
            "hash": sha256_file(path),
        })
    report = {
        "stage": "13",
        "purpose": "static executive reporting assets",
        "report_title": "Customer Retention Intelligence — Executive Edition",
        "currency": CURRENCY,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "figures": figure_info,
        "executive_tables": csv_info,
        "executive_metrics_hash": sha256_file(os.path.join(OUTPUT_DIR, "executive_metrics.json")),
        "notes": [
            "Static reporting assets only; no dashboard, web application, or interactive interface created",
            "No model retraining or holdout reevaluation performed",
            "No Stage 5-12 approved outputs modified",
            "Uncalibrated model scores are not presented as individual churn probabilities",
            "Historical revenue is not presented as customer lifetime value or profit",
            "Stage 11 scenarios are illustrative assumptions, not measured financial outcomes",
            "Stage 12 allocation is not represented as financially optimal",
        ],
    }
    with open(os.path.join(OUTPUT_DIR, "stage13_report.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    # Reproducibility manifest
    protected_paths = [
        STAGE5_FEATURES, STAGE6_LABELS,
        STAGE9_PREDICTIONS, STAGE9_METRICS,
        os.path.join(STAGE10_DIR, "customer_risk_value.csv"),
        os.path.join(STAGE10_DIR, "segment_summary.csv"),
        os.path.join(STAGE10_DIR, "risk_summary.csv"),
        os.path.join(STAGE10_DIR, "historical_value_summary.json"),
        os.path.join(STAGE10_DIR, "stage10_report.json"),
        os.path.join(STAGE11_DIR, "scenario_summary.csv"),
        os.path.join(STAGE11_DIR, "sensitivity_analysis.csv"),
        os.path.join(STAGE11_DIR, "segment_scenarios.csv"),
        os.path.join(STAGE11_DIR, "segment_scenarios_global_capacity.csv"),
        os.path.join(STAGE11_DIR, "scenario_assumptions.json"),
        os.path.join(STAGE11_DIR, "stage11_report.json"),
        os.path.join(STAGE12_DIR, "customer_decisions.csv"),
        os.path.join(STAGE12_DIR, "campaign_shortlist.csv"),
        os.path.join(STAGE12_DIR, "excluded_customers.csv"),
        os.path.join(STAGE12_DIR, "decision_summary.csv"),
        os.path.join(STAGE12_DIR, "decision_rules.json"),
        os.path.join(STAGE12_DIR, "decision_audit.json"),
        os.path.join(STAGE12_DIR, "stage12_report.json"),
    ]
    manifest = {
        "stage": "13",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "package_versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "source_artifact_hashes": {p: sha256_file(p) for p in protected_paths},
        "output_artifact_hashes": {
            os.path.join(OUTPUT_DIR, "executive_metrics.json"): sha256_file(os.path.join(OUTPUT_DIR, "executive_metrics.json")),
            **{os.path.join(OUTPUT_DIR, f): sha256_file(os.path.join(OUTPUT_DIR, f)) for f in csv_files},
            **{p: sha256_file(p) for p in figure_paths},
        },
        "figure_count": len(figure_paths),
        "table_count": len(csv_files),
    }
    with open(os.path.join(OUTPUT_DIR, "reproducibility_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    return report, manifest


def main() -> None:
    data = load_source_data()
    figure_paths = generate_figures(data)
    report, manifest = write_outputs(data, figure_paths)
    print(json.dumps({
        "figures_generated": len(figure_paths),
        "figures": [os.path.basename(p) for p in figure_paths],
        "executive_metrics_hash": report["executive_metrics_hash"],
    }, indent=2))


if __name__ == "__main__":
    main()