"""Figures for Section IV (Materials and Methods) of the manuscript, in English.

Writes vector PDFs to figures/:
  methods_eda_m5.pdf       M5 overview: aggregate sales by category with the
                           temporal splits, per-series zero share, weekly profile.
  methods_macro_shift.pdf  FRED z-scores (after the 2-month modeling lag):
                           training range vs. validation and test means.

Inputs: data/processed/m5_long/ (M5 in long format) and
results/macro_shift_ranges.csv. Usage (from the repo root):
    python scripts/make_methods_figures.py
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures"
M5_LONG = ROOT / "data" / "processed" / "m5_long"

# Same validated palette as scripts/make_figures.py.
BLUE, ORANGE, TEAL = "#1F6CB0", "#C75F1A", "#2E9E8F"
GRAY, INK, MUTED, GRID = "#9AA0A6", "#1A1A1A", "#555555", "#E3E5E8"
SHADE_VAL, SHADE_TEST = "#EEF3F9", "#FBF1EA"

# Splits (src/config.py): effective training start, validation, test.
TRAIN_START_EFF = pd.Timestamp("2012-02-01")
VAL_START, VAL_END = pd.Timestamp("2015-01-01"), pd.Timestamp("2015-12-31")
TEST_START, TEST_END = pd.Timestamp("2016-01-01"), pd.Timestamp("2016-05-22")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def load_m5() -> pl.LazyFrame:
    return pl.scan_parquet(str(M5_LONG / "**" / "*.parquet"), hive_partitioning=True)


def fig_eda() -> None:
    lf = load_m5()
    daily = (
        lf.group_by("date", "cat_id").agg(pl.col("sales").cast(pl.Int64).sum())
        .collect().to_pandas()
        .pivot(index="date", columns="cat_id", values="sales").sort_index()
    )
    zero_share = (
        lf.group_by("item_id", "store_id")
        .agg((pl.col("sales") == 0).mean().alias("zero_share"))
        .collect()["zero_share"].to_numpy()
    )
    wday = (
        lf.group_by("date").agg(pl.col("sales").cast(pl.Int64).sum())
        .collect().to_pandas()
    )
    wday["dow"] = pd.to_datetime(wday["date"]).dt.dayofweek  # Mon=0
    wday = wday[pd.to_datetime(wday["date"]) <= VAL_END]  # training + validation only
    profile = wday.groupby("dow")["sales"].mean()
    profile = profile / profile.mean()

    share_intermittent = float((zero_share > 0.5).mean())
    print(f"series with >50% zero days: {share_intermittent:.4f} (n={zero_share.size})")
    print(f"days: {daily.index.min()} .. {daily.index.max()} ({len(daily)})")

    fig = plt.figure(figsize=(7.16, 2.25))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.6, 1.05, 1.05], wspace=0.38)

    # (a) aggregate daily sales by category, 28-day centered mean over raw.
    ax = fig.add_subplot(gs[0])
    ax.axvspan(VAL_START, VAL_END, color=SHADE_VAL, lw=0, zorder=0)
    ax.axvspan(TEST_START, TEST_END, color=SHADE_TEST, lw=0, zorder=0)
    ax.axvline(TRAIN_START_EFF, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    colors = {"FOODS": BLUE, "HOUSEHOLD": ORANGE, "HOBBIES": TEAL}
    for cat in ["FOODS", "HOUSEHOLD", "HOBBIES"]:
        s = daily[cat] / 1e3
        ax.plot(s.index, s.values, color=colors[cat], lw=0.25, alpha=0.35)
        ax.plot(s.index, s.rolling(28, center=True).mean().values,
                color=colors[cat], lw=1.1, label=cat.capitalize())
    ax.set_ylabel("Daily unit sales (thousands)")
    ax.set_ylim(0, 46)
    ax.set_xlim(daily.index.min(), daily.index.max())
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ytop = ax.get_ylim()[1]
    ax.text(pd.Timestamp("2013-06-15"), ytop * 0.97, "Training", ha="center",
            va="top", color=MUTED, fontsize=7)
    ax.text(VAL_START + (VAL_END - VAL_START) / 2, ytop * 0.97, "Validation",
            ha="center", va="top", color=MUTED, fontsize=7)
    ax.text(TEST_START + (TEST_END - TEST_START) / 2, ytop * 0.97, "Test",
            ha="center", va="top", color=MUTED, fontsize=7)
    ax.legend(loc="center", bbox_to_anchor=(0.45, 0.285), ncol=3, handlelength=1.4,
              columnspacing=1.0)
    ax.set_title("(a) Aggregate sales by category", loc="left")

    # (b) per-series share of zero-sales days.
    ax = fig.add_subplot(gs[1])
    ax.hist(zero_share, bins=np.linspace(0, 1, 41), color=BLUE, alpha=0.85,
            edgecolor="white", linewidth=0.3)
    ax.axvline(0.5, color=ORANGE, lw=1.0, ls=(0, (3, 2)))
    ax.text(0.03, ax.get_ylim()[1] * 0.97,
            f"{share_intermittent * 100:.1f}% of series\n> 50% zero days",
            ha="left", va="top", fontsize=7, color=INK)
    ax.set_xlabel("Share of zero-sales days")
    ax.set_xlim(0, 1)
    ax.set_ylabel("Number of series")
    ax.set_title("(b) Intermittency", loc="left")

    # (c) day-of-week profile (relative to the weekly mean).
    ax = fig.add_subplot(gs[2])
    labels = ["M", "T", "W", "T", "F", "S", "S"]
    ax.bar(range(7), profile.values, color=[GRAY] * 5 + [BLUE] * 2, width=0.7)
    ax.axhline(1.0, color=MUTED, lw=0.6)
    ax.set_xticks(range(7), labels)
    ax.set_ylim(0.7, None)
    ax.set_ylabel("Mean total sales / weekly mean")
    ax.set_title("(c) Weekly profile", loc="left")

    for ax in fig.axes:
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    out = OUT / "methods_eda_m5.pdf"
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def fig_macro_shift() -> None:
    df = pd.read_csv(RES / "macro_shift_ranges.csv")
    df = df[df["column"].str.endswith("_z")]
    wide = df.pivot(index="column", columns="period", values=["mean", "min", "max"])
    order = wide[("mean", "test")].sort_values().index
    wide = wide.loc[order]
    codes = [c.removeprefix("fred_").removesuffix("_z") for c in wide.index]
    y = np.arange(len(wide))

    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    ax.hlines(y, wide[("min", "train")], wide[("max", "train")], color=GRAY,
              lw=4.0, alpha=0.55, label="Training range (2012-02 to 2014)")
    ax.scatter(wide[("mean", "val")], y, s=14, marker="o", color=BLUE,
               zorder=3, label="Validation mean (2015)")
    ax.scatter(wide[("mean", "test")], y, s=16, marker="D", color=ORANGE,
               zorder=3, label="Test mean (2016)")
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.set_yticks(y, codes)
    ax.set_xlabel("z-score (scaler fitted on training data)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.14), ncol=1,
              handlelength=1.2)
    n_out = int((df[df["period"] == "test"]["frac_outside_train"] > 0).sum())
    print(f"z columns outside training range on some test day: {n_out}/20")
    out = OUT / "methods_macro_shift.pdf"
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_eda()
    fig_macro_shift()
