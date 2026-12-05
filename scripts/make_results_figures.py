"""Figures for Section V (Results and Discussion) of the manuscript, in English.

Writes vector PDFs to figures/:
  results_ranking.pdf         Test WRMSSE by model and configuration, with the
                              TFT re-predicted with the full 168-day window.
  results_levels.pdf          Relative B - A gap by aggregation level (test).
  results_robustness.pdf      B - A gap with 95% CI, official (112-day) vs.
                              corrected (168-day) inference window.
  results_reconciliation.pdf  (a) Test WRMSSE by model and reconciliation
                              strategy; (b) MinT-WLS vs. bottom-up by level.

Inputs: results/ only (no data access). Usage (from the repo root):
    python scripts/make_results_figures.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures"

# Same validated palette as scripts/make_methods_figures.py.
BLUE, ORANGE, TEAL = "#1F6CB0", "#C75F1A", "#2E9E8F"
GRAY, INK, MUTED, GRID = "#9AA0A6", "#1A1A1A", "#555555", "#E3E5E8"
SHADE = "#F1F2F4"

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

LEVELS = [str(i) for i in range(1, 13)]


def load(name: str) -> dict:
    with open(RES / name, encoding="utf-8") as f:
        return json.load(f)


def save(fig, name: str) -> None:
    out = OUT / name
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


# --- Ranking of models on the test period ------------------------------------
def fig_ranking() -> None:
    d = pd.read_csv(RES / "test_results.csv")
    d = d[d["seed"].isna() | (d["seed"].astype(str) == "ensemble")]
    h25 = pd.read_csv(RES / "h25_sensitivity_test.csv")
    h25 = h25[h25["seed"].astype(str) == "ensemble"].set_index("config")["wrmsse_repred"]
    names = {
        ("lightgbm", "A", "tweedie"): "LightGBM A (Tweedie)",
        ("lightgbm", "A", "regression"): "LightGBM A (L2)",
        ("lightgbm", "B", "regression"): "LightGBM B (L2)",
        ("lightgbm", "B", "tweedie"): "LightGBM B (Tweedie)",
        ("tft", "A", "mse"): "TFT A (ensemble)",
        ("tft", "B", "mse"): "TFT B (ensemble)",
    }
    rows = []
    for _, r in d.iterrows():
        if r["model"] == "snaive":
            rows.append(("SeasonalNaive", r["wrmsse"], GRAY, None))
        else:
            corr = h25[r["config"]] if r["model"] == "tft" else None
            rows.append((names[(r["model"], r["config"], r["objective"])], r["wrmsse"],
                         BLUE if r["config"] == "A" else ORANGE, corr))
    rows.sort(key=lambda t: t[1], reverse=True)

    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
    for yi, (_, v, _, corr) in zip(y, rows):
        ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=6.5, color=INK)
        if corr is not None:
            ax.scatter(corr, yi, marker="D", s=13, facecolor="white",
                       edgecolor=INK, lw=0.8, zorder=3)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Test WRMSSE (lower is better)")
    ax.xaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, GRAY)]
    handles.append(plt.Line2D([], [], ls="none", marker="D", ms=3.6,
                              mfc="white", mec=INK, mew=0.8))
    ax.legend(handles, ["Config. A (no macro)", "Config. B (macro)", "Baseline",
                        "TFT, 168-day window"],
              loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=2,
              handlelength=1.1, columnspacing=1.0)
    save(fig, "results_ranking.pdf")


# --- Relative B - A gap by aggregation level ---------------------------------
def fig_levels() -> None:
    t = pd.read_csv(RES / "test_results.csv")
    ens = t[t["seed"].astype(str) == "ensemble"].set_index("config")
    tft_off = [100 * (ens.loc["B", f"wrmsse_L{k}"] - ens.loc["A", f"wrmsse_L{k}"])
               / ens.loc["A", f"wrmsse_L{k}"] for k in LEVELS]
    h = pd.read_csv(RES / "h25_sensitivity_test.csv")
    h = h[h["seed"].astype(str) == "ensemble"].set_index("config")
    tft_cor = [100 * (h.loc["B", f"L{k}_repred"] - h.loc["A", f"L{k}_repred"])
               / h.loc["A", f"L{k}_repred"] for k in LEVELS]
    lg = pd.read_csv(RES / "baseline_results_test.csv")
    lg = lg[(lg["model"] == "lightgbm") & (lg["objective"] == "tweedie")].set_index("config")
    lgbm = [100 * (lg.loc["B", f"wrmsse_l{k}"] - lg.loc["A", f"wrmsse_l{k}"])
            / lg.loc["A", f"wrmsse_l{k}"] for k in LEVELS]

    # Consistency with the paired bootstrap (absolute gaps per level).
    boot = load("bootstrap_tft_test.json")["comparisons"][0]["delta_by_level"]
    for k in LEVELS:
        diff = ens.loc["B", f"wrmsse_L{k}"] - ens.loc["A", f"wrmsse_L{k}"]
        assert abs(diff - boot[k]) < 1e-9, k

    series = [("TFT, official (112-day window)", tft_off, ORANGE),
              ("TFT, corrected (168-day window)", tft_cor, BLUE),
              ("LightGBM (Tweedie)", lgbm, TEAL)]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    x = np.arange(12)
    w = 0.27
    ax.axvspan(8.5, 11.5, color=SHADE, lw=0, zorder=0)
    for i, (lab, vals, c) in enumerate(series):
        ax.bar(x + (i - 1) * w, vals, width=w - 0.03, color=c, label=lab, zorder=2)
    ax.text(10, 47, "Product levels", ha="center", va="top", fontsize=6.5, color=MUTED)
    ax.set_xticks(x, [f"L{k}" for k in LEVELS])
    ax.set_xlim(-0.6, 11.6)
    ax.set_ylim(0, 50)
    ax.set_ylabel("Test WRMSSE gap, B vs. A (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              handlelength=1.1, columnspacing=1.0)
    for lab, vals, _ in series:
        print(f"  {lab}: " + " ".join(f"{v:.1f}" for v in vals))
    save(fig, "results_levels.pdf")


# --- Robustness to the inference-window mismatch -----------------------------
def fig_robustness() -> None:
    def rel(c: dict) -> tuple[float, float, float]:
        a = c["wrmsse_a"]
        return 100 * c["delta_obs"] / a, 100 * c["ci_low"] / a, 100 * c["ci_high"] / a

    hv = {c["variant"]: c for c in load("h25_bootstrap_val.json")["comparisons"]}
    ht = {c["variant"]: c for c in load("h25_bootstrap_test.json")["comparisons"]}
    off, cor = "oficial_input_size_112", "h25_repredicho_input_size_168"
    data = {"Official (112-day window)": [rel(hv[off]), rel(ht[off])],
            "Corrected (168-day window)": [rel(hv[cor]), rel(ht[cor])]}
    colors = {"Official (112-day window)": ORANGE, "Corrected (168-day window)": BLUE}

    fig, ax = plt.subplots(figsize=(3.5, 2.0))
    x = np.arange(2)
    w = 0.34
    for i, (lab, vals) in enumerate(data.items()):
        pos = x + (i - 0.5) * w
        mids = [v[0] for v in vals]
        err = [[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]]
        ax.bar(pos, mids, width=w - 0.04, color=colors[lab], label=lab, zorder=2)
        ax.errorbar(pos, mids, yerr=err, fmt="none", ecolor=INK, capsize=2.5,
                    lw=0.8, zorder=3)
        for p, v in zip(pos, vals):
            ax.text(p, v[2] + 0.8, f"+{v[0]:.1f}%", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, ["Validation 2015", "Test 2016"])
    ax.set_ylabel("WRMSSE gap, B vs. A (%)")
    ax.set_ylim(0, 37)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper right", handlelength=1.1)
    save(fig, "results_robustness.pdf")


# --- Hierarchical reconciliation ---------------------------------------------
def fig_reconciliation() -> None:
    d = pd.read_csv(RES / "reconciliation_test.csv")
    models = ["lgbm_A_tweedie", "lgbm_B_tweedie", "tft_A", "tft_B"]
    mlabels = ["LightGBM A", "LightGBM B", "TFT A", "TFT B"]
    strats = ["base", "bu", "td", "td_avg", "mint_ols", "mint_wls"]
    slabels = ["Base", "BU", "TD-f", "TD-h", "MinT-\nOLS", "MinT-\nWLS"]
    piv = d.set_index(["model", "strategy"])
    m = np.array([[piv.loc[(mo, s), "wrmsse"] for s in strats] for mo in models])

    fig = plt.figure(figsize=(7.16, 2.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.32)

    # (a) heatmap of total WRMSSE.
    ax = fig.add_subplot(gs[0])
    ax.imshow(m, cmap="Blues_r", aspect="auto", vmin=m.min() - 0.03, vmax=m.max() + 0.08)
    for i in range(m.shape[0]):
        best = m[i].argmin()
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center", fontsize=6.8,
                    color="white" if m[i, j] < 0.70 else INK,
                    fontweight="bold" if j == best else "normal")
    ax.set_xticks(range(len(strats)), slabels)
    ax.set_yticks(range(len(models)), mlabels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("(a) Test WRMSSE by strategy", loc="left")

    # (b) MinT-WLS relative to bottom-up, by level.
    ax = fig.add_subplot(gs[1])
    x = np.arange(12)
    w = 0.2
    cols = {"lgbm_A_tweedie": BLUE, "lgbm_B_tweedie": "#7FAAD6",
            "tft_A": ORANGE, "tft_B": "#E3A57C"}
    ax.axvspan(8.5, 11.5, color=SHADE, lw=0, zorder=0)
    for i, (mo, lab) in enumerate(zip(models, mlabels)):
        bu = np.array([piv.loc[(mo, "bu"), f"wrmsse_L{k}"] for k in LEVELS])
        wls = np.array([piv.loc[(mo, "mint_wls"), f"wrmsse_L{k}"] for k in LEVELS])
        ax.bar(x + (i - 1.5) * w, 100 * (wls - bu) / bu, width=w - 0.02,
               color=cols[mo], label=lab, zorder=2)
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xticks(x, [f"L{k}" for k in LEVELS])
    ax.set_xlim(-0.6, 11.6)
    ax.set_ylabel("MinT-WLS vs. BU (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_ylim(-44, 37)
    ax.legend(loc="lower right", ncol=4, handlelength=1.0, columnspacing=0.8)
    ax.set_title("(b) Change from reconciliation by level", loc="left")
    save(fig, "results_reconciliation.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_ranking()
    fig_levels()
    fig_robustness()
    fig_reconciliation()
