"""Figuras del informe ejecutivo al director, generadas desde results/.

Uso (desde la raíz del repo):  python docs/informe_director/make_figures.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# Paleta validada (scripts/validate_palette.js, modo claro): PASS en las 5 pruebas.
BLUE, ORANGE, TEAL = "#1F6CB0", "#C75F1A", "#2E9E8F"
GRAY, INK, MUTED, GRID = "#9AA0A6", "#1A1A1A", "#555555", "#E3E5E8"

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})


def load(name):
    with open(RES / name, encoding="utf-8") as f:
        return json.load(f)


def fmt(x):
    return f"{x:.3f}".replace(".", ",")


COMMA = plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


# --- Figura 1: ranking de modelos en test 2016 --------------------------------
def fig_ranking():
    d = pd.read_csv(RES / "test_results.csv")
    d = d[d["seed"].isna() | (d["seed"].astype(str) == "ensemble")].copy()
    names = {
        ("lightgbm", "A", "tweedie"): "LightGBM A (tweedie)",
        ("lightgbm", "A", "regression"): "LightGBM A (regression)",
        ("lightgbm", "B", "regression"): "LightGBM B (regression)",
        ("lightgbm", "B", "tweedie"): "LightGBM B (tweedie)",
        ("tft", "A", "mse"): "TFT A (ensamble)",
        ("tft", "B", "mse"): "TFT B (ensamble)",
    }
    rows = []
    for _, r in d.iterrows():
        if r["model"] == "snaive":
            rows.append(("SeasonalNaive", r["wrmsse"], GRAY))
        else:
            key = (r["model"], r["config"], r["objective"])
            rows.append((names[key], r["wrmsse"], BLUE if r["config"] == "A" else ORANGE))
    rows.sort(key=lambda t: t[1], reverse=True)

    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
    for yi, (_, v, _) in zip(y, rows):
        ax.text(v + 0.008, yi, fmt(v), va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("WRMSSE en test 2016 (menor es mejor)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, GRAY)]
    ax.legend(handles, ["Config. A (sin macro)", "Config. B (con macro)", "Referencia"],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8.5)
    ax.xaxis.set_major_formatter(COMMA)
    fig.savefig(OUT / "fig1_ranking_test.png")
    plt.close(fig)


# --- Figura 2: brecha B − A por nivel jerárquico (test) ------------------------
def fig_levels():
    tft = load("bootstrap_tft_test.json")["comparisons"][0]["delta_by_level"]
    tft168 = load("h25_bootstrap_test.json")["comparisons"][0]["delta_by_level"]
    lgbm = load("bootstrap_lgbm_test.json")["comparisons"][0]["delta_by_level"]
    levels = [str(i) for i in range(1, 13)]
    series = [
        ("TFT oficial (112 días)", tft, ORANGE),
        ("TFT corregido (168 días)", tft168, BLUE),
        ("LightGBM tweedie", lgbm, TEAL),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    x = np.arange(12)
    w = 0.27
    for i, (lab, d, c) in enumerate(series):
        ax.bar(x + (i - 1) * w, [d[k] for k in levels], width=w - 0.03, color=c, label=lab)
    ax.axvspan(8.5, 11.5, color="#F1F2F4", lw=0, zorder=0)
    ax.text(10, ax.get_ylim()[1] * 0.92, "Niveles de producto\n(L10–L12)", ha="center",
            va="top", fontsize=8.5, color=MUTED)
    ax.set_xticks(x, [f"L{k}" for k in levels])
    ax.set_ylabel("Δ WRMSSE (B − A)")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.yaxis.set_major_formatter(COMMA)
    fig.savefig(OUT / "fig2_brecha_por_nivel.png")
    plt.close(fig)


# --- Figura 3: sensibilidad H-25 (brecha B − A con IC 95 %) --------------------
def fig_h25():
    gate = load("tft_gate_val.json")
    off_val = (gate["wrmsse_A"], gate["delta"], gate["bootstrap"]["ci_low"], gate["bootstrap"]["ci_high"])
    t = load("bootstrap_tft_test.json")["comparisons"][0]
    off_test = (t["wrmsse_a"], t["delta_obs"], t["ci_low"], t["ci_high"])
    hv = load("h25_bootstrap_val.json")["comparisons"][0]
    ht = load("h25_bootstrap_test.json")["comparisons"][0]
    cor_val = (hv["wrmsse_a"], hv["delta_obs"], hv["ci_low"], hv["ci_high"])
    cor_test = (ht["wrmsse_a"], ht["delta_obs"], ht["ci_low"], ht["ci_high"])

    def pct(t4):
        a, d, lo, hi = t4
        return 100 * d / a, 100 * lo / a, 100 * hi / a

    groups = ["Validación 2015", "Test 2016"]
    data = {"Oficial (112 días)": [pct(off_val), pct(off_test)],
            "Corregido (168 días)": [pct(cor_val), pct(cor_test)]}
    colors = {"Oficial (112 días)": ORANGE, "Corregido (168 días)": BLUE}

    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    x = np.arange(2)
    w = 0.34
    for i, (lab, vals) in enumerate(data.items()):
        pos = x + (i - 0.5) * w
        mids = [v[0] for v in vals]
        err = [[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]]
        ax.bar(pos, mids, width=w - 0.04, color=colors[lab], label=lab)
        ax.errorbar(pos, mids, yerr=err, fmt="none", ecolor=INK, capsize=4, lw=1)
        for p, v in zip(pos, vals):
            ax.text(p, v[2] + 1.0, f"+{v[0]:.1f} %".replace(".", ","), ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylabel("Brecha B − A (% sobre A)")
    ax.set_ylim(0, 37)
    ax.yaxis.set_major_formatter(COMMA)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, loc="upper right")
    fig.savefig(OUT / "fig3_sensibilidad_h25.png")
    plt.close(fig)


# --- Figura 4: reconciliación jerárquica en test --------------------------------
def fig_reconciliation():
    d = pd.read_csv(RES / "reconciliation_test.csv")
    models = ["lgbm_A_tweedie", "lgbm_B_tweedie", "tft_A", "tft_B"]
    mlabels = ["LightGBM A", "LightGBM B", "TFT A", "TFT B"]
    strats = ["base", "bu", "td", "td_avg", "mint_ols", "mint_wls"]
    slabels = ["Base", "Bottom-up", "Top-down", "TD prop. hist.", "MinT-OLS", "MinT-WLS"]
    m = d.pivot(index="model", columns="strategy", values="wrmsse").loc[models, strats].values

    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    im = ax.imshow(m, cmap="Blues_r", aspect="auto", vmin=m.min() - 0.02, vmax=m.max() + 0.06)
    for i in range(m.shape[0]):
        best = m[i].argmin()
        for j in range(m.shape[1]):
            ax.text(j, i, fmt(m[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if m[i, j] < 0.70 else INK,
                    fontweight="bold" if j == best else "normal")
    ax.set_xticks(range(len(strats)), slabels)
    ax.set_yticks(range(len(models)), mlabels)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("WRMSSE test", fontsize=9)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_formatter(COMMA)
    fig.savefig(OUT / "fig4_reconciliacion_test.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_ranking()
    fig_levels()
    fig_h25()
    fig_reconciliation()
    print("Figuras en", OUT)
