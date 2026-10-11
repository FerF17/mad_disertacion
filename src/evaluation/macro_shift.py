"""
Diagnóstico del desplazamiento macro y del sesgo por nivel (H-22 / H-23).

H-22 propone, sin verificar, un mecanismo para explicar por qué la Config. B
(40 covariables FRED `_z`/`_yoy`) empeora al TFT: las covariables macro de
2015/2016 se salen de la distribución de train y mueven el nivel de TODAS las
series en la misma dirección (sesgo común); el error se suma en los niveles
agregados (L1-L9) y se diluye en el ruido a nivel SKU-tienda (L10-L12).

Este módulo es SOLO LECTURA de artefactos existentes (feature store y
pronósticos en `data/processed/`); no reentrena nada ni toca hiperparámetros
(D-24). Produce tres resultados:

1. **Rango macro** (`macro_period_stats`): para cada una de las 40 columnas
   macro de la Config. B, estadísticos de los periodos train / val / test y
   cuánto se desplaza cada periodo respecto de la distribución de train.
   Granularidad DIARIA: se usa el mismo frame que ve el modelo, es decir las
   columnas tras `apply_macro_model_lag` (rezago D-15 de 2 meses), una fila por
   día de calendario. Como la macro es mensual, cada valor se repite durante
   el mes y el día pesa por su duración, igual que en el entrenamiento.
2. **Sesgo por nivel** (`bias_by_level`): para cada modelo y cada nivel L1-L12,
   sesgo medio (pronóstico - real), sesgo relativo, sesgo en unidades RMSSE y
   fracción del MSE explicada por el sesgo (bias²/MSE), global y por ventana
   de pronóstico.
3. **Vínculo exploratorio** (`monthly_link`): correlación de Spearman entre el
   desplazamiento macro medio de cada mes y el sesgo mensual relativo B-A del
   total (L1). Con n del orden de 17 meses y sin control de confusores es
   EXPLORATORIO: no establece causalidad. No hay una base honesta para ligar
   una columna macro concreta con un sesgo concreto (el modelo mezcla las 40),
   así que no se intenta una correlación por columna.

Convenciones heredadas: el real y los 12 niveles salen de
`aggregate_to_levels` (misma agregación que `WrmsseEvaluator`), las escalas y
pesos de `WrmsseEvaluator.from_artifact`; el sesgo se mide como
`err = forecast - sales` (positivo = sobrepronóstico).

Nota H-19: el parquet de validación `lgbm_B_tweedie_val` es el del
reentrenamiento de `make shap-analysis`, no necesariamente idéntico al run que
dio el WRMSSE de `baseline_results.csv`. Se usa tal cual está en disco.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src.config import (
    FORECASTS_DIR,
    M5_TEST_END_EFFECTIVE,
    M5_TEST_START,
    M5_TRAIN_END,
    M5_VAL_END,
    M5_VAL_START,
    MODEL_TRAIN_START_EFFECTIVE,
    RESULTS_DIR,
)
from src.evaluation.hierarchy import aggregate_to_levels
from src.evaluation.metrics import WrmsseEvaluator
from src.features.build_features import load_features_final
from src.features.scaling import git_commit_hash
from src.models.dataset import (
    apply_macro_model_lag,
    resolve_feature_columns,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
RANGES_PATH: Path = RESULTS_DIR / "macro_shift_ranges.csv"
BIAS_PATH: Path = RESULTS_DIR / "macro_shift_bias.csv"
SUMMARY_PATH: Path = RESULTS_DIR / "macro_shift_summary.json"

# Periodos del diagnóstico (fechas inclusivas). Mismos rangos que
# `dataset._SPLIT_DATE_RANGE`.
PERIODS: dict[str, tuple[str, str]] = {
    "train": (MODEL_TRAIN_START_EFFECTIVE, M5_TRAIN_END),
    "val": (M5_VAL_START, M5_VAL_END),
    "test": (M5_TEST_START, M5_TEST_END_EFFECTIVE),
}
# Años a leer del feature store: incluye 2011 por el margen del rezago macro
# (misma razón que `dataset._SPLIT_YEARS`).
_MACRO_YEARS = [2011, 2012, 2013, 2014, 2015, 2016]
# La macro es idéntica en todas las filas de una fecha: basta una tienda.
_MACRO_STORE = "CA_1"
ALL_WINDOWS = "all"
TOP_N = 10
_SEEDS = (1, 2, 3)
_CONFIGS = ("A", "B")
# Familias de pronóstico del diagnóstico: etiqueta -> plantilla de archivo.
_LEVELS = tuple(range(1, 13))


class MacroShiftError(RuntimeError):
    """Entradas inconsistentes para el diagnóstico (periodo vacío, columnas, etc.)."""


# ─── 1) Rango macro ─────────────────────────────────────────────────────────────


def macro_period_stats(
    daily: pd.DataFrame,
    columns: list[str],
    periods: dict[str, tuple[str, str]] | None = None,
    reference: str = "train",
) -> pd.DataFrame:
    """Estadísticos de cada columna macro por periodo frente a la distribución de train.

    Args:
        daily: una fila por día, con columna `date` y las `columns`.
        columns: columnas macro a resumir.
        periods: `{nombre: (inicio, fin)}` inclusivos; por defecto `PERIODS`.
        reference: periodo cuya distribución sirve de referencia.

    Returns:
        DataFrame largo (una fila por columna y periodo) con `n_days`, `mean`,
        `std`, `min`, `max`, `mean_pctile_in_train` (percentil, 0-100, de la
        media del periodo dentro de la distribución diaria de la referencia),
        `frac_outside_train` (fracción de días del periodo fuera de
        [mín, máx] de la referencia) y `z_mean_vs_train` ((media_periodo -
        media_ref) / desv_ref, con ddof=0; NaN si la desviación es 0).

    Raises:
        MacroShiftError: periodo sin días o referencia ausente.
    """
    periods = PERIODS if periods is None else periods
    if reference not in periods:
        raise MacroShiftError(f"Referencia {reference!r} no está en los periodos.")
    dates = pd.to_datetime(daily["date"])
    slices: dict[str, pd.DataFrame] = {}
    for name, (start, end) in periods.items():
        mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
        sub = daily.loc[mask.to_numpy(), columns]
        if sub.empty:
            raise MacroShiftError(f"Periodo {name!r} sin días en [{start}, {end}].")
        slices[name] = sub

    ref = slices[reference]
    rows = []
    for col in columns:
        ref_vals = ref[col].to_numpy(dtype=float)
        ref_sorted = np.sort(ref_vals)
        ref_mean = float(np.mean(ref_vals))
        ref_std = float(np.std(ref_vals, ddof=0))
        ref_min, ref_max = float(ref_sorted[0]), float(ref_sorted[-1])
        for name, sub in slices.items():
            vals = sub[col].to_numpy(dtype=float)
            mean = float(np.mean(vals))
            pctile = (
                100.0
                * float(np.searchsorted(ref_sorted, mean, side="right"))
                / (ref_sorted.size)
            )
            rows.append(
                {
                    "column": col,
                    "period": name,
                    "n_days": int(vals.size),
                    "mean": mean,
                    "std": float(np.std(vals, ddof=0)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "mean_pctile_in_train": pctile,
                    "frac_outside_train": float(
                        np.mean((vals < ref_min) | (vals > ref_max))
                    ),
                    "z_mean_vs_train": (
                        (mean - ref_mean) / ref_std if ref_std > 0 else float("nan")
                    ),
                }
            )
    return pd.DataFrame(rows)


def rank_shifted(stats: pd.DataFrame, period: str, top_n: int = TOP_N) -> pd.DataFrame:
    """Las `top_n` columnas más desplazadas de un periodo, por |z medio| descendente."""
    sub = stats[stats["period"] == period].copy()
    sub["abs_z_mean"] = sub["z_mean_vs_train"].abs()
    return sub.sort_values("abs_z_mean", ascending=False).head(top_n)


def n_columns_outside(stats: pd.DataFrame, period: str, threshold: float = 0.0) -> int:
    """Nº de columnas con más de `threshold` de sus días fuera de [mín, máx] de train.

    Con `threshold=0.0` cuenta las que salen del rango en al menos un día.
    """
    sub = stats[stats["period"] == period]
    return int((sub["frac_outside_train"] > threshold).sum())


def load_macro_daily(columns: list[str] | None = None) -> pd.DataFrame:
    """Macro diaria TAL COMO LA VE EL MODELO (rezago D-15), de train a fin de test.

    No lee `fred_*` directo: pasa por `apply_macro_model_lag`, la misma función
    que usa `load_modeling_frame`. Solo lee una tienda (la macro no depende de
    la serie).

    Returns:
        DataFrame con `date` y las 40 columnas macro de la Config. B (las que
        B añade a A), una fila por día de `MODEL_TRAIN_START_EFFECTIVE` a
        `M5_TEST_END_EFFECTIVE`.
    """
    if columns is None:
        columns = macro_columns_config_b()
    lazy = load_features_final(years=_MACRO_YEARS, stores=[_MACRO_STORE])
    lazy = lazy.select("date", "macro_source_month", *columns)
    lazy = apply_macro_model_lag(lazy)
    lazy = lazy.filter(
        (pl.col("date") >= pl.lit(PERIODS["train"][0]).str.to_date())
        & (pl.col("date") <= pl.lit(PERIODS["test"][1]).str.to_date())
    )
    frame = (
        lazy.select("date", *columns)
        .unique(subset=["date"], keep="first")
        .sort("date")
        .collect()
        .to_pandas()
    )
    if frame[columns].isna().any().any():
        raise MacroShiftError("Hay nulos macro dentro de la ventana tras el rezago.")
    return frame


def macro_columns_config_b() -> list[str]:
    """Las 40 columnas macro (`_z`/`_yoy`) que la Config. B añade a la A."""
    extra = [
        c
        for c in resolve_feature_columns("B")
        if c not in set(resolve_feature_columns("A"))
    ]
    return extra


# ─── 2) Sesgo por nivel ─────────────────────────────────────────────────────────


def _series_stats(joined: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Sesgo, media real y MSE por serie (y ventana si `by` la incluye)."""
    return joined.group_by(by).agg(
        pl.col("err").mean().alias("bias"),
        pl.col("sales").mean().alias("ybar"),
        (pl.col("err") ** 2).mean().alias("mse"),
    )


def _reduce_level(stats: pl.DataFrame) -> dict:
    """Resume un nivel a partir de las estadísticas por serie.

    Espera `bias`, `ybar`, `mse`, `scale` y `weight` por serie. Las medidas con
    escala (`bias_scaled_w`, `bias2_mse_share_w`) usan los pesos oficiales del
    WRMSSE (suma 1 por nivel; las series excluidas pesan 0); el resto es
    promedio simple sobre todas las series del nivel.
    """
    bias = stats["bias"].to_numpy()
    ybar = stats["ybar"].to_numpy()
    mse = stats["mse"].to_numpy()
    scale = stats["scale"].to_numpy().astype(float)
    weight = stats["weight"].to_numpy().astype(float)
    valid = np.isfinite(scale) & (scale > 0)
    w = np.where(valid, weight, 0.0)
    w_sum = w.sum()
    safe_scale = np.where(valid, scale, 1.0)

    mean_actual = float(ybar.mean())
    mse_total = float(mse.sum())
    out = {
        "n_series": int(bias.size),
        "bias_mean": float(bias.mean()),
        "mean_actual": mean_actual,
        "bias_rel": float(bias.mean() / mean_actual) if mean_actual != 0 else np.nan,
        "frac_pos_bias": float(np.mean(bias > 0)),
        "bias2_mse_share": (
            float((bias**2).sum() / mse_total) if mse_total > 0 else np.nan
        ),
    }
    if w_sum > 0:
        out["bias_scaled_w"] = float((w * bias / np.sqrt(safe_scale)).sum() / w_sum)
        denom = float((w * mse / safe_scale).sum())
        out["bias2_mse_share_w"] = (
            float((w * bias**2 / safe_scale).sum() / denom) if denom > 0 else np.nan
        )
    else:
        out["bias_scaled_w"] = np.nan
        out["bias2_mse_share_w"] = np.nan
    return out


def bias_by_level(
    err_levels: dict[int, pl.DataFrame],
    true_levels: dict[int, pl.DataFrame],
    evaluator: WrmsseEvaluator,
    windows: pl.DataFrame | None = None,
) -> pd.DataFrame:
    """Sesgo y descomposición bias²/MSE por nivel (y ventana de pronóstico).

    Para cada serie `i` de un nivel, con `e_t = pronóstico_t - real_t`
    agregado a ese nivel: `bias_i = mean(e)`, `MSE_i = mean(e²)` y la
    identidad `MSE_i = bias_i² + var(e)`, de modo que `bias_i²/MSE_i` es la
    fracción del error cuadrático explicada por un desplazamiento constante.
    Por nivel se reporta:

    - `bias_mean`: media simple sobre series de `bias_i` (unidades de venta).
    - `mean_actual`, `bias_rel = bias_mean / mean_actual`.
    - `frac_pos_bias`: fracción de series con sesgo positivo (señal de sesgo
      común: cerca de 0 o 1 = todas se equivocan en la misma dirección).
    - `bias2_mse_share = Σ bias_i² / Σ MSE_i`.
    - `bias_scaled_w`: Σ w_i·bias_i/√escala_i (peso oficial del WRMSSE; unidades
      RMSSE) y `bias2_mse_share_w` = Σ w_i·bias_i²/escala_i / Σ w_i·MSE_i/escala_i,
      la misma razón pero en la métrica que optimiza el WRMSSE.

    Args:
        err_levels: `aggregate_to_levels(frame, "err")`.
        true_levels: `aggregate_to_levels(frame, "sales")`.
        evaluator: aporta escalas y pesos por nivel.
        windows: opcional `DataFrame[date, window]` (una ventana por fecha);
            añade filas por ventana además de la fila global `ALL_WINDOWS`.

    Returns:
        DataFrame con una fila por (`level`, `window`).
    """
    rows = []
    for level in sorted(err_levels):
        joined = err_levels[level].join(
            true_levels[level], on=["series_id", "date"], how="inner"
        )
        if joined.height != err_levels[level].height:
            raise MacroShiftError(f"Nivel {level}: real y error no alinean.")
        sw = evaluator.scales[level].join(
            evaluator.weights[level], on="series_id", how="inner"
        )

        def _emit(stats: pl.DataFrame, window: str) -> None:
            stats = stats.join(sw, on="series_id", how="left").with_columns(
                pl.col("weight").fill_null(0.0)
            )
            rows.append({"level": level, "window": window, **_reduce_level(stats)})

        _emit(_series_stats(joined, ["series_id"]), ALL_WINDOWS)
        if windows is not None:
            with_w = joined.join(windows, on="date", how="left")
            if with_w["window"].null_count():
                raise MacroShiftError("Hay fechas sin ventana asignada.")
            for (win,), part in with_w.group_by(["window"], maintain_order=True):
                _emit(_series_stats(part, ["series_id"]), str(win))
    return pd.DataFrame(rows)


def evaluate_forecast_bias(
    frame: pl.DataFrame, evaluator: WrmsseEvaluator
) -> tuple[pd.DataFrame, pl.DataFrame]:
    """Sesgo por nivel de un parquet de pronósticos hoja (`sales`, `forecast`).

    Returns:
        `(tabla_de_sesgo, serie_diaria_L1)`; la segunda tiene `date`, `sales`,
        `err` del total nacional, insumo de `monthly_link`.
    """
    leaf = frame.with_columns(
        (pl.col("forecast").cast(pl.Float64) - pl.col("sales").cast(pl.Float64)).alias(
            "err"
        ),
        pl.col("sales").cast(pl.Float64),
    )
    windows = None
    if "origin_d" in leaf.columns:
        windows = leaf.select(
            "date", pl.col("origin_d").cast(pl.String).alias("window")
        )
        windows = windows.unique(subset=["date"], keep="first")
        if windows.height != leaf["date"].n_unique():
            raise MacroShiftError("Una fecha con varias ventanas.")
    err_levels = aggregate_to_levels(leaf, value_col="err")
    true_levels = aggregate_to_levels(leaf, value_col="sales")
    table = bias_by_level(err_levels, true_levels, evaluator, windows)
    daily = (
        true_levels[1]
        .join(err_levels[1], on=["series_id", "date"])
        .select("date", "sales", "err")
        .sort("date")
    )
    return table, daily


# ─── 3) Vínculo exploratorio mensual ────────────────────────────────────────────


def monthly_shift(
    daily: pd.DataFrame, columns: list[str], periods: dict | None = None
) -> pd.Series:
    """Desplazamiento macro medio por mes: media sobre columnas de |z| vs train.

    Para cada mes, `|mean_mes(col) - mean_train(col)| / std_train(col)`
    promediado sobre las columnas con desviación de train > 0. Índice: mes
    (`Period[M]`).
    """
    periods = PERIODS if periods is None else periods
    dates = pd.to_datetime(daily["date"])
    s, e = periods["train"]
    train = daily.loc[((dates >= s) & (dates <= e)).to_numpy(), columns]
    std = train.std(ddof=0)
    keep = [c for c in columns if std[c] > 0]
    z = (daily[keep] - train[keep].mean()) / std[keep]
    z["month"] = dates.dt.to_period("M").to_numpy()
    return z.groupby("month")[keep].mean().abs().mean(axis=1)


def monthly_link(
    shift: pd.Series, daily_a: pl.DataFrame, daily_b: pl.DataFrame
) -> dict:
    """Spearman entre desplazamiento macro mensual y sesgo relativo B-A del total.

    `bias_rel(mes) = Σ err / Σ sales` sobre L1 en el mes; se correlaciona
    `shift` con (bias_rel_B - bias_rel_A) y con su valor absoluto. EXPLORATORIO:
    n pequeño, meses autocorrelacionados, sin causalidad.
    """
    from scipy.stats import spearmanr

    def _monthly(d: pl.DataFrame) -> pd.Series:
        pdf = d.to_pandas()
        pdf["month"] = pd.to_datetime(pdf["date"]).dt.to_period("M")
        g = pdf.groupby("month")[["err", "sales"]].sum()
        return g["err"] / g["sales"]

    rel_a, rel_b = _monthly(daily_a), _monthly(daily_b)
    table = pd.DataFrame(
        {"shift": shift, "bias_rel_a": rel_a, "bias_rel_b": rel_b}
    ).dropna()
    table["delta_bias_rel"] = table["bias_rel_b"] - table["bias_rel_a"]
    n = len(table)
    if n < 3:
        return {"n_months": n, "note": "n < 3: sin correlación"}
    r1 = spearmanr(table["shift"], table["delta_bias_rel"])
    r2 = spearmanr(table["shift"], table["delta_bias_rel"].abs())
    return {
        "n_months": int(n),
        "spearman_shift_vs_delta_bias": float(r1.statistic),
        "p_shift_vs_delta_bias": float(r1.pvalue),
        "spearman_shift_vs_abs_delta_bias": float(r2.statistic),
        "p_shift_vs_abs_delta_bias": float(r2.pvalue),
        "label": "EXPLORATORIO: n pequeño, sin causalidad",
        "months": [
            {"month": str(m), **{k: float(v) for k, v in row.items()}}
            for m, row in table.iterrows()
        ],
    }


# ─── Orquestación e I/O ─────────────────────────────────────────────────────────


def _model_files(split: str) -> list[tuple[str, str, str, int | None]]:
    """`(nombre_archivo, familia, config, semilla)` de los pronósticos de un split."""
    files = []
    for cfg in _CONFIGS:
        files.append((f"tft_{cfg}_{split}", "tft_ensemble", cfg, None))
        for s in _SEEDS:
            files.append((f"tft_{cfg}_s{s}_{split}", "tft_seed", cfg, s))
        files.append((f"lgbm_{cfg}_tweedie_{split}", "lgbm_tweedie", cfg, None))
    return files


def _fmt(value: float) -> str:
    return "nan" if value is None or not np.isfinite(value) else f"{value:.4f}"


def _model_mean(table: pd.DataFrame, family: str, cfg: str, split: str, col: str):
    """`{nivel: valor}` de una métrica global para la fila (familia, config, split)."""
    sub = table[
        (table["family"] == family)
        & (table["config"] == cfg)
        & (table["split"] == split)
        & (table["window"] == ALL_WINDOWS)
        & (table["seed"].isna())
    ]
    return {int(r["level"]): float(r[col]) for _, r in sub.iterrows()}


def run(force: bool = False, forecasts_dir: Path = FORECASTS_DIR) -> dict:
    """Corre el diagnóstico completo y escribe CSV/JSON en `results/`."""
    if (
        not force
        and RANGES_PATH.exists()
        and BIAS_PATH.exists()
        and SUMMARY_PATH.exists()
    ):
        logger.info("Salidas ya existen; usar --force para recalcular.")
        return json.loads(SUMMARY_PATH.read_text("utf-8"))

    t0 = time.time()
    columns = macro_columns_config_b()
    daily = load_macro_daily(columns)
    stats = macro_period_stats(daily, columns)
    RANGES_PATH.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(RANGES_PATH, index=False)
    logger.info("Rangos macro: %d columnas (%.1f s)", len(columns), time.time() - t0)

    tables, daily_l1 = [], {}
    for split, scope in (("val", "validation"), ("test", "test")):
        evaluator = WrmsseEvaluator.from_artifact(scope=scope)
        for name, family, cfg, seed in _model_files(split):
            path = forecasts_dir / f"{name}.parquet"
            if not path.exists():
                logger.warning("Falta %s; se omite.", path.name)
                continue
            t1 = time.time()
            frame = pl.read_parquet(path)
            table, d1 = evaluate_forecast_bias(frame, evaluator)
            del frame
            table.insert(0, "seed", seed if seed is not None else np.nan)
            table.insert(0, "config", cfg)
            table.insert(0, "family", family)
            table.insert(0, "split", split)
            table.insert(0, "model", name)
            tables.append(table)
            daily_l1[(family, cfg, split)] = d1
            logger.info("  %s (%.1f s)", name, time.time() - t1)
    bias = pd.concat(tables, ignore_index=True)
    # Orden determinista: el group_by paralelo no garantiza el de las filas.
    bias = (
        bias.assign(_w=bias["window"].astype(str))
        .sort_values(["model", "level", "_w"], kind="stable")
        .drop(columns="_w")
        .reset_index(drop=True)
    )
    bias.to_csv(BIAS_PATH, index=False)

    shift = monthly_shift(daily, columns)
    links = {}
    for family in ("tft_ensemble", "lgbm_tweedie"):
        parts = [
            (daily_l1[(family, "A", sp)], daily_l1[(family, "B", sp)])
            for sp in ("val", "test")
            if (family, "A", sp) in daily_l1 and (family, "B", sp) in daily_l1
        ]
        if parts:
            links[family] = monthly_link(
                shift,
                pl.concat([p[0] for p in parts]),
                pl.concat([p[1] for p in parts]),
            )

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit_hash(),
        "granularity": "diaria, macro tras apply_macro_model_lag (D-15, 2 meses)",
        "periods": PERIODS,
        "n_macro_columns": len(columns),
        "n_outside_train_any_day": {
            p: n_columns_outside(stats, p) for p in ("val", "test")
        },
        "n_outside_train_majority_days": {
            p: n_columns_outside(stats, p, 0.5) for p in ("val", "test")
        },
        "n_abs_z_mean_gt_1": {
            p: int((stats[stats["period"] == p]["z_mean_vs_train"].abs() > 1).sum())
            for p in ("val", "test")
        },
        "top_shifted": {
            p: rank_shifted(stats, p)[
                [
                    "column",
                    "z_mean_vs_train",
                    "mean_pctile_in_train",
                    "frac_outside_train",
                ]
            ].to_dict("records")
            for p in ("val", "test")
        },
        "bias_rel_by_level": {
            f"{fam}_{cfg}_{sp}": _model_mean(bias, fam, cfg, sp, "bias_rel")
            for fam in ("tft_ensemble", "lgbm_tweedie")
            for cfg in _CONFIGS
            for sp in ("val", "test")
        },
        "bias2_mse_share_by_level": {
            f"{fam}_{cfg}_{sp}": _model_mean(bias, fam, cfg, sp, "bias2_mse_share")
            for fam in ("tft_ensemble", "lgbm_tweedie")
            for cfg in _CONFIGS
            for sp in ("val", "test")
        },
        "monthly_link_exploratory": links,
        "notes": [
            "H-19: lgbm_B_tweedie_val es el reentrenamiento de shap-analysis.",
            "El vínculo mensual es exploratorio (n pequeño, sin causalidad).",
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    logger.info("Listo en %.1f s: %s", time.time() - t0, SUMMARY_PATH)
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI: `python -m src.evaluation.macro_shift [--force]`."""
    parser = argparse.ArgumentParser(
        description="Diagnóstico de desplazamiento macro y sesgo por nivel (H-22)."
    )
    parser.add_argument("--force", action="store_true", help="recalcula las salidas")
    parser.add_argument("--forecasts-dir", type=Path, default=FORECASTS_DIR)
    args = parser.parse_args(argv)
    try:
        run(force=args.force, forecasts_dir=args.forecasts_dir)
    except (MacroShiftError, FileNotFoundError) as exc:
        logger.error(str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
