"""
Tests del WRMSSE/RMSSE desde cero (`src/evaluation/metrics.py`), Sprint S3 —
Fase 1. El archivo más importante del sprint: es la métrica con la que se
leerán todas las comparaciones de modelos de S3-S6, así que cada test aquí
existe para descartar una forma CONCRETA en la que una implementación
incorrecta podría, sin embargo, pasar una suite descuidada.

Arquetipos cubiertos (todos con datos SINTÉTICOS, nunca el artefacto real):

1. Forma cerrada (`TestClosedForm`): `y(t) = t` da escala exactamente 1.0;
   un pronóstico constante tiene un RMSSE con valor analítico verificable a
   mano.
2. Pronóstico perfecto -> WRMSSE = 0 (`TestPerfectForecast`).
3. Invarianza de escala (`TestScaleInvariance`): multiplicar una serie y su
   pronóstico por una constante no cambia su RMSSE.
4. Pesos (`TestWeights`): `sum(w) == 1` por nivel; los 12 niveles
   contribuyen 1/12 cada uno al WRMSSE global sin importar cuántas series
   tenga cada uno; precio o ventas en cero dan peso 0.
5. El discriminante del recorte inicial (`TestInitialTrimDiscriminant`, la
   sección más importante del archivo): recortar desde la primera venta NO
   NULA da una escala distinta de no recortar, y distinta de recortar desde
   la primera `sell_price` no nula (la definición, incorrecta, que documenta
   `is_active` — ver el docstring de `src/evaluation/metrics.py`, Gotcha 2).
6. Regresión del desbordamiento Int16 (`TestInt16OverflowRegression`, Gotcha
   1 del módulo): un salto 0 -> 400 en `pl.Int16` debe dar escala positiva y
   correcta.
7. Guard anti-fuga (`TestAntiLeakGuard`).
8. Cross-check independiente (`TestIndependentCrossCheck`): un WRMSSE
   recalculado con pandas puro, sin tocar el módulo, sobre un M5 miniatura.
9. Integridad del artefacto persistido (`TestVerifyWeightsIntegrity`).

`tests/test_hierarchy.py` cubre la jerarquía en sí (conteos, `series_id`,
`verify_hierarchy`); este archivo asume que esa base es correcta y se
concentra en la aritmética de la métrica.
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.evaluation.hierarchy import LEVEL_KEYS
from src.evaluation.metrics import (
    MetricError,
    WrmsseEvaluator,
    assert_scales_use_only_train,
    compute_scales,
    compute_weights,
    load_weights,
    print_summary,
    rmsse,
    save_weights,
    verify_weights_integrity,
    wrmsse,
    wrmsse_by_level,
)

# ─── Identidad de una única serie hoja (tests de forma cerrada) ────────────────
_LEAF = dict(
    item_id="ITEM_X", store_id="S1", state_id="CA", cat_id="FOODS", dept_id="FOODS_1"
)
_START = date(2011, 1, 29)


def _single_series_bottom(
    sales: list[float], sell_price: float = 2.0, start: date = _START
) -> pl.DataFrame:
    """Frame hoja de UNA sola serie: útil para tests con forma cerrada, donde
    los 12 niveles colapsan a la misma serie y no hay nada que agregar."""
    n = len(sales)
    dates = [start + timedelta(days=i) for i in range(n)]
    return pl.DataFrame(
        {
            "item_id": [_LEAF["item_id"]] * n,
            "store_id": [_LEAF["store_id"]] * n,
            "state_id": [_LEAF["state_id"]] * n,
            "cat_id": [_LEAF["cat_id"]] * n,
            "dept_id": [_LEAF["dept_id"]] * n,
            "date": dates,
            "sales": sales,
            "sell_price": [sell_price] * n,
        }
    )


# ─── M5 miniatura reutilizable: 2 estados x 2 tiendas, 2 categorías x 2 ────────
# departamentos, 2 ítems/departamento -> 8 ítems x 4 tiendas = 32 series hoja.
_STATES = ("CA", "TX")
_STORES_BY_STATE = {"CA": ("CA_1", "CA_2"), "TX": ("TX_1", "TX_2")}
_CATS = ("FOODS", "HOBBIES")
_DEPTS_BY_CAT = {"FOODS": ("FOODS_1", "FOODS_2"), "HOBBIES": ("HOBBIES_1", "HOBBIES_2")}


def _mini_leaves() -> list[tuple[str, str, str, str, str]]:
    items = []
    for cat in _CATS:
        for dept in _DEPTS_BY_CAT[cat]:
            for i in range(1, 3):
                items.append((f"{dept}_{i:03d}", cat, dept))
    leaves = []
    for item_id, cat_id, dept_id in items:
        for state in _STATES:
            for store_id in _STORES_BY_STATE[state]:
                leaves.append((item_id, store_id, state, cat_id, dept_id))
    return leaves


def _mini_hierarchy_bottom(
    n_train_days: int = 40, seed: int = 42
) -> tuple[pl.DataFrame, date]:
    """32 series hoja con ventas Poisson deterministas (semilla fija) y
    precio constante > 0 — ninguna serie queda excluida por escala inválida,
    lo que mantiene comparables los tests que suman pesos/WRMSSE."""
    rng = np.random.default_rng(seed)
    start = _START
    rows = []
    for item_id, store_id, state_id, cat_id, dept_id in _mini_leaves():
        base = rng.integers(3, 8)
        for d in range(n_train_days):
            dt = start + timedelta(days=d)
            sales = int(max(0, base + rng.integers(-2, 3)))
            rows.append((item_id, store_id, state_id, cat_id, dept_id, dt, sales, 2.5))
    bottom = pl.DataFrame(
        rows,
        schema=[
            "item_id",
            "store_id",
            "state_id",
            "cat_id",
            "dept_id",
            "date",
            "sales",
            "sell_price",
        ],
        orient="row",
    ).with_columns(pl.col("sales").cast(pl.Int32))
    train_end = start + timedelta(days=n_train_days - 1)
    return bottom, train_end


def _mini_hierarchy_forecast(
    bottom: pl.DataFrame, train_end: date, n_horizon: int = 4, seed: int = 7
) -> pl.DataFrame:
    """Horizonte sintético: continúa cada serie hoja con nuevas ventas
    Poisson y un pronóstico "razonable" (ventas + ruido pequeño)."""
    rng = np.random.default_rng(seed)
    leaves = (
        bottom.select(["item_id", "store_id", "state_id", "cat_id", "dept_id"])
        .unique()
        .rows()
    )
    rows = []
    for item_id, store_id, state_id, cat_id, dept_id in leaves:
        for d in range(n_horizon):
            dt = train_end + timedelta(days=d + 1)
            sales = int(max(0, 5 + rng.integers(-2, 3)))
            forecast = float(sales + rng.integers(-1, 2))
            rows.append(
                (item_id, store_id, state_id, cat_id, dept_id, dt, sales, forecast)
            )
    return pl.DataFrame(
        rows,
        schema=[
            "item_id",
            "store_id",
            "state_id",
            "cat_id",
            "dept_id",
            "date",
            "sales",
            "forecast",
        ],
        orient="row",
    ).with_columns(pl.col("sales").cast(pl.Int32), pl.col("forecast").cast(pl.Float64))


# ─── 1. Forma cerrada ───────────────────────────────────────────────────────────


class TestClosedForm:
    """Con `y(t) = t`, todo tiene forma cerrada: las diferencias sucesivas
    son siempre 1, así que la escala es exactamente 1.0 sin aproximación."""

    def test_ramp_series_gives_a_scale_of_exactly_one(self):
        # sales[0] = 0 (venta legítima en cero, no dato ausente): el recorte
        # a la primera venta NO NULA arranca en t=1 (valor 1), y de ahí en
        # adelante las diferencias sucesivas son constantes = 1.
        sales = list(range(50))  # 0, 1, 2, ..., 49
        bottom = _single_series_bottom([float(s) for s in sales])
        train_end = _START + timedelta(days=len(sales) - 1)

        scales = compute_scales(bottom, train_end=train_end.isoformat())
        for level in range(1, 13):
            scale = scales[level]["scale"].item()
            assert scale == pytest.approx(1.0), (
                f"Nivel {level}: con y(t)=t la escala debe ser exactamente 1.0 "
                f"(diferencias sucesivas siempre 1), se obtuvo {scale}."
            )

    def test_constant_forecast_rmsse_matches_the_hand_computed_value(self):
        """y_true = [100, 101, 102, 103], pronóstico constante = 100, escala
        = 1.0 (heredada de la rampa de entrenamiento). A mano:
        mse = mean([0, 1, 4, 9]) = 3.5 -> rmsse = sqrt(3.5)."""
        y_true = np.array([100.0, 101.0, 102.0, 103.0])
        y_pred = np.full(4, 100.0)
        result = rmsse(y_true, y_pred, scale=1.0)
        assert result == pytest.approx(math.sqrt(3.5))


# ─── 2. Pronóstico perfecto ─────────────────────────────────────────────────────


class TestPerfectForecast:
    def test_perfect_forecast_gives_wrmsse_zero(self):
        bottom, train_end = _mini_hierarchy_bottom()
        scales = compute_scales(bottom, train_end=train_end.isoformat())
        weights = compute_weights(bottom, train_end=train_end.isoformat())
        evaluator = WrmsseEvaluator(scales, weights)

        forecast_bottom = _mini_hierarchy_forecast(bottom, train_end)
        perfect = forecast_bottom.with_columns(
            pl.col("sales").cast(pl.Float64).alias("forecast")
        )
        result = evaluator.evaluate(perfect, value_col="sales", forecast_col="forecast")

        assert result["wrmsse"] == pytest.approx(0.0, abs=1e-9)
        assert all(
            v == pytest.approx(0.0, abs=1e-9)
            for v in result["wrmsse_by_level"].values()
        )


# ─── 3. Invarianza de escala ────────────────────────────────────────────────────


class TestScaleInvariance:
    def test_rmsse_is_invariant_to_a_common_multiplicative_rescaling(self):
        """Multiplicar la serie observada, el pronóstico Y la escala por
        k^2 (la escala, al ser una media de diferencias AL CUADRADO, escala
        por k^2 cuando la serie original escala por k) no debe cambiar el
        RMSSE: es exactamente la propiedad que el "scaled" del nombre
        promete — el error queda medido en unidades relativas a la propia
        volatilidad de la serie, no en las unidades originales."""
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 20, size=10).astype(np.float64)
        y_pred = y_true + rng.normal(scale=2.0, size=10)
        scale = 4.0

        original = rmsse(y_true, y_pred, scale)
        k = 100.0
        rescaled = rmsse(y_true * k, y_pred * k, scale * k**2)

        assert rescaled == pytest.approx(original)

    def test_compute_scales_itself_scales_quadratically_with_the_series(self):
        """La propiedad anterior solo es útil si `compute_scales` de verdad
        produce una escala que escala por k^2 cuando la serie se multiplica
        por k -- este test lo verifica sobre el pipeline real, no solo
        sobre la fórmula de `rmsse` en aislamiento."""
        base = [0.0, 3.0, 1.0, 4.0, 2.0, 5.0, 0.0, 6.0, 3.0, 7.0] * 4
        bottom = _single_series_bottom(base)
        train_end = _START + timedelta(days=len(base) - 1)
        scaled_bottom = _single_series_bottom([v * 100.0 for v in base])

        scale_original = compute_scales(bottom, train_end=train_end.isoformat())[12][
            "scale"
        ].item()
        scale_rescaled = compute_scales(scaled_bottom, train_end=train_end.isoformat())[
            12
        ]["scale"].item()

        assert scale_rescaled == pytest.approx(scale_original * 100.0**2)


# ─── 4. Pesos ───────────────────────────────────────────────────────────────────


class TestWeights:
    def test_weights_sum_to_one_within_every_level(self):
        bottom, train_end = _mini_hierarchy_bottom()
        weights = compute_weights(bottom, train_end=train_end.isoformat())
        for level in range(1, 13):
            total = weights[level]["weight"].sum()
            assert total == pytest.approx(1.0), f"Nivel {level}: sum(weight)={total}"

    def test_the_twelve_levels_contribute_equally_to_the_global_wrmsse(self):
        """Se construyen 12 niveles con UNA sola serie cada uno (peso
        trivial = 1) y un RMSSE por nivel EXACTAMENTE igual al número del
        nivel (1, 2, ..., 12): si el WRMSSE global ponderase por nº de
        series en vez de promediar 12 valores iguales, este test lo
        delataría incluso sin necesitar 30.490 series reales."""
        true_levels: dict[int, pl.DataFrame] = {}
        pred_levels: dict[int, pl.DataFrame] = {}
        scales: dict[int, pl.DataFrame] = {}
        weights: dict[int, pl.DataFrame] = {}
        for level in range(1, 13):
            sid = f"L{level}/only"
            # mse = level^2 con escala 1.0 -> rmsse = level.
            true_levels[level] = pl.DataFrame(
                {"series_id": [sid], "date": [_START], "sales": [float(level)]}
            )
            pred_levels[level] = pl.DataFrame(
                {"series_id": [sid], "date": [_START], "sales": [0.0]}
            )
            scales[level] = pl.DataFrame(
                {"series_id": [sid], "scale": [1.0], "n_obs": [10]}
            )
            weights[level] = pl.DataFrame({"series_id": [sid], "weight": [1.0]})

        by_level = wrmsse_by_level(true_levels, pred_levels, scales, weights)
        for level in range(1, 13):
            assert by_level[level] == pytest.approx(float(level))

        global_wrmsse = wrmsse(true_levels, pred_levels, scales, weights)
        assert global_wrmsse == pytest.approx(sum(range(1, 13)) / 12)

    def test_a_series_with_zero_price_receives_zero_weight(self):
        bottom, train_end = _mini_hierarchy_bottom()
        zero_priced = bottom.with_columns(
            pl.when(
                (pl.col("item_id") == "FOODS_1_001") & (pl.col("store_id") == "CA_1")
            )
            .then(0.0)
            .otherwise(pl.col("sell_price"))
            .alias("sell_price")
        )
        weights = compute_weights(zero_priced, train_end=train_end.isoformat())
        leaf_weight = (
            weights[12]
            .filter(pl.col("series_id") == "L12/FOODS_1_001__CA_1")["weight"]
            .item()
        )
        assert leaf_weight == pytest.approx(0.0)

    def test_a_series_with_zero_sales_receives_zero_weight(self):
        bottom, train_end = _mini_hierarchy_bottom()
        zero_sales = bottom.with_columns(
            pl.when(
                (pl.col("item_id") == "FOODS_1_001") & (pl.col("store_id") == "CA_1")
            )
            .then(0)
            .otherwise(pl.col("sales"))
            .alias("sales")
        )
        weights = compute_weights(zero_sales, train_end=train_end.isoformat())
        leaf_weight = (
            weights[12]
            .filter(pl.col("series_id") == "L12/FOODS_1_001__CA_1")["weight"]
            .item()
        )
        assert leaf_weight == pytest.approx(0.0)


# ─── 5. El discriminante del recorte inicial ───────────────────────────────────


class TestInitialTrimDiscriminant:
    """La sección más importante del archivo: sin este test, una
    implementación que usara todo el histórico (o que recortara desde
    `is_active`/`sell_price` en vez de desde la primera venta no nula)
    pasaría el resto de la suite igual de bien."""

    def test_trimming_to_the_first_nonzero_sale_changes_the_scale(self):
        """300 ceros iniciales + ventas reales: la escala CON recorte (solo
        el tramo activo) y SIN recorte (histórico completo, incluidos los
        300 ceros) deben ser distintas. Sin recortar, los ~300 diffs de
        0-0=0 diluyen la escala hacia abajo."""
        leading_zeros = [0.0] * 300
        active = [5.0, 0.0, 6.0, 2.0, 8.0, 1.0, 7.0, 3.0, 9.0, 4.0] * 3
        full_series = leading_zeros + active
        bottom = _single_series_bottom(full_series)
        train_end = _START + timedelta(days=len(full_series) - 1)

        scale_with_trim = compute_scales(bottom, train_end=train_end.isoformat())[12][
            "scale"
        ].item()

        # Escala "sin recorte" recalculada a mano: mean((Y_t - Y_{t-1})^2)
        # sobre TODA la serie, sin descartar los ceros iniciales.
        arr = np.array(full_series, dtype=np.float64)
        diffs_no_trim = np.diff(arr)
        scale_without_trim = float(np.mean(diffs_no_trim**2))

        assert scale_with_trim != pytest.approx(scale_without_trim)
        assert scale_without_trim < scale_with_trim, (
            "Sin recortar, los diffs 0-0=0 de los 300 días iniciales diluyen "
            "la media hacia abajo respecto de la escala oficial (recortada)."
        )

    def test_trimming_by_first_available_price_differs_from_the_official_criterion(
        self,
    ):
        """Gotcha 2 del módulo: recortar desde la primera `sell_price` no
        nula (el criterio, INCORRECTO, que documenta `is_active`) da una
        escala distinta de recortar desde la primera VENTA no nula (el
        criterio oficial que implementa `compute_scales`). Se construye una
        serie donde el precio está disponible desde el día 50 pero la
        primera venta real no ocurre hasta el día 300 -- exactamente el
        patrón medido sobre el artefacto real (19.537 series activan
        `is_active` antes de su primera venta)."""
        n = 350
        sales = [0.0] * n
        for i, v in enumerate([5.0, 0.0, 6.0, 2.0, 8.0, 1.0, 7.0, 3.0, 9.0, 4.0] * 3):
            sales[300 + i] = v
        sell_price = [None] * 50 + [2.5] * (n - 50)

        bottom = _single_series_bottom(sales)
        bottom = bottom.with_columns(pl.Series("sell_price", sell_price))
        train_end = _START + timedelta(days=n - 1)

        official_scale = compute_scales(bottom, train_end=train_end.isoformat())[12][
            "scale"
        ].item()

        # Estilo is_active: recorta desde la primera `sell_price` no nula
        # (día 50), NO desde la primera venta (día 300).
        price_arr = np.array(sell_price, dtype=object)
        first_priced_idx = next(i for i, p in enumerate(price_arr) if p is not None)
        sales_arr = np.array(sales, dtype=np.float64)
        trimmed_by_price = sales_arr[first_priced_idx:]
        is_active_style_scale = float(np.mean(np.diff(trimmed_by_price) ** 2))

        assert official_scale != pytest.approx(is_active_style_scale), (
            "Recortar por `is_active` (primera sell_price no nula, día 50) y "
            "por la primera venta no nula (día 300, criterio oficial) deben "
            "dar escalas distintas: son dos definiciones distintas del "
            "arranque de la serie."
        )


# ─── 6. Regresión del desbordamiento Int16 ─────────────────────────────────────


class TestInt16OverflowRegression:
    def test_a_jump_from_zero_to_four_hundred_gives_a_positive_correct_scale(self):
        """`sales` en `pl.Int16`, con un salto 0 -> 400 -> 0 -> 400 tras 300
        ceros iniciales (recortados). Sin castear a Float64 antes de restar
        y elevar al cuadrado, 400^2 = 160.000 desborda Int16 (rango
        [-32768, 32767]) y "da la vuelta" -- en este proyecto llegó a medirse
        una escala NEGATIVA (-43.96) por este bug exacto. Con el cast
        correcto, la escala debe ser exactamente 400^2 = 160.000 (forma
        cerrada: dos diferencias de magnitud 400, mean(400^2, 400^2) =
        160.000)."""
        leading_zeros = [0] * 300
        jump_pattern = [400, 0, 400]
        sales = leading_zeros + jump_pattern
        n = len(sales)

        bottom = pl.DataFrame(
            {
                "item_id": [_LEAF["item_id"]] * n,
                "store_id": [_LEAF["store_id"]] * n,
                "state_id": [_LEAF["state_id"]] * n,
                "cat_id": [_LEAF["cat_id"]] * n,
                "dept_id": [_LEAF["dept_id"]] * n,
                "date": [_START + timedelta(days=i) for i in range(n)],
                "sales": sales,
                "sell_price": [2.0] * n,
            }
        ).with_columns(pl.col("sales").cast(pl.Int16))
        train_end = _START + timedelta(days=n - 1)

        scale = compute_scales(bottom, train_end=train_end.isoformat())[12][
            "scale"
        ].item()

        assert scale > 0, (
            f"La escala dio {scale} (<=0): indica que el desbordamiento de "
            "Int16 no se evitó (falta el cast a Float64 antes de elevar al "
            "cuadrado)."
        )
        assert scale == pytest.approx(400.0**2)


# ─── 7. Guard anti-fuga ─────────────────────────────────────────────────────────


class TestAntiLeakGuard:
    def test_assert_scales_use_only_train_rejects_a_frame_reaching_past_train_end(
        self,
    ):
        """Corrupción inyectada: se añade una fila con fecha posterior a
        `train_end` a un frame por lo demás normal, imitando la corrupción
        de archivos de `tests/test_build_features.py` (escribir un valor
        indebido y verificar que el guard correspondiente lo atrapa)."""
        bottom, train_end = _mini_hierarchy_bottom(n_train_days=10)
        leaked_row = bottom.head(1).with_columns(
            (pl.col("date") + timedelta(days=365)).alias("date")
        )
        corrupted = pl.concat([bottom, leaked_row])

        with pytest.raises(MetricError):
            assert_scales_use_only_train(corrupted, train_end=train_end.isoformat())

    def test_assert_scales_use_only_train_accepts_a_frame_ending_exactly_at_train_end(
        self,
    ):
        bottom, train_end = _mini_hierarchy_bottom(n_train_days=10)
        assert_scales_use_only_train(
            bottom, train_end=train_end.isoformat()
        )  # no lanza


# ─── 8. Cross-check independiente (pandas puro) ────────────────────────────────


def _independent_wrmsse_reference(
    train_pdf: pd.DataFrame, forecast_pdf: pd.DataFrame, train_end: date
) -> tuple[float, dict[int, float]]:
    """Recalcula el WRMSSE con pandas puro, siguiendo la fórmula literal del
    docstring de `src/evaluation/metrics.py`, SIN importar nada del módulo
    bajo test. Sirve de cross-check independiente, análogo a cómo
    `test_macro_selection.py` valida su CCF contra
    `statsmodels.tsa.stattools.ccf`."""
    window_start = train_end - timedelta(days=27)
    window = train_pdf[
        (train_pdf["date"] >= window_start) & (train_pdf["date"] <= train_end)
    ].copy()
    window["dollars"] = window["sales"] * window["sell_price"].fillna(0.0)

    by_level: dict[int, float] = {}
    for level, keys in enumerate(LEVEL_KEYS, start=1):
        keys = list(keys)

        if keys:
            g_train = train_pdf.groupby(keys + ["date"], as_index=False)["sales"].sum()
            train_groups = g_train.groupby(keys)
        else:
            g_train = train_pdf.groupby(["date"], as_index=False)["sales"].sum()
            train_groups = [((), g_train)]

        scales_ind: dict = {}
        for key_vals, grp in train_groups:
            grp = grp.sort_values("date")
            s = grp["sales"].to_numpy(dtype=float)
            nz = np.nonzero(s)[0]
            if len(nz) == 0 or len(s[nz[0] :]) < 2:
                scales_ind[key_vals] = None
                continue
            trimmed = s[nz[0] :]
            scales_ind[key_vals] = float(np.mean(np.diff(trimmed) ** 2))

        if keys:
            g_w = window.groupby(keys, as_index=False)["dollars"].sum()
            total_dollars = g_w["dollars"].sum()
            weights_ind = {
                tuple(row[k] for k in keys): (
                    (row["dollars"] / total_dollars) if total_dollars else 0.0
                )
                for _, row in g_w.iterrows()
            }
        else:
            weights_ind = {(): 1.0}

        if keys:
            g_true = forecast_pdf.groupby(keys + ["date"], as_index=False)[
                "sales"
            ].sum()
            g_pred = forecast_pdf.groupby(keys + ["date"], as_index=False)[
                "forecast"
            ].sum()
            merged = g_true.merge(g_pred, on=keys + ["date"])
            series_groups = merged.groupby(keys)
        else:
            g_true = forecast_pdf.groupby(["date"], as_index=False)["sales"].sum()
            g_pred = forecast_pdf.groupby(["date"], as_index=False)["forecast"].sum()
            merged = g_true.merge(g_pred, on=["date"])
            series_groups = [((), merged)]

        level_total = 0.0
        for key_vals, grp in series_groups:
            mse = float(np.mean((grp["sales"] - grp["forecast"]) ** 2))
            scale = scales_ind.get(key_vals)
            if scale is None or scale <= 0:
                continue
            level_total += weights_ind.get(key_vals, 0.0) * math.sqrt(mse / scale)
        by_level[level] = level_total

    return float(np.mean(list(by_level.values()))), by_level


class TestIndependentCrossCheck:
    def test_module_wrmsse_matches_an_independent_pandas_recomputation(self):
        bottom, train_end = _mini_hierarchy_bottom(n_train_days=20, seed=123)
        forecast_bottom = _mini_hierarchy_forecast(
            bottom, train_end, n_horizon=4, seed=99
        )

        scales = compute_scales(bottom, train_end=train_end.isoformat())
        weights = compute_weights(bottom, train_end=train_end.isoformat())
        evaluator = WrmsseEvaluator(scales, weights)
        module_result = evaluator.evaluate(
            forecast_bottom, value_col="sales", forecast_col="forecast"
        )

        train_pdf = bottom.to_pandas()
        forecast_pdf = forecast_bottom.to_pandas()
        train_pdf["date"] = pd.to_datetime(train_pdf["date"]).dt.date
        forecast_pdf["date"] = pd.to_datetime(forecast_pdf["date"]).dt.date

        independent_wrmsse, independent_by_level = _independent_wrmsse_reference(
            train_pdf, forecast_pdf, train_end
        )

        assert module_result["wrmsse"] == pytest.approx(independent_wrmsse, rel=1e-6)
        for level in range(1, 13):
            assert module_result["wrmsse_by_level"][level] == pytest.approx(
                independent_by_level[level], rel=1e-6
            ), f"Nivel {level} diverge del cross-check independiente."


# ─── 9. Integridad del artefacto persistido ────────────────────────────────────


# `verify_weights_integrity` compara los conteos por nivel contra
# `LEVEL_EXPECTED_SERIES`, que son los del M5 OFICIAL COMPLETO (30.490
# hojas) -- no los de `_mini_hierarchy_bottom` (32 hojas), que sirve para el
# resto de tests de este archivo pero nunca haría pasar esta comprobación.
# Se construye aquí, igual que en `tests/test_hierarchy.py`, un índice
# SINTÉTICO con la misma forma exacta del M5 (misma distribución de tiendas
# por estado y de departamentos por categoría, 3.049 ítems cíclicos): cross
# join + Poisson vectorizado lo mantiene barato (~1,2 M filas, <1s).
_OFFICIAL_STORES_BY_STATE = {
    "CA": ("CA_1", "CA_2", "CA_3", "CA_4"),
    "TX": ("TX_1", "TX_2", "TX_3"),
    "WI": ("WI_1", "WI_2", "WI_3"),
}
_OFFICIAL_DEPTS_BY_CAT = {
    "FOODS": ("FOODS_1", "FOODS_2", "FOODS_3"),
    "HOBBIES": ("HOBBIES_1", "HOBBIES_2"),
    "HOUSEHOLD": ("HOUSEHOLD_1", "HOUSEHOLD_2"),
}
_OFFICIAL_N_ITEMS = 3_049


def _official_shaped_bottom(
    n_train_days: int = 40, seed: int = 42
) -> tuple[pl.DataFrame, date]:
    stores = [
        (store, state)
        for state, ss in _OFFICIAL_STORES_BY_STATE.items()
        for store in ss
    ]
    depts = [(dept, cat) for cat, ds in _OFFICIAL_DEPTS_BY_CAT.items() for dept in ds]
    items = [
        (f"ITEM_{i:04d}", *depts[i % len(depts)][::-1])
        for i in range(_OFFICIAL_N_ITEMS)
    ]
    rows = [
        (item_id, store_id, state_id, cat_id, dept_id)
        for item_id, cat_id, dept_id in items
        for store_id, state_id in stores
    ]
    index = pl.DataFrame(
        rows,
        schema=["item_id", "store_id", "state_id", "cat_id", "dept_id"],
        orient="row",
    )
    dates = [_START + timedelta(days=d) for d in range(n_train_days)]
    cross = index.join(pl.DataFrame({"date": dates}), how="cross")

    rng = np.random.default_rng(seed)
    sales = rng.poisson(4, size=cross.height).astype(np.int32)
    cross = cross.with_columns(
        pl.Series("sales", sales), pl.lit(2.5).alias("sell_price")
    )
    train_end = _START + timedelta(days=n_train_days - 1)
    return cross, train_end


def _well_formed_artifact(tmp_path: Path) -> Path:
    bottom, train_end = _official_shaped_bottom(n_train_days=40)
    scales = compute_scales(bottom, train_end=train_end.isoformat())
    weights = compute_weights(bottom, train_end=train_end.isoformat())
    path = tmp_path / "wrmsse_weights.parquet"
    save_weights(scales, weights, scope="validation", path=path)
    return path


class TestVerifyWeightsIntegrity:
    def test_passes_for_a_well_formed_artifact(self, tmp_path):
        path = _well_formed_artifact(tmp_path)
        assert verify_weights_integrity(path) is True

    def test_detects_weights_that_do_not_sum_to_one(self, tmp_path):
        path = _well_formed_artifact(tmp_path)
        df = load_weights(path)
        target = df.filter(pl.col("level") == 12).head(1)["series_id"].item()
        corrupted = df.with_columns(
            pl.when((pl.col("level") == 12) & (pl.col("series_id") == target))
            .then(pl.col("weight") + 0.5)
            .otherwise(pl.col("weight"))
            .alias("weight")
        )
        corrupted.write_parquet(path)

        assert verify_weights_integrity(path) is False

    def test_detects_a_negative_scale(self, tmp_path):
        path = _well_formed_artifact(tmp_path)
        df = load_weights(path)
        target = df.filter(pl.col("level") == 12).head(1)["series_id"].item()
        corrupted = df.with_columns(
            pl.when((pl.col("level") == 12) & (pl.col("series_id") == target))
            .then(-1.0)
            .otherwise(pl.col("scale"))
            .alias("scale")
        )
        corrupted.write_parquet(path)

        assert verify_weights_integrity(path) is False

    def test_detects_a_missing_level(self, tmp_path):
        path = _well_formed_artifact(tmp_path)
        df = load_weights(path)
        corrupted = df.filter(pl.col("level") != 7)
        corrupted.write_parquet(path)

        assert verify_weights_integrity(path) is False

    def test_detects_an_unknown_scope(self, tmp_path):
        path = _well_formed_artifact(tmp_path)
        df = load_weights(path)
        corrupted = df.with_columns(pl.lit("bogus_scope").alias("scope"))
        corrupted.write_parquet(path)

        assert verify_weights_integrity(path) is False

    def test_returns_false_when_the_file_is_missing(self, tmp_path):
        assert verify_weights_integrity(tmp_path / "does_not_exist.parquet") is False


# ─── Rutas de error y casos borde de la API ────────────────────────────────────


class TestErrorPaths:
    """Ramas de error que no aparecen en el camino feliz de los tests
    anteriores: columnas ausentes, un nivel entero sin dólares en la
    ventana de pesos, un horizonte no uniforme entre series, un forecast
    que referencia series sin escala/peso precomputado, persistencia
    incremental de `save_weights`, y `load_weights`/`from_artifact` sobre
    un artefacto ausente o incompleto."""

    def test_compute_scales_rejects_a_frame_missing_required_columns(self):
        bottom = _single_series_bottom([0.0, 1.0, 2.0]).drop("cat_id")
        with pytest.raises(MetricError):
            compute_scales(bottom, train_end=(_START + timedelta(days=2)).isoformat())

    def test_compute_weights_rejects_a_frame_missing_required_columns(self):
        bottom = _single_series_bottom([0.0, 1.0, 2.0]).drop("sell_price")
        with pytest.raises(MetricError):
            compute_weights(bottom, train_end=(_START + timedelta(days=2)).isoformat())

    def test_compute_weights_gives_zero_weight_when_the_whole_level_has_no_dollars(
        self,
    ):
        """Con una única serie de precio 0, el nivel ENTERO (no solo esa
        serie) no tiene ningún dólar en la ventana: la rama degenerada de
        `level_total == 0` debe devolver peso 0 sin dividir por cero."""
        bottom = _single_series_bottom([1.0] * 30, sell_price=0.0)
        train_end = _START + timedelta(days=29)
        weights = compute_weights(bottom, train_end=train_end.isoformat())
        for level in range(1, 13):
            assert weights[level]["weight"].item() == pytest.approx(0.0)

    def test_wrmsse_by_level_handles_an_empty_level_without_raising(self):
        empty_true = pl.DataFrame(
            {"series_id": [], "date": [], "sales": []},
            schema={"series_id": pl.Utf8, "date": pl.Date, "sales": pl.Float64},
        )
        empty_pred = empty_true.clone()
        empty_scale = pl.DataFrame(
            {"series_id": [], "scale": [], "n_obs": []},
            schema={"series_id": pl.Utf8, "scale": pl.Float64, "n_obs": pl.Int64},
        )
        empty_weight = pl.DataFrame(
            {"series_id": [], "weight": []},
            schema={"series_id": pl.Utf8, "weight": pl.Float64},
        )
        by_level = wrmsse_by_level(
            {1: empty_true}, {1: empty_pred}, {1: empty_scale}, {1: empty_weight}
        )
        assert by_level[1] == 0.0

    def test_wrmsse_by_level_rejects_a_non_uniform_horizon_across_series(self):
        """Una serie con 3 fechas y otra con 2 hace que el total de filas
        del nivel no sea divisible entre el nº de series: el horizonte no
        es uniforme y debe señalarse explícitamente en vez de calcular un
        RMSSE silenciosamente mal formado."""
        true_frame = pl.DataFrame(
            {
                "series_id": ["A", "A", "A", "B", "B"],
                "date": [
                    _START,
                    _START + timedelta(days=1),
                    _START + timedelta(days=2),
                    _START,
                    _START + timedelta(days=1),
                ],
                "sales": [1.0, 2.0, 3.0, 1.0, 2.0],
            }
        )
        pred_frame = true_frame.clone()
        scale_frame = pl.DataFrame(
            {"series_id": ["A", "B"], "scale": [1.0, 1.0], "n_obs": [10, 10]}
        )
        weight_frame = pl.DataFrame({"series_id": ["A", "B"], "weight": [0.5, 0.5]})

        with pytest.raises(MetricError):
            wrmsse_by_level(
                {1: true_frame}, {1: pred_frame}, {1: scale_frame}, {1: weight_frame}
            )

    def test_wrmsse_by_level_rejects_a_series_without_precomputed_scale_or_weight(
        self,
    ):
        """Si el forecast trae una serie que el `WrmsseEvaluator` nunca vio
        (p. ej. un scope o una jerarquía distintos), no debe calcularse un
        RMSSE con datos ausentes en silencio."""
        true_frame = pl.DataFrame(
            {"series_id": ["A"], "date": [_START], "sales": [1.0]}
        )
        pred_frame = true_frame.clone()
        scale_frame = pl.DataFrame(
            {"series_id": ["OTHER"], "scale": [1.0], "n_obs": [10]}
        )
        weight_frame = pl.DataFrame({"series_id": ["OTHER"], "weight": [1.0]})

        with pytest.raises(MetricError):
            wrmsse_by_level(
                {1: true_frame}, {1: pred_frame}, {1: scale_frame}, {1: weight_frame}
            )

    def test_save_weights_preserves_the_other_scope_on_a_second_call(self, tmp_path):
        bottom, train_end = _mini_hierarchy_bottom()
        scales = compute_scales(bottom, train_end=train_end.isoformat())
        weights = compute_weights(bottom, train_end=train_end.isoformat())
        path = tmp_path / "weights.parquet"

        save_weights(scales, weights, scope="validation", path=path)
        save_weights(scales, weights, scope="test", path=path)

        combined = load_weights(path)
        assert set(combined["scope"].unique().to_list()) == {"validation", "test"}

    def test_load_weights_raises_file_not_found_with_a_helpful_message(self, tmp_path):
        missing = tmp_path / "nope.parquet"
        with pytest.raises(FileNotFoundError, match="src.evaluation.metrics"):
            load_weights(missing)

    def test_from_artifact_raises_for_a_scope_absent_from_the_artifact(self, tmp_path):
        path = _well_formed_artifact(tmp_path)  # solo scope="validation"
        with pytest.raises(MetricError):
            WrmsseEvaluator.from_artifact(scope="test", path=path)

    def test_from_artifact_reconstructs_a_working_evaluator(self, tmp_path):
        """Camino feliz de `from_artifact`: reconstruir el evaluador desde
        el parquet persistido debe dar el MISMO resultado que construirlo
        directamente en memoria a partir de las mismas escalas/pesos."""
        bottom, train_end = _mini_hierarchy_bottom()
        scales = compute_scales(bottom, train_end=train_end.isoformat())
        weights = compute_weights(bottom, train_end=train_end.isoformat())
        path = tmp_path / "weights.parquet"
        save_weights(scales, weights, scope="validation", path=path)

        direct_evaluator = WrmsseEvaluator(scales, weights)
        loaded_evaluator = WrmsseEvaluator.from_artifact(scope="validation", path=path)

        forecast_bottom = _mini_hierarchy_forecast(bottom, train_end)
        direct_result = direct_evaluator.evaluate(
            forecast_bottom, forecast_col="forecast"
        )
        loaded_result = loaded_evaluator.evaluate(
            forecast_bottom, forecast_col="forecast"
        )

        assert loaded_result["wrmsse"] == pytest.approx(direct_result["wrmsse"])

    def test_verify_weights_integrity_detects_missing_columns(self, tmp_path):
        path = tmp_path / "malformed.parquet"
        pl.DataFrame({"scope": ["validation"], "level": [1]}).write_parquet(path)
        assert verify_weights_integrity(path) is False

    def test_a_level_where_every_series_has_an_invalid_scale_gets_all_zero_weights(
        self, caplog
    ):
        """Rama degenerada de `_zero_and_renormalize_invalid_scales`: si
        NINGUNA serie del nivel tiene escala válida, `remaining_sum` es 0 y
        no hay nada que renormalizar -- el nivel entero debe quedar con
        peso 0 (y no un NaN o una división por cero) y ser señalado con un
        WARNING desde `WrmsseEvaluator`."""
        scales = {
            1: pl.DataFrame(
                {"series_id": ["only"], "scale": [None], "n_obs": [0]},
                schema={"series_id": pl.Utf8, "scale": pl.Float64, "n_obs": pl.Int64},
            )
        }
        weights = {1: pl.DataFrame({"series_id": ["only"], "weight": [1.0]})}

        with caplog.at_level("WARNING"):
            evaluator = WrmsseEvaluator(scales, weights)

        assert evaluator.weights[1]["weight"].item() == pytest.approx(0.0)
        assert any("excluidas del WRMSSE" in r.message for r in caplog.records)

    def test_verify_weights_integrity_detects_a_null_weight(self, tmp_path):
        path = _well_formed_artifact(tmp_path)
        df = load_weights(path)
        target = df.filter(pl.col("level") == 12).head(1)["series_id"].item()
        corrupted = df.with_columns(
            pl.when((pl.col("level") == 12) & (pl.col("series_id") == target))
            .then(None)
            .otherwise(pl.col("weight"))
            .alias("weight")
        )
        corrupted.write_parquet(path)

        assert verify_weights_integrity(path) is False

    def test_print_summary_on_a_missing_artifact_does_not_raise(self, tmp_path, capsys):
        print_summary(tmp_path / "does_not_exist.parquet")
        assert "no existe" in capsys.readouterr().out

    def test_print_summary_reports_series_counts_and_exclusions(self, tmp_path, capsys):
        bottom, train_end = _mini_hierarchy_bottom(n_train_days=40)
        no_sales = bottom.with_columns(
            pl.when(
                (pl.col("item_id") == "FOODS_1_001") & (pl.col("store_id") == "CA_1")
            )
            .then(0)
            .otherwise(pl.col("sales"))
            .alias("sales")
        )
        scales = compute_scales(no_sales, train_end=train_end.isoformat())
        weights = compute_weights(no_sales, train_end=train_end.isoformat())
        path = tmp_path / "weights.parquet"
        save_weights(scales, weights, scope="validation", path=path)

        print_summary(path)
        out = capsys.readouterr().out

        assert "scope=validation" in out
        assert "L12" in out
        assert "excluidas=   1" in out  # la serie sin ventas queda excluida

    def test_save_weights_logs_a_warning_when_it_excludes_series(
        self, caplog, tmp_path
    ):
        bottom, train_end = _mini_hierarchy_bottom(n_train_days=40)
        # Una serie sin ninguna venta no nula en train: escala indefinida.
        no_sales = bottom.with_columns(
            pl.when(
                (pl.col("item_id") == "FOODS_1_001") & (pl.col("store_id") == "CA_1")
            )
            .then(0)
            .otherwise(pl.col("sales"))
            .alias("sales")
        )
        scales = compute_scales(no_sales, train_end=train_end.isoformat())
        weights = compute_weights(no_sales, train_end=train_end.isoformat())

        with caplog.at_level("WARNING"):
            save_weights(
                scales, weights, scope="validation", path=tmp_path / "weights.parquet"
            )

        assert any("excluidas del WRMSSE" in r.message for r in caplog.records)
