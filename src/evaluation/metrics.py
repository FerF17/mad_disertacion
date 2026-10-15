"""
WRMSSE/RMSSE desde cero (Sprint S3, Fase 1) — el núcleo de la disertación.

Este módulo implementa, literalmente y sin atajos, la métrica oficial de la
competencia M5 (Makridakis, Spiliotis & Assimakopoulos, 2022): el Weighted
Root Mean Squared Scaled Error sobre los 12 niveles de la jerarquía
(`src/evaluation/hierarchy.py`). Es el instrumento con el que se leerán TODAS
las comparaciones de modelos de los Sprints S3-S6 (LightGBM baseline, TFT_A/
B/C, el [GATE] de significancia). Un error aquí no se corrige "afinando el
modelo" más adelante: se hereda silenciosamente en cada tabla del Cap. 4.

    escala_i = mean( (Y_t − Y_{t−1})² )  para t en el periodo de entrenamiento,
               contando DESDE LA PRIMERA VENTA NO NULA de la serie i
    RMSSE_i  = sqrt( mean_{t en horizonte}( (Y_t − Ŷ_t)² ) / escala_i )
    w_i      = dólares de la serie i en los ÚLTIMOS 28 DÍAS del periodo de
               entrenamiento (sum de sales × sell_price), normalizados a 1
               dentro de su nivel
    WRMSSE   = (1/12) · Σ_{l=1..12} Σ_{i∈l} w_i · RMSSE_i

Gotcha 1 — desbordamiento de Int16 en la escala
--------------------------------------------------
`sales` es `pl.Int16` en `features_final` (ver `src/data/schemas.py`).
Calcular `(sales - sales.shift(1))**2` en aritmética Int16 DESBORDA
silenciosamente para diferencias absolutas > ~181 (√(2^15) ≈ 181): una
serie con un salto real de 0 a 400 produce un cuadrado que se sale del
rango de Int16 y "da la vuelta" (wraparound), y la escala agregada puede
terminar siendo NEGATIVA — se midió `min = −43.96` en una primera pasada
sobre el artefacto real. La corrección es mecánica pero obligatoria: TODA
columna de valor se castea a `pl.Float64` inmediatamente después de
agregarla a cada nivel (`compute_scales`), antes de restar y elevar al
cuadrado. `tests/test_metrics.py` incluye un test de regresión dedicado con
un salto 0 → 400 en `pl.Int16` que reproduce el bug si el cast se omite.

Gotcha 2 — `is_active` NO es el denominador oficial del WRMSSE
------------------------------------------------------------------
`docs/feature_catalog.md` y el docstring de `FLAG_SPECS` en
`src/features/registry.py` afirman que `is_active` "coincide con el
denominador oficial del WRMSSE del M5, que arranca en la primera venta
observada". Es INCORRECTO y este módulo no lo usa: `is_active` se deriva de
`sell_price` no nulo (marca cuándo el ítem tiene precio publicado en esa
tienda), no de la primera venta registrada. Medición sobre train
(2011-01-29 → 2014-12-31, 30.490 series): `is_active` coincide con el
primer `sell_price` no nulo en 29.584 series, pero coincide con la PRIMERA
VENTA no nula en solo 10.004 (32,8%). En 19.537 series (64%) `is_active` se
activa ANTES de la primera venta; nunca después. Sobre ESAS 19.537 series el
adelanto tiene mediana 3 días y media 3,97, con un máximo de 1.204; medido
sobre las 29.541 series con gap definido (es decir, incluyendo las que no
tienen adelanto), la media baja a 2,62 y la mediana a 2. Se distinguen las
dos cifras a propósito: son estadísticos condicionales e incondicionales de
la misma magnitud, y confundirlos al redactar el Cap. 4 atribuiría a un
subconjunto una media que corresponde al total. La escala de este módulo
se calcula recortando cada serie a partir de su primer `sales != 0` — NO
a partir de
`is_active` — precisamente para reproducir el denominador oficial del M5 en
vez de la aproximación (incorrecta) documentada en el catálogo de
features. `is_active` sigue siendo válido para su uso original (filtrar
filas de entrenamiento, decisión D-13): son dos preguntas distintas
("¿cuándo existía el ítem en esa tienda?" vs. "¿cuándo empezó a venderse?")
que conviene no confundir aunque compartan un nombre parecido de columna.

Alcance temporal de escala y pesos: dos scopes, un solo artefacto
---------------------------------------------------------------------
La escala y los pesos dependen del periodo que se declare como "train": los
runs de validación de S3 los calculan sobre `M5_DAY_ONE → M5_TRAIN_END`
(2014-12-31); la evaluación final de S4+ sobre test los recalcula sobre
`M5_DAY_ONE → M5_VAL_END` (2015-12-31), incorporando el año de validación
al entrenamiento efectivo antes de medir contra el test set oculto. Ambos
scopes se derivan del MISMO `features_final/` con dos valores de
`train_end` y se persisten juntos en `results/wrmsse_weights.parquet` bajo
una columna `scope` (`"validation"` / `"test"`), para que ningún sprint
posterior tenga que re-derivar escalas ni pesos — solo leer el artefacto
con el `scope` que corresponda (`WrmsseEvaluator.from_artifact`).

Series sin escala válida: excluidas, nunca rellenadas
----------------------------------------------------------
Una serie sin ninguna venta no nula en el periodo de entrenamiento (949 de
30.490 en el artefacto real), o con menos de 2 observaciones tras el
recorte a la primera venta, no tiene una escala definida (no hay ningún
`Y_t − Y_{t−1}` que calcular). Estas series reciben peso 0 y se EXCLUYEN
del WRMSSE — nunca se les asigna una escala de repuesto ni se las trata
como si tuvieran RMSSE=0, porque ninguna de las dos alternativas es
observada. El peso que le habría correspondido a una serie excluida se
redistribuye proporcionalmente entre el resto de series de su mismo nivel,
de modo que Σw siga siendo exactamente 1 por nivel incluso después de la
exclusión (ver `_zero_and_renormalize_invalid_scales`). El conteo de
excluidas se registra con `WARNING` y se conserva en el artefacto
persistido (columna `excluded`), nunca se silencia.

Uso desde CLI:
    python -m src.evaluation.metrics               # construye validation + test
    python -m src.evaluation.metrics --dev          # sobre features_final_dev
    python -m src.evaluation.metrics --check-only   # verifica el artefacto existente
    python -m src.evaluation.metrics --force        # recalcula aunque ya exista
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from src.config import (
    FEATURES_FINAL_DEV_DIR,
    FEATURES_FINAL_DIR,
    M5_DAY_ONE,
    M5_N_HIERARCHICAL_LEVELS,
    M5_TRAIN_END,
    M5_VAL_END,
    WRMSSE_WEIGHTS_PATH,
)
from src.evaluation.hierarchy import LEVEL_EXPECTED_SERIES, aggregate_to_levels

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
# Ventana de pesos: dólares de los últimos 28 días del periodo de
# entrenamiento (especificación oficial del M5).
_DEFAULT_WINDOW_DAYS = 28

# Columnas mínimas que debe traer `bottom` para compute_scales/compute_weights.
_BOTTOM_COLUMNS = (
    "item_id",
    "store_id",
    "state_id",
    "cat_id",
    "dept_id",
    "date",
    "sales",
    "sell_price",
)

# Únicos scopes que persiste `save_weights` (ver docstring del módulo,
# "Alcance temporal de escala y pesos"). `verify_weights_integrity` rechaza
# cualquier otro valor: un `scope` desconocido en el artefacto indicaría una
# escritura manual o un bug en `build_wrmsse_artifact`, nunca un caso de uso
# legítimo — S4/S5 solo esperan encontrar estos dos.
_VALID_SCOPES = ("validation", "test")


class MetricError(RuntimeError):
    """Error de cómputo de la métrica.

    Cubre columnas ausentes, fuga temporal, horizonte de pronóstico no
    uniforme entre series, o artefacto corrupto.
    """


# ─── Utilidades internas ────────────────────────────────────────────────────────


def _parse_date(value: str | date) -> date:
    """Normaliza `train_end`/fechas de config (str ISO o `date`) a `date`."""
    return value if isinstance(value, date) else date.fromisoformat(value)


def _require_columns(frame: pl.DataFrame, required: tuple[str, ...]) -> None:
    missing = set(required) - set(frame.columns)
    if missing:
        raise MetricError(
            f"Faltan columnas requeridas en `bottom`: {sorted(missing)}. "
            "¿Se ejecutó `make features`?"
        )


# ─── Guard anti-fuga ────────────────────────────────────────────────────────────


def assert_scales_use_only_train(
    bottom: pl.DataFrame, train_end: str = M5_TRAIN_END
) -> None:
    """Verifica que `bottom` no alcanza fechas posteriores a `train_end`.

    Igual que `assert_no_validation_leak` en `src/features/macro_selection.py`,
    la garantía se comprueba sobre el DATO recibido, no sobre la intención de
    quien llama. `compute_scales`/`compute_weights` filtran internamente a
    `date <= train_end` y llaman a este guard sobre el resultado ya filtrado
    como defensa en profundidad (un futuro refactor que rompiera el filtro —
    p. ej. un operador `<` cambiado por error, o una comparación de tipos que
    silenciosamente deja de filtrar— quedaría atrapado aquí en vez de colarse
    en la escala o el peso reportados). Se expone también como función
    pública porque es exactamente el mismo chequeo que un llamador externo
    querría hacer antes de invocar cualquier función de este módulo con un
    frame de procedencia dudosa.

    Args:
        bottom: frame a verificar (ya materializado; solo se mira `date`).
        train_end: última fecha admitida (inclusive).

    Raises:
        MetricError: si la fecha máxima observada supera `train_end`.
    """
    train_end_date = _parse_date(train_end)
    observed_max = bottom.select(pl.col("date").max()).item()
    if observed_max is not None and observed_max > train_end_date:
        raise MetricError(
            f"El frame recibido alcanza {observed_max}, posterior a "
            f"train_end={train_end}. La escala y los pesos del WRMSSE no "
            "pueden calcularse viendo datos de validación/test."
        )


# ─── Escalas ────────────────────────────────────────────────────────────────────


def compute_scales(
    bottom: pl.DataFrame, train_end: str = M5_TRAIN_END
) -> dict[int, pl.DataFrame]:
    """Escala del denominador RMSSE por serie, en los 12 niveles del M5.

    `escala_i = mean((Y_t - Y_{t-1})^2)`, contando desde la PRIMERA VENTA NO
    NULA de la serie i (no desde `is_active` — ver el docstring del módulo,
    Gotcha 2: `is_active` coincide con esa definición en solo el 32,8% de
    las series). Toda columna de valor se castea a `pl.Float64` antes de
    restar y elevar al cuadrado (Gotcha 1: `sales` es `pl.Int16` y desborda
    silenciosamente en aritmética entera).

    Series sin ninguna venta no nula en `[M5_DAY_ONE, train_end]`, o con
    menos de 2 observaciones tras el recorte, no tienen escala definida:
    quedan con `scale=None` y `n_obs` reportado (0 o 1). Es responsabilidad
    de quien consuma este resultado (`save_weights`, `WrmsseEvaluator`)
    excluirlas del WRMSSE — esta función solo mide y reporta.

    Args:
        bottom: filas a nivel hoja con columnas de identidad, `date` y
            `sales` (al menos). Se filtra internamente a `date <= train_end`;
            NO hace falta que el llamador ya lo haya hecho.
        train_end: última fecha (inclusive) del periodo de entrenamiento.
            `M5_TRAIN_END` para el scope `"validation"`, `M5_VAL_END` para
            `"test"` (ver docstring del módulo).

    Returns:
        Diccionario `{nivel (1..12): DataFrame(series_id, scale, n_obs)}`.

    Raises:
        MetricError: si faltan columnas requeridas en `bottom`.
    """
    _require_columns(
        bottom,
        ("item_id", "store_id", "state_id", "cat_id", "dept_id", "date", "sales"),
    )
    train_end_date = _parse_date(train_end)
    train = bottom.filter(pl.col("date") <= train_end_date)
    assert_scales_use_only_train(train, train_end)

    levels = aggregate_to_levels(train, value_col="sales")

    scales: dict[int, pl.DataFrame] = {}
    for level, frame in levels.items():
        frame = frame.sort(["series_id", "date"]).with_columns(
            pl.col("sales").cast(pl.Float64)
        )
        all_ids = frame.select("series_id").unique()

        first_nonzero = (
            frame.filter(pl.col("sales") != 0)
            .group_by("series_id")
            .agg(pl.col("date").min().alias("first_nonzero_date"))
        )
        trimmed = frame.join(first_nonzero, on="series_id", how="inner").filter(
            pl.col("date") >= pl.col("first_nonzero_date")
        )
        diffs = trimmed.with_columns(
            (pl.col("sales") - pl.col("sales").shift(1).over("series_id")).alias(
                "_diff"
            )
        )
        agg = diffs.group_by("series_id").agg(
            (pl.col("_diff") ** 2).mean().alias("scale"),
            pl.col("sales").count().alias("n_obs"),
        )

        merged = all_ids.join(agg, on="series_id", how="left").with_columns(
            pl.col("n_obs").fill_null(0)
        )
        merged = merged.with_columns(
            pl.when(pl.col("n_obs") < 2)
            .then(None)
            .otherwise(pl.col("scale"))
            .alias("scale")
        )
        scales[level] = merged.select(["series_id", "scale", "n_obs"])

    return scales


# ─── Pesos ──────────────────────────────────────────────────────────────────────


def compute_weights(
    bottom: pl.DataFrame,
    train_end: str = M5_TRAIN_END,
    window_days: int = _DEFAULT_WINDOW_DAYS,
) -> dict[int, pl.DataFrame]:
    """Peso por serie (dólares en los últimos `window_days` de train), por nivel.

    `w_i = dolares_i / sum(dolares del nivel)`, con
    `dolares_i = sum(sales * sell_price)` sobre los últimos `window_days`
    días (inclusive) de `[M5_DAY_ONE, train_end]`. `sell_price` nulo (el
    ítem aún no existía en esa tienda) se trata como precio 0 — sin precio
    publicado no hay ingreso que atribuirle a esos días, que es exactamente
    el caso que `sell_price` nulo señala.

    Series con `sales=0` o `sell_price=0`/nulo durante toda la ventana
    reciben peso 0 (no indefinido: 0 dólares es una cantidad perfectamente
    válida, a diferencia de una escala sin observaciones).

    Args:
        bottom: filas a nivel hoja con columnas de identidad, `date`,
            `sales` y `sell_price`. Se filtra internamente a
            `date <= train_end`.
        train_end: última fecha (inclusive) del periodo de entrenamiento.
        window_days: longitud de la ventana de ponderación (28, oficial M5).

    Returns:
        Diccionario `{nivel (1..12): DataFrame(series_id, weight)}`, con
        `sum(weight) == 1` dentro de cada nivel (o `0` si, en un caso
        degenerado, el nivel entero no tiene dólares en la ventana).

    Raises:
        MetricError: si faltan columnas requeridas en `bottom`.
    """
    _require_columns(bottom, _BOTTOM_COLUMNS)
    train_end_date = _parse_date(train_end)
    train = bottom.filter(pl.col("date") <= train_end_date)
    assert_scales_use_only_train(train, train_end)

    window_start = train_end_date - timedelta(days=window_days - 1)
    windowed = train.filter(
        (pl.col("date") >= window_start) & (pl.col("date") <= train_end_date)
    ).with_columns(
        (
            pl.col("sales").cast(pl.Float64)
            * pl.col("sell_price").cast(pl.Float64).fill_null(0.0)
        ).alias("dollars")
    )

    levels = aggregate_to_levels(windowed, value_col="dollars")

    weights: dict[int, pl.DataFrame] = {}
    for level, frame in levels.items():
        totals = frame.group_by("series_id").agg(
            pl.col("dollars").sum().alias("total_dollars")
        )
        level_total = totals.select(pl.col("total_dollars").sum()).item()
        if not level_total:
            weights[level] = totals.with_columns(pl.lit(0.0).alias("weight")).select(
                ["series_id", "weight"]
            )
        else:
            weights[level] = totals.with_columns(
                (pl.col("total_dollars") / level_total).alias("weight")
            ).select(["series_id", "weight"])

    return weights


# ─── RMSSE / WRMSSE vectorizados ────────────────────────────────────────────────


def rmsse(
    y_true: np.ndarray, y_pred: np.ndarray, scale: np.ndarray | float
) -> np.ndarray:
    """RMSSE vectorizado: `sqrt(mean((y_true - y_pred)^2, eje horizonte) / scale)`.

    Args:
        y_true: valores observados, forma `(horizonte,)` para una sola serie
            o `(n_series, horizonte)` para un lote.
        y_pred: pronóstico, misma forma que `y_true`.
        scale: escala (denominador) por serie: escalar o `(n_series,)`,
            transmitido (broadcast) contra el resultado de `(n_series,)`.

    Returns:
        `np.ndarray` de forma `(n_series,)` (o escalar 0-d si la entrada era
        1D). Puede contener `NaN`/`inf` si `scale` es 0 o negativa — el
        llamador (`wrmsse_by_level`) es responsable de neutralizarlas antes
        de ponderar, porque esas series ya deben tener peso 0.
    """
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    mse = np.mean((y_true_arr - y_pred_arr) ** 2, axis=-1)
    scale_arr = np.asarray(scale, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(mse / scale_arr)


def series_contributions_by_level(
    true_levels: dict[int, pl.DataFrame],
    pred_levels: dict[int, pl.DataFrame],
    scales: dict[int, pl.DataFrame],
    weights: dict[int, pl.DataFrame],
    value_col: str = "sales",
) -> dict[int, pl.DataFrame]:
    """Contribución de cada serie al WRMSSE: `weight` y `rmsse` por nivel.

    Es el cuerpo de lo que antes vivía dentro de `wrmsse_by_level`, extraído
    para que el bootstrap pareado (`src/evaluation/bootstrap.py`, D-25) pueda
    remuestrear series sin reimplementar la métrica: el WRMSSE parcial de un
    nivel es exactamente `sum(weight * rmsse)` sobre este frame, así que
    `wrmsse_by_level` se reduce a esa suma y ambos caminos no pueden divergir.

    Alinea `true_levels`/`pred_levels` por `(series_id, date)`, reordena por
    serie y arma las matrices `(n_series, horizonte)` que consume `rmsse`
    (se asume el MISMO horizonte para todas las series de un nivel — el
    caso de uso normal, un solo origen de pronóstico a h=28). Las series sin
    escala válida (nula, cero o NaN) ya deben llegar con `weight=0` desde
    `scales`/`weights` (ver `_zero_and_renormalize_invalid_scales`); aun así
    se sustituye su escala por 1 antes de dividir, para que un peso 0
    multiplicado por un RMSSE indefinido (0 * NaN = NaN en IEEE 754) no
    contamine la suma ponderada del nivel.

    Args:
        true_levels: salida de `aggregate_to_levels(..., value_col=value_col)`
            sobre los valores observados.
        pred_levels: misma forma, sobre el pronóstico.
        scales: salida de `compute_scales` (o de un `WrmsseEvaluator`).
        weights: salida de `compute_weights`, ya ajustada por exclusiones.
        value_col: nombre de la columna de valor en `true_levels`/`pred_levels`
            (ambas comparten nombre; `pred_levels` se distingue por sufijo
            tras el join).

    Returns:
        `{nivel (1..12): DataFrame[series_id, weight, rmsse]}` con `weight`
        ya saneado (NaN -> 0) y `rmsse` ya con `nan_to_num`, en el orden en
        que aparecen las series tras ordenar por `(series_id, date)`. Un
        nivel sin series devuelve un frame vacío.

    Raises:
        MetricError: si el número de filas de un nivel no es múltiplo del
            número de series (horizonte no uniforme entre series).
    """
    result: dict[int, pl.DataFrame] = {}
    for level, true_frame in true_levels.items():
        pred_frame = pred_levels[level]
        merged = true_frame.join(
            pred_frame, on=["series_id", "date"], suffix="_pred"
        ).sort(["series_id", "date"])

        n_series = merged.select(pl.col("series_id").n_unique()).item()
        n_rows = merged.height
        if n_series == 0:
            result[level] = pl.DataFrame(
                schema={
                    "series_id": pl.String,
                    "weight": pl.Float64,
                    "rmsse": pl.Float64,
                }
            )
            continue
        if n_rows % n_series != 0:
            raise MetricError(
                f"Nivel {level}: el horizonte de pronóstico no es uniforme "
                "entre series (nº de filas no divisible entre nº de series). "
                "¿`forecast_bottom` cubre el mismo rango de fechas para todas "
                "las series?"
            )
        horizon = n_rows // n_series

        y_true_mat = (
            merged[value_col].cast(pl.Float64).to_numpy().reshape(n_series, horizon)
        )
        y_pred_mat = (
            merged[f"{value_col}_pred"]
            .cast(pl.Float64)
            .to_numpy()
            .reshape(n_series, horizon)
        )
        ordered_ids = merged.select("series_id").unique(maintain_order=True)
        order_index = ordered_ids.with_row_index("_order")

        sw = scales[level].join(weights[level], on="series_id", how="inner")
        sw_ordered = order_index.join(sw, on="series_id", how="left").sort("_order")

        if sw_ordered.select(pl.col("weight").is_null().any()).item():
            raise MetricError(
                f"Nivel {level}: hay serie(s) en el forecast sin escala/peso "
                "precomputado. ¿El `WrmsseEvaluator` corresponde al mismo "
                "scope y jerarquía que `forecast_bottom`?"
            )

        scale_arr = sw_ordered["scale"].to_numpy().astype(np.float64)
        weight_arr = sw_ordered["weight"].to_numpy().astype(np.float64)
        scale_safe = np.where(np.isnan(scale_arr) | (scale_arr <= 0), 1.0, scale_arr)
        weight_safe = np.nan_to_num(weight_arr, nan=0.0)

        series_rmsse = rmsse(y_true_mat, y_pred_mat, scale_safe)
        series_rmsse = np.nan_to_num(series_rmsse, nan=0.0, posinf=0.0, neginf=0.0)
        result[level] = pl.DataFrame(
            {
                "series_id": ordered_ids["series_id"],
                "weight": weight_safe,
                "rmsse": series_rmsse,
            }
        )

    return result


def wrmsse_by_level(
    true_levels: dict[int, pl.DataFrame],
    pred_levels: dict[int, pl.DataFrame],
    scales: dict[int, pl.DataFrame],
    weights: dict[int, pl.DataFrame],
    value_col: str = "sales",
) -> dict[int, float]:
    """WRMSSE parcial de cada uno de los 12 niveles (sin promediarlos).

    Es la suma `sum(weight * rmsse)` de `series_contributions_by_level`, que
    concentra el alineado, las validaciones y el saneamiento de escalas
    inválidas (ver su docstring).

    Returns:
        `{nivel (1..12): wrmsse_parcial_del_nivel}`.

    Raises:
        MetricError: ver `series_contributions_by_level`.
    """
    contributions = series_contributions_by_level(
        true_levels, pred_levels, scales, weights, value_col=value_col
    )
    return {
        level: float(np.sum(frame["weight"].to_numpy() * frame["rmsse"].to_numpy()))
        for level, frame in contributions.items()
    }


def wrmsse(
    true_levels: dict[int, pl.DataFrame],
    pred_levels: dict[int, pl.DataFrame],
    scales: dict[int, pl.DataFrame],
    weights: dict[int, pl.DataFrame],
    value_col: str = "sales",
) -> float:
    """WRMSSE global: media aritmética simple de los 12 WRMSSE por nivel.

    Los 12 niveles pesan lo mismo en el promedio final (1/12 cada uno),
    independientemente de cuántas series tenga cada uno — es la definición
    oficial del M5, deliberadamente distinta de ponderar por nº de series
    (eso sobre-representaría el nivel 12, con 30.490 series, frente al
    nivel 1, con una sola).
    """
    by_level = wrmsse_by_level(true_levels, pred_levels, scales, weights, value_col)
    return float(np.mean(list(by_level.values())))


# ─── Exclusión y renormalización de series sin escala válida ──────────────────


def _zero_and_renormalize_invalid_scales(
    merged: pl.DataFrame,
) -> tuple[pl.DataFrame, int]:
    """Fuerza peso 0 a series con escala nula/cero/NaN y renormaliza el resto.

    `merged` debe traer, al menos, `scale` y `weight`. Sin esta
    renormalización, excluir series bajaría la suma de pesos del nivel por
    debajo de 1 (las series excluidas ya tenían algo de peso dolarizado);
    redistribuir ese remanente proporcionalmente entre las series válidas es
    lo que mantiene la invariante `sum(weight) == 1` por nivel que
    `verify_weights_integrity` exige, sin inventar señal donde no la hay
    (cada serie válida sigue recibiendo una fracción proporcional a su peso
    original, no un reparto igualitario).

    Returns:
        `(frame_con_weight_ajustado_y_columna_excluded, n_series_excluidas)`.
    """
    invalid = (
        merged["scale"].is_null() | merged["scale"].is_nan() | (merged["scale"] <= 0)
    )
    n_excluded = int(invalid.sum())
    remaining_sum = merged.filter(~invalid)["weight"].sum()
    remaining_sum = 0.0 if remaining_sum is None else float(remaining_sum)

    if remaining_sum > 0:
        weight_expr = (
            pl.when(invalid).then(0.0).otherwise(pl.col("weight") / remaining_sum)
        )
    else:
        weight_expr = pl.lit(0.0)

    adjusted = merged.with_columns(
        weight_expr.alias("weight"), invalid.alias("excluded")
    )
    return adjusted, n_excluded


# ─── Evaluador precomputado ─────────────────────────────────────────────────────


class WrmsseEvaluator:
    """Precomputa escalas y pesos una sola vez; evalúa forecasts repetidamente.

    El sprint hace del orden de una decena de evaluaciones (baseline vs.
    configuraciones A/B/C, con y sin macro): recalcular escalas y pesos en
    cada una releería y reagregaría el feature store completo por nada, ya
    que ninguno de los dos depende del pronóstico. `WrmsseEvaluator` separa
    ese trabajo (caro, una sola vez en `__init__`/`from_artifact`) de
    `evaluate` (barato: solo agrega el forecast recibido a los 12 niveles y
    calcula RMSSE).
    """

    def __init__(
        self, scales: dict[int, pl.DataFrame], weights: dict[int, pl.DataFrame]
    ) -> None:
        self.scales: dict[int, pl.DataFrame] = {}
        self.weights: dict[int, pl.DataFrame] = {}
        for level in scales:
            merged = weights[level].join(scales[level], on="series_id", how="inner")
            adjusted, n_excluded = _zero_and_renormalize_invalid_scales(merged)
            if n_excluded:
                logger.warning(
                    "  Nivel L%d: %d serie(s) excluidas del WRMSSE por escala "
                    "nula/cero/NaN (peso forzado a 0 y renormalizado).",
                    level,
                    n_excluded,
                )
            self.scales[level] = adjusted.select(["series_id", "scale", "n_obs"])
            self.weights[level] = adjusted.select(["series_id", "weight"])

    @classmethod
    def from_artifact(
        cls, scope: str = "validation", path: Path = WRMSSE_WEIGHTS_PATH
    ) -> "WrmsseEvaluator":
        """Reconstruye el evaluador desde `results/wrmsse_weights.parquet`.

        El artefacto YA trae el peso ajustado por exclusión (lo aplicó
        `save_weights`); reaplicar `_zero_and_renormalize_invalid_scales` en
        `__init__` sobre esos datos es idempotente (nada cambia) y evita que
        este constructor tenga una rama de código distinta a la del
        constructor directo.

        Args:
            scope: `"validation"` (default, S3) o `"test"` (S4+).
            path: ruta del artefacto persistido.

        Raises:
            MetricError: si el `scope` pedido no tiene filas en el artefacto.
        """
        payload = load_weights(path)
        scoped = payload.filter(pl.col("scope") == scope)
        if scoped.height == 0:
            raise MetricError(
                f"No hay filas para scope={scope!r} en {path}. Scopes "
                f"disponibles: {sorted(payload['scope'].unique().to_list())}."
            )
        scales = {
            level: scoped.filter(pl.col("level") == level).select(
                ["series_id", "scale", "n_obs"]
            )
            for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1)
        }
        weights = {
            level: scoped.filter(pl.col("level") == level).select(
                ["series_id", "weight"]
            )
            for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1)
        }
        return cls(scales, weights)

    def _levels_for(
        self, forecast_bottom: pl.DataFrame, value_col: str, forecast_col: str
    ) -> tuple[dict[int, pl.DataFrame], dict[int, pl.DataFrame]]:
        """Agrega observado y pronóstico a los 12 niveles (lógica compartida)."""
        true_levels = aggregate_to_levels(forecast_bottom, value_col=value_col)
        pred_levels = aggregate_to_levels(forecast_bottom, value_col=forecast_col)
        # `aggregate_to_levels` no sabe distinguir "observado" de
        # "pronosticado": se llama dos veces, una por columna, y
        # `wrmsse_by_level` las une por (series_id, date) con sufijo.
        pred_levels = {
            level: frame.rename({forecast_col: value_col})
            for level, frame in pred_levels.items()
        }
        return true_levels, pred_levels

    def evaluate(
        self,
        forecast_bottom: pl.DataFrame,
        value_col: str = "sales",
        forecast_col: str = "forecast",
    ) -> dict:
        """Evalúa un pronóstico a nivel hoja contra las escalas/pesos precomputados.

        Args:
            forecast_bottom: filas a nivel hoja con columnas de identidad,
                `date`, `value_col` (observado) y `forecast_col`
                (pronosticado). Debe cubrir el mismo horizonte para todas
                las series hoja.
            value_col: columna de valor observado (`"sales"` por defecto).
            forecast_col: columna de valor pronosticado.

        Returns:
            `{"wrmsse": float, "wrmsse_by_level": {nivel: float}}`.
        """
        true_levels, pred_levels = self._levels_for(
            forecast_bottom, value_col, forecast_col
        )
        by_level = wrmsse_by_level(
            true_levels, pred_levels, self.scales, self.weights, value_col=value_col
        )
        return {
            "wrmsse": float(np.mean(list(by_level.values()))),
            "wrmsse_by_level": by_level,
        }

    def evaluate_series(
        self,
        forecast_bottom: pl.DataFrame,
        value_col: str = "sales",
        forecast_col: str = "forecast",
    ) -> dict[int, pl.DataFrame]:
        """Como `evaluate`, pero devuelve la contribución por serie y nivel.

        Returns:
            `{nivel: DataFrame[series_id, weight, rmsse]}` (ver
            `series_contributions_by_level`). Insumo del bootstrap pareado.
        """
        true_levels, pred_levels = self._levels_for(
            forecast_bottom, value_col, forecast_col
        )
        return series_contributions_by_level(
            true_levels, pred_levels, self.scales, self.weights, value_col=value_col
        )


# ─── Persistencia ──────────────────────────────────────────────────────────────


def save_weights(
    scales: dict[int, pl.DataFrame],
    weights: dict[int, pl.DataFrame],
    scope: str,
    path: Path = WRMSSE_WEIGHTS_PATH,
) -> None:
    """Guarda las escalas + pesos (ya ajustados por exclusión) de un `scope`.

    Si `path` ya existe, se reemplazan solo las filas del `scope` recibido
    (se preservan las del otro scope) — así `build_wrmsse_artifact` puede
    construir `"validation"` y `"test"` con dos llamadas independientes sin
    que la segunda pise a la primera.
    """
    frames = []
    total_excluded = 0
    for level in sorted(scales):
        merged = weights[level].join(scales[level], on="series_id", how="inner")
        adjusted, n_excluded = _zero_and_renormalize_invalid_scales(merged)
        total_excluded += n_excluded
        adjusted = adjusted.with_columns(
            pl.lit(level).alias("level"), pl.lit(scope).alias("scope")
        )
        frames.append(
            adjusted.select(
                ["scope", "level", "series_id", "scale", "n_obs", "weight", "excluded"]
            )
        )

    if total_excluded:
        logger.warning(
            "  scope=%s: %d serie(s) con escala nula/cero/NaN excluidas del "
            "WRMSSE (peso forzado a 0 y renormalizado dentro de su nivel).",
            scope,
            total_excluded,
        )

    combined = pl.concat(frames)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = pl.read_parquet(path).filter(pl.col("scope") != scope)
        combined = pl.concat([existing, combined])
    combined.write_parquet(path, compression="snappy")


def load_weights(path: Path = WRMSSE_WEIGHTS_PATH) -> pl.DataFrame:
    """Carga el artefacto de escalas + pesos desde parquet.

    Raises:
        FileNotFoundError: con el comando a ejecutar en el mensaje.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Ejecutar: python -m src.evaluation.metrics"
        )
    return pl.read_parquet(path)


def build_wrmsse_artifact(
    base_dir: Path = FEATURES_FINAL_DIR, path: Path = WRMSSE_WEIGHTS_PATH
) -> bool:
    """Construye ambos scopes (`"validation"`, `"test"`) desde `features_final/`.

    `"validation"` usa `train_end=M5_TRAIN_END`; `"test"` usa
    `train_end=M5_VAL_END` (ver docstring del módulo, "Alcance temporal de
    escala y pesos"). Ambos se calculan sobre el MISMO `bottom` leído una
    sola vez (`base_dir` completo hasta `M5_VAL_END`), variando solo el
    filtro de fecha aplicado internamente por `compute_scales`/
    `compute_weights` — evita leer el feature store dos veces.

    Returns:
        `True` si, tras persistir, `verify_weights_integrity(path)` pasa.
    """
    from src.features.build_features import load_features_final

    train_end_max = _parse_date(M5_VAL_END)
    years = list(range(_parse_date(M5_DAY_ONE).year, train_end_max.year + 1))
    lazy = load_features_final(years=years, base_dir=base_dir)
    bottom = (
        lazy.select(list(_BOTTOM_COLUMNS))
        .filter(pl.col("date") <= train_end_max)
        .collect()
    )

    for scope, train_end in (("validation", M5_TRAIN_END), ("test", M5_VAL_END)):
        scales = compute_scales(bottom, train_end=train_end)
        weights = compute_weights(bottom, train_end=train_end)
        save_weights(scales, weights, scope=scope, path=path)
        logger.info("  scope=%s: escalas y pesos calculados y guardados.", scope)

    return verify_weights_integrity(path)


def verify_weights_integrity(path: Path = WRMSSE_WEIGHTS_PATH) -> bool:
    """Verifica el artefacto de escalas + pesos ya escrito en disco.

    Comprueba: que cada `scope` presente esté en `_VALID_SCOPES` (`"validation"`
    o `"test"` — cualquier otro valor indica una escritura manual o un bug en
    `build_wrmsse_artifact`), y, por cada combinación `(scope, nivel)`: el
    conteo exacto de series contra `LEVEL_EXPECTED_SERIES`, `sum(weight) ≈ 1`
    (tolerancia `1e-6`, ver `_zero_and_renormalize_invalid_scales`), ninguna
    escala negativa, y ningún peso nulo/NaN.

    Returns:
        `True` si todas las comprobaciones pasan.
    """
    if not path.exists():
        logger.error(
            "  ✗ No existe %s. Ejecutar: python -m src.evaluation.metrics", path
        )
        return False

    df = pl.read_parquet(path)
    required_cols = {
        "scope",
        "level",
        "series_id",
        "scale",
        "n_obs",
        "weight",
        "excluded",
    }
    missing = required_cols - set(df.columns)
    if missing:
        logger.error("  ✗ Faltan columnas en el artefacto: %s", sorted(missing))
        return False

    ok = True
    unknown_scopes = sorted(set(df["scope"].unique().to_list()) - set(_VALID_SCOPES))
    if unknown_scopes:
        logger.error(
            "  ✗ scope(s) desconocido(s) en el artefacto: %s (válidos: %s).",
            unknown_scopes,
            _VALID_SCOPES,
        )
        ok = False

    for scope in sorted(df["scope"].unique().to_list()):
        scope_df = df.filter(pl.col("scope") == scope)
        for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1):
            level_df = scope_df.filter(pl.col("level") == level)
            n = level_df.height
            expected = LEVEL_EXPECTED_SERIES[level - 1]
            if n != expected:
                logger.error(
                    "  ✗ scope=%s nivel L%d: %d series (se esperaban %d).",
                    scope,
                    level,
                    n,
                    expected,
                )
                ok = False

            total_weight = level_df["weight"].sum()
            total_weight = 0.0 if total_weight is None else float(total_weight)
            if not math.isclose(total_weight, 1.0, abs_tol=1e-6):
                logger.error(
                    "  ✗ scope=%s nivel L%d: sum(weight)=%.8f (se esperaba 1.0).",
                    scope,
                    level,
                    total_weight,
                )
                ok = False

            n_negative_scale = level_df.filter(
                pl.col("scale").is_not_null() & (pl.col("scale") < 0)
            ).height
            if n_negative_scale:
                logger.error(
                    "  ✗ scope=%s nivel L%d: %d escala(s) negativa(s).",
                    scope,
                    level,
                    n_negative_scale,
                )
                ok = False

            n_bad_weight = level_df.filter(
                pl.col("weight").is_null() | pl.col("weight").is_nan()
            ).height
            if n_bad_weight:
                logger.error(
                    "  ✗ scope=%s nivel L%d: %d peso(s) nulo(s)/NaN.",
                    scope,
                    level,
                    n_bad_weight,
                )
                ok = False

    if ok:
        n_scopes = df["scope"].n_unique()
        logger.info(
            "  ✓ Artefacto íntegro: %d filas, %d scope(s).", df.height, n_scopes
        )
    return ok


# ─── Resumen legible ────────────────────────────────────────────────────────────


def print_summary(path: Path = WRMSSE_WEIGHTS_PATH) -> None:
    """Imprime, por scope y nivel: nº de series, excluidas y escala mediana."""
    if not path.exists():
        print(f"  {path} no existe.")
        return

    df = pl.read_parquet(path)
    for scope in sorted(df["scope"].unique().to_list()):
        scope_df = df.filter(pl.col("scope") == scope)
        print(f"\n  scope={scope}")
        for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1):
            level_df = scope_df.filter(pl.col("level") == level)
            n = level_df.height
            n_excluded = level_df.filter(pl.col("excluded")).height
            scale_median = level_df["scale"].median()
            scale_str = "n/a" if scale_median is None else f"{scale_median:.4f}"
            print(
                f"    L{level:2d}: {n:6d} series | excluidas={n_excluded:4d} | "
                f"escala mediana={scale_str}"
            )


# ─── CLI ────────────────────────────────────────────────────────────────────────


def main() -> None:
    """Construye o verifica el artefacto de escalas + pesos del WRMSSE.

    Opera sobre el feature store real, no sobre datos sintéticos.
    """
    parser = argparse.ArgumentParser(
        description="Construye el artefacto de escalas + pesos del WRMSSE (S3)."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="solo verifica la integridad del artefacto ya existente",
    )
    parser.add_argument(
        "--force", action="store_true", help="recalcula aunque el artefacto ya exista"
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="usa el feature store de desarrollo (FOODS_3) en vez del completo",
    )
    args = parser.parse_args()

    if args.check_only:
        ok = verify_weights_integrity()
        sys.exit(0 if ok else 1)

    if WRMSSE_WEIGHTS_PATH.exists() and not args.force:
        logger.info("%s ya existe. Usar --force para recalcular.", WRMSSE_WEIGHTS_PATH)
        print_summary()
        sys.exit(0)

    base_dir = FEATURES_FINAL_DEV_DIR if args.dev else FEATURES_FINAL_DIR
    try:
        ok = build_wrmsse_artifact(base_dir=base_dir)
    except (MetricError, FileNotFoundError) as exc:
        logger.error(str(exc))
        sys.exit(1)

    print_summary()
    logger.info("Artefacto guardado en %s", WRMSSE_WEIGHTS_PATH)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
