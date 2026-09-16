"""
Selección de covariables macro por información mutua (MI) + CCF (Sprint S2).

Este módulo resuelve el segundo de los dos vectores de fuga de información
del Sprint S2 (el primero es `src/features/scaling.py`) y alimenta la
Config. C del diseño experimental (§4.4 del plan maestro: "todos los features
de A más el subconjunto reducido de features macro seleccionados por mutual
information, top-10") y la RQ3 de la disertación ("qué subconjunto de
indicadores FRED exhibe la mayor capacidad predictiva incremental").

Igual que `src/data/align.py` con R07, la garantía anti-fuga vive en un solo
sitio (`assert_no_validation_leak`), tiene su propia excepción
(`MacroSelectionLeakError`) y se verifica sobre el dato RECIBIDO, no sobre la
intención del llamador. A diferencia de `fit_macro_scaler` (que filtra
internamente y solo falla si el filtrado resulta inefectivo), aquí la función
EXIGE que el llamador ya haya filtrado a `date <= M5_TRAIN_END` y falla si no
es así. La razón es que la selección de features es una decisión de diseño
experimental que se toma una sola vez y se congela en
`results/macro_feature_selection.json`: si pudiera "arreglarse" filtrando por
dentro, sería fácil para un notebook exploratorio llamarla sobre el dataset
completo sin darse cuenta, obtener una Config. C que ya sabe qué indicadores
funcionan en 2016, y así invalidar en silencio la comparación TFT_B vs TFT_A
del Cap. 4 — que dejaría de medir el efecto de las covariables macro para
medir, sin que nadie lo note, el efecto de haber mirado el test.

Tres problemas que el plan maestro no contempla
------------------------------------------------
1. **Agregación.** Las macro son nacionales (mismo valor para las 30.490
   series en un día dado); calcular MI contra ventas a nivel SKU es ruido de
   SKU disfrazado de señal macro. Se agrega a 16 series jerárquicas
   (nacional, 3 estados, 3 categorías, 9 estado×categoría — niveles 1, 3, 4 y
   5 de la jerarquía oficial del M5).
2. **Pseudo-replicación.** Las macro son mensuales expandidas a diario con
   rezago de 1 mes: en la ventana de train cada `fred_*` toma como máximo ~48
   valores distintos. Computar MI sobre 43,7 M filas infla la aparente
   significancia por un factor de ~10⁶ sin una sola observación
   independiente adicional. El análisis PRIMARIO se hace a resolución
   MENSUAL (n efectivo ≈ 47-48); el diario (n ≈ 1.433) es solo robustez y se
   etiqueta explícitamente como tal.
3. **Estacionariedad.** MI y CCF sobre series con tendencia son espurios —
   `ccf()` entre dos tendencias devuelve ~0,9 para cualquier par. Se aplican
   códigos de transformación al estilo FRED-MD (McCracken & Ng, 2020) a
   AMBOS lados (macro y ventas agregadas): `level` (diagnóstico), `yoy`
   (primaria: cambio interanual, elimina tendencia y estacionalidad de un
   solo golpe) y `dlog` (robustez: diferencia mes a mes).

Convención de signo de la CCF
------------------------------
Verificada empíricamente en statsmodels 0.14.6 (ver
`test_ccf_sign_convention_with_a_known_lead`): con
`sales[t] = macro[t - k]` (macro adelanta k pasos a las ventas),
`ccf(sales, macro, adjusted=False, nlags=...)` tiene su pico en el índice
`k`. El orden de los argumentos es `ccf(ventas, macro)`, no al revés.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from datetime import date, datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import polars as pl
from sklearn.feature_selection import mutual_info_regression
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, ccf, kpss

from src.config import (
    CENSUS_COLUMN_PREFIX,
    CENSUS_MARTS_CATEGORIES,
    FEATURE_STORE_DEV_DIR,
    FEATURE_STORE_DIR,
    FRED_COLUMN_PREFIX,
    FRED_EXTENDED_INDICATORS,
    M5_CATEGORIES,
    M5_STATES,
    M5_TRAIN_END,
    MACRO_CCF_MAX_LAG,
    MACRO_MI_N_NEIGHBORS,
    MACRO_PERMUTATION_REPS,
    MACRO_SELECTION_BLOCK_MONTHS,
    MACRO_SELECTION_BOOTSTRAP,
    MACRO_SELECTION_MATRIX_PATH,
    MACRO_SELECTION_PATH,
    MACRO_SIGNIFICANCE_ALPHA,
    MACRO_TOP_K,
    RANDOM_SEED,
)
from src.features.scaling import (
    build_daily_macro_frame,
    git_commit_hash,
    is_log_safe,
    library_versions,
    macro_columns,
)

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
_TRANSFORMS: tuple[str, ...] = ("level", "yoy", "dlog")
_TRANSFORM_PERIOD_MONTHLY: dict[str, int] = {"level": 0, "yoy": 12, "dlog": 1}
_TRANSFORM_PERIOD_DAILY: dict[str, int] = {"level": 0, "yoy": 365, "dlog": 1}
_PRIMARY_TRANSFORM = "yoy"
_PRIMARY_LEVEL = "national"  # target de la selección de Config. C
_ARIMA_ORDER = (1, 0, 0)  # AR(1) parsimonioso — suficiente para blanquear
_MIN_STATIONARITY_OBS = 8


class MacroSelectionLeakError(RuntimeError):
    """Se lanza cuando el frame de selección alcanza fechas de val/test.

    Ver el docstring del módulo: a diferencia de `fit_macro_scaler`, esta
    función no filtra por dentro — el llamador debe entregar un frame ya
    acotado a `date <= M5_TRAIN_END`. Filtrar aquí ocultaría el error en vez
    de señalarlo, y la selección de features (a diferencia del escalado) se
    congela una sola vez en un artefacto que S3/S4 leerán sin volver a
    ejecutarla.
    """


class MacroSelectionError(RuntimeError):
    """Errores generales de la selección: datos insuficientes, specs inválidas."""


# ─── Guard anti-fuga ────────────────────────────────────────────────────────────


def assert_no_validation_leak(
    train: pl.LazyFrame, train_end: str = M5_TRAIN_END
) -> None:
    """Verifica que `train` no alcanza fechas posteriores a `train_end`.

    Usar val/test aquí elegiría la Config. C sabiendo qué indicadores
    funcionan en 2016, y la comparación TFT_B vs TFT_A del Cap. 4 dejaría de
    medir el efecto macro para medir el efecto de haber mirado el test.

    Args:
        train: frame a verificar (perezoso, se colapsa solo la columna `date`).
        train_end: última fecha admitida (inclusive).

    Raises:
        MacroSelectionLeakError: si la fecha máxima observada supera
            `train_end`.
    """
    observed_max = train.select(pl.col("date").max()).collect().item()
    train_end_date = date.fromisoformat(train_end)
    if observed_max is not None and observed_max > train_end_date:
        raise MacroSelectionLeakError(
            f"El frame de selección llega hasta {observed_max}, posterior a "
            f"M5_TRAIN_END={train_end}. La selección de features no puede "
            "ver validación ni test. Filtrar antes de llamar."
        )


# ─── Agregación jerárquica de ventas ────────────────────────────────────────────


def aggregate_daily_sales(train: pl.LazyFrame) -> dict[str, pl.DataFrame]:
    """Agrega las ventas diarias a 16 series de la jerarquía oficial del M5.

    Niveles 1 (nacional), 3 (estado), 4 (categoría) y 5 (estado × categoría):
    1 + 3 + 3 + 9 = 16 series. Es el nivel de agregación al que tiene sentido
    correlacionar covariables macro NACIONALES — a nivel SKU, la varianza
    entre series es ruido idiosincrático respecto de cualquier regresor
    macro, y calcular MI ahí sería carísimo y no informativo.

    Estrategia de una sola pasada: se agrega una única vez a la granularidad
    (date, state_id, cat_id) — 1.433 días × 3 × 3 ≈ 13.000 filas — y las 16
    series se derivan de esa tabla ya reducida, en vez de reescanear las
    filas de `train` 16 veces.

    Args:
        train: feature store (o una porción ya filtrada a train) en forma
            perezosa, con columnas `date`, `sales`, `state_id`, `cat_id`.

    Returns:
        Diccionario `{nombre_de_serie: DataFrame(date, sales)}` con 16
        entradas: `"national"`, `f"state_{estado}"`, `f"cat_{categoria}"`,
        `f"state_{estado}_cat_{categoria}"`.

    Raises:
        MacroSelectionError: si faltan columnas requeridas.
    """
    required = {"date", "sales", "state_id", "cat_id"}
    available = set(train.collect_schema().names())
    missing = required - available
    if missing:
        raise MacroSelectionError(
            f"Faltan columnas requeridas en `train`: {sorted(missing)}."
        )

    base = (
        train.group_by(["date", "state_id", "cat_id"])
        .agg(pl.col("sales").sum())
        .collect()
    )

    series: dict[str, pl.DataFrame] = {
        "national": base.group_by("date").agg(pl.col("sales").sum()).sort("date")
    }
    for state in M5_STATES:
        series[f"state_{state}"] = (
            base.filter(pl.col("state_id") == state)
            .group_by("date")
            .agg(pl.col("sales").sum())
            .sort("date")
        )
    for cat in M5_CATEGORIES:
        series[f"cat_{cat}"] = (
            base.filter(pl.col("cat_id") == cat)
            .group_by("date")
            .agg(pl.col("sales").sum())
            .sort("date")
        )
    for state in M5_STATES:
        for cat in M5_CATEGORIES:
            key = f"state_{state}_cat_{cat}"
            series[key] = (
                base.filter((pl.col("state_id") == state) & (pl.col("cat_id") == cat))
                .select(["date", "sales"])
                .sort("date")
            )

    return series


# ─── Colapso mensual (análisis primario) ───────────────────────────────────────


def _collapse_macro_to_monthly(
    macro_daily: pl.DataFrame, columns: Sequence[str], date_col: str = "date"
) -> pl.DataFrame:
    """Colapsa el frame macro diario a mensual (1 fila por mes calendario).

    Dentro de un mismo mes calendario todas las filas comparten el mismo
    `macro_source_month` (ver `src/data/align.py`): el valor macro es
    constante dentro del mes, así que quedarse con la primera fila de cada
    mes no pierde información, solo elimina la redundancia introducida por
    el forward-fill diario.
    """
    return (
        macro_daily.with_columns(pl.col(date_col).dt.truncate("1mo").alias("month"))
        .unique(subset=["month"], keep="first")
        .sort("month")
        .select(["month", *columns])
    )


def _collapse_sales_to_monthly(
    daily_sales: pl.DataFrame, date_col: str = "date", value_col: str = "sales"
) -> pl.DataFrame:
    """Suma las ventas diarias de una serie agregada dentro de cada mes."""
    return (
        daily_sales.with_columns(pl.col(date_col).dt.truncate("1mo").alias("month"))
        .group_by("month")
        .agg(pl.col(value_col).sum())
        .sort("month")
    )


def build_monthly_table(
    train: pl.LazyFrame, macro_cols: Sequence[str]
) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    """Construye la tabla mensual (macro + 16 niveles de ventas) para MI/CCF.

    Returns:
        Tupla `(tabla_mensual, series_diarias_por_nivel)`: la tabla mensual
        tiene columnas `month`, las 23 macro y los 16 niveles de venta; las
        series diarias se devuelven también para alimentar el análisis de
        robustez a resolución diaria sin recalcularlas.
    """
    macro_daily = build_daily_macro_frame(train, macro_cols)
    macro_monthly = _collapse_macro_to_monthly(macro_daily, macro_cols)

    sales_by_level = aggregate_daily_sales(train)
    table = macro_monthly
    for level, daily_frame in sales_by_level.items():
        monthly = _collapse_sales_to_monthly(daily_frame).rename({"sales": level})
        table = table.join(monthly, on="month", how="inner")

    return table.sort("month"), sales_by_level


# ─── Transformaciones tipo FRED-MD ─────────────────────────────────────────────


def transform_array(
    values: np.ndarray, kind: str, log_safe: bool, period: int
) -> np.ndarray:
    """Aplica una transformación FRED-MD a un array 1D.

    Args:
        values: serie cruda (macro o ventas agregadas).
        kind: `"level"` (identidad), `"yoy"` (cambio interanual) o `"dlog"`
            (cambio de un paso — pese al nombre, usa diferencia simple, no
            logarítmica, cuando `log_safe` es False).
        log_safe: si la serie es siempre > 0 (`is_log_safe`); determina si
            el cambio se calcula en log o en diferencia simple. La MISMA
            decisión se aplica a `yoy` y a `dlog` de una misma columna, para
            no mezclar dos convenciones distintas sobre la misma serie.
        period: número de pasos de rezago (0 para `level`, típicamente 12
            para `yoy` mensual o 365 para `yoy` diario, 1 para `dlog`).

    Returns:
        Array transformado, con `period` valores iniciales en NaN.
    """
    values = values.astype(float)
    if kind == "level":
        return values

    shifted = np.roll(values, period)
    shifted[:period] = np.nan
    if log_safe:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.log(values) - np.log(shifted)
    return values - shifted


def stationarity_pvalues(series: np.ndarray) -> tuple[float | None, float | None]:
    """p-valores de ADF (H0: raíz unitaria) y KPSS (H0: estacionaria).

    Se reportan ambos porque tienen hipótesis nulas opuestas: un valor bajo
    de ADF sugiere estacionariedad, un valor bajo de KPSS sugiere lo
    contrario. Ninguno de los dos se usa para descartar columnas — el plan
    solo exige "guardar los p-valores"; la decisión de usar `yoy` como
    transformación primaria ya está tomada de antemano por su capacidad
    conocida de eliminar tendencia y estacionalidad simultáneamente.

    Returns:
        `(adf_pvalue, kpss_pvalue)`, cualquiera de los dos puede ser `None`
        si la serie es demasiado corta o el test no converge.
    """
    clean = series[~np.isnan(series)]
    if len(clean) < _MIN_STATIONARITY_OBS:
        return None, None

    adf_p: float | None
    kpss_p: float | None
    try:
        adf_p = float(adfuller(clean, autolag="AIC")[1])
    except Exception:  # noqa: BLE001 — un test que no converge no debe tumbar todo
        adf_p = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_p = float(kpss(clean, regression="c", nlags="auto")[1])
    except Exception:  # noqa: BLE001
        kpss_p = None
    return adf_p, kpss_p


# ─── Información mutua ──────────────────────────────────────────────────────────


def mutual_information_vector(
    X: np.ndarray,
    y: np.ndarray,
    n_neighbors: int = MACRO_MI_N_NEIGHBORS,
    random_state: int = RANDOM_SEED,
) -> np.ndarray:
    """MI (estimador KSG) de cada columna de `X` contra `y`.

    `random_state` NO es opcional: el estimador Kraskov-Stögbauer-Grassberger
    añade ruido para romper empates entre observaciones; sin semilla fija, el
    top-10 de la Config. C cambiaría entre ejecuciones y el experimento
    dejaría de ser reproducible.
    """
    return mutual_info_regression(
        X,
        y,
        discrete_features=False,
        n_neighbors=n_neighbors,
        random_state=random_state,
    )


def moving_block_bootstrap_indices(
    n: int, block_size: int, rng: np.random.Generator
) -> np.ndarray:
    """Genera un remuestreo por bloques contiguos que preserva la dependencia serial.

    Un bootstrap i.i.d. sobre observaciones mensuales es inválido: dos meses
    consecutivos no son intercambiables (la serie macro y las ventas
    agregadas están autocorrelacionadas). El remuestreo por bloques móviles
    concatena tramos contiguos de `block_size` observaciones elegidos con
    reemplazo hasta cubrir `n` observaciones, preservando esa dependencia
    dentro de cada bloque.

    Args:
        n: tamaño de la muestra original.
        block_size: longitud de cada bloque contiguo.
        rng: generador numpy ya inicializado (para reproducibilidad entre
            réplicas, se instancia una sola vez fuera de esta función).

    Returns:
        Array de `n` índices en `[0, n)`, formado por bloques contiguos.

    Raises:
        MacroSelectionError: si `block_size > n`.
    """
    if block_size > n:
        raise MacroSelectionError(
            f"block_size={block_size} no puede exceder el tamaño de la "
            f"muestra (n={n})."
        )
    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size
    starts = rng.integers(0, max_start + 1, size=n_blocks)
    idx = np.concatenate([np.arange(start, start + block_size) for start in starts])
    return idx[:n]


def stability_selection(
    X: np.ndarray,
    y: np.ndarray,
    columns: Sequence[str],
    top_k: int = MACRO_TOP_K,
    n_bootstrap: int = MACRO_SELECTION_BOOTSTRAP,
    block_size: int = MACRO_SELECTION_BLOCK_MONTHS,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    """Frecuencia de selección de cada columna en el top-`k` por MI, vía bootstrap.

    Con n ≈ 47 meses la varianza del estimador KSG es alta y el ranking de
    variables es inestable frente al remuestreo. Se estabiliza reportando,
    para cada columna, la fracción de réplicas de un moving block bootstrap
    en las que entra en el top-`k` por MI. Una columna que entra el 95% de
    las veces es un hallazgo robusto; una que entra el 40% es ruido.

    Returns:
        Diccionario `{columna: frecuencia_de_seleccion}` en `[0, 1]`.
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    counts = np.zeros(len(columns), dtype=int)
    for _ in range(n_bootstrap):
        idx = moving_block_bootstrap_indices(n, block_size, rng)
        mi_b = mutual_information_vector(X[idx], y[idx], random_state=seed)
        top_idx = np.argsort(mi_b)[::-1][:top_k]
        counts[top_idx] += 1
    frequencies = counts / n_bootstrap
    return dict(zip(columns, frequencies.tolist()))


# ─── Test de permutación por bloques y elegibilidad de la Config. C ───────────


def permutation_null_mi(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_permutations: int = MACRO_PERMUTATION_REPS,
    block: int = MACRO_SELECTION_BLOCK_MONTHS,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Distribución nula del MI bajo independencia, preservando la dependencia serial.

    El umbral de significancia de un indicador no puede fijarse por
    convención ("MI > 0,1") porque el estimador KSG con n ~ 47 tiene una
    varianza alta que depende de la autocorrelación de las dos series: hay
    que simular la propia distribución nula. Se hace remuestreando `y` en
    bloques contiguos con `moving_block_bootstrap_indices` (el mismo
    mecanismo que ya usa `stability_selection`, con el mismo
    `block_size=MACRO_SELECTION_BLOCK_MONTHS`) mientras `x` queda fijo en su
    orden original: eso rompe el emparejamiento entre `x` e `y` — la
    hipótesis nula que interesa simular — sin destruir la dependencia serial
    DENTRO de cada serie.

    Una permutación i.i.d. (barajar cada observación de `y` de forma
    independiente) sería inválida aquí: al destruir también la
    autocorrelación de `y`, el nulo resultante es el de dos ruidos blancos
    independientes, que tiene MI esperado bajo la nula más bajo y más
    concentrado que el de dos series autocorrelacionadas independientes. Un
    nulo así de estrecho infla la significancia — el percentil 95 medido
    sobre datos AR(1) reales (~0,26 con n=48, k=3) es sustancialmente mayor
    que el que produciría una permutación i.i.d. sobre la misma serie (ver
    `test_permutation_null_preserves_serial_dependence`).

    Args:
        x: covariable macro ya transformada (yoy), fija en su orden original.
        y: serie de ventas agregada ya transformada (yoy); se remuestrea por
            bloques en cada réplica.
        n_permutations: número de réplicas nulas (`MACRO_PERMUTATION_REPS`).
        block: longitud de bloque, la misma que usa el bootstrap de
            estabilidad (`MACRO_SELECTION_BLOCK_MONTHS`) — no tendría
            sentido usar dos nociones distintas de "bloque" en el mismo
            pipeline.
        seed: semilla del generador, para que el p-valor sea reproducible.

    Returns:
        Array de `n_permutations` valores de MI simulados bajo la nula de
        independencia entre `x` e `y`.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    x_col = np.asarray(x, dtype=float).reshape(-1, 1)
    y_arr = np.asarray(y, dtype=float)
    null_mi = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        idx = moving_block_bootstrap_indices(n, block, rng)
        y_perm = y_arr[idx]
        null_mi[i] = mutual_information_vector(x_col, y_perm, random_state=seed)[0]
    return null_mi


def permutation_p_value(observed_mi: float, null_mi: np.ndarray) -> float:
    """p-valor empírico de un MI observado frente a su distribución nula.

    `p = (1 + #{MI_nulo >= MI_observado}) / (1 + n_permutations)`. La
    corrección +1 en numerador y denominador (Davison & Hinkley, 1997) evita
    un p-valor exactamente 0 cuando NINGUNA de las réplicas nulas iguala o
    supera el MI observado: con un número finito de permutaciones, "cero de
    400" no es evidencia de una probabilidad poblacional nula, solo de que
    no se observó un evento con probabilidad tan baja como 1/400 —
    reportar p=0 sería sobre-confiado e indefendible.
    """
    n = null_mi.shape[0]
    exceed = int(np.sum(null_mi >= observed_mi))
    return float((1 + exceed) / (1 + n))


def select_config_c(
    indicators: list[dict],
    alpha: float = MACRO_SIGNIFICANCE_ALPHA,
    top_k: int | None = MACRO_TOP_K,
) -> list[str]:
    """Selecciona la Config. C a partir de MI, p-valor y elegibilidad.

    Reemplaza la regla original ("top-10 por frecuencia de selección en el
    bootstrap"), que no distinguía una MI genuina de un empate en cero: con
    `mutual_info_regression` recortando a 0 los estimados KSG negativos,
    varios indicadores sin dependencia detectable compartían MI = 0 y su
    `mi_rank` quedaba decidido por el orden arbitrario de `argsort` entre
    empates — un indicador así podía acumular una frecuencia de bootstrap
    alta por puro azar de desempate, nunca por señal.

    Regla de elegibilidad, en este orden:
        1. Inelegible si `mi <= 0` (empate en cero → el estimador KSG no
           detectó dependencia alguna; ninguna frecuencia de bootstrap
           puede compensar eso).
        2. Inelegible si `p_value >= alpha` (no distinguible del ruido de la
           distribución nula por bloques).
        3. De los elegibles, ordenar por p-valor ascendente (desempate por
           MI descendente) y tomar como mucho `top_k`.

    Si menos de `top_k` indicadores resultan elegibles, se devuelven los que
    haya (no se rellena el resto con indicadores no significativos) y se
    registra un WARNING explícito: el déficit es un resultado reportable de
    la RQ3 ("el dato solo sostiene N indicadores distinguibles del ruido"),
    no un fallo del pipeline.

    Args:
        indicators: lista de diccionarios con, al menos, `column`, `mi` y
            `p_value` por indicador.
        alpha: umbral de significancia (`MACRO_SIGNIFICANCE_ALPHA`).
        top_k: tamaño máximo de la Config. C (`MACRO_TOP_K`); `None` no
            acota (devuelve todos los elegibles).

    Returns:
        Lista de nombres de columna (orden: p-valor ascendente, MI
        descendente), de tamaño `<= top_k`.
    """
    eligible = [
        ind
        for ind in indicators
        if ind.get("mi") is not None
        and ind["mi"] > 0
        and ind.get("p_value") is not None
        and ind["p_value"] < alpha
    ]
    eligible_sorted = sorted(eligible, key=lambda ind: (ind["p_value"], -ind["mi"]))

    requested = top_k if top_k is not None else len(indicators)
    selected = eligible_sorted if top_k is None else eligible_sorted[:top_k]

    if len(selected) < requested:
        logger.warning(
            "Déficit en la Config. C: se pedían %d indicadores (top_k) pero "
            "solo %d resultaron elegibles (MI > 0 y p < %.2f). Ese déficit "
            "es un resultado reportable de la RQ3 ('el dato solo sostiene "
            "%d covariables macro distinguibles del ruido'), no un fallo "
            "del pipeline de selección.",
            requested,
            len(selected),
            alpha,
            len(selected),
        )

    return [ind["column"] for ind in selected]


# ─── CCF con prewhitening Box-Jenkins ──────────────────────────────────────────


def prewhiten_input(x: np.ndarray, order: tuple[int, int, int] = _ARIMA_ORDER):
    """Ajusta un ARIMA parsimonioso a la serie de entrada (macro).

    Devuelve el objeto de resultados ajustado, o `None` si el ARIMA no
    converge — el llamador debe capturar ese caso, registrar la columna como
    no blanqueable, y continuar sin que una sola serie tumbe todo el
    análisis.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ARIMA(x, order=order, trend="c").fit()
    except Exception:  # noqa: BLE001
        return None


def ccf_peak_prewhitened(
    y: np.ndarray, x_fit, max_lag: int = MACRO_CCF_MAX_LAG
) -> dict:
    """CCF prewhitened entre `y` (ventas) y la serie ya blanqueada por `x_fit`.

    Filtra `y` con los MISMOS coeficientes ajustados a `x` (`x_fit.apply`,
    sin reajustar) — es la esencia del prewhitening Box-Jenkins: sin él, la
    CCF entre dos series con tendencia es espuria (≈0,9 para cualquier par).

    Convención de signo (ver docstring del módulo, verificada en
    `test_ccf_sign_convention_with_a_known_lead`): `ccf(y, x)[k]` es grande
    cuando `x` adelanta a `y` en `k` pasos.

    Returns:
        `{"peak_lag", "peak_value", "significance_band", "values"}`, o los
        tres primeros en `None` si el prewhitening de `y` falla.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_fit = x_fit.apply(y, refit=False)
        x_resid = np.asarray(x_fit.resid)
        y_resid = np.asarray(y_fit.resid)
        n = len(y_resid)
        values = np.asarray(ccf(y_resid, x_resid, adjusted=False, nlags=max_lag + 1))
        band = float(1.96 / np.sqrt(n)) if n > 0 else None
        peak_lag = int(np.argmax(np.abs(values)))
        peak_value = float(values[peak_lag])
        return {
            "peak_lag": peak_lag,
            "peak_value": peak_value,
            "significance_band": band,
            "values": values.tolist(),
        }
    except Exception:  # noqa: BLE001
        return {
            "peak_lag": None,
            "peak_value": None,
            "significance_band": None,
            "values": None,
        }


# ─── Orquestación ──────────────────────────────────────────────────────────────


def run_macro_selection(train: pl.LazyFrame) -> tuple[dict, list[dict]]:
    """Ejecuta la selección completa de covariables macro sobre `train`.

    Args:
        train: feature store ya filtrado a `date <= M5_TRAIN_END` (se
            reverifica con `assert_no_validation_leak`).

    Returns:
        Tupla `(payload_json, filas_matriz)`: `payload_json` es el contenido
        de `results/macro_feature_selection.json`; `filas_matriz` son las
        filas de `results/macro_selection_matrix.csv` (una por covariable ×
        nivel de agregación × transformación).

    Raises:
        MacroSelectionLeakError: si `train` alcanza fechas de val/test.
        MacroSelectionError: si no hay covariables macro o la tabla mensual
            queda vacía.
    """
    assert_no_validation_leak(train)

    macro_cols = macro_columns(train.collect_schema().names())
    if not macro_cols:
        raise MacroSelectionError("No hay columnas macro (fred_*/census_*) en `train`.")

    monthly_table, sales_by_level = build_monthly_table(train, macro_cols)
    n_months = monthly_table.height
    if n_months == 0:
        raise MacroSelectionError("La tabla mensual de análisis quedó vacía.")

    levels = list(sales_by_level.keys())
    logger.info(
        "n efectivo (meses de train): %d | %d covariables macro | %d niveles "
        "de agregación",
        n_months,
        len(macro_cols),
        len(levels),
    )

    log_safe = {col: is_log_safe(monthly_table, col) for col in macro_cols}
    for level in levels:
        log_safe[level] = is_log_safe(monthly_table, level)

    # ─ Estacionariedad (macro, transform primario 'yoy') ─
    adf_kpss: dict[str, tuple[float | None, float | None]] = {}
    yoy_series_macro: dict[str, np.ndarray] = {}
    for col in macro_cols:
        raw = monthly_table[col].to_numpy()
        yoy = transform_array(
            raw, "yoy", log_safe[col], _TRANSFORM_PERIOD_MONTHLY["yoy"]
        )
        yoy_series_macro[col] = yoy
        adf_kpss[col] = stationarity_pvalues(yoy)

    # ─ Matriz completa: MI y CCF para las 3 transformaciones × 16 niveles ─
    matrix_rows: list[dict] = []
    unstable_prewhiten: set[str] = set()

    # MI vectorizada por (transform, nivel): un solo `mutual_info_regression`
    # calcula la MI de las 23 macro simultáneamente contra ese nivel.
    mi_by_transform_level: dict[tuple[str, str], np.ndarray] = {}
    valid_mask_by_transform: dict[str, np.ndarray] = {}
    transformed_macro_by_kind: dict[str, dict[str, np.ndarray]] = {}
    transformed_level_by_kind: dict[str, dict[str, np.ndarray]] = {}

    for kind in _TRANSFORMS:
        period = _TRANSFORM_PERIOD_MONTHLY[kind]
        macro_transformed = {
            col: transform_array(
                monthly_table[col].to_numpy(), kind, log_safe[col], period
            )
            for col in macro_cols
        }
        level_transformed = {
            lvl: transform_array(
                monthly_table[lvl].to_numpy(), kind, log_safe[lvl], period
            )
            for lvl in levels
        }
        transformed_macro_by_kind[kind] = macro_transformed
        transformed_level_by_kind[kind] = level_transformed

        stacked = np.column_stack([macro_transformed[c] for c in macro_cols])
        valid = ~np.isnan(stacked).any(axis=1)
        valid_mask_by_transform[kind] = valid
        X = stacked[valid]

        for lvl in levels:
            y = level_transformed[lvl][valid]
            y_valid = ~np.isnan(y)
            if y_valid.sum() < _MIN_STATIONARITY_OBS or X[y_valid].shape[0] < 3:
                mi_by_transform_level[(kind, lvl)] = np.full(len(macro_cols), np.nan)
                continue
            mi_by_transform_level[(kind, lvl)] = mutual_information_vector(
                X[y_valid], y[y_valid]
            )

    # Prewhitening: una sola vez por (macro_col, transform); reutilizado en
    # los 16 niveles vía `.apply(refit=False)`.
    for kind in _TRANSFORMS:
        for col in macro_cols:
            x_kind = transformed_macro_by_kind[kind][col]
            valid = ~np.isnan(x_kind)
            if valid.sum() < _MIN_STATIONARITY_OBS:
                fit = None
            else:
                fit = prewhiten_input(x_kind[valid])
            if fit is None:
                unstable_prewhiten.add(f"{col}[{kind}]")

            for lvl in levels:
                y_kind = transformed_level_by_kind[kind][lvl]
                mi_val = mi_by_transform_level[(kind, lvl)][macro_cols.index(col)]
                if fit is not None:
                    y_aligned = y_kind[valid]
                    y_valid_mask = ~np.isnan(y_aligned)
                    if y_valid_mask.sum() >= _MIN_STATIONARITY_OBS:
                        ccf_result = ccf_peak_prewhitened(y_aligned[y_valid_mask], fit)
                    else:
                        ccf_result = {
                            "peak_lag": None,
                            "peak_value": None,
                            "significance_band": None,
                            "values": None,
                        }
                else:
                    ccf_result = {
                        "peak_lag": None,
                        "peak_value": None,
                        "significance_band": None,
                        "values": None,
                    }
                matrix_rows.append(
                    {
                        "column": col,
                        "aggregation_level": lvl,
                        "transform": kind,
                        "mi": None if np.isnan(mi_val) else float(mi_val),
                        "ccf_peak_lag": ccf_result["peak_lag"],
                        "ccf_peak_value": ccf_result["peak_value"],
                        "ccf_significance_band": ccf_result["significance_band"],
                        "n_valid": int(valid.sum()),
                        "prewhitened": fit is not None,
                    }
                )

    if unstable_prewhiten:
        logger.warning(
            "%d serie(s) no pudieron blanquearse (ARIMA no convergió) y "
            "quedaron sin CCF: %s",
            len(unstable_prewhiten),
            sorted(unstable_prewhiten),
        )

    # ─ Selección de Config. C: MI + bootstrap por bloques sobre 'national', yoy ─
    valid_primary = valid_mask_by_transform[_PRIMARY_TRANSFORM]
    X_primary = np.column_stack(
        [transformed_macro_by_kind[_PRIMARY_TRANSFORM][c] for c in macro_cols]
    )[valid_primary]
    y_primary = transformed_level_by_kind[_PRIMARY_TRANSFORM][_PRIMARY_LEVEL][
        valid_primary
    ]
    y_valid_primary = ~np.isnan(y_primary)
    X_primary = X_primary[y_valid_primary]
    y_primary = y_primary[y_valid_primary]

    point_mi = mutual_information_vector(X_primary, y_primary)
    mi_rank = {
        col: int(rank) + 1
        for rank, col in enumerate(
            sorted(
                macro_cols, key=lambda c: point_mi[macro_cols.index(c)], reverse=True
            )
        )
    }
    frequency = stability_selection(X_primary, y_primary, macro_cols)

    # ─ Test de permutación por bloques: p-valor empírico por indicador ─
    # Reemplaza la selección original ("top-10 por frecuencia de bootstrap"),
    # que no distinguía una MI genuina de un empate en cero ni fijaba un
    # umbral de significancia frente al ruido del estimador con n ~ 47 (ver
    # `select_config_c`). Se calcula solo sobre la transformación/nivel
    # primarios ('yoy', 'national'): es el único par que alimenta la
    # Config. C.
    null_mi_by_col: dict[str, np.ndarray] = {}
    p_value_by_col: dict[str, float] = {}
    null_p95_by_col: dict[str, float] = {}
    for i, col in enumerate(macro_cols):
        null_mi = permutation_null_mi(X_primary[:, i], y_primary)
        null_mi_by_col[col] = null_mi
        p_value_by_col[col] = permutation_p_value(float(point_mi[i]), null_mi)
        null_p95_by_col[col] = float(np.percentile(null_mi, 95))

    # ─ Robustez diaria (secundaria, NO es el n efectivo) ─
    macro_daily = build_daily_macro_frame(train, macro_cols)
    daily_table = macro_daily.join(
        sales_by_level[_PRIMARY_LEVEL], on="date", how="inner"
    ).sort("date")
    n_days = daily_table.height
    daily_yoy_macro = {
        col: transform_array(
            daily_table[col].to_numpy(),
            "yoy",
            log_safe[col],
            _TRANSFORM_PERIOD_DAILY["yoy"],
        )
        for col in macro_cols
    }
    daily_yoy_sales = transform_array(
        daily_table["sales"].to_numpy(),
        "yoy",
        log_safe[_PRIMARY_LEVEL],
        _TRANSFORM_PERIOD_DAILY["yoy"],
    )
    stacked_daily = np.column_stack([daily_yoy_macro[c] for c in macro_cols])
    valid_daily = ~np.isnan(stacked_daily).any(axis=1) & ~np.isnan(daily_yoy_sales)
    daily_mi = mutual_information_vector(
        stacked_daily[valid_daily], daily_yoy_sales[valid_daily]
    )

    # ─ Ensamblado del payload ─
    indicators = []
    for col in macro_cols:
        adf_p, kpss_p = adf_kpss[col]
        mi_val = float(point_mi[macro_cols.index(col)])
        p_value = p_value_by_col[col]
        is_significant = bool(p_value < MACRO_SIGNIFICANCE_ALPHA)
        is_eligible = bool(mi_val > 0 and is_significant)
        indicators.append(
            {
                "column": col,
                "mi": mi_val,
                "mi_rank": mi_rank[col],
                "selection_frequency": frequency[col],
                "p_value": p_value,
                "null_mi_p95": null_p95_by_col[col],
                "is_significant": is_significant,
                "is_eligible": is_eligible,
                "ccf_peak_lag": next(
                    r["ccf_peak_lag"]
                    for r in matrix_rows
                    if r["column"] == col
                    and r["aggregation_level"] == _PRIMARY_LEVEL
                    and r["transform"] == _PRIMARY_TRANSFORM
                ),
                "ccf_peak_value": next(
                    r["ccf_peak_value"]
                    for r in matrix_rows
                    if r["column"] == col
                    and r["aggregation_level"] == _PRIMARY_LEVEL
                    and r["transform"] == _PRIMARY_TRANSFORM
                ),
                "adf_pvalue": adf_p,
                "kpss_pvalue": kpss_p,
            }
        )

    config_c_columns = select_config_c(indicators)
    excluded_zero_mi = sorted(ind["column"] for ind in indicators if ind["mi"] <= 0)
    excluded_not_significant = sorted(
        ind["column"]
        for ind in indicators
        if ind["mi"] > 0 and not ind["is_significant"]
    )

    # Extiende la matriz completa con el p-valor, pero solo en las filas de
    # la transformación/nivel primarios: son las únicas para las que se
    # simuló una distribución nula (recalcularla para las 16 × 3
    # combinaciones restantes costaría ~50x más permutaciones sin aportar a
    # la Config. C, que se decide solo sobre 'national'/'yoy').
    for row in matrix_rows:
        is_primary_row = (
            row["transform"] == _PRIMARY_TRANSFORM
            and row["aggregation_level"] == _PRIMARY_LEVEL
        )
        row["p_value"] = p_value_by_col[row["column"]] if is_primary_row else None
        row["is_significant"] = (
            bool(p_value_by_col[row["column"]] < MACRO_SIGNIFICANCE_ALPHA)
            if is_primary_row
            else None
        )

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit_hash(),
        "train_end": M5_TRAIN_END,
        "n_months": n_months,
        "n_days": n_days,
        "random_seed": RANDOM_SEED,
        "transform": _PRIMARY_TRANSFORM,
        "aggregation_level": _PRIMARY_LEVEL,
        "aggregation_levels_available": levels,
        "mi_estimator": {
            "method": "mutual_info_regression (Kraskov-Stogbauer-Grassberger)",
            "n_neighbors": MACRO_MI_N_NEIGHBORS,
        },
        "ccf": {
            "prewhitened": True,
            "arima_order": list(_ARIMA_ORDER),
            "max_lag": MACRO_CCF_MAX_LAG,
            "significance_band": "±1.96/sqrt(n)",
            "unstable_columns": sorted(unstable_prewhiten),
        },
        "bootstrap": {
            "n": MACRO_SELECTION_BOOTSTRAP,
            "block_months": MACRO_SELECTION_BLOCK_MONTHS,
            "scheme": "moving_block",
        },
        "permutation": {
            "n_permutations": MACRO_PERMUTATION_REPS,
            "block_months": MACRO_SELECTION_BLOCK_MONTHS,
            "alpha": MACRO_SIGNIFICANCE_ALPHA,
            "scheme": "block",
        },
        "library_versions": library_versions(),
        "indicators": indicators,
        "config_c_columns": config_c_columns,
        "config_c_columns_note": (
            "config_c_columns lista los nombres CRUDOS de las covariables "
            "macro (p. ej. 'fred_UNRATE'), tal como aparecen en el feature "
            "store antes del escalado — NO llevan el sufijo '_z'. El "
            "escalado (`src/features/scaling.py::zscore_exprs`) añade la "
            "versión z-scoreada bajo ese sufijo (p. ej. 'fred_UNRATE_z'); "
            "si S3/S4 consumen la versión escalada deben aplicar el sufijo "
            "'_z' a cada nombre de esta lista, no leerlos tal cual."
        ),
        "config_c_deficit": {
            "requested_top_k": MACRO_TOP_K,
            "obtained": len(config_c_columns),
            "excluded_zero_mi": excluded_zero_mi,
            "excluded_not_significant": excluded_not_significant,
        },
        "daily_robustness": {
            "note": (
                "Análisis secundario a resolución diaria (n_days abajo). La "
                "macro es una función escalonada mensual expandida a diario: "
                "este n NO es el n efectivo — ver n_months."
            ),
            "n_days": n_days,
            "n_valid": int(valid_daily.sum()),
            "mi": {col: float(v) for col, v in zip(macro_cols, daily_mi)},
        },
    }
    return payload, matrix_rows


# ─── Persistencia ──────────────────────────────────────────────────────────────


def save_selection(
    payload: dict,
    matrix_rows: list[dict],
    json_path: Path = MACRO_SELECTION_PATH,
    matrix_path: Path = MACRO_SELECTION_MATRIX_PATH,
) -> None:
    """Guarda el JSON auditable y la matriz CSV (ambos se commitean)."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, sort_keys=False)
        fh.write("\n")

    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(matrix_rows).to_csv(matrix_path, index=False)


def load_selection(path: Path = MACRO_SELECTION_PATH) -> dict:
    """Carga el artefacto de selección desde JSON.

    Raises:
        FileNotFoundError: con el comando a ejecutar en el mensaje.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Ejecutar: python -m src.features.macro_selection"
        )
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def verify_selection_integrity(path: Path = MACRO_SELECTION_PATH) -> bool:
    """Verifica el artefacto de selección sobre el archivo ya escrito en disco.

    S3/S4 leerán `config_c_columns` de este JSON y nunca re-derivarán la
    selección (ver docstring del módulo); esta función es lo que les permite
    confiar en el artefacto sin volver a ejecutar todo el pipeline de
    selección.

    Comprueba: que el archivo exista, que `train_end` coincida con
    `M5_TRAIN_END` vigente, que `config_c_columns` no exceda `MACRO_TOP_K`
    elementos (tener MENOS es un déficit válido — ver
    `select_config_c` — pero tener MÁS es imposible bajo la regla actual y
    señala un artefacto corrupto o generado con código antiguo), que cada
    uno sea una covariable macro reconocida del catálogo de
    `src/config.py` (FRED extendido + Census MARTS), y que ninguno tenga
    `mi <= 0` en la lista `indicators` — un empate en cero es inelegible
    sin importar su frecuencia de bootstrap.

    Returns:
        True si todas las comprobaciones pasan.
    """
    if not path.exists():
        logger.error(
            "No existe %s. Ejecutar: python -m src.features.macro_selection", path
        )
        return False

    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)

    ok = True
    if payload.get("train_end") != M5_TRAIN_END:
        logger.error(
            "  x train_end del artefacto (%s) no coincide con M5_TRAIN_END "
            "vigente (%s). Recalcular la selección.",
            payload.get("train_end"),
            M5_TRAIN_END,
        )
        ok = False

    config_c = payload.get("config_c_columns", [])
    if len(config_c) > MACRO_TOP_K:
        logger.error(
            "  x config_c_columns tiene %d elementos, más que MACRO_TOP_K=%d "
            "(la regla actual nunca debería producir un excedente).",
            len(config_c),
            MACRO_TOP_K,
        )
        ok = False
    elif len(config_c) < MACRO_TOP_K:
        logger.info(
            "  config_c_columns tiene %d de MACRO_TOP_K=%d elementos: "
            "déficit esperado si menos de %d indicadores resultaron "
            "elegibles (MI > 0 y p < alpha). No es un fallo de integridad.",
            len(config_c),
            MACRO_TOP_K,
            MACRO_TOP_K,
        )

    # El infijo `marts_` es parte del nombre canónico: `etl_census.py` renombra
    # a `marts_{código}` y `align.monthly_to_daily(prefix="census_")` antepone
    # el prefijo. Sin él, esta verificación marcaría como "no reconocida"
    # cualquier columna Census que llegara a entrar en la Config. C (hoy
    # ninguna lo hace — ver H-08 —, por eso el defecto estaba latente).
    known_columns = {f"{FRED_COLUMN_PREFIX}{k}" for k in FRED_EXTENDED_INDICATORS} | {
        f"{CENSUS_COLUMN_PREFIX}marts_{k}" for k in CENSUS_MARTS_CATEGORIES
    }
    unknown = [c for c in config_c if c not in known_columns]
    if unknown:
        logger.error(
            "  x config_c_columns contiene columnas no reconocidas en el "
            "catálogo de src/config.py: %s",
            unknown,
        )
        ok = False

    zero_mi_columns = {
        ind["column"]
        for ind in payload.get("indicators", [])
        if ind.get("mi") is not None and ind["mi"] <= 0
    }
    leaked = sorted(zero_mi_columns & set(config_c))
    if leaked:
        logger.error(
            "  x config_c_columns contiene indicador(es) con MI <= 0 (sin "
            "dependencia detectada por el estimador KSG): %s. Un empate en "
            "cero es inelegible sin importar su frecuencia de bootstrap.",
            leaked,
        )
        ok = False

    if ok:
        logger.info(
            "  OK: %d indicadores, config_c_columns=%s", len(config_c), config_c
        )
    return ok


# ─── CLI ────────────────────────────────────────────────────────────────────────


def main() -> None:
    """Ejecuta la selección de covariables macro sobre el feature store real."""
    parser = argparse.ArgumentParser(
        description="Selecciona la Config. C de covariables macro (MI + CCF, RQ3)."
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
        ok = verify_selection_integrity()
        sys.exit(0 if ok else 1)

    if MACRO_SELECTION_PATH.exists() and not args.force:
        logger.info("%s ya existe. Usar --force para recalcular.", MACRO_SELECTION_PATH)
        sys.exit(0)

    from src.data.build_feature_store import load_feature_store

    base_dir = FEATURE_STORE_DEV_DIR if args.dev else FEATURE_STORE_DIR
    train_end_date = date.fromisoformat(M5_TRAIN_END)
    years = sorted({y for y in range(2011, train_end_date.year + 1)})
    lazy = load_feature_store(years=years, base_dir=base_dir).filter(
        pl.col("date") <= train_end_date
    )

    try:
        payload, matrix_rows = run_macro_selection(lazy)
    except (MacroSelectionLeakError, MacroSelectionError) as exc:
        logger.error(str(exc))
        sys.exit(1)

    save_selection(payload, matrix_rows)

    logger.info(
        "Selección completada: n_months=%d | n_days=%d | config_c_columns=%s",
        payload["n_months"],
        payload["n_days"],
        payload["config_c_columns"],
    )
    deficit = payload["config_c_deficit"]
    if deficit["obtained"] < deficit["requested_top_k"]:
        logger.warning(
            "Déficit de Config. C: se pedían %d, se obtuvieron %d. "
            "Excluidos por MI<=0: %s. Excluidos por p>=alpha: %s.",
            deficit["requested_top_k"],
            deficit["obtained"],
            deficit["excluded_zero_mi"],
            deficit["excluded_not_significant"],
        )
    if payload["ccf"]["unstable_columns"]:
        logger.warning(
            "Series no blanqueables (sin CCF confiable): %s",
            payload["ccf"]["unstable_columns"],
        )
    logger.info(
        "Artefactos guardados en %s y %s",
        MACRO_SELECTION_PATH,
        MACRO_SELECTION_MATRIX_PATH,
    )
    sys.exit(0)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/→/─ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
