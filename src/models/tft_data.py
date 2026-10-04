"""
Dataset en formato Nixtla para el TFT de `neuralforecast` (Sprint S4, Fases 1-2).

Qué recibe el TFT y qué NO recibe (D-26)
-----------------------------------------
El TFT aprende de la historia CRUDA de `y` (las últimas `input_size` ventas de
cada serie, que `neuralforecast` toma como ventana deslizante). Por eso este
módulo EXCLUYE deliberadamente las 14 `FeatureSpec` de ventas de la
Config. A de LightGBM (`sales_lag_28`, `sales_lag_365`, `sales_roll_*_h28`):
son una forma manual de resumir esa misma historia para un modelo de árboles
que no tiene memoria propia; dárselas también a una red recurrente duplicaría
la señal y, además, obligaría a que `futr_exog` contuviera funciones de `y`
(una fuga potencial dentro del horizonte). `tft_exog_columns` lo hace
ejecutable: lanza `TftDataError` si alguna columna futura empieza por
`sales_`.

Las covariables se reparten así:

- `futr_exog` (conocidas en todo el horizonte desde el origen): los 12
  `CALENDAR_SPECS`, `sell_price`, `sell_price_available` y `snap` (Config. A);
  y, en la Config. B, además las 40 columnas macro (`fred_*_z`, `fred_*_yoy`)
  de `resolve_feature_specs("B")`. La macro llega con el rezago de modelado de
  2 meses (D-15, `dataset.apply_macro_model_lag`) que `load_modeling_frame` ya
  aplica, así que está disponible en los 28 días del horizonte sin fuga (H-09).
  La Config. B se diferencia de la A EXACTAMENTE en esas 40 columnas — el
  único factor que debe variar entre brazos (D-19).
- `stat_exog`: one-hot de `dept_id`, `cat_id`, `store_id` y `state_id` (cuatro
  niveles de la jerarquía con pocas categorías). `item_id` queda fuera: con
  3.049 valores un one-hot sería enorme y el identificador de serie ya lo
  aprende implícitamente la historia.
- Ninguna categórica entra como `futr_exog`: los eventos (`event_name_1`,
  `event_type_1`) ya están cubiertos por `is_event`, `n_events`,
  `days_to_next_event`, `days_since_last_event` del calendario.

Nulos: `sell_price` es nulo cuando el ítem aún no se vende en la tienda
(D-13) y los dos `days_*_event` pueden serlo en los extremos del calendario.
`neuralforecast` rechaza cualquier NaN en las exógenas, así que se rellenan
con `0.0`; `sell_price_available` (también `futr_exog`) permite al modelo
distinguir "precio cero" de "sin precio".

Los nombres de columna se obtienen siempre del registro
(`CALENDAR_SPECS`, `dataset.resolve_feature_specs`), nunca se hardcodean.

El `unique_id` es `f"{item_id}__{store_id}"`, el mismo que usa
`baseline_stats.make_unique_id` (reutilizado aquí, no reimplementado).
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Sequence

import polars as pl

from src.features.registry import CALENDAR_SPECS, SALES_SPECS
from src.models import dataset
from src.models.baseline_stats import make_unique_id

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
# Columnas de jerarquía de las que sale el `stat_exog` (one-hot).
STATIC_SOURCE_COLUMNS: tuple[str, ...] = ("dept_id", "cat_id", "store_id", "state_id")

# Columnas de identidad que `load_modeling_frame` conserva y que necesita el
# esquema de pronóstico de LightGBM (`baseline_lgbm.predict_windows`).
IDENTITY_COLUMNS: tuple[str, ...] = (
    "item_id",
    "store_id",
    "state_id",
    "cat_id",
    "dept_id",
)


class TftDataError(RuntimeError):
    """Errores de la construcción del dataset del TFT.

    Cubre: columna futura derivada de `sales` (guard anti-fuga), columnas
    exógenas ausentes en el frame, historia con fechas posteriores al origen y
    series con huecos temporales.
    """


# ─── Listas de exógenas ─────────────────────────────────────────────────────────


def tft_exog_columns(config: str) -> tuple[list[str], list[str]]:
    """Columnas `futr_exog` y columnas fuente del `stat_exog` de una configuración.

    Args:
        config: `"A"` o `"B"` (la Config. C está fuera del alcance de S4,
            D-23).

    Returns:
        `(futr_list, static_source_columns)`. `futr_list` son los nombres de
        las exógenas futuras (calendario, `sell_price_available`, `sell_price`,
        `snap` y, en B, las 40 macro). `static_source_columns` son las
        columnas de jerarquía a las que `build_static_df` aplica one-hot — los
        nombres finales del `stat_exog` dependen de las categorías presentes
        en los datos, por eso los devuelve `build_static_df`.

    Raises:
        TftDataError: si `config` no es `"A"`/`"B"`, o si alguna columna
            futura empieza por `sales_` (derivada de la historia de ventas).
        DatasetError: propagado desde `dataset.resolve_feature_specs`.
    """
    if config not in ("A", "B"):
        raise TftDataError(f"config={config!r} inválida para el TFT; usar 'A' o 'B'.")

    sales_names = {spec.name for spec in SALES_SPECS}
    spec_names = [
        spec.name
        for spec in dataset.resolve_feature_specs(config)
        if spec.name not in sales_names
    ]
    futr = list(dict.fromkeys([*spec_names, *dataset._BASE_RAW_COLUMNS]))

    leaking = [c for c in futr if c.startswith("sales_")]
    if leaking:
        raise TftDataError(
            f"Columnas futuras derivadas de `sales` en la Config. {config}: "
            f"{leaking}. El TFT debe aprender de la historia cruda de `y`, no "
            "de lags/rolling precomputados (D-26)."
        )
    calendar_missing = [s.name for s in CALENDAR_SPECS if s.name not in futr]
    if calendar_missing:
        raise TftDataError(
            f"Faltan columnas de calendario en futr_exog: {calendar_missing}."
        )
    return futr, list(STATIC_SOURCE_COLUMNS)


# ─── Estáticas ──────────────────────────────────────────────────────────────────


def build_static_df(frame: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """`static_df` con one-hot de la jerarquía, una fila por serie.

    Pasar a esta función la unión de las identidades de train y validación
    (no solo train): así el vocabulario de categorías es el mismo en `fit` y en
    `predict`, y las series que solo aparecen en 2015 (altas tardías) tienen
    sus columnas definidas.

    Args:
        frame: frame con `item_id`, `store_id` y `STATIC_SOURCE_COLUMNS`.

    Returns:
        `(static_df, stat_list)`: `static_df` con `unique_id` y las columnas
        one-hot `Float32` (nombre `{columna}_{valor}`, orden alfabético);
        `stat_list` la lista de esas columnas, para `stat_exog_list`.
    """
    series = (
        frame.select("item_id", *STATIC_SOURCE_COLUMNS)
        .unique(subset=["item_id", "store_id"], keep="first")
        .with_columns(
            pl.struct("item_id", "store_id")
            .map_elements(
                lambda s: make_unique_id(s["item_id"], s["store_id"]),
                return_dtype=pl.Utf8,
            )
            .alias("unique_id")
        )
    )
    dummies = series.select("unique_id", *STATIC_SOURCE_COLUMNS).to_dummies(
        columns=list(STATIC_SOURCE_COLUMNS), separator="_"
    )
    stat_list = sorted(c for c in dummies.columns if c != "unique_id")
    static_df = (
        dummies.select("unique_id", *stat_list)
        .with_columns([pl.col(c).cast(pl.Float32) for c in stat_list])
        .sort("unique_id")
    )
    return static_df, stat_list


# ─── Paneles ─────────────────────────────────────────────────────────────────────


def frame_to_panel(frame: pl.DataFrame, futr_list: Sequence[str]) -> pl.DataFrame:
    """Convierte un frame de `load_modeling_frame` al formato Nixtla.

    Args:
        frame: salida (ya `collect()`) de `dataset.load_modeling_frame`.
        futr_list: columnas exógenas futuras a conservar.

    Returns:
        `DataFrame` con `unique_id` (str), `ds` (Date), `y` (Float32) y las
        `futr_list` en `Float32` con nulos/NaN rellenados con `0.0`, ordenado
        por `(unique_id, ds)`.

    Raises:
        TftDataError: si alguna `futr_list` empieza por `sales_` o falta en
            `frame`.
    """
    leaking = [c for c in futr_list if c.startswith("sales_")]
    if leaking:
        raise TftDataError(f"futr_exog no puede contener columnas sales_*: {leaking}.")
    missing = [
        c
        for c in ("item_id", "store_id", "date", "sales", *futr_list)
        if c not in frame.columns
    ]
    if missing:
        raise TftDataError(f"Faltan columnas en el frame de modelado: {missing}.")

    return frame.select(
        pl.concat_str([pl.col("item_id"), pl.lit("__"), pl.col("store_id")]).alias(
            "unique_id"
        ),
        pl.col("date").alias("ds"),
        pl.col("sales").cast(pl.Float32).alias("y"),
        *[pl.col(c).cast(pl.Float32).fill_nan(0.0).fill_null(0.0) for c in futr_list],
    ).sort(["unique_id", "ds"])


def build_panel(split: str, config: str, dev: bool = False) -> pl.DataFrame:
    """Panel Nixtla de un split (`train`/`val`/`test`) y una configuración.

    Se apoya en `dataset.load_modeling_frame`, que ya aplica el rezago macro
    de H-09 (D-15), la ventana `MODEL_TRAIN_START_EFFECTIVE..M5_TRAIN_END` y el
    filtro `is_active == 1` SOLO en train.

    Returns:
        Ver `frame_to_panel`.
    """
    futr_list, _ = tft_exog_columns(config)
    frame = dataset.load_modeling_frame(split, config, dev=dev).collect()
    panel = frame_to_panel(frame, futr_list)
    del frame
    return panel


# ─── Guardas ─────────────────────────────────────────────────────────────────────


def assert_contiguous_panel(panel: pl.DataFrame) -> None:
    """Verifica que cada serie tiene un `ds` diario SIN huecos.

    `neuralforecast` asume series contiguas a la frecuencia declarada; un hueco
    desalinearía la ventana de entrada (el rezago `k` dejaría de ser `k` días).
    Dentro de train, el filtro `is_active == 1` solo recorta el INICIO de cada
    serie (D-13), no debería abrir huecos intermedios; esta guarda lo comprueba
    en vez de suponerlo.

    Raises:
        TftDataError: si alguna serie tiene `n_filas != (max(ds) - min(ds)) + 1`.
    """
    stats = panel.group_by("unique_id").agg(
        pl.len().alias("n"),
        ((pl.col("ds").max() - pl.col("ds").min()).dt.total_days() + 1).alias("span"),
    )
    bad = stats.filter(pl.col("n") != pl.col("span"))
    if bad.height:
        raise TftDataError(
            f"{bad.height} serie(s) con huecos temporales (p. ej. "
            f"{bad['unique_id'][0]!r}); neuralforecast exige series contiguas."
        )


def assert_no_future_in_history(df: pl.DataFrame, origin_date: date) -> None:
    """Falla si el `df` de una predicción contiene `ds` posterior al origen.

    Es la garantía anti-fuga del protocolo de LightGBM: para la ventana con
    origen `T`, ningún `y` de `T+1..T+28` puede entrar al `df` que recibe
    `NeuralForecast.predict`.

    Raises:
        TftDataError: si `df["ds"].max() > origin_date`.
    """
    last = df["ds"].max()
    if last is not None and last > origin_date:
        raise TftDataError(
            f"La historia de la predicción contiene ds={last} > origen "
            f"{origin_date}: fuga de información del horizonte."
        )


def window_inputs(
    history: pl.DataFrame,
    origin_date: date,
    horizon: int,
    input_size: int,
    futr_list: Sequence[str],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """`df` y `futr_df` de `NeuralForecast.predict` para un origen `T`.

    `df` = historia de las últimas `input_size` fechas hasta `T` INCLUSIVE (con
    `y` y exógenas); `futr_df` = `unique_id`, `ds` y exógenas de `T+1..T+horizon`
    (sin `y`). Recortar la historia a `input_size` días no cambia el
    pronóstico: el TFT solo mira la última ventana de entrada por serie (la
    normalización `robust` se calcula sobre esa misma ventana), y evita
    materializar ~37 M de filas en cada una de las 13 predicciones.

    Raises:
        TftDataError: si `history` contiene fechas posteriores a `T` en `df`
            (no puede ocurrir por construcción, pero se verifica) o si `futr_df`
            no cubre `T+1..T+horizon`.
    """
    lower = origin_date - timedelta(days=input_size - 1)
    upper = origin_date + timedelta(days=horizon)
    df = history.filter((pl.col("ds") >= lower) & (pl.col("ds") <= origin_date))
    assert_no_future_in_history(df, origin_date)
    futr_df = history.filter(
        (pl.col("ds") > origin_date) & (pl.col("ds") <= upper)
    ).select("unique_id", "ds", *futr_list)
    n_days = futr_df["ds"].n_unique()
    if n_days != horizon:
        raise TftDataError(
            f"futr_df cubre {n_days} día(s) para el origen {origin_date}; se "
            f"esperaban {horizon}."
        )
    return df, futr_df
