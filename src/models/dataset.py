"""
Ensamblado del dataset de modelado y corrección del hallazgo H-09 (Sprint S3, Fase 2).

`features_final/` (Sprint S2) es un artefacto CAUSAL respecto de cada fila
`t`: `FRED_ALIGN_LAG_MONTHS=1` garantiza que la macro de la fecha `t` proviene
de `mes(t) - 1`, publicado antes de `t`. Pero un pronóstico DIRECTO a
horizonte `M5_FORECAST_HORIZON=28` no se evalúa fila a fila — se evalúa desde
un ORIGEN `T` fijo, y en el paso `j`-ésimo (`j=1..28`) la fecha objetivo es
`T+j`. La garantía de S2 no dice nada sobre si la macro de `T+j` estaba
publicada en `T`; en general NO lo está: si `T` cae a mediados de un mes, los
días del horizonte que caen en el mes siguiente reciben (bajo la sola regla
de S2) la macro de ese mismo mes, publicada el día 1 de ESE mes — es decir,
después de `T`. Es el mismo error conceptual que D-12 corrigió para
`sales_lag_*`/`sales_roll_*` (causalidad de la tabla vs. disponibilidad a
horizonte del esquema de pronóstico), sin corregir para la macro: por eso
`macro_derived_specs` etiqueta sus 46 columnas como `family="known"`, y
`_HORIZON_EXEMPT_FAMILIES` en `src/features/temporal.py` las exime de
`assert_horizon_safe` — exención correcta para la causalidad de tabla,
insuficiente para la disponibilidad a horizonte.

La solución (H-09, ver `src/config.py::MACRO_MODEL_LAG_MONTHS`) es un rezago
EFECTIVO de modelado de 2 meses, aplicado aquí — nunca en `features_final/`,
que no se reconstruye — al ensamblar el dataset de un modelo concreto, que es
el único punto donde se conoce el origen `T` de cada ventana de pronóstico.
Con rezago 2: para todo `t <= T + 28`, `mes(t) <= mes(T) + 1`, luego
`mes(t) - 2 <= mes(T) - 1`, que es exactamente lo publicado en `T` bajo la
regla de S2 (rezago 1). `apply_macro_model_lag` implementa esta corrección;
`assert_macro_available_at_origin` la verifica sobre el frame ya ensamblado,
contra las ventanas de `src/models/splits.py`.

Este módulo también resuelve las tres configuraciones de features (A/B/C)
del diseño experimental (§4.4 del plan maestro), ANIDADas por construcción
(`cols(A) ⊂ cols(C) ⊂ cols(B)`), y la codificación entera determinista de las
columnas categóricas, compartida entre las tres configuraciones para que la
comparación A/B/C no se confunda con un artefacto de una codificación
distinta entre brazos.

Segundo warm-up descubierto por H-09: `MODEL_TRAIN_START_EFFECTIVE`
-----------------------------------------------------------------------
`MODEL_TRAIN_START` (D-14, `src/config.py`) se fijó mirando solo el warm-up
de `sales_lag_365`. Al ensamblar por primera vez el dataset de las Config.
B/C con el rezago de H-09 apareció un SEGUNDO warm-up, independiente del de
`sales`: el frame macro mensual arranca en 2010-12 y la covariable `_yoy`
necesita 12 meses de historia (primer valor no nulo en 2011-12); con
`MACRO_MODEL_LAG_MONTHS=2`, los primeros 3 días de `MODEL_TRAIN_START`
(2012-01-29..2012-01-31) piden el mes fuente 2011-11 — un mes antes del
primero disponible — y quedan con `_yoy` NULL.
`MODEL_TRAIN_START_EFFECTIVE = "2012-02-01"` (`src/config.py`) es el MÁXIMO
de ambos warm-ups y es el origen real de entrenamiento de las tres
configuraciones (también de A, que no usa macro: `MODEL_TRAIN_START` existe
para que las tres compartan una única ventana, D-14). `load_modeling_frame`
filtra el split `"train"` por `MODEL_TRAIN_START_EFFECTIVE`, no por
`MODEL_TRAIN_START`.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Sequence

import polars as pl

from src.config import (
    CENSUS_COLUMN_PREFIX,
    CENSUS_MARTS_CATEGORIES,
    FEATURES_FINAL_DEV_DIR,
    FEATURES_FINAL_DIR,
    FRED_COLUMN_PREFIX,
    FRED_EXTENDED_INDICATORS,
    M5_FORECAST_HORIZON,
    M5_TEST_END_EFFECTIVE,
    M5_TEST_START,
    M5_TRAIN_END,
    M5_VAL_END,
    M5_VAL_START,
    MACRO_MODEL_LAG_MONTHS,
    MODEL_TRAIN_START_EFFECTIVE,
)
from src.features.build_features import load_features_final
from src.features.macro_selection import load_selection
from src.features.registry import (
    CALENDAR_SPECS,
    FLAG_SPECS,
    SALES_SPECS,
    macro_derived_specs,
)
from src.features.scaling import macro_columns
from src.features.temporal import FeatureSpec, assert_horizon_safe
from src.models.splits import ForecastWindow

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
_MACRO_PROVENANCE_COL = "macro_source_month"
# Columna auxiliar temporal usada solo dentro de `apply_macro_model_lag`; se
# renombra de vuelta a `_MACRO_PROVENANCE_COL` antes de devolver el frame, así
# que nunca es visible fuera de esta función.
_TARGET_MONTH_COL = "_target_macro_source_month"

_VALID_CONFIGS: tuple[str, ...] = ("A", "B", "C")
_VALID_SPLITS: tuple[str, ...] = ("train", "val", "test")

# Config. A (§4.4 del plan): columnas base fuera del registro de S2 — no son
# `FeatureSpec` porque ya existían en la capa silver de S1
# (`feature_store_schema`), no se derivaron en S2.
_BASE_RAW_COLUMNS: tuple[str, ...] = ("sell_price", "snap")

# Categóricas de la Config. A. `dept_id`/`state_id`/`event_type_1` no están en
# el registro de S2 (son columnas base de S1), igual que `_BASE_RAW_COLUMNS`.
CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "event_name_1",
    "event_type_1",
)

# Banderas de régimen (D-13): SOLO delimitan qué filas se usan para entrenar,
# NUNCA son input del modelo. Se listan aquí para que los tests puedan
# verificar por nombre que ninguna configuración las incluye jamás.
REGIME_FLAG_COLUMNS: tuple[str, ...] = ("has_full_history", "is_active")

# Columnas de identificación/objetivo que `load_modeling_frame` conserva
# además de las features resueltas por `resolve_feature_columns`, para que
# el llamador pueda particionar por serie, ordenar por fecha y extraer el
# target sin tener que releer el feature store. `_MACRO_PROVENANCE_COL` se
# conserva también (aunque nunca es un input del modelo) para que
# `assert_macro_available_at_origin` pueda auditar el frame YA ENSAMBLADO,
# sin tener que reconstruirlo desde cero solo para verificarlo.
_KEY_AND_TARGET_COLUMNS: tuple[str, ...] = (
    "item_id",
    "store_id",
    "date",
    "d",
    "sales",
    _MACRO_PROVENANCE_COL,
)

# El split de train usa `MODEL_TRAIN_START_EFFECTIVE` (2012-02-01), NO
# `MODEL_TRAIN_START` (2012-01-29, D-14): ver el docstring del módulo. Es el
# máximo de dos warm-ups (`sales_lag_365` y la macro `_yoy` bajo H-09) y se
# aplica por igual a las tres configuraciones — incluida A, que no usa
# ninguna covariable macro — precisamente para que las tres compartan una
# única ventana de entrenamiento (D-14).
_SPLIT_DATE_RANGE: dict[str, tuple[str, str]] = {
    "train": (MODEL_TRAIN_START_EFFECTIVE, M5_TRAIN_END),
    "val": (M5_VAL_START, M5_VAL_END),
    "test": (M5_TEST_START, M5_TEST_END_EFFECTIVE),
}

# Años de partición a leer por split. Cada uno incluye UN año de margen
# ANTERIOR al rango de fechas real del split: `MACRO_MODEL_LAG_MONTHS=2`
# retrocede como mucho 2 meses desde `mes(t)`, lo que cruza como mucho una
# frontera de año calendario (fechas de enero o febrero retroceden a
# noviembre/diciembre del año anterior). Sin este margen, `apply_macro_model_lag`
# no encontraría el `macro_source_month` necesario para los primeros días de
# cada split y esos días quedarían con macro NULL.
_SPLIT_YEARS: dict[str, list[int]] = {
    "train": [2011, 2012, 2013, 2014],
    "val": [2014, 2015],
    "test": [2015, 2016],
}


class DatasetError(RuntimeError):
    """Errores del ensamblado del dataset de modelado.

    Cubre: una `config`/`split` no reconocidos, ausencia de columnas macro
    donde se esperaban, nulos macro dentro de la ventana de modelado tras
    `apply_macro_model_lag` (indicaría que el margen de años no cubre el
    rezago), y la verificación de disponibilidad macro a horizonte
    (`assert_macro_available_at_origin`).
    """


# ─── Resolución de columnas macro por configuración ───────────────────────────


def _all_raw_macro_columns() -> list[str]:
    """Las 23 columnas macro crudas del catálogo declarado en `src/config.py`.

    Se construye desde el catálogo NOMINAL (`FRED_EXTENDED_INDICATORS` +
    `CENSUS_MARTS_CATEGORIES`), no desde un artefacto en disco: es
    determinista y no requiere leer `features_final/` solo para enumerar
    columnas macro de la Config. B.

    OJO con el nombre de las columnas Census: NO es `census_{categoría}`. La
    cadena real de nombrado son dos pasos en dos módulos distintos —
    `src/data/etl_census.py` renombra las columnas a `marts_{código}` y
    después `align.monthly_to_daily(prefix=CENSUS_COLUMN_PREFIX)` antepone
    `census_` — de modo que el nombre canónico lleva el infijo `marts_`:
    `census_marts_4451`. Reconstruirlo sin él producía columnas fantasma
    (`census_4451_z`) que dejaban a la Config. B —el brazo de tratamiento de
    H₁— entrenando sin las 3 series del Census, que es justo lo que H-05
    añadió para tener una fuente independiente de FRED.
    """
    return [f"{FRED_COLUMN_PREFIX}{k}" for k in FRED_EXTENDED_INDICATORS] + [
        f"{CENSUS_COLUMN_PREFIX}marts_{k}" for k in CENSUS_MARTS_CATEGORIES
    ]


def _sell_price_available_spec() -> FeatureSpec:
    """Recupera el `FeatureSpec` de `sell_price_available` desde `FLAG_SPECS`.

    Es la única de las 3 banderas de régimen que SÍ es input del modelo (D-13:
    informa si hay precio, a diferencia de `is_active`/`has_full_history`, que
    solo filtran filas).
    """
    (spec,) = [s for s in FLAG_SPECS if s.name == "sell_price_available"]
    return spec


def resolve_feature_specs(config: str) -> list[FeatureSpec]:
    """Resuelve el catálogo de `FeatureSpec` de una configuración A/B/C.

    Args:
        config: `"A"`, `"B"` o `"C"`.

    Returns:
        Config. A: las 14 `FeatureSpec` de familia H28 de `SALES_SPECS`
        (`sales_lag_28`, `sales_lag_365`, 12 `sales_roll_*_h28`) + las 12
        `CALENDAR_SPECS` + `sell_price_available`.
        Config. B: A + las 46 `FeatureSpec` derivadas (`_z`/`_yoy`) de las 23
        columnas macro crudas del catálogo completo.
        Config. C: A + las 4 `FeatureSpec` derivadas de las columnas de
        `macro_feature_selection.json::config_c_columns` (leídas con
        `load_selection`, NUNCA re-derivadas).

    Raises:
        DatasetError: si `config` no es una de `"A"`, `"B"`, `"C"`.
    """
    if config not in _VALID_CONFIGS:
        raise DatasetError(
            f"config={config!r} inválida; debe ser una de {_VALID_CONFIGS}."
        )

    h28_specs = [spec for spec in SALES_SPECS if spec.family == "H28"]
    specs: list[FeatureSpec] = [
        *h28_specs,
        *CALENDAR_SPECS,
        _sell_price_available_spec(),
    ]

    if config == "B":
        specs += macro_derived_specs(_all_raw_macro_columns())
    elif config == "C":
        selection = load_selection()
        # `config_c_columns_note` del artefacto es explícito: son nombres
        # CRUDOS (sin sufijo `_z`/`_yoy`) — `macro_derived_specs` añade ambos
        # sufijos, que es exactamente lo que S3/S4 deben consumir.
        specs += macro_derived_specs(selection["config_c_columns"])

    return specs


def resolve_feature_columns(config: str) -> list[str]:
    """Nombres de columna de una configuración, verificados a horizonte h=28.

    Llama a `assert_horizon_safe` ANTES de devolver nada: es la salvaguarda
    que impide que una feature de familia H1 se cuele en el dataset de
    modelado e infle el [GATE] de S3 sin significado (ver D-12).

    Args:
        config: `"A"`, `"B"` o `"C"`.

    Returns:
        Nombres de columna de `resolve_feature_specs(config)` más las
        columnas base fuera del registro (`sell_price`, `snap`) y las
        categóricas (`CATEGORICAL_COLUMNS`).

    Raises:
        DatasetError: si `config` es inválida (propagado desde
            `resolve_feature_specs`).
        CausalityError: si alguna `FeatureSpec` resuelta es insegura para el
            horizonte `M5_FORECAST_HORIZON` (familia H1, o cualquier
            `min_available_lag` insuficiente).
    """
    specs = resolve_feature_specs(config)
    assert_horizon_safe(specs, M5_FORECAST_HORIZON)
    return (
        [spec.name for spec in specs]
        + list(_BASE_RAW_COLUMNS)
        + list(CATEGORICAL_COLUMNS)
    )


# ─── H-09: rezago macro efectivo de modelado ──────────────────────────────────


def apply_macro_model_lag(lazy: pl.LazyFrame) -> pl.LazyFrame:
    """Corrige H-09: recalcula las columnas macro con `MACRO_MODEL_LAG_MONTHS`.

    Implementación (ver docstring del módulo para la garantía matemática):

    1. Extrae el frame único `(macro_source_month, <columnas macro>)` de
       `lazy` — una función escalonada mensual, ~72 filas en el M5 completo,
       no 59 M. Esto asume que `lazy` cubre suficiente historia mensual para
       contener el `macro_source_month` que el paso 3 va a necesitar (ver
       `_SPLIT_YEARS` en `load_modeling_frame`, que añade el margen de un año).
    2. Calcula, por fila del frame principal, `target_source_month =
       mes(date) - MACRO_MODEL_LAG_MONTHS`.
    3. Une (`join`) el frame principal (sin sus columnas macro originales)
       contra el frame único del paso 1, por `target_source_month ==
       macro_source_month`, reemplazando las columnas macro.
    4. Actualiza `macro_source_month` al nuevo valor (`target_source_month`),
       para que la procedencia quede auditable sobre el frame resultante —
       mismo principio que la columna de procedencia de D-02.

    Se aplica a TODAS las columnas macro presentes (crudas y derivadas:
    `macro_columns()` las detecta por prefijo `fred_`/`census_`, y no excluye
    los sufijos `_z`/`_yoy` — a diferencia de
    `build_features.py::_split_macro_columns`, que sí los excluye porque solo
    quiere las crudas). Aquí se quieren AMBAS, porque H-09 afecta por igual a
    una covariable macro cruda y a su versión normalizada.

    Args:
        lazy: frame con, al menos, `date`, `macro_source_month` y las
            columnas macro (`fred_*`/`census_*`) — típicamente
            `load_features_final(...)`.

    Returns:
        El mismo frame con las columnas macro (incluida
        `macro_source_month`) sustituidas por su valor con rezago efectivo
        de `MACRO_MODEL_LAG_MONTHS` meses. El join es LEFT y no duplica ni
        pierde filas: el frame del paso 1 es único por `macro_source_month`.

    Raises:
        DatasetError: si falta la columna de procedencia, o si no se
            encuentra ninguna columna macro en `lazy`.
    """
    names = lazy.collect_schema().names()
    if _MACRO_PROVENANCE_COL not in names:
        raise DatasetError(
            f"El frame recibido no tiene la columna de procedencia "
            f"'{_MACRO_PROVENANCE_COL}'; no parece ser un `features_final` "
            "válido."
        )

    macro_cols = macro_columns(names)
    if not macro_cols:
        raise DatasetError(
            "No se encontraron columnas macro (fred_*/census_*) en el frame "
            "recibido: no hay nada sobre lo que aplicar el rezago de H-09."
        )

    macro_by_month = (
        lazy.select(_MACRO_PROVENANCE_COL, *macro_cols)
        .unique(subset=[_MACRO_PROVENANCE_COL], keep="first")
        .rename({_MACRO_PROVENANCE_COL: _TARGET_MONTH_COL})
    )

    return (
        lazy.drop(macro_cols)
        .with_columns(
            pl.col("date")
            .dt.truncate("1mo")
            .dt.offset_by(f"-{MACRO_MODEL_LAG_MONTHS}mo")
            .alias(_TARGET_MONTH_COL)
        )
        .drop(_MACRO_PROVENANCE_COL)
        .join(macro_by_month, on=_TARGET_MONTH_COL, how="left")
        .rename({_TARGET_MONTH_COL: _MACRO_PROVENANCE_COL})
    )


def assert_macro_available_at_origin(
    frame: pl.LazyFrame | pl.DataFrame, windows: Sequence[ForecastWindow]
) -> None:
    """Verifica, sobre el frame YA ENSAMBLADO, que H-09 se sostiene en cada ventana.

    Para cada `window` y cada día `t` de su horizonte (`window.target_days`),
    exige `macro_source_month(t) < mes(window.origin_date)`: la macro
    asociada a `t` debe haberse publicado (bajo la regla de rezago de 1 mes
    de S2, `FRED_ALIGN_LAG_MONTHS`) antes del origen de la ventana, nunca
    después. Es la misma desigualdad que ya usa
    `build_feature_store.py`/`test_join_preserves_the_anti_look_ahead_
    guarantee` para R07, pero comparada contra `mes(origin_date)` en vez de
    `mes(t)` — la diferencia exacta entre causalidad de tabla y disponibilidad
    a horizonte que motiva H-09.

    Args:
        frame: frame ya ensamblado (con `apply_macro_model_lag` aplicado),
            con columnas `date` y `macro_source_month`.
        windows: ventanas a verificar (típicamente `validation_windows()` o
            `test_windows()`).

    Raises:
        DatasetError: si alguna fila, dentro de alguna ventana, tiene
            `macro_source_month >= mes(origin_date)`. El mensaje identifica
            la primera ventana infractora y cuántas filas violan la garantía.
    """
    df = frame.collect() if isinstance(frame, pl.LazyFrame) else frame

    total_violations = 0
    first: tuple[ForecastWindow, dict] | None = None
    for window in windows:
        origin_month_start = date(window.origin_date.year, window.origin_date.month, 1)
        in_window = df.filter(
            (pl.col("date") >= window.target_start)
            & (pl.col("date") <= window.target_end)
        )
        bad = in_window.filter(pl.col(_MACRO_PROVENANCE_COL) >= origin_month_start)
        if bad.height > 0:
            total_violations += bad.height
            if first is None:
                first = (window, bad.row(0, named=True))

    if total_violations:
        window, row = first
        raise DatasetError(
            f"{total_violations} fila(s) violan la disponibilidad macro a "
            f"horizonte (H-09): la ventana con origen {window.origin_date} "
            f"tiene al menos una fecha objetivo cuyo "
            f"'{_MACRO_PROVENANCE_COL}' ({row[_MACRO_PROVENANCE_COL]}) no "
            f"estaría publicado en el origen. Revisar `apply_macro_model_lag` "
            "o `MACRO_MODEL_LAG_MONTHS`."
        )


def _assert_no_macro_nulls_in_window(
    lazy: pl.LazyFrame, start: date, end: date, macro_cols: Sequence[str]
) -> None:
    """Falla ruidosamente si `apply_macro_model_lag` dejó nulos macro en `start..end`.

    Solo audita `macro_cols` — las columnas macro que la configuración
    resuelta REALMENTE va a usar (intersección de `resolve_feature_columns`
    con las columnas macro presentes) — no todas las columnas macro del
    universo: la Config. A no usa ninguna, y sería incorrecto bloquearla por
    un nulo en una columna que ni siquiera va a entrar al modelo.

    Con `MODEL_TRAIN_START_EFFECTIVE = 2012-02-01` (el máximo de los dos
    warm-ups — `sales_lag_365` y la macro `_yoy` bajo H-09, ver docstring del
    módulo) no debería haber NINGÚN nulo macro dentro de la ventana de
    modelado, para ninguna de las tres familias (cruda, `_z`, `_yoy`): un
    nulo aquí indicaría que el margen de años de `_SPLIT_YEARS` no alcanza a
    cubrir el rezago, o que `MODEL_TRAIN_START_EFFECTIVE` dejó de ser el
    máximo de ambos warm-ups tras un cambio en `MACRO_MODEL_LAG_MONTHS` o en
    la historia macro disponible.
    """
    if not macro_cols:
        return

    counts = (
        lazy.select([pl.col(c).is_null().sum().alias(c) for c in macro_cols])
        .collect()
        .row(0, named=True)
    )
    offending = {col: n for col, n in counts.items() if n > 0}
    if offending:
        raise DatasetError(
            f"Tras aplicar el rezago macro de modelado (H-09, "
            f"MACRO_MODEL_LAG_MONTHS={MACRO_MODEL_LAG_MONTHS}), "
            f"{sum(offending.values()):,} valor(es) macro quedaron NULL en "
            f"la ventana {start}..{end}: {offending}. Se esperaba cobertura "
            "completa; revisar el margen de años cargado en `_SPLIT_YEARS`."
        )


# ─── Ensamblado del dataset de modelado ───────────────────────────────────────


def load_modeling_frame(split: str, config: str, dev: bool = False) -> pl.LazyFrame:
    """Ensambla el dataset de modelado de un split y una configuración de features.

    Orden de operaciones (cada una documentada en su propia función):
    1. Carga `features_final` con el margen de años de `_SPLIT_YEARS` (incluye
       un año de margen anterior al split, necesario para que
       `apply_macro_model_lag` encuentre el `macro_source_month` de los
       primeros días del split).
    2. Aplica el rezago macro de modelado (`apply_macro_model_lag`, H-09).
    3. Filtra a la ventana real del split (`date` dentro de su rango oficial
       — para `"train"`, `MODEL_TRAIN_START_EFFECTIVE..M5_TRAIN_END`, NO
       `MODEL_TRAIN_START`: ver docstring del módulo). **Solo en `"train"`**
       filtra además a `is_active == 1` (D-13: excluye filas anteriores a la
       introducción del ítem en esa tienda). En `"val"`/`"test"` NO se filtra:
       el WRMSSE se define sobre todas las series-día del horizonte, y
       descartar filas al predecir haría que cada modelo se evaluara sobre un
       conjunto distinto.
    4. Verifica que no queden nulos, dentro de esa ventana, en las columnas
       macro que la configuración pedida REALMENTE usa
       (`_assert_no_macro_nulls_in_window`) — la Config. A no tiene ninguna
       columna macro y por tanto nunca puede fallar por este motivo.
    5. Selecciona las columnas de la configuración (`resolve_feature_columns`)
       más las columnas de identificación/objetivo/auditoría
       (`item_id`, `store_id`, `date`, `d`, `sales`, `macro_source_month`) —
       esta última nunca es un input del modelo, se conserva solo para que
       `assert_macro_available_at_origin` pueda auditar el frame ya
       ensamblado sin tener que reconstruirlo.

    Args:
        split: `"train"`, `"val"` o `"test"`.
        config: `"A"`, `"B"` o `"C"`.
        dev: si es `True`, lee `FEATURES_FINAL_DEV_DIR` (subset `FOODS_3`) en
            vez del artefacto completo.

    Returns:
        `LazyFrame` con las columnas de la configuración pedida más las de
        identificación/objetivo, filtrado al rango oficial del split.

    Raises:
        DatasetError: si `split` no es una de `"train"/"val"/"test"`, si
            `config` es inválida (propagado), o si quedan nulos macro en la
            ventana de modelado.
        CausalityError: propagado desde `resolve_feature_columns` si la
            configuración resultara insegura a horizonte.
    """
    if split not in _VALID_SPLITS:
        raise DatasetError(
            f"split={split!r} inválido; debe ser una de {_VALID_SPLITS}."
        )

    base_dir = FEATURES_FINAL_DEV_DIR if dev else FEATURES_FINAL_DIR
    years = _SPLIT_YEARS[split]
    start_date = date.fromisoformat(_SPLIT_DATE_RANGE[split][0])
    end_date = date.fromisoformat(_SPLIT_DATE_RANGE[split][1])

    # `resolve_feature_columns` se resuelve ANTES de tocar el frame: además
    # de validar `config`, determina qué columnas macro importan de verdad
    # para esta configuración (ver `_assert_no_macro_nulls_in_window`).
    feature_columns = resolve_feature_columns(config)

    lazy = load_features_final(years=years, base_dir=base_dir)
    lazy = apply_macro_model_lag(lazy)
    lazy = lazy.filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))

    # `is_active` filtra SOLO en entrenamiento. D-13 la define como criterio
    # para EXCLUIR FILAS DE ENTRENAMIENTO anteriores a la introducción del
    # ítem en esa tienda, nunca como input del modelo; aplicarla también a
    # val/test sería un error distinto y más grave: el WRMSSE pondera y
    # escala sobre TODAS las series-día del horizonte (es la definición
    # oficial del M5), así que descartar filas al predecir haría que cada
    # modelo se evaluara sobre un conjunto ligeramente distinto y las cifras
    # del Cap. 4 dejarían de ser comparables entre sí. Medido en el subset
    # dev: filtrar en validación perdía 13.704 filas de 2.993.172, de forma
    # silenciosa y desigual entre series.
    if split == "train":
        lazy = lazy.filter(pl.col("is_active") == 1)

    names = lazy.collect_schema().names()
    relevant_macro_cols = [c for c in feature_columns if c in macro_columns(names)]
    _assert_no_macro_nulls_in_window(lazy, start_date, end_date, relevant_macro_cols)

    # Una columna de feature que la configuración pide y el artefacto no tiene
    # es SIEMPRE un error, nunca algo que se pueda ignorar: significa que el
    # modelo entrenaría sin una covariable que el diseño experimental declara
    # como parte de su tratamiento. Descartarla en silencio fue exactamente lo
    # que ocultó el bug de nombrado de las columnas Census (ver
    # `_all_raw_macro_columns`): la Config. B declaraba 82 columnas, el frame
    # entregaba 76, y nada lo señalaba.
    missing = [c for c in feature_columns if c not in names]
    if missing:
        raise DatasetError(
            f"La configuración {config!r} pide {len(missing)} columna(s) que "
            f"no existen en el artefacto: {missing}. Revisar la construcción "
            "del catálogo de columnas en `_all_raw_macro_columns` / "
            "`resolve_feature_columns`, o reconstruir la capa gold con "
            "`make features`."
        )

    # dict.fromkeys en vez de un set: conserva el orden y elimina duplicados
    # (p. ej. `item_id`/`store_id` ya están en `CATEGORICAL_COLUMNS`).
    keep = list(dict.fromkeys([*feature_columns, *_KEY_AND_TARGET_COLUMNS]))
    keep = [c for c in keep if c in names]

    return lazy.select(keep)


# ─── Codificación categórica ───────────────────────────────────────────────────


def encode_categoricals(
    frame: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, dict[str, int]]]:
    """Codifica `CATEGORICAL_COLUMNS` a enteros deterministas, compartidos por A/B/C.

    El mapeo se calcula por columna, ordenando alfabéticamente los valores
    distintos no nulos y asignándoles `0..n-1`: es determinista (no depende
    del orden de aparición en el frame) y reproducible entre llamadas sobre
    el mismo conjunto de valores. Se calcula UNA vez y se reutiliza para las
    tres configuraciones: si cada una tuviera su propia codificación, una
    comparación de importancia de variables entre A/B/C dejaría de ser
    limpia (el mismo entero significaría una tienda distinta según la
    configuración).

    Args:
        frame: frame que contiene, al menos, alguna de `CATEGORICAL_COLUMNS`.

    Returns:
        Tupla `(frame_codificado, mapeo)`: `frame_codificado` reemplaza cada
        columna categórica presente por su versión entera (`pl.Int32`, con
        `None` para valores no vistos en el ajuste); `mapeo` es
        `{columna: {valor_original: entero}}`, serializable a JSON y
        persistible para reproducir la codificación fuera de este proceso.
    """
    present = [c for c in CATEGORICAL_COLUMNS if c in frame.columns]
    mapping: dict[str, dict[str, int]] = {}
    encoded = frame

    for col in present:
        uniques = (
            frame.select(pl.col(col).cast(pl.Utf8).alias(col))
            .filter(pl.col(col).is_not_null())
            .unique()
            .sort(col)[col]
            .to_list()
        )
        col_map = {value: i for i, value in enumerate(uniques)}
        mapping[col] = col_map
        encoded = encoded.with_columns(
            pl.col(col)
            .cast(pl.Utf8)
            .replace_strict(col_map, default=None, return_dtype=pl.Int32)
            .alias(col)
        )

    return encoded, mapping
