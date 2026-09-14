"""
Contratos de datos formales del pipeline ETL (Sprint S1).

Este módulo define, con `pandera`, el esquema que debe cumplir cada artefacto
del pipeline. Los contratos se declaran ANTES de escribir las transformaciones:
el ETL debe producir exactamente lo que aquí se especifica, no al revés.

Capas del pipeline y su contrato asociado:

    raw (bronze)      CALENDAR_SCHEMA        data/raw/m5/calendar.csv
                      SELL_PRICES_SCHEMA     data/raw/m5/sell_prices.csv
                      FRED_MONTHLY_SCHEMA    data/raw/fred/fred_all_series.csv

    processed(silver) M5_LONG_SCHEMA         data/processed/m5_long/
                      FRED_DAILY_SCHEMA      data/processed/fred_daily.parquet
                      CENSUS_DAILY_SCHEMA    data/processed/census_retail_daily.parquet
                      feature_store_schema() data/processed/feature_store/

    processed (gold)  features_final_schema() data/processed/features_final/
                      Capa gold de Sprint S2: feature_store_schema() + las
                      features derivadas registradas en
                      src/features/registry.py (sales causales, calendario,
                      banderas de régimen y macro normalizada).

Convención de motores: los artefactos de alto volumen (M5, feature store) se
validan con `pandera.polars` porque el ETL los construye con polars en modo
streaming; las series macro, que son pequeñas, se validan con `pandera.pandas`.

Uso:
    from src.data.schemas import M5_LONG_SCHEMA, validate

    validate(df, M5_LONG_SCHEMA, "m5_long", sample=100_000)
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import pandas as pd
import pandera.pandas as pa_pd
import pandera.polars as pa_pl
import polars as pl

from src.config import (
    FRED_COLUMN_PREFIX,
    FRED_EXTENDED_INDICATORS,
    M5_CATEGORIES,
    M5_SALES_LAST_D,
    M5_STATES,
)
from src.features.registry import (
    CALENDAR_SPECS,
    FLAG_SPECS,
    SALES_SPECS,
    is_nullable,
    macro_derived_specs,
)
from src.features.temporal import FeatureSpec

logger = logging.getLogger(__name__)

# ─── Constantes de dominio usadas por los checks ─────────────────────────────
# Cota superior de ventas diarias por SKU. El máximo observado en el M5 es 763;
# 5.000 deja margen amplio y a la vez detecta corrupción por parsing (p. ej. si
# una columna se leyera como el índice del día en lugar de como unidades).
_MAX_DAILY_SALES = 5_000

# Cota superior de precio unitario en USD. El máximo observado es ~107.
_MAX_SELL_PRICE = 1_000.0

_EVENT_TYPES = ["Sporting", "Cultural", "National", "Religious"]


# ─── Capa raw (bronze) ────────────────────────────────────────────────────────

CALENDAR_SCHEMA = pa_pl.DataFrameSchema(
    {
        "date": pa_pl.Column(pl.Date, nullable=False, unique=True),
        "wm_yr_wk": pa_pl.Column(pl.Int32, pa_pl.Check.between(11101, 11621)),
        "wday": pa_pl.Column(pl.Int8, pa_pl.Check.between(1, 7)),
        "month": pa_pl.Column(pl.Int8, pa_pl.Check.between(1, 12)),
        "year": pa_pl.Column(pl.Int16, pa_pl.Check.between(2011, 2016)),
        "d": pa_pl.Column(pl.Int16, pa_pl.Check.between(1, 1969), unique=True),
        "event_name_1": pa_pl.Column(pl.String, nullable=True),
        "event_type_1": pa_pl.Column(
            pl.String, pa_pl.Check.isin(_EVENT_TYPES), nullable=True
        ),
        "event_name_2": pa_pl.Column(pl.String, nullable=True),
        "event_type_2": pa_pl.Column(
            pl.String, pa_pl.Check.isin(_EVENT_TYPES), nullable=True
        ),
        "snap_CA": pa_pl.Column(pl.Int8, pa_pl.Check.isin([0, 1])),
        "snap_TX": pa_pl.Column(pl.Int8, pa_pl.Check.isin([0, 1])),
        "snap_WI": pa_pl.Column(pl.Int8, pa_pl.Check.isin([0, 1])),
    },
    strict=False,  # weekday (nombre del día) se descarta; wday lo sustituye
    coerce=True,
    name="calendar",
    description="Calendario M5 normalizado: 1.969 días de 2011-01-29 a 2016-06-19.",
)

SELL_PRICES_SCHEMA = pa_pl.DataFrameSchema(
    {
        "store_id": pa_pl.Column(pl.String, nullable=False),
        "item_id": pa_pl.Column(pl.String, nullable=False),
        "wm_yr_wk": pa_pl.Column(pl.Int32, nullable=False),
        # El precio nunca es nulo en el archivo raw: la ausencia de precio se
        # representa por ausencia de fila (el ítem aún no se vendía en esa tienda).
        "sell_price": pa_pl.Column(
            pl.Float32, pa_pl.Check.between(0.01, _MAX_SELL_PRICE), nullable=False
        ),
    },
    strict=True,
    coerce=True,
    name="sell_prices",
    description="Precios semanales por tienda × ítem × semana Walmart.",
)

FRED_MONTHLY_SCHEMA = pa_pd.DataFrameSchema(
    {
        indicator: pa_pd.Column(float, nullable=True, required=False)
        for indicator in FRED_EXTENDED_INDICATORS
    },
    index=pa_pd.Index("datetime64[ns]", unique=True, name="date"),
    strict=False,
    coerce=True,
    name="fred_monthly",
    description=(
        "Series FRED en su frecuencia nativa mensual, índice = primer día del mes."
    ),
)


# ─── Capa processed (silver) ──────────────────────────────────────────────────

M5_LONG_SCHEMA = pa_pl.DataFrameSchema(
    {
        "item_id": pa_pl.Column(pl.String, nullable=False),
        "dept_id": pa_pl.Column(pl.String, nullable=False),
        "cat_id": pa_pl.Column(
            pl.String, pa_pl.Check.isin(list(M5_CATEGORIES)), nullable=False
        ),
        "store_id": pa_pl.Column(pl.String, nullable=False),
        "state_id": pa_pl.Column(
            pl.String, pa_pl.Check.isin(list(M5_STATES)), nullable=False
        ),
        "d": pa_pl.Column(
            pl.Int16, pa_pl.Check.between(1, M5_SALES_LAST_D), nullable=False
        ),
        "date": pa_pl.Column(pl.Date, nullable=False),
        # Las ventas nunca son nulas: un día sin ventas es un 0 explícito.
        # Esto es central para el M5 — el 78,4% de las series tiene >50% de ceros.
        "sales": pa_pl.Column(
            pl.Int16, pa_pl.Check.between(0, _MAX_DAILY_SALES), nullable=False
        ),
        "wm_yr_wk": pa_pl.Column(pl.Int32, nullable=False),
        # sell_price SÍ admite nulos tras el join: los días anteriores a la
        # introducción del ítem en esa tienda no tienen precio publicado.
        "sell_price": pa_pl.Column(
            pl.Float32,
            pa_pl.Check.between(0.01, _MAX_SELL_PRICE),
            nullable=True,
        ),
        "wday": pa_pl.Column(pl.Int8, pa_pl.Check.between(1, 7)),
        "month": pa_pl.Column(pl.Int8, pa_pl.Check.between(1, 12)),
        "year": pa_pl.Column(pl.Int16, pa_pl.Check.between(2011, 2016)),
        "event_name_1": pa_pl.Column(pl.String, nullable=True),
        "event_type_1": pa_pl.Column(pl.String, nullable=True),
        "event_name_2": pa_pl.Column(pl.String, nullable=True),
        "event_type_2": pa_pl.Column(pl.String, nullable=True),
        # Las tres banderas SNAP se conservan crudas en esta capa por fidelidad
        # a la fuente. El feature store las colapsa en una sola columna `snap`
        # resuelta según state_id (ver feature_store_schema).
        "snap_CA": pa_pl.Column(pl.Int8, pa_pl.Check.isin([0, 1])),
        "snap_TX": pa_pl.Column(pl.Int8, pa_pl.Check.isin([0, 1])),
        "snap_WI": pa_pl.Column(pl.Int8, pa_pl.Check.isin([0, 1])),
    },
    strict=True,
    coerce=True,
    name="m5_long",
    description=(
        "Ventas M5 en formato long (una fila por SKU × día) con calendario y "
        "precio incorporados. 30.490 series × 1.941 días = 59,2 M filas."
    ),
)

FRED_DAILY_SCHEMA = pa_pd.DataFrameSchema(
    {
        f"{FRED_COLUMN_PREFIX}{indicator}": pa_pd.Column(
            float, nullable=True, required=False
        )
        for indicator in FRED_EXTENDED_INDICATORS
    }
    | {
        # Columna de procedencia: el mes cuyo valor se está usando en esa fecha.
        # Existe para hacer auditable la ausencia de look-ahead bias — el test
        # de R07 verifica que source_month < mes(date) para toda fila.
        "fred_source_month": pa_pd.Column("datetime64[ns]", nullable=False),
    },
    index=pa_pd.Index("datetime64[ns]", unique=True, name="date"),
    strict=False,
    coerce=True,
    name="fred_daily",
    description=(
        "Series FRED expandidas a frecuencia diaria mediante forward-fill con "
        "rezago de 1 mes. fred_source_month documenta la procedencia de cada fila."
    ),
)

CENSUS_DAILY_SCHEMA = pa_pd.DataFrameSchema(
    {
        "census_source_month": pa_pd.Column("datetime64[ns]", nullable=False),
    },
    index=pa_pd.Index("datetime64[ns]", unique=True, name="date"),
    strict=False,  # las columnas census_* se descubren desde la respuesta MARTS
    coerce=True,
    name="census_daily",
    description=(
        "Ventas minoristas del US Census Bureau (MARTS) alineadas a diario con "
        "el mismo rezago de 1 mes que las series FRED."
    ),
)


def feature_store_schema(
    fred_columns: list[str] | None = None,
    census_columns: list[str] | None = None,
) -> pa_pl.DataFrameSchema:
    """Construye el contrato del feature store base a partir del M5 long.

    El esquema es dinámico porque el conjunto de columnas macro depende del
    catálogo FRED efectivamente descargado y de las series MARTS disponibles.

    Args:
        fred_columns: nombres de las columnas macro FRED presentes en el store.
            Si es None se asume el catálogo extendido completo, prefijado.
        census_columns: nombres de las columnas del Census Bureau presentes.

    Returns:
        Esquema polars del feature store base (capa silver, sin features
        derivados — los lags y rolling stats se agregan en Sprint S2).
    """
    if fred_columns is None:
        fred_columns = [
            f"{FRED_COLUMN_PREFIX}{ind}" for ind in FRED_EXTENDED_INDICATORS
        ]
    if census_columns is None:
        census_columns = []

    columns: dict[str, Any] = {
        name: col
        for name, col in M5_LONG_SCHEMA.columns.items()
        if not name.startswith("snap_")
    }

    # SNAP resuelto: el valor de snap_{state_id} correspondiente a cada fila.
    # Es una resolución relacional pura, no un feature aprendido, por lo que
    # pertenece a la capa silver y no a la de feature engineering.
    columns["snap"] = pa_pl.Column(pl.Int8, pa_pl.Check.isin([0, 1]), nullable=False)

    for name in fred_columns:
        columns[name] = pa_pl.Column(pl.Float32, nullable=True)
    for name in census_columns:
        columns[name] = pa_pl.Column(pl.Float32, nullable=True)

    # Procedencia macro: permite reconstruir qué mes alimentó cada fila diaria.
    columns["macro_source_month"] = pa_pl.Column(pl.Date, nullable=False)

    return pa_pl.DataFrameSchema(
        columns,
        strict=True,
        coerce=True,
        name="feature_store_base",
        description=(
            "Capa base del feature store: M5 long + macro alineada. Insumo "
            "directo del feature engineering de Sprint S2."
        ),
    )


def features_final_schema(
    fred_columns: list[str] | None = None,
    census_columns: list[str] | None = None,
    specs: Sequence[FeatureSpec] | None = None,
) -> pa_pl.DataFrameSchema:
    """Construye el contrato de la capa gold `features_final` (Sprint S2).

    Se genera EXTENDIENDO `feature_store_schema()` (por dict-comprehension
    sobre sus columnas, nunca redeclarándolas) y añadiendo las columnas
    derivadas del registro `src.features.registry`: un cambio en la capa
    silver (p. ej. una nueva columna FRED) se propaga aquí solo, sin editar
    este módulo.

    Las columnas derivadas se generan desde el registro y no se escriben a
    mano: el contrato y el código que produce `features_final` (S2, otra
    fase) comparten la misma fuente de verdad (`SALES_SPECS`,
    `CALENDAR_SPECS`, `FLAG_SPECS`, `macro_derived_specs`), así que no pueden
    divergir en silencio — si el registro cambia, este contrato cambia con
    él automáticamente.

    `strict=True` es la razón de ser de este contrato: sin él, una columna
    derivada NO registrada (p. ej. un experimento del ETL que se cuela sin
    pasar por `src/features/registry.py`) pasaría la validación sin que
    nada lo señale, y `docs/feature_catalog.md` —generado desde el mismo
    registro— quedaría describiendo un subconjunto de las columnas reales
    del artefacto.

    Nulabilidad: las derivadas causales de `sales` (familias H1/H28) SÍ son
    nullable, por el warm-up de `causal_expr`. Las de calendario y las
    banderas de régimen NO lo son, salvo `days_to_next_event` y
    `days_since_last_event`, que quedan NULL en los extremos del rango de
    `calendar.csv` sin evento futuro/pasado dentro de los datos (ver
    `src.features.registry.NULLABLE_CALENDAR_NAMES`). Las macro derivadas
    (`_z`, `_yoy`) son nullable, igual que la columna macro cruda de la que
    derivan. Toda esta lógica vive en `src.features.registry.is_nullable`,
    no aquí, por la misma razón de fuente única de verdad.

    Args:
        fred_columns: columnas FRED presentes (ver `feature_store_schema`).
            Si es None se asume el catálogo extendido completo, prefijado.
        census_columns: columnas del Census Bureau presentes. Si es None se
            asume que no hay ninguna.
        specs: catálogo de `FeatureSpec` derivadas a partir del cual generar
            las columnas adicionales. Si es None se construye como
            `SALES_SPECS + CALENDAR_SPECS + FLAG_SPECS +
            macro_derived_specs(fred_columns + census_columns)` — el
            catálogo completo de S2 para el conjunto de columnas macro
            efectivamente presentes.

    Returns:
        Esquema polars de la capa gold `features_final`.
    """
    if fred_columns is None:
        fred_columns = [
            f"{FRED_COLUMN_PREFIX}{ind}" for ind in FRED_EXTENDED_INDICATORS
        ]
    if census_columns is None:
        census_columns = []

    base_schema = feature_store_schema(
        fred_columns=fred_columns, census_columns=census_columns
    )
    columns: dict[str, Any] = {name: col for name, col in base_schema.columns.items()}

    if specs is None:
        macro_columns = [*fred_columns, *census_columns]
        specs = [
            *SALES_SPECS,
            *CALENDAR_SPECS,
            *FLAG_SPECS,
            *macro_derived_specs(macro_columns),
        ]

    for spec in specs:
        columns[spec.name] = pa_pl.Column(spec.dtype, nullable=is_nullable(spec))

    return pa_pl.DataFrameSchema(
        columns,
        strict=True,
        coerce=True,
        name="features_final",
        description=(
            "Capa gold de Sprint S2: feature_store_schema() + features "
            "derivadas (sales causales, calendario, banderas de régimen y "
            "macro normalizada), generadas desde src.features.registry."
        ),
    )


# ─── Utilidades de validación ─────────────────────────────────────────────────


class SchemaValidationError(RuntimeError):
    """Se lanza cuando un artefacto del pipeline incumple su contrato."""


def validate(
    df: pl.DataFrame | pl.LazyFrame | pd.DataFrame,
    schema: pa_pl.DataFrameSchema | pa_pd.DataFrameSchema,
    name: str,
    sample: int | None = None,
    seed: int = 42,
) -> None:
    """Valida un DataFrame contra su contrato y lanza si no lo cumple.

    Args:
        df: objeto a validar. Un LazyFrame se materializa solo si se pide
            muestreo; en caso contrario pandera lo valida perezosamente.
        schema: contrato pandera correspondiente al motor de `df`.
        name: nombre del artefacto, usado en los mensajes de log y de error.
        sample: si se indica, valida solo n filas aleatorias en lugar del
            frame completo. Necesario para artefactos de decenas de millones
            de filas, donde una validación exhaustiva de checks por fila
            costaría más que la propia transformación.
        seed: semilla del muestreo, para que la validación sea reproducible.

    Raises:
        SchemaValidationError: si alguna columna, tipo o check falla. El
            mensaje incluye el reporte de fallos de pandera.
    """
    target = df
    if sample is not None:
        if isinstance(df, pl.LazyFrame):
            target = df.collect()
        if isinstance(target, pl.DataFrame) and target.height > sample:
            target = target.sample(n=sample, seed=seed)
        elif isinstance(target, pd.DataFrame) and len(target) > sample:
            target = target.sample(n=sample, random_state=seed)

    try:
        schema.validate(target, lazy=True)
    except Exception as exc:  # pandera.errors.SchemaErrors y variantes
        raise SchemaValidationError(
            f"El artefacto '{name}' incumple su contrato de datos:\n{exc}"
        ) from exc

    suffix = f" (muestra de {sample:,} filas)" if sample else ""
    logger.info("  ✓ contrato '%s' validado sin errores%s", name, suffix)
