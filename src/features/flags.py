"""
Banderas de régimen (Sprint S2, Fase 3) — familia "mask" del registro.

Este módulo contiene las expresiones de polars de las 3 columnas declaradas
en `src/features/registry.py::FLAG_SPECS`. Se mantiene separado de
`src/features/calendar.py` porque estas banderas no son known future
covariates (no se le dan al modelo como input de calendario) sino máscaras
que delimitan qué filas se usan para ENTRENAR: la distinción "known" vs
"mask" en `family` no es cosmética, es la que exime a ambos grupos de
`assert_horizon_safe` por razones distintas (ver
`src/features/temporal.py::_HORIZON_EXEMPT_FAMILIES`).

Ninguna de las tres se calcula sobre `sales`, así que tampoco usan
`causal_expr`; sí usan `.over(SERIES_KEYS)` donde corresponde (`is_active`),
igual que las features causales, para no mezclar series contiguas.
"""

from __future__ import annotations

import polars as pl

from src.config import FEATURE_WARMUP_DAYS, SERIES_KEYS


def flag_exprs() -> list[pl.Expr]:
    """Construye las 3 expresiones de banderas de régimen (`FLAG_SPECS`).

    Returns:
        Lista de 3 `pl.Expr`, en el mismo orden que
        `src.features.registry.FLAG_SPECS`: `has_full_history`, `is_active`,
        `sell_price_available`.
    """
    has_full_history = (
        (pl.col("d") > FEATURE_WARMUP_DAYS).cast(pl.Int8).alias("has_full_history")
    )

    # Primer día con precio publicado por serie: el mínimo se toma sobre TODA
    # la serie (incluido el futuro respecto de cualquier fila temprana) a
    # propósito — ver la nota obligatoria en el rationale de `is_active` en
    # el registro: es admisible porque nunca se usa como input del modelo,
    # solo para excluir filas de entrenamiento.
    first_active_d = (
        pl.when(pl.col("sell_price").is_not_null())
        .then(pl.col("d"))
        .otherwise(None)
        .min()
        .over(SERIES_KEYS)
    )
    # Si una serie no tiene NUNCA precio publicado, first_active_d es NULL;
    # se resuelve como "nunca activa" (0) en vez de propagar el NULL, porque
    # la bandera se declara NO nullable en el contrato.
    is_active = (
        pl.when(first_active_d.is_null())
        .then(pl.lit(0, dtype=pl.Int8))
        .otherwise((pl.col("d") >= first_active_d).cast(pl.Int8))
        .alias("is_active")
    )

    sell_price_available = (
        pl.col("sell_price").is_not_null().cast(pl.Int8).alias("sell_price_available")
    )

    return [has_full_history, is_active, sell_price_available]
