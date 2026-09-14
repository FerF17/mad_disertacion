"""
Features de calendario — known future covariates (Sprint S2, Fase 3).

Este módulo contiene las expresiones de polars de las 12 columnas de
calendario declaradas en `src/features/registry.py::CALENDAR_SPECS`. Vive
separado de `src/features/temporal.py` porque esas features NO son una
ventana causal sobre `sales` — no usan `causal_expr` ni `.over(SERIES_KEYS)`—
sino que dependen únicamente de la columna `date` (y de `wday`,
`event_name_1`, `event_name_2`) del calendario del M5.

`calendar.csv` es una covariable CONOCIDA en el futuro: la fecha de Navidad
de 2016 se conoce desde 2011, así que estas columnas son
`time_varying_known_reals` legítimas para el TFT (family="known") y están
exentas de `assert_horizon_safe` (ver `_HORIZON_EXEMPT_FAMILIES` en
`temporal.py`).

Granularidad y `.over(SERIES_KEYS)`
------------------------------------
`calendar_exprs` está pensada para aplicarse directamente sobre el feature
store (una fila por serie × día), igual que `causal_expr`. Diez de las doce
expresiones son puramente row-wise (dependen solo de `date`/`wday`/eventos
de ESA fila) y no necesitan agrupación. `days_to_next_event` y
`days_since_last_event` sí la necesitan: se calculan con
`forward_fill`/`backward_fill` sobre la fecha del evento más cercano, una
operación que opera sobre el ORDEN DE FILAS, exactamente igual que
`.shift()`/`.rolling_*()` en `temporal.py`. Sin `.over(SERIES_KEYS)`, el
forward/backward fill se ejecutaría sobre las 30.490 series concatenadas
como si fueran una única serie temporal: el último evento visto al final de
una serie se filtraría silenciosamente al principio de la siguiente,
contaminando exactamente los días que deberían quedar NULL (antes del primer
evento de cada serie). Se descubrió este error al validar contra datos
reales de `feature_store_dev` (una tienda con ~800 series): sin
`.over(SERIES_KEYS)` casi todos los NULL de borde desaparecían, sustituidos
por la cola de la serie anterior.
"""

from __future__ import annotations

import math

import polars as pl

from src.config import SERIES_KEYS

_TWO_PI = 2 * math.pi
_WDAY_PERIOD = 7  # wm_yr_wk wday ∈ {1..7} (M5: 1=sábado, 2=domingo, ..., 7=viernes)
_WOY_PERIOD = 52  # semanas por año, aproximación estándar para la codificación cíclica


def calendar_exprs() -> list[pl.Expr]:
    """Construye las 12 expresiones de calendario (`CALENDAR_SPECS`).

    Returns:
        Lista de 12 `pl.Expr`, en el mismo orden que
        `src.features.registry.CALENDAR_SPECS`: `day_of_month`,
        `week_of_year`, `day_of_year`, `is_weekend`, `is_event`, `n_events`,
        `days_to_next_event`, `days_since_last_event`, `wday_sin`,
        `wday_cos`, `woy_sin`, `woy_cos`.
    """
    day_of_month = pl.col("date").dt.day().cast(pl.Int8).alias("day_of_month")

    week_of_year_raw = pl.col("date").dt.week().cast(pl.Int8)
    week_of_year = week_of_year_raw.alias("week_of_year")

    day_of_year = pl.col("date").dt.ordinal_day().cast(pl.Int16).alias("day_of_year")

    is_weekend = pl.col("wday").is_in([1, 2]).cast(pl.Int8).alias("is_weekend")

    has_event_1 = pl.col("event_name_1").is_not_null()
    has_event_2 = pl.col("event_name_2").is_not_null()
    is_event = has_event_1.cast(pl.Int8).alias("is_event")
    # event_name_2 nunca aparece sin event_name_1 en el calendario M5 (0 de
    # 1.969 días), así que is_event ya captura "hay evento ese día"; n_events
    # solo necesita sumar la segunda bandera para distinguir el día doble.
    n_events = (has_event_1.cast(pl.Int8) + has_event_2.cast(pl.Int8)).alias("n_events")

    # event_date: la fecha del propio día si hubo evento, si no NULL.
    # forward_fill/backward_fill reconstruyen, para cada fila, la fecha del
    # evento anterior/posterior más cercano dentro de los datos disponibles.
    event_date = pl.when(has_event_1).then(pl.col("date")).otherwise(None)
    # .over(SERIES_KEYS): ver la nota de diseño del docstring del módulo —
    # sin esto el forward/backward fill contamina el principio/final de cada
    # serie con la cola de la serie anterior/siguiente.
    last_event_date = event_date.forward_fill().over(SERIES_KEYS)
    next_event_date = event_date.backward_fill().over(SERIES_KEYS)

    # NULL en los extremos del rango (antes del primer evento registrado o
    # después del último) en vez de un tope arbitrario — ver rationale en
    # el registro (CALENDAR_SPECS / NULLABLE_CALENDAR_NAMES).
    days_since_last_event = (
        (pl.col("date") - last_event_date)
        .dt.total_days()
        .cast(pl.Int16)
        .alias("days_since_last_event")
    )
    days_to_next_event = (
        (next_event_date - pl.col("date"))
        .dt.total_days()
        .cast(pl.Int16)
        .alias("days_to_next_event")
    )

    wday_rad = pl.col("wday").cast(pl.Float64) * (_TWO_PI / _WDAY_PERIOD)
    wday_sin = wday_rad.sin().cast(pl.Float32).alias("wday_sin")
    wday_cos = wday_rad.cos().cast(pl.Float32).alias("wday_cos")

    woy_rad = week_of_year_raw.cast(pl.Float64) * (_TWO_PI / _WOY_PERIOD)
    woy_sin = woy_rad.sin().cast(pl.Float32).alias("woy_sin")
    woy_cos = woy_rad.cos().cast(pl.Float32).alias("woy_cos")

    return [
        day_of_month,
        week_of_year,
        day_of_year,
        is_weekend,
        is_event,
        n_events,
        days_to_next_event,
        days_since_last_event,
        wday_sin,
        wday_cos,
        woy_sin,
        woy_cos,
    ]
