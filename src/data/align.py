"""
Alineación temporal de series de baja frecuencia a frecuencia diaria.

Este módulo contiene la única implementación de la regla anti look-ahead del
proyecto (riesgo R07). Tanto las series FRED como las del US Census Bureau
pasan por aquí, de modo que existe un solo punto que auditar y un solo lugar
donde puede introducirse una fuga de información.

La regla
--------
El valor de un indicador correspondiente al mes *m* se publica con rezago y no
puede usarse para predecir dentro de ese mismo mes. Por tanto, para una fecha
diaria *t* el módulo asigna el valor del mes:

    mes_fuente(t) = mes(t) − FRED_ALIGN_LAG_MONTHS

Con el rezago por defecto de 1 mes, todos los días de febrero de 2011 reciben
el valor de enero de 2011. La condición `mes_fuente(t) < mes(t)` se cumple por
construcción para cualquier fecha, incluido el día 1 de cada mes, que es el
caso borde donde un forward-fill ingenuo filtraría el futuro.

Cada frame resultante lleva una columna de procedencia (`source_month`) que
registra de qué mes proviene el dato de esa fila. No es decorativa: es lo que
permite verificar la ausencia de fuga a posteriori sobre el artefacto ya
escrito, sin tener que confiar en el código que lo generó.

Limitación conocida
-------------------
Un rezago de 1 mes calendario supone que el dato del mes *m* está disponible
el día 1 del mes *m+1*. En la práctica, varias series se publican a mitad del
mes siguiente (el CPI de enero aparece a mediados de febrero). Para esos días
el rezago nominal de 1 mes es algo optimista. El parámetro `lag_months` existe
precisamente para poder endurecer el criterio a 2 meses si el director de
tesis lo considera necesario. Ver docs/PROJECT_REFERENCE.md.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config import FRED_ALIGN_LAG_MONTHS, M5_CALENDAR_END, M5_DAY_ONE

logger = logging.getLogger(__name__)


class LookAheadError(ValueError):
    """Se lanza cuando una alineación violaría la regla anti look-ahead."""


def to_monthly(frame: pd.DataFrame) -> pd.DataFrame:
    """Normaliza cualquier serie a frecuencia mensual indexada al día 1.

    Las series de FRED no comparten frecuencia: `UNRATE` o `CPIAUCSL` son
    mensuales, mientras que `VIXCLS`, `T10Y2Y`, `DCOILWTICO` y `USEPUINDXD`
    son diarias. Resamplear todo a media mensual las unifica sin casos
    especiales: sobre una serie ya mensual la operación es la identidad,
    porque cada mes contiene una sola observación.

    Usar la media del mes (y no el último valor) es lo que hace FRED-MD para
    las series de alta frecuencia (McCracken & Ng, 2020), y evita que el
    indicador quede determinado por el ruido de un único día.

    Args:
        frame: DataFrame con DatetimeIndex y una columna por indicador.

    Returns:
        DataFrame mensual indexado al primer día de cada mes.
    """
    normalized = frame.copy()
    normalized.index = pd.DatetimeIndex(normalized.index)
    monthly = normalized.resample("MS").mean()
    monthly.index.name = "month"
    return monthly


def monthly_to_daily(
    monthly: pd.DataFrame,
    start: str | pd.Timestamp = M5_DAY_ONE,
    end: str | pd.Timestamp = M5_CALENDAR_END,
    lag_months: int = FRED_ALIGN_LAG_MONTHS,
    prefix: str = "",
    provenance_col: str = "source_month",
) -> pd.DataFrame:
    """Expandir series mensuales a frecuencia diaria sin look-ahead bias.

    Args:
        monthly: DataFrame mensual (salida de `to_monthly`).
        start: primer día del rango diario a generar.
        end: último día del rango diario a generar.
        lag_months: meses de rezago. Debe ser ≥ 1; un rezago de 0 asignaría
            al día *t* el valor de su propio mes, que aún no se ha publicado.
        prefix: prefijo a anteponer a cada columna de indicador.
        provenance_col: nombre de la columna que registra el mes de origen.

    Returns:
        DataFrame diario indexado por `date`, con las columnas prefijadas y
        la columna de procedencia al final.

    Raises:
        LookAheadError: si `lag_months` < 1, o si el resultado contuviera
            alguna fila cuyo mes de origen no sea estrictamente anterior al
            mes de la fecha. Lo segundo no debería ocurrir nunca; se verifica
            igualmente porque una regresión silenciosa aquí invalidaría todo
            el experimento.

    Example:
        >>> idx = pd.to_datetime(["2011-01-01", "2011-02-01"])
        >>> m = pd.DataFrame({"UNRATE": [9.1, 9.0]}, index=idx)
        >>> daily = monthly_to_daily(m, "2011-02-01", "2011-02-03", prefix="fred_")
        >>> daily["fred_UNRATE"].unique().tolist()   # el valor de enero
        [9.1]
    """
    if lag_months < 1:
        raise LookAheadError(
            f"lag_months={lag_months} asignaría a cada día el valor de su propio "
            "mes, que en esa fecha todavía no se ha publicado. Debe ser ≥ 1."
        )

    daily_index = pd.date_range(start=start, end=end, freq="D", name="date")
    source_month = (daily_index.to_period("M") - lag_months).to_timestamp()

    aligned = pd.DataFrame({provenance_col: source_month}, index=daily_index)

    normalized = monthly.copy()
    normalized.index = pd.DatetimeIndex(normalized.index).to_period("M").to_timestamp()
    if normalized.index.has_duplicates:
        raise LookAheadError(
            "El frame mensual tiene meses duplicados; el join produciría filas "
            "espurias. Pasar la serie por `to_monthly` antes de alinear."
        )

    indicators = normalized.add_prefix(prefix)
    aligned = aligned.join(indicators, on=provenance_col)
    aligned = aligned[[*indicators.columns, provenance_col]]

    _assert_no_look_ahead(aligned, provenance_col)
    _log_coverage(aligned, indicators.columns, provenance_col)
    return aligned


def _assert_no_look_ahead(daily: pd.DataFrame, provenance_col: str) -> None:
    """Verifica que ninguna fila usa información de su propio mes o posterior.

    Es una aserción sobre el resultado, no sobre el procedimiento: aunque la
    construcción del índice sea correcta, comprobarlo sobre el frame ya
    materializado es lo que convierte la garantía en verificable.
    """
    own_month = daily.index.to_period("M").to_timestamp()
    offending = daily.index[daily[provenance_col] >= own_month]
    if len(offending) > 0:
        raise LookAheadError(
            f"{len(offending)} fila(s) usan datos de su propio mes o del futuro. "
            f"Primera fecha afectada: {offending[0].date()}."
        )


def _log_coverage(
    daily: pd.DataFrame, indicator_cols: pd.Index, provenance_col: str
) -> None:
    """Advierte si el rezago dejó días iniciales sin dato macro.

    Ocurre cuando la serie mensual no cubre los `lag_months` anteriores al
    inicio del rango diario. No es un error — esos días quedan nulos — pero
    conviene que sea visible en el log y no una sorpresa en el feature store.
    """
    if len(indicator_cols) == 0:
        return
    missing = daily[indicator_cols].isna().all(axis=1)
    if missing.any():
        logger.warning(
            "  %d día(s) sin dato macro (mes de origen fuera del rango "
            "descargado). Rango afectado: %s → %s",
            int(missing.sum()),
            daily.index[missing].min().date(),
            daily.index[missing].max().date(),
        )
    logger.info(
        "  ✓ %d días alineados | %d indicadores | procedencia %s → %s",
        len(daily),
        len(indicator_cols),
        daily[provenance_col].min().date(),
        daily[provenance_col].max().date(),
    )
