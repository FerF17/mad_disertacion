"""
Ventanas de pronóstico y protocolo de backtesting (Sprint S3, Fase 2).

El M5 no admite un único split train/val/test evaluado en un solo origen: el
[GATE] de S3 exige un protocolo de backtesting con MÚLTIPLES orígenes de
pronóstico, cada uno emitiendo un pronóstico directo a horizonte
`M5_FORECAST_HORIZON` (28 días). Este módulo declara qué es una "ventana de
pronóstico" (`ForecastWindow`) y cómo se generan las ventanas de validación y
de test de forma reproducible, contigua y sin solapamiento.

Vocabulario
-----------
Una ventana de pronóstico queda determinada por su ORIGEN `T` (el último día
observado): el modelo emite un pronóstico directo para los días
`T+1 .. T+h`, donde `h = M5_FORECAST_HORIZON`. `origin_d` y `origin_date` son
la misma fecha en dos representaciones (índice `d` del M5 y fecha de
calendario); `target_start`/`target_end` delimitan el horizonte pronosticado.

Convención de `rolling_origins`
--------------------------------
Las ventanas se construyen CONTIGUAS y SIN SOLAPAMIENTO, retrocediendo desde
`end` hacia `start`: la última ventana termina exactamente en `end`, la
penúltima termina el día anterior al inicio de la última, y así
sucesivamente. Si `(end - start + 1)` no es múltiplo exacto de `horizon`, el
remanente de días queda SIN CUBRIR al PRINCIPIO del rango (los días más
antiguos, más cercanos a `start`) — nunca al final, porque el extremo `end`
es el que fija el protocolo de evaluación (p. ej. `M5_TEST_END_EFFECTIVE`,
ver H-01) y no puede desplazarse. Esta es una decisión de diseño explícita,
no un accidente: repartir el remanente entre varias ventanas más cortas
complicaría la comparabilidad de las métricas de cada origen (todas deben
promediar sobre exactamente `h` días), y descartarlo al principio en vez de
al final preserva el extremo que la especificación del M5 fija como
autoridad.

Por qué el rezago macro (H-09) no vive aquí
---------------------------------------------
Este módulo solo declara las ventanas — quién es `T` y qué días cubre su
horizonte. La garantía de que la covariable macro esté efectivamente
disponible en `T` para todo el horizonte (H-09) se aplica al ensamblar el
dataset de modelado, en `src/models/dataset.py::apply_macro_model_lag`, que
consume estas ventanas mediante `assert_macro_available_at_origin`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Sequence

from src.config import (
    BACKTEST_N_ORIGINS_TEST,
    BACKTEST_N_ORIGINS_VAL,
    M5_DAY_ONE,
    M5_FORECAST_HORIZON,
    M5_TEST_END_EFFECTIVE,
    M5_TEST_START,
    M5_VAL_END,
    M5_VAL_START,
)

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# `d_1` del M5, como objeto `date` — evita reparsear la constante de
# `src/config.py` en cada llamada a `d_from_date`/`date_from_d`.
_M5_DAY_ONE_DATE: date = date.fromisoformat(M5_DAY_ONE)


class SplitError(RuntimeError):
    """Se lanza cuando una ventana o un conjunto de ventanas es inconsistente.

    Cubre tres situaciones: un `ForecastWindow` cuyas fechas no cuadran entre
    sí (`target_start` no es `origin_date + 1`, o el horizonte implícito no
    es `M5_FORECAST_HORIZON`), una petición de `rolling_origins` que no cabe
    en el rango disponible, y una ventana que se sale del rango permitido
    (`assert_windows_within`) — p. ej. una ventana de validación que invadiera
    2016, lo que corrompería la separación train/val/test que el M5 exige.
    """


@dataclass(frozen=True)
class ForecastWindow:
    """Una ventana de pronóstico directo a horizonte `M5_FORECAST_HORIZON`.

    Attributes:
        origin_d: último día OBSERVADO (índice `d` del M5, `d_1` = `M5_DAY_ONE`).
            El pronóstico empieza en `origin_d + 1`.
        origin_date: la misma fecha que `origin_d`, como `date`.
        target_start: `origin_date + 1` día — primer día pronosticado.
        target_end: `origin_date + M5_FORECAST_HORIZON` días — último día
            pronosticado.

    Raises:
        SplitError: en `__post_init__`, si `target_start` no es exactamente
            `origin_date + 1`, si el horizonte implícito por
            `target_start`/`target_end` no es `M5_FORECAST_HORIZON`, o si
            `origin_d` no coincide con `d_from_date(origin_date)`.
    """

    origin_d: int
    origin_date: date
    target_start: date
    target_end: date

    def __post_init__(self) -> None:
        expected_start = self.origin_date + timedelta(days=1)
        if self.target_start != expected_start:
            raise SplitError(
                f"target_start={self.target_start} no es origin_date+1 día "
                f"(se esperaba {expected_start}) para origin_date="
                f"{self.origin_date}."
            )
        if self.horizon != M5_FORECAST_HORIZON:
            raise SplitError(
                f"La ventana con origen {self.origin_date} cubre "
                f"{self.horizon} día(s) (target_start={self.target_start}, "
                f"target_end={self.target_end}), se esperaban exactamente "
                f"M5_FORECAST_HORIZON={M5_FORECAST_HORIZON}."
            )
        expected_d = d_from_date(self.origin_date)
        if self.origin_d != expected_d:
            raise SplitError(
                f"origin_d={self.origin_d} no coincide con "
                f"d_from_date(origin_date)={expected_d} para "
                f"origin_date={self.origin_date}."
            )

    @property
    def horizon(self) -> int:
        """Número de días que cubre el horizonte de esta ventana."""
        return (self.target_end - self.target_start).days + 1

    @property
    def target_days(self) -> list[date]:
        """Las fechas objetivo de la ventana, en orden, de `target_start` a `target_end`."""
        return [self.target_start + timedelta(days=i) for i in range(self.horizon)]


def d_from_date(dt: date) -> int:
    """Convierte una fecha de calendario al índice `d` del M5 (`d_1 = M5_DAY_ONE`).

    Args:
        dt: fecha a convertir.

    Returns:
        Índice `d` (1-indexado): `d_from_date(M5_DAY_ONE) == 1`.
    """
    return (dt - _M5_DAY_ONE_DATE).days + 1


def date_from_d(d: int) -> date:
    """Convierte un índice `d` del M5 a fecha de calendario. Inversa de `d_from_date`.

    Args:
        d: índice `d` (1-indexado, `d_1 = M5_DAY_ONE`).

    Returns:
        La fecha de calendario correspondiente.
    """
    return _M5_DAY_ONE_DATE + timedelta(days=d - 1)


def rolling_origins(
    start: date, end: date, horizon: int, n_origins: int
) -> list[ForecastWindow]:
    """Genera `n_origins` ventanas contiguas y sin solapamiento hacia atrás desde `end`.

    Ver la convención completa en el docstring del módulo: la última ventana
    termina exactamente en `end`; si `(end - start + 1)` no es múltiplo de
    `horizon`, el remanente queda sin cubrir al PRINCIPIO del rango (los días
    más antiguos), nunca al final.

    Args:
        start: primer día admitido del rango total (inclusive).
        end: último día admitido del rango total (inclusive) — coincide con
            `target_end` de la última ventana.
        horizon: tamaño en días de cada ventana (`M5_FORECAST_HORIZON`).
        n_origins: número de ventanas a generar.

    Returns:
        Lista de `n_origins` `ForecastWindow`, en orden CRONOLÓGICO ascendente
        (la más antigua primero), aunque se construyen internamente hacia
        atrás desde `end`.

    Raises:
        SplitError: si `horizon` o `n_origins` no son positivos, o si
            `n_origins * horizon` excede los días disponibles en
            `start..end`.
    """
    if horizon <= 0 or n_origins <= 0:
        raise SplitError(
            f"horizon={horizon} y n_origins={n_origins} deben ser ambos " "positivos."
        )

    total_days = (end - start).days + 1
    needed_days = horizon * n_origins
    if needed_days > total_days:
        raise SplitError(
            f"No caben {n_origins} ventana(s) de horizon={horizon} días en "
            f"el rango {start}..{end} ({total_days} día(s) disponibles, se "
            f"necesitan {needed_days})."
        )

    windows: list[ForecastWindow] = []
    current_end = end
    for _ in range(n_origins):
        current_start = current_end - timedelta(days=horizon - 1)
        origin_date = current_start - timedelta(days=1)
        windows.append(
            ForecastWindow(
                origin_d=d_from_date(origin_date),
                origin_date=origin_date,
                target_start=current_start,
                target_end=current_end,
            )
        )
        current_end = current_start - timedelta(days=1)

    windows.reverse()  # orden cronológico ascendente, más legible para el llamador

    remainder = total_days - needed_days
    if remainder:
        remainder_end = start + timedelta(days=remainder - 1)
        logger.info(
            "  rolling_origins: %d día(s) remanentes al inicio del rango "
            "(%s..%s) quedan fuera de las %d ventanas de horizon=%d "
            "((end-start+1)=%d no es múltiplo exacto de horizon).",
            remainder,
            start,
            remainder_end,
            n_origins,
            horizon,
            total_days,
        )
    return windows


def validation_windows() -> list[ForecastWindow]:
    """Genera las `BACKTEST_N_ORIGINS_VAL` (13) ventanas de validación de 2015.

    Returns:
        Lista de 13 `ForecastWindow` contiguas, sin solapamiento, dentro de
        `M5_VAL_START..M5_VAL_END`, en orden cronológico ascendente.
    """
    return rolling_origins(
        start=date.fromisoformat(M5_VAL_START),
        end=date.fromisoformat(M5_VAL_END),
        horizon=M5_FORECAST_HORIZON,
        n_origins=BACKTEST_N_ORIGINS_VAL,
    )


def test_windows() -> list[ForecastWindow]:
    """Genera las `BACKTEST_N_ORIGINS_TEST` (5) ventanas de test de la cobertura efectiva.

    Usa `M5_TEST_END_EFFECTIVE` (2016-05-22, ver H-01), no `M5_TEST_END`: los
    28 días finales de la especificación oficial no tienen ventas observadas
    en los archivos públicos del M5.

    Returns:
        Lista de 5 `ForecastWindow` contiguas, sin solapamiento, dentro de
        `M5_TEST_START..M5_TEST_END_EFFECTIVE`, en orden cronológico
        ascendente. La última termina exactamente en `M5_TEST_END_EFFECTIVE`.
    """
    return rolling_origins(
        start=date.fromisoformat(M5_TEST_START),
        end=date.fromisoformat(M5_TEST_END_EFFECTIVE),
        horizon=M5_FORECAST_HORIZON,
        n_origins=BACKTEST_N_ORIGINS_TEST,
    )


def assert_windows_within(
    windows: Sequence[ForecastWindow], start: date, end: date
) -> None:
    """Verifica que ninguna ventana se salga de `start..end`.

    Es la salvaguarda contra que una ventana de validación invada el rango de
    test (o viceversa): con los splits del M5 fijos de antemano (H-01), una
    ventana que cruzara esa frontera invalidaría la separación train/val/test
    de la que depende toda la comparación TFT_A vs. TFT_B del Cap. 4.

    Args:
        windows: ventanas a verificar.
        start: primer día permitido (inclusive).
        end: último día permitido (inclusive).

    Raises:
        SplitError: si alguna ventana tiene `target_start < start` o
            `target_end > end`. El mensaje identifica la primera ventana
            infractora.
    """
    offending = [w for w in windows if w.target_start < start or w.target_end > end]
    if offending:
        first = offending[0]
        raise SplitError(
            f"{len(offending)} ventana(s) exceden el rango permitido "
            f"{start}..{end}: la primera tiene origen {first.origin_date}, "
            f"target_start={first.target_start}, target_end={first.target_end}."
        )
