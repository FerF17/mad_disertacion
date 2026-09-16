"""
Tests del protocolo de ventanas de pronóstico (Sprint S3, `src/models/splits.py`).

Esta suite cubre dos riesgos distintos: (1) que una `ForecastWindow` mal
construida pase silenciosamente (fechas inconsistentes entre sí, horizonte
distinto de `M5_FORECAST_HORIZON`), y (2) que el protocolo de backtesting
genere ventanas que se solapen, dejen huecos sin documentar, o invadan el
split contiguo — en particular que una ventana de validación llegue a tocar
2016 (test), lo que corrompería la separación que H-01 fija como autoridad
para el [GATE] de S3.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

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

# Alias deliberado: importar la función real `test_windows` bajo su propio
# nombre haría que pytest la recolectara como un test más (coincide con el
# patrón `test_*`), ejecutándola sin aserciones y emitiendo un
# PytestReturnNotNoneWarning porque devuelve una lista en vez de None.
from src.models.splits import (
    ForecastWindow,
    SplitError,
    assert_windows_within,
    d_from_date,
    date_from_d,
    rolling_origins,
)
from src.models.splits import test_windows as m5_test_windows
from src.models.splits import validation_windows

_VAL_START = date.fromisoformat(M5_VAL_START)
_VAL_END = date.fromisoformat(M5_VAL_END)
_TEST_START = date.fromisoformat(M5_TEST_START)
_TEST_END = date.fromisoformat(M5_TEST_END_EFFECTIVE)


# ─── ForecastWindow: construcción y validación ─────────────────────────────────


class TestForecastWindowConstruction:
    def test_a_well_formed_window_is_accepted(self):
        window = ForecastWindow(
            origin_d=d_from_date(date(2015, 1, 14)),
            origin_date=date(2015, 1, 14),
            target_start=date(2015, 1, 15),
            target_end=date(2015, 2, 11),
        )
        assert window.horizon == M5_FORECAST_HORIZON

    def test_target_days_lists_every_date_in_order(self):
        window = ForecastWindow(
            origin_d=d_from_date(date(2015, 1, 14)),
            origin_date=date(2015, 1, 14),
            target_start=date(2015, 1, 15),
            target_end=date(2015, 2, 11),
        )
        days = window.target_days
        assert len(days) == M5_FORECAST_HORIZON
        assert days[0] == date(2015, 1, 15)
        assert days[-1] == date(2015, 2, 11)
        assert days == sorted(days)

    def test_rejects_a_target_start_that_is_not_origin_plus_one_day(self):
        """Un `target_start` desalineado del origen sería una ventana con un
        hueco (o un solapamiento) invisible salvo que se valide explícitamente."""
        with pytest.raises(SplitError, match="target_start"):
            ForecastWindow(
                origin_d=d_from_date(date(2015, 1, 14)),
                origin_date=date(2015, 1, 14),
                target_start=date(2015, 1, 16),  # debería ser 2015-01-15
                target_end=date(2015, 2, 12),
            )

    def test_rejects_a_horizon_different_from_m5_forecast_horizon(self):
        """Un horizonte implícito distinto de 28 inflaría o desinflaría el
        [GATE] de S3 sin que nada más en el pipeline lo señale."""
        with pytest.raises(SplitError, match="cubre"):
            ForecastWindow(
                origin_d=d_from_date(date(2015, 1, 14)),
                origin_date=date(2015, 1, 14),
                target_start=date(2015, 1, 15),
                target_end=date(2015, 2, 12),  # 29 días, no 28
            )

    def test_rejects_an_origin_d_inconsistent_with_origin_date(self):
        with pytest.raises(SplitError, match="origin_d"):
            ForecastWindow(
                origin_d=999999,  # deliberadamente incorrecto
                origin_date=date(2015, 1, 14),
                target_start=date(2015, 1, 15),
                target_end=date(2015, 2, 11),
            )


# ─── rolling_origins: contigüidad, no solapamiento, cobertura ─────────────────


class TestRollingOrigins:
    """`ForecastWindow` exige horizon == M5_FORECAST_HORIZON (28, ver
    `__post_init__`), así que estos tests de mecánica usan siempre
    horizon=M5_FORECAST_HORIZON y varían el rango de fechas."""

    def test_windows_are_contiguous_and_do_not_overlap_when_the_range_is_exact(self):
        """2 orígenes de horizon=28 sobre 56 días exactos: cobertura total."""
        start = date(2015, 1, 1)
        end = date(2015, 2, 25)  # 31 + 25 = 56 días = 2 x 28
        windows = rolling_origins(start, end, horizon=M5_FORECAST_HORIZON, n_origins=2)

        assert len(windows) == 2
        assert windows[0].target_start == start
        assert windows[-1].target_end == end
        for prev, nxt in zip(windows, windows[1:]):
            assert nxt.target_start == prev.target_end + timedelta(
                days=1
            ), "hay un hueco o un solapamiento entre ventanas consecutivas"

    def test_windows_are_returned_in_ascending_chronological_order(self):
        windows = rolling_origins(
            date(2015, 1, 1),
            date(2015, 2, 25),
            horizon=M5_FORECAST_HORIZON,
            n_origins=2,
        )
        origins = [w.origin_date for w in windows]
        assert origins == sorted(origins)

    def test_last_window_always_ends_exactly_at_end(self):
        """La última ventana debe terminar en `end`: es el extremo que fija
        el protocolo de evaluación (p. ej. M5_TEST_END_EFFECTIVE, H-01) y no
        puede desplazarse por un remanente."""
        end = date(2015, 3, 1)  # 60 días desde 2015-01-01: no múltiplo de 28
        windows = rolling_origins(
            date(2015, 1, 1), end, horizon=M5_FORECAST_HORIZON, n_origins=2
        )
        assert windows[-1].target_end == end

    def test_remainder_is_left_uncovered_at_the_start_of_the_range(self):
        """60 días con horizon=28, n_origins=2: cubre 56 de 60, el remanente
        de 4 días queda AL PRINCIPIO (los más antiguos), no al final."""
        start = date(2015, 1, 1)
        end = date(2015, 3, 1)  # 60 días
        windows = rolling_origins(start, end, horizon=M5_FORECAST_HORIZON, n_origins=2)

        assert windows[-1].target_end == end
        assert windows[0].target_start == start + timedelta(
            days=4
        ), "el remanente debía quedar sin cubrir al principio del rango"

    def test_rejects_when_the_requested_windows_do_not_fit_in_the_range(self):
        with pytest.raises(SplitError):
            rolling_origins(
                date(2015, 1, 1),
                date(2015, 1, 20),
                horizon=M5_FORECAST_HORIZON,
                n_origins=2,
            )

    def test_rejects_non_positive_horizon_or_n_origins(self):
        with pytest.raises(SplitError):
            rolling_origins(date(2015, 1, 1), date(2015, 2, 25), horizon=0, n_origins=2)
        with pytest.raises(SplitError):
            rolling_origins(
                date(2015, 1, 1),
                date(2015, 2, 25),
                horizon=M5_FORECAST_HORIZON,
                n_origins=0,
            )


# ─── validation_windows / test_windows sobre las constantes reales ────────────


class TestValidationWindows:
    def test_returns_exactly_backtest_n_origins_val_windows(self):
        assert len(validation_windows()) == BACKTEST_N_ORIGINS_VAL

    def test_every_window_stays_within_the_2015_validation_range(self):
        windows = validation_windows()
        assert_windows_within(windows, _VAL_START, _VAL_END) is None

    def test_last_window_ends_exactly_at_m5_val_end(self):
        assert validation_windows()[-1].target_end == _VAL_END


class TestTestWindows:
    def test_returns_exactly_backtest_n_origins_test_windows(self):
        assert len(m5_test_windows()) == BACKTEST_N_ORIGINS_TEST

    def test_test_windows_never_reach_beyond_observed_sales(self):
        """Ninguna ventana de test debe pasar de M5_TEST_END_EFFECTIVE
        (2016-05-22): más allá de eso no hay ventas observadas en los
        archivos públicos del M5 (H-01)."""
        for window in m5_test_windows():
            assert window.target_end <= _TEST_END, (
                f"la ventana con origen {window.origin_date} llega hasta "
                f"{window.target_end}, más allá de M5_TEST_END_EFFECTIVE="
                f"{_TEST_END}"
            )

    def test_last_window_ends_exactly_at_m5_test_end_effective(self):
        assert m5_test_windows()[-1].target_end == _TEST_END


class TestValidationWindowsNeverTouchTest:
    def test_a_window_that_invades_2016_is_rejected_by_assert_windows_within(self):
        """Corrupción inyectada: una ventana con `target_end` en 2016 debe
        hacer que `assert_windows_within` falle cuando se verifica contra el
        rango de validación de 2015 — si no fallara, nada impediría que una
        ventana de validación se filtrara silenciosamente al test set."""
        windows = list(validation_windows())
        origin_date = date(2015, 12, 20)
        corrupted = ForecastWindow(
            origin_d=d_from_date(origin_date),
            origin_date=origin_date,
            target_start=origin_date + timedelta(days=1),
            target_end=origin_date + timedelta(days=M5_FORECAST_HORIZON),  # 2016-01-17
        )
        windows[-1] = corrupted

        with pytest.raises(SplitError, match="exceden"):
            assert_windows_within(windows, _VAL_START, _VAL_END)


# ─── d_from_date / date_from_d ─────────────────────────────────────────────────


class TestDayIndexConversion:
    def test_m5_day_one_maps_to_index_1(self):
        assert d_from_date(date.fromisoformat(M5_DAY_ONE)) == 1

    def test_d_from_date_and_date_from_d_are_inverses(self):
        base = date.fromisoformat(M5_DAY_ONE)
        for offset in (0, 1, 6, 27, 364, 1940):
            dt = base + timedelta(days=offset)
            d = d_from_date(dt)
            assert date_from_d(d) == dt
            assert d_from_date(date_from_d(d)) == d
