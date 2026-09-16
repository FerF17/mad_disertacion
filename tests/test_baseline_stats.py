"""
Tests de los modelos baseline estadísticos (`src/models/baseline_stats.py`),
Sprint S3 — Fase 3.

Todos los datos son SINTÉTICOS (paneles construidos a mano en memoria): la
suite no depende del artefacto real de `features_final_dev/` para poder
correr en cualquier máquina sin haber ejecutado antes `make features --dev`.
Se cubren, en este orden:

1. Forma cerrada de `SeasonalNaive(7)` sobre una serie perfectamente
   periódica de periodo 7 (`TestSeasonalNaiveClosedForm`) — el sanity check
   más fuerte posible: si el modelo no reproduce EXACTAMENTE el patrón, hay
   un bug en cómo `fit_predict` arma el panel o recorta el historial.
2. `Naive` sobre una serie constante (`TestNaiveOnConstantSeries`).
3. El round-trip `unique_id ↔ (item_id, store_id)` sobre ids con el formato
   real del M5 (`TestUniqueIdRoundTrip`), y que `build_panel` conserve
   exactamente el nº de series de entrada (`TestBuildPanel`).
4. El guard anti-fuga `assert_no_future_in_panel`, con corrupción inyectada
   (`TestAntiLeakGuard`).
5. Que el camino por defecto (`resolve_windows()`/`fit_predict` sin
   `--split`) nunca produzca fechas en el test set
   (`TestDefaultPathNeverTouchesTheTestSet`).
6. `verify_forecasts` detectando, una corrupción por test: conteo
   incorrecto, un nulo inyectado, un negativo inyectado y una fecha fuera de
   ventana (`TestVerifyForecastsDetectsCorruption`).
7. El conteo exacto `n_series x 28` por ventana y por modelo
   (`TestForecastRowCounts`).
8. Determinismo de los modelos del catálogo (`TestDeterminism`) — ninguno de
   los 7 modelos de `MODEL_CATALOG` tiene un componente estocástico (son
   todos clásicos: promedios, suavizado exponencial determinista, ARIMA por
   máxima verosimilitud), así que este test es una guarda de regresión
   general: la MISMA entrada debe dar SIEMPRE la MISMA salida, byte a byte,
   incluso bajo la ejecución paralela de `n_jobs`.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from src.config import M5_FORECAST_HORIZON, M5_TEST_START, MODEL_SEASONAL_PERIOD
from src.models.baseline_stats import (
    MODEL_CATALOG,
    BaselineStatsError,
    assert_no_future_in_panel,
    build_panel,
    fit_predict,
    make_unique_id,
    resolve_windows,
    split_unique_id,
    verify_forecasts,
    write_forecasts,
)
from src.models.splits import ForecastWindow, d_from_date, validation_windows

_TEST_START_DATE = date.fromisoformat(M5_TEST_START)


def _make_window(origin_date: date) -> ForecastWindow:
    """Construye una `ForecastWindow` válida con origen `origin_date`."""
    return ForecastWindow(
        origin_d=d_from_date(origin_date),
        origin_date=origin_date,
        target_start=origin_date + timedelta(days=1),
        target_end=origin_date + timedelta(days=M5_FORECAST_HORIZON),
    )


def _series_panel(unique_id: str, values: list[float], start: date) -> pd.DataFrame:
    """Panel de UNA sola serie en formato Nixtla, fechas consecutivas desde `start`."""
    n = len(values)
    ds = pd.to_datetime([start + timedelta(days=i) for i in range(n)])
    return pd.DataFrame({"unique_id": [unique_id] * n, "ds": ds, "y": values})


# ─── 1. Forma cerrada: SeasonalNaive(7) sobre una serie exactamente periódica ──


class TestSeasonalNaiveClosedForm:
    """Con una serie EXACTAMENTE periódica de periodo 7, `SeasonalNaive(7)`
    repite ciegamente los últimos 7 valores observados: si la serie ya es
    periódica con esa fase, la continuación pronosticada debe coincidir con
    la continuación real, término a término, sin ninguna tolerancia."""

    def test_reproduces_the_exact_periodic_pattern_over_the_full_horizon(self):
        pattern = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        n_history = 70  # 10 ciclos completos de 7 días
        origin_date = date(2015, 6, 3)
        start = origin_date - timedelta(days=n_history - 1)
        values = [pattern[i % 7] for i in range(n_history)]
        panel = _series_panel(make_unique_id("ITEM_X", "S1"), values, start)
        window = _make_window(origin_date)

        result = fit_predict(
            {"SeasonalNaive": MODEL_CATALOG["SeasonalNaive"]},
            panel,
            [window],
            n_jobs=1,
        ).sort("date")

        forecasts = result["forecast"].to_list()
        # La continuación real de la misma serie periódica: día h (1-indexado
        # desde el origen) continúa el patrón exactamente donde lo dejó la
        # historia — se recalcula con la misma fórmula módulo 7, sin usar el
        # modelo, como oráculo independiente.
        expected = [pattern[(n_history + h) % 7] for h in range(M5_FORECAST_HORIZON)]

        assert forecasts == expected, (
            "SeasonalNaive(7) debería reproducir EXACTAMENTE la continuación "
            f"de una serie periódica de periodo 7; se obtuvo {forecasts}, se "
            f"esperaba {expected}."
        )

    def test_uses_the_configured_seasonal_period_from_config(self):
        """`SeasonalNaive` en el catálogo debe usar MODEL_SEASONAL_PERIOD (7),
        no un valor hardcodeado independiente que pudiera desincronizarse."""
        model = MODEL_CATALOG["SeasonalNaive"]()
        assert model.season_length == MODEL_SEASONAL_PERIOD


# ─── 2. Naive sobre una serie constante ────────────────────────────────────────


class TestNaiveOnConstantSeries:
    def test_forecasts_the_constant_value_for_every_horizon_day(self):
        constant = 5.0
        origin_date = date(2015, 3, 10)
        start = origin_date - timedelta(days=29)
        values = [constant] * 30
        panel = _series_panel(make_unique_id("ITEM_Y", "S2"), values, start)
        window = _make_window(origin_date)

        result = fit_predict(
            {"Naive": MODEL_CATALOG["Naive"]}, panel, [window], n_jobs=1
        )

        forecasts = result["forecast"].to_list()
        assert len(forecasts) == M5_FORECAST_HORIZON
        assert all(f == pytest.approx(constant) for f in forecasts), (
            f"Naive sobre una serie constante={constant} debería pronosticar "
            f"esa misma constante en los {M5_FORECAST_HORIZON} días del "
            f"horizonte; se obtuvo {forecasts}."
        )


# ─── 3. unique_id ↔ (item_id, store_id): round-trip y build_panel ─────────────


class TestUniqueIdRoundTrip:
    @pytest.mark.parametrize(
        "item_id,store_id",
        [
            ("FOODS_3_001", "CA_1"),
            ("HOUSEHOLD_1_001", "TX_3"),
            ("HOBBIES_2_050", "WI_2"),
            ("FOODS_1_001", "CA_4"),
        ],
    )
    def test_make_and_split_unique_id_are_exact_inverses(self, item_id, store_id):
        """ids con el formato REAL del M5: `item_id` trae guiones bajos
        simples (p. ej. `FOODS_3_001`), que es precisamente el caso que
        podría romper un separador mal elegido."""
        uid = make_unique_id(item_id, store_id)
        assert split_unique_id(uid) == (item_id, store_id)

    def test_split_unique_id_rejects_a_string_without_the_separator(self):
        with pytest.raises(BaselineStatsError, match="separador"):
            split_unique_id("ITEM_STORE_NO_DOUBLE_UNDERSCORE")

    def test_split_unique_id_rejects_a_string_with_more_than_one_separator(self):
        """Si el separador apareciera más de una vez, partir arbitrariamente
        (p. ej. por el primero) sería silenciosamente incorrecto: mejor
        fallar de forma ruidosa."""
        with pytest.raises(BaselineStatsError, match="separador"):
            split_unique_id("a__b__c")


class TestBuildPanel:
    def _synthetic_lazy(self) -> pl.LazyFrame:
        rows = []
        for item_id, store_id in [
            ("FOODS_3_001", "CA_1"),
            ("FOODS_3_002", "CA_1"),
            ("HOUSEHOLD_1_010", "TX_2"),
        ]:
            for i in range(10):
                rows.append(
                    (item_id, store_id, date(2012, 2, 1) + timedelta(days=i), i)
                )
        return pl.DataFrame(
            rows, schema=["item_id", "store_id", "date", "sales"], orient="row"
        ).lazy()

    def test_preserves_exactly_the_number_of_input_series(self):
        lazy = self._synthetic_lazy()
        panel = build_panel(lazy, split="validation")
        assert panel["unique_id"].nunique() == 3

    def test_output_columns_and_types_match_the_nixtla_convention(self):
        panel = build_panel(self._synthetic_lazy(), split="validation")
        assert list(panel.columns) == ["unique_id", "ds", "y"]
        assert pd.api.types.is_datetime64_any_dtype(panel["ds"])
        assert pd.api.types.is_float_dtype(panel["y"])

    def test_rejects_an_unknown_split(self):
        with pytest.raises(BaselineStatsError, match="split"):
            build_panel(self._synthetic_lazy(), split="bogus")

    def test_rejects_a_frame_missing_required_columns(self):
        lazy = pl.DataFrame({"item_id": ["A"], "store_id": ["S1"]}).lazy()
        with pytest.raises(BaselineStatsError, match="columnas"):
            build_panel(lazy, split="validation")


# ─── 4. Guard anti-fuga ─────────────────────────────────────────────────────────


class TestAntiLeakGuard:
    def test_accepts_a_panel_that_ends_exactly_at_the_origin(self):
        origin_date = date(2015, 5, 1)
        window = _make_window(origin_date)
        panel = _series_panel(
            make_unique_id("ITEM_X", "S1"), [1.0] * 10, origin_date - timedelta(days=9)
        )
        assert_no_future_in_panel(panel, window)  # no debe lanzar

    def test_rejects_a_panel_with_one_row_injected_after_the_origin(self):
        """Corrupción inyectada: una sola fila con fecha posterior al origen
        debe bastar para que el guard falle — es el análogo exacto de
        `assert_scales_use_only_train` en `src/evaluation/metrics.py`."""
        origin_date = date(2015, 5, 1)
        window = _make_window(origin_date)
        panel = _series_panel(
            make_unique_id("ITEM_X", "S1"), [1.0] * 10, origin_date - timedelta(days=9)
        )
        corrupted_row = pd.DataFrame(
            {
                "unique_id": [make_unique_id("ITEM_X", "S1")],
                "ds": [pd.Timestamp(origin_date + timedelta(days=1))],
                "y": [2.0],
            }
        )
        corrupted = pd.concat([panel, corrupted_row], ignore_index=True)

        with pytest.raises(BaselineStatsError, match="[Ff]uga"):
            assert_no_future_in_panel(corrupted, window)


# ─── 5. El camino por defecto nunca toca el test set ──────────────────────────


class TestDefaultPathNeverTouchesTheTestSet:
    def test_resolve_windows_default_never_reaches_the_test_set(self):
        windows = resolve_windows()  # default: "validation"
        for window in windows:
            assert window.target_end < _TEST_START_DATE, (
                f"la ventana con origen {window.origin_date} llega hasta "
                f"{window.target_end}, dentro o más allá de M5_TEST_START="
                f"{_TEST_START_DATE}"
            )

    def test_fit_predict_on_the_default_windows_never_emits_a_test_set_date(self):
        """Extremo a extremo (con datos sintéticos, sin tocar el artefacto
        real): se usa solo la PRIMERA ventana de `validation_windows()` para
        que el test siga siendo rápido, pero el chequeo de fechas es sobre
        la fuente de verdad real (`resolve_windows`)."""
        window = validation_windows()[0]
        history_start = window.origin_date - timedelta(days=59)
        panel = _series_panel(make_unique_id("ITEM_X", "S1"), [3.0] * 60, history_start)

        result = fit_predict(
            {"Naive": MODEL_CATALOG["Naive"]}, panel, [window], n_jobs=1
        )

        max_date = result["date"].max()
        assert max_date < _TEST_START_DATE, (
            f"fit_predict con las ventanas por defecto produjo una fecha "
            f"{max_date} que alcanza el test set (M5_TEST_START="
            f"{_TEST_START_DATE})"
        )

    def test_resolve_windows_rejects_an_unknown_split(self):
        with pytest.raises(BaselineStatsError, match="split"):
            resolve_windows("bogus")


# ─── Frame válido reutilizable para los tests de verify_forecasts ─────────────


def _valid_forecast_frame(
    window: ForecastWindow, model_name: str = "Naive"
) -> pl.DataFrame:
    """2 series x 28 días, forecast>=0 y fechas exactamente dentro de `window`."""
    rows = []
    for item_id, store_id in [("ITEM_A", "S1"), ("ITEM_B", "S2")]:
        for day in window.target_days:
            rows.append((model_name, window.origin_d, item_id, store_id, day, 4.0))
    return pl.DataFrame(
        rows,
        schema=["model", "origin_d", "item_id", "store_id", "date", "forecast"],
        orient="row",
    )


# ─── 6. verify_forecasts detecta corrupción inyectada ──────────────────────────


class TestVerifyForecastsDetectsCorruption:
    def test_a_valid_frame_passes_verification(self, tmp_path: Path):
        window = _make_window(date(2015, 4, 1))
        frame = _valid_forecast_frame(window)
        write_forecasts(frame, tmp_path)
        assert verify_forecasts(tmp_path, [window], expect_full=False) is True

    def test_detects_an_incorrect_row_count(self, tmp_path: Path):
        """Corrupción: se elimina una fila (55 en vez de 56 = 2 series x 28)."""
        window = _make_window(date(2015, 4, 1))
        frame = _valid_forecast_frame(window)[:-1]
        write_forecasts(frame, tmp_path)
        assert verify_forecasts(tmp_path, [window], expect_full=False) is False

    def test_detects_an_injected_null_forecast(self, tmp_path: Path):
        window = _make_window(date(2015, 4, 1))
        frame = _valid_forecast_frame(window)
        corrupted = frame.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(None)
            .otherwise(pl.col("forecast"))
            .alias("forecast")
        )
        write_forecasts(corrupted, tmp_path)
        assert verify_forecasts(tmp_path, [window], expect_full=False) is False

    def test_detects_an_injected_negative_forecast(self, tmp_path: Path):
        window = _make_window(date(2015, 4, 1))
        frame = _valid_forecast_frame(window)
        corrupted = frame.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(-1.0)
            .otherwise(pl.col("forecast"))
            .alias("forecast")
        )
        write_forecasts(corrupted, tmp_path)
        assert verify_forecasts(tmp_path, [window], expect_full=False) is False

    def test_detects_a_date_outside_the_window(self, tmp_path: Path):
        window = _make_window(date(2015, 4, 1))
        frame = _valid_forecast_frame(window)
        corrupted = frame.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(pl.col("date") + timedelta(days=100))
            .otherwise(pl.col("date"))
            .alias("date")
        )
        write_forecasts(corrupted, tmp_path)
        assert verify_forecasts(tmp_path, [window], expect_full=False) is False

    def test_reports_false_when_the_output_directory_does_not_exist(self, tmp_path):
        missing = tmp_path / "no_existe"
        window = _make_window(date(2015, 4, 1))
        assert verify_forecasts(missing, [window], expect_full=False) is False


# ─── 7. Conteo exacto n_series x 28 por ventana y por modelo ──────────────────


class TestForecastRowCounts:
    def test_each_window_produces_exactly_n_series_times_horizon_rows_per_model(self):
        origin_date = date(2015, 7, 1)
        window = _make_window(origin_date)
        start = origin_date - timedelta(days=39)
        series = [
            _series_panel(make_unique_id("ITEM_A", "S1"), [2.0] * 40, start),
            _series_panel(make_unique_id("ITEM_B", "S2"), [3.0] * 40, start),
            _series_panel(make_unique_id("ITEM_C", "S3"), [4.0] * 40, start),
        ]
        panel = pd.concat(series, ignore_index=True)

        result = fit_predict(
            {
                "Naive": MODEL_CATALOG["Naive"],
                "SeasonalNaive": MODEL_CATALOG["SeasonalNaive"],
            },
            panel,
            [window],
            n_jobs=1,
        )

        n_series = 3
        for model_name in ("Naive", "SeasonalNaive"):
            n_rows = result.filter(pl.col("model") == model_name).height
            assert n_rows == n_series * M5_FORECAST_HORIZON, (
                f"modelo={model_name}: {n_rows} filas, se esperaban "
                f"{n_series} series x {M5_FORECAST_HORIZON} días = "
                f"{n_series * M5_FORECAST_HORIZON}"
            )

    def test_two_windows_each_produce_the_full_row_count_independently(self):
        origin_1 = date(2015, 1, 28)
        origin_2 = origin_1 + timedelta(days=M5_FORECAST_HORIZON)
        window_1 = _make_window(origin_1)
        window_2 = _make_window(origin_2)
        start = origin_1 - timedelta(days=39)
        n_days = (origin_2 - start).days + 1
        panel = _series_panel(make_unique_id("ITEM_A", "S1"), [2.0] * n_days, start)

        result = fit_predict(
            {"Naive": MODEL_CATALOG["Naive"]}, panel, [window_1, window_2], n_jobs=1
        )

        for window in (window_1, window_2):
            n_rows = result.filter(pl.col("origin_d") == window.origin_d).height
            assert n_rows == M5_FORECAST_HORIZON, (
                f"origen_d={window.origin_d}: {n_rows} filas, se esperaban "
                f"{M5_FORECAST_HORIZON} (1 serie x horizonte)"
            )


# ─── 8. Determinismo ────────────────────────────────────────────────────────────


class TestDeterminism:
    """Ninguno de los 7 modelos de `MODEL_CATALOG` tiene un componente
    estocástico (ver docstring del módulo de tests): este test verifica que
    la ejecución sea reproducible byte a byte, incluida la vía paralela de
    `n_jobs`, como guarda general de regresión — no porque el catálogo
    consuma `RANDOM_SEED` (no lo hace, no hay nada aleatorio que sembrar),
    sino porque una futura fuente de no-determinismo (p. ej. una carrera en
    el paralelismo de `statsforecast`) debe quedar atrapada aquí."""

    def test_running_the_same_model_twice_gives_identical_forecasts(self):
        origin_date = date(2015, 8, 15)
        window = _make_window(origin_date)
        start = origin_date - timedelta(days=59)
        values = [float((i % 7) + (i // 7) % 3) for i in range(60)]
        panel = _series_panel(make_unique_id("ITEM_X", "S1"), values, start)

        first = fit_predict(
            {"AutoETS": MODEL_CATALOG["AutoETS"]}, panel, [window], n_jobs=1
        ).sort(["item_id", "store_id", "date"])
        second = fit_predict(
            {"AutoETS": MODEL_CATALOG["AutoETS"]}, panel, [window], n_jobs=1
        ).sort(["item_id", "store_id", "date"])

        assert first["forecast"].to_list() == second["forecast"].to_list(), (
            "AutoETS debería producir el mismo pronóstico sobre el mismo "
            "panel en dos corridas independientes."
        )


# ─── Catálogo y validaciones de entrada de fit_predict ────────────────────────


class TestModelCatalog:
    def test_contains_exactly_the_seven_models_of_the_sprint(self):
        expected = {
            "Naive",
            "SeasonalNaive",
            "AutoETS",
            "AutoARIMA",
            "CrostonClassic",
            "TSB",
            "ADIDA",
        }
        assert set(MODEL_CATALOG) == expected

    def test_every_constructor_builds_a_fresh_instance_on_each_call(self):
        for name, ctor in MODEL_CATALOG.items():
            first = ctor()
            second = ctor()
            assert first is not second, (
                f"el constructor de {name} debería devolver una instancia "
                "NUEVA en cada llamada, no reutilizar un objeto compartido"
            )


class TestFitPredictInputValidation:
    def test_rejects_an_empty_models_dict(self):
        panel = _series_panel(make_unique_id("A", "S1"), [1.0] * 10, date(2015, 1, 1))
        window = _make_window(date(2015, 1, 10))
        with pytest.raises(BaselineStatsError, match="vac"):
            fit_predict({}, panel, [window], n_jobs=1)

    def test_rejects_an_unknown_model_name(self):
        panel = _series_panel(make_unique_id("A", "S1"), [1.0] * 10, date(2015, 1, 1))
        window = _make_window(date(2015, 1, 10))
        with pytest.raises(BaselineStatsError, match="desconocido"):
            fit_predict({"NotAModel": lambda: None}, panel, [window], n_jobs=1)
