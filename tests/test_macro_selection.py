"""
Tests del escalado macro sin fuga (`src/features/scaling.py`) y de la
selección de covariables por MI + CCF (`src/features/macro_selection.py`),
Sprint S2 — Fases 4 y 5.

Esta suite cubre dos riesgos de fuga de información distintos, análogos a
R07 pero en la capa de features en vez de en la capa de alineación macro:

1. **Escalador contaminado.** Si `fit_macro_scaler` calculara media/std sobre
   val o test, el z-score de esos periodos quedaría "absorbido" por sus
   propios valores extremos en vez de delatarlos. Un test que solo comprobara
   `mean(z_train) ~= 0` PASARÍA IGUAL con esa fuga (ver
   `TestScalerLeakDiscriminant`, la sección más importante del archivo).
2. **Selección de features que mira el futuro.** Si la selección de
   Config. C se ejecutara sobre un frame que alcanza val/test, el
   experimento TFT_B vs TFT_A dejaría de medir el efecto de las covariables
   macro para medir el efecto de haber mirado el test (ver
   `TestSelectionLeakGuard`).

El resto de la suite cubre riesgos secundarios pero igualmente silenciosos:
una convención de signo de CCF mal asumida invertiría por completo la
interpretación de qué indicador "lidera" a las ventas; un bootstrap i.i.d.
en vez de por bloques rompería la dependencia serial sin que el código lo
señale; y un `random_state` no fijado haría que la Config. C cambiara entre
ejecuciones sin previo aviso.

Todos los datos son sintéticos — la suite no depende del feature store real
y corre en CI sin el dataset.
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from statsmodels.tsa.stattools import ccf as sm_ccf

from src.config import (
    FRED_COLUMN_PREFIX,
    FRED_EXTENDED_INDICATORS,
    M5_CATEGORIES,
    M5_STATES,
    M5_TRAIN_END,
    MACRO_SIGNIFICANCE_ALPHA,
    MACRO_TOP_K,
    RANDOM_SEED,
)
from src.features.macro_selection import (
    MacroSelectionError,
    MacroSelectionLeakError,
    aggregate_daily_sales,
    assert_no_validation_leak,
    moving_block_bootstrap_indices,
    mutual_information_vector,
    permutation_null_mi,
    permutation_p_value,
    run_macro_selection,
    select_config_c,
    verify_selection_integrity,
)
from src.features.scaling import (
    MacroScalerError,
    MacroScalerLeakError,
    build_daily_macro_frame,
    fit_macro_scaler,
    is_log_safe,
    macro_columns,
    monthly_macro_frame,
    yoy_exprs,
    zscore_exprs,
)

# ─── Fixtures y helpers sintéticos ──────────────────────────────────────────────

_RNG = np.random.default_rng(RANDOM_SEED)


def _macro_daily(start: str, n_days: int) -> pl.DataFrame:
    """Frame macro diario mínimo: `date`, `fred_A` (siempre > 0), `fred_B`
    (puede ser <= 0, como un spread de tasas)."""
    start_date = date.fromisoformat(start)
    dates = [start_date + timedelta(days=i) for i in range(n_days)]
    month_index = np.array([(d.year - start_date.year) * 12 + d.month for d in dates])
    fred_a = 100.0 + 0.3 * month_index + 5 * np.sin(2 * np.pi * month_index / 12)
    fred_b = 2 * np.sin(2 * np.pi * month_index / 12) - 0.02 * month_index
    return (
        pl.DataFrame(
            {
                "date": dates,
                "fred_A": fred_a.astype(np.float32),
                "fred_B": fred_b.astype(np.float32),
            }
        )
        .with_columns(pl.col("date").cast(pl.Date))
        .with_columns(
            pl.col("date")
            .dt.truncate("1mo")
            .dt.offset_by("-1mo")
            .alias("macro_source_month")
        )
    )


def _synthetic_feature_store(
    start: str = "2011-01-01", n_days: int = 930
) -> pl.DataFrame:
    """Feature-store sintético mínimo: ventas por (date, state_id, cat_id) +
    dos covariables macro nacionales (constantes dentro de cada día).

    ~930 días (~30-31 meses) desde 2011-01-01 caen todos dentro de
    `M5_TRAIN_END` (2014-12-31), así que sirve tanto para probar el pipeline
    de selección completo como para no disparar el guard anti-fuga.
    """
    start_date = date.fromisoformat(start)
    dates = [start_date + timedelta(days=i) for i in range(n_days)]
    macro = _macro_daily(start, n_days)

    n = n_days
    frames = []
    rng = np.random.default_rng(RANDOM_SEED)
    for s_i, state in enumerate(M5_STATES):
        for c_i, cat in enumerate(M5_CATEGORIES):
            base_level = 60 + 10 * s_i + 6 * c_i
            for _rep in range(3):
                noise = rng.normal(scale=4.0, size=n)
                trend = 0.02 * np.arange(n)
                seasonal = 3 * np.sin(2 * np.pi * np.arange(n) / 365)
                sales = np.clip(base_level + trend + seasonal + noise, 0, None)
                frames.append(
                    pl.DataFrame(
                        {
                            "date": dates,
                            "state_id": [state] * n,
                            "cat_id": [cat] * n,
                            "sales": sales.round().astype(np.int32),
                        }
                    ).with_columns(pl.col("date").cast(pl.Date))
                )
    sales_frame = pl.concat(frames)
    return sales_frame.join(macro, on="date", how="inner")


# ─── El escalador: el test discriminante ───────────────────────────────────────


class TestScalerLeakDiscriminant:
    """Un test que solo comprobara mean(z_train) ~= 0 pasaría igual con fuga.

    Esta clase inyecta una perturbación absurda en val/test y comprueba que
    (a) los estadísticos del escalador no se mueven un ápice y (b) el
    z-score de esos periodos queda enorme en vez de absorbido. Es
    precisamente esa ausencia de absorción lo que delata que el ajuste no
    vio esos datos.
    """

    def _frames(self):
        full = _macro_daily("2011-01-01", n_days=1800)  # hasta ~2016
        anomaly_start = date.fromisoformat("2015-01-01")
        perturbed = full.with_columns(
            pl.when(pl.col("date") >= anomaly_start)
            .then(pl.col("fred_A") * 1000)
            .otherwise(pl.col("fred_A"))
            .alias("fred_A")
        )
        train_only = full.filter(pl.col("date") <= date.fromisoformat(M5_TRAIN_END))
        return perturbed, train_only

    def test_extreme_values_in_val_and_test_do_not_move_the_stats(self):
        perturbed, train_only = self._frames()

        stats_from_full = fit_macro_scaler(perturbed, ["fred_A", "fred_B"])
        stats_from_train_only = fit_macro_scaler(train_only, ["fred_A", "fred_B"])

        assert stats_from_full["columns"]["fred_A"]["mean"] == pytest.approx(
            stats_from_train_only["columns"]["fred_A"]["mean"]
        )
        assert stats_from_full["columns"]["fred_A"]["std"] == pytest.approx(
            stats_from_train_only["columns"]["fred_A"]["std"]
        )
        assert stats_from_full["n_days"] == stats_from_train_only["n_days"]

        z_col = zscore_exprs(stats_from_full)
        scored = perturbed.with_columns(z_col)
        post_anomaly = scored.filter(pl.col("date") >= date.fromisoformat("2015-01-01"))
        max_abs_z = post_anomaly.select(pl.col("fred_A_z").abs().max()).item()

        assert max_abs_z > 100, (
            "Si el escalador hubiera visto val/test, absorbería la "
            "perturbación x1000 y el z-score quedaría en un rango normal en "
            "vez de disparado."
        )

    def test_std_of_z_is_one_on_train_but_not_globally(self):
        perturbed, train_only = self._frames()
        stats = fit_macro_scaler(train_only, ["fred_A", "fred_B"])
        z_exprs = zscore_exprs(stats)

        train_scored = train_only.with_columns(z_exprs)
        std_on_train = train_scored.select(pl.col("fred_A_z").std(ddof=0)).item()
        assert std_on_train == pytest.approx(1.0, abs=1e-6)

        full_scored = perturbed.with_columns(z_exprs)
        std_global = full_scored.select(pl.col("fred_A_z").std(ddof=0)).item()
        assert std_global > 5.0, (
            "std(z) ~= 1 sobre TODO el dataset (incluida la anomalía) "
            "significaría que los estadísticos son globales, es decir, que "
            "hubo fuga."
        )


# ─── Ajuste del escalador: casos borde ─────────────────────────────────────────


class TestScalerFitting:
    def test_scaler_rejects_a_constant_series(self):
        frame = _macro_daily("2011-01-01", 400).with_columns(
            pl.lit(42.0).alias("fred_CONST")
        )
        with pytest.raises(MacroScalerError):
            fit_macro_scaler(frame, ["fred_CONST"])

    def test_scaler_raises_leak_error_when_the_filtered_frame_is_empty(self):
        frame = _macro_daily("2015-06-01", 100)  # todo posterior a M5_TRAIN_END
        with pytest.raises(MacroScalerLeakError):
            fit_macro_scaler(frame, ["fred_A"])

    def test_scaler_rejects_a_frame_with_duplicated_dates(self):
        frame = _macro_daily("2011-01-01", 30)
        duplicated = pl.concat([frame, frame.head(5)])
        with pytest.raises(MacroScalerError):
            fit_macro_scaler(duplicated, ["fred_A"])


# ─── macro_columns e invariancia nacional ──────────────────────────────────────


class TestMacroColumnsAndDailyFrame:
    def test_macro_columns_excludes_provenance_columns(self):
        names = [
            "fred_A",
            "fred_source_month",
            "census_X",
            "macro_source_month",
            "sales",
        ]
        assert macro_columns(names) == ["fred_A", "census_X"]

    def test_build_daily_macro_frame_dedupes_to_one_row_per_date(self):
        store = _synthetic_feature_store(n_days=60)
        daily = build_daily_macro_frame(store.lazy(), ["fred_A", "fred_B"])
        assert daily.height == 60
        assert daily["date"].n_unique() == 60

    def test_build_daily_macro_frame_rejects_a_non_national_macro_column(self):
        store = _synthetic_feature_store(n_days=30)
        # Rompe la invariancia: una sola fila de un día concreto recibe un
        # valor de fred_A distinto al resto de filas de ese mismo día.
        broken = store.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(pl.col("fred_A") + 999.0)
            .otherwise(pl.col("fred_A"))
            .alias("fred_A")
        )
        with pytest.raises(MacroScalerError):
            build_daily_macro_frame(broken.lazy(), ["fred_A", "fred_B"])


# ─── YoY: log-diferencia vs diferencia simple ──────────────────────────────────


class TestYoyTransform:
    def test_yoy_uses_simple_difference_for_series_that_can_be_negative(self):
        daily = _macro_daily("2011-01-01", 900)
        monthly = monthly_macro_frame(daily)

        assert is_log_safe(monthly, "fred_A") is True
        assert is_log_safe(monthly, "fred_B") is False

        transforms = {"fred_A": "log", "fred_B": "diff"}
        exprs = yoy_exprs(["fred_A", "fred_B"], transforms)
        out = monthly.with_columns(exprs)

        row = out.row(-1, named=True)
        prev_row = out.row(-1 - 12, named=True)
        expected_diff = row["fred_B"] - prev_row["fred_B"]
        assert row["fred_B_yoy"] == pytest.approx(expected_diff)

        expected_log = np.log(row["fred_A"]) - np.log(prev_row["fred_A"])
        assert row["fred_A_yoy"] == pytest.approx(expected_log, rel=1e-5)

    def test_monthly_macro_frame_has_one_row_per_source_month(self):
        daily = _macro_daily("2011-01-01", 900)
        monthly = monthly_macro_frame(daily)
        assert monthly.height == monthly["macro_source_month"].n_unique()


# ─── Agregación jerárquica de ventas ────────────────────────────────────────────


class TestAggregateDailySales:
    def test_aggregation_levels_produce_the_expected_number_of_series(self):
        store = _synthetic_feature_store(n_days=120)
        series = aggregate_daily_sales(store.lazy())
        assert len(series) == 1 + len(M5_STATES) + len(M5_CATEGORIES) + len(
            M5_STATES
        ) * len(M5_CATEGORIES)

    def test_national_total_equals_the_sum_of_state_totals(self):
        store = _synthetic_feature_store(n_days=90)
        series = aggregate_daily_sales(store.lazy())
        state_sum = None
        for state in M5_STATES:
            s = series[f"state_{state}"].rename({"sales": f"s_{state}"})
            state_sum = s if state_sum is None else state_sum.join(s, on="date")
        state_sum = state_sum.with_columns(
            pl.sum_horizontal([f"s_{s}" for s in M5_STATES]).alias("sales")
        ).select(["date", "sales"])

        national = series["national"].sort("date")
        merged = national.join(state_sum.sort("date"), on="date", suffix="_states")
        assert (merged["sales"] == merged["sales_states"]).all()


# ─── Guard anti-fuga de la selección ───────────────────────────────────────────


class TestSelectionLeakGuard:
    def test_selection_rejects_a_frame_reaching_into_validation(self):
        dates = [
            date.fromisoformat(M5_TRAIN_END) - timedelta(days=1),
            date.fromisoformat(M5_TRAIN_END),
            date.fromisoformat(M5_TRAIN_END) + timedelta(days=1),
        ]
        frame = pl.DataFrame({"date": dates}).with_columns(pl.col("date").cast(pl.Date))
        with pytest.raises(MacroSelectionLeakError):
            assert_no_validation_leak(frame.lazy())

    def test_selection_accepts_a_frame_exactly_at_train_end(self):
        dates = [
            date.fromisoformat(M5_TRAIN_END) - timedelta(days=1),
            date.fromisoformat(M5_TRAIN_END),
        ]
        frame = pl.DataFrame({"date": dates}).with_columns(pl.col("date").cast(pl.Date))
        assert_no_validation_leak(frame.lazy())  # no debe lanzar


# ─── Información mutua: reproducibilidad ───────────────────────────────────────


class TestMutualInformationReproducibility:
    def test_mutual_information_is_reproducible_with_a_fixed_seed(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(60, 3))
        y = X[:, 0] * 2 + rng.normal(scale=0.1, size=60)

        first = mutual_information_vector(X, y)
        second = mutual_information_vector(X, y)

        assert np.array_equal(first, second), (
            "Sin random_state fijo, el ruido que rompe empates en el "
            "estimador KSG cambiaría el resultado entre llamadas y el "
            "top-10 de la Config. C dejaría de ser reproducible."
        )


# ─── Moving block bootstrap ─────────────────────────────────────────────────────


class TestMovingBlockBootstrap:
    def test_moving_block_bootstrap_preserves_serial_blocks(self):
        rng = np.random.default_rng(RANDOM_SEED)
        idx = moving_block_bootstrap_indices(n=20, block_size=5, rng=rng)

        assert len(idx) == 20
        blocks = idx.reshape(-1, 5)
        for block in blocks:
            assert np.all(np.diff(block) == 1), (
                "Cada bloque debe ser un tramo CONTIGUO de índices: un "
                "bootstrap i.i.d. sobre series de tiempo rompería la "
                "dependencia serial que este esquema debe preservar."
            )

    def test_moving_block_bootstrap_rejects_a_block_larger_than_the_sample(self):
        rng = np.random.default_rng(RANDOM_SEED)
        with pytest.raises(MacroSelectionError):
            moving_block_bootstrap_indices(n=10, block_size=12, rng=rng)


# ─── Convención de signo de la CCF ──────────────────────────────────────────────


class TestCcfSignConvention:
    def test_ccf_sign_convention_with_a_known_lead(self):
        """Verificación independiente (sin prewhitening) de la convención de
        signo documentada en el módulo: con macro adelantando 3 pasos a las
        ventas, `ccf(ventas, macro)` debe tener su pico en el índice 3."""
        rng = np.random.default_rng(0)
        n = 500
        macro = rng.normal(size=n)
        sales = np.empty(n)
        sales[:3] = rng.normal(size=3)
        sales[3:] = macro[:-3]  # macro adelanta 3 pasos a sales

        values = sm_ccf(sales, macro, adjusted=False, nlags=10)
        peak_lag = int(np.argmax(np.abs(values)))

        assert peak_lag == 3


# ─── Integridad del artefacto persistido ───────────────────────────────────────


class TestVerifySelectionIntegrity:
    def _well_formed_payload(self) -> dict:
        columns = [
            f"{FRED_COLUMN_PREFIX}{name}"
            for name in list(FRED_EXTENDED_INDICATORS)[:MACRO_TOP_K]
        ]
        return {
            "train_end": M5_TRAIN_END,
            "config_c_columns": columns,
        }

    def test_verify_selection_integrity_passes_for_a_well_formed_artifact(
        self, tmp_path
    ):
        path = tmp_path / "sel.json"
        path.write_text(json.dumps(self._well_formed_payload()), encoding="utf-8")
        assert verify_selection_integrity(path) is True

    def test_verify_selection_integrity_detects_a_stale_train_end(self, tmp_path):
        payload = self._well_formed_payload()
        payload["train_end"] = "2000-01-01"
        path = tmp_path / "sel.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        assert verify_selection_integrity(path) is False

    def test_verify_selection_integrity_detects_unknown_columns(self, tmp_path):
        payload = self._well_formed_payload()
        payload["config_c_columns"][0] = "fred_NOT_A_REAL_INDICATOR"
        path = tmp_path / "sel.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        assert verify_selection_integrity(path) is False

    def test_verify_selection_integrity_returns_false_when_file_is_missing(
        self, tmp_path
    ):
        assert verify_selection_integrity(tmp_path / "does_not_exist.json") is False


# ─── Pipeline completo: reproducibilidad end-to-end ────────────────────────────


class TestFullPipelineReproducibility:
    def test_json_is_reproducible_except_generated_at(self):
        store = _synthetic_feature_store(n_days=930)
        train_lazy = store.lazy()

        payload_1, matrix_1 = run_macro_selection(train_lazy)
        payload_2, matrix_2 = run_macro_selection(train_lazy)

        for payload in (payload_1, payload_2):
            payload.pop("generated_at")

        assert payload_1 == payload_2, (
            "Dos ejecuciones sobre el mismo frame deben producir el mismo "
            "JSON (salvo `generated_at`): la reproducibilidad de la "
            "Config. C depende de que MI, bootstrap y CCF sean "
            "deterministas."
        )
        assert matrix_1 == matrix_2

    def test_pipeline_reports_a_config_c_within_top_k(self):
        store = _synthetic_feature_store(n_days=930)
        payload, _ = run_macro_selection(store.lazy())

        assert len(payload["config_c_columns"]) <= MACRO_TOP_K
        assert payload["n_months"] >= 24
        assert set(payload["config_c_columns"]).issubset({"fred_A", "fred_B"})


# ─── Test de permutación por bloques y elegibilidad de la Config. C ───────────
#
# Corrige dos defectos del criterio original ("top-10 por frecuencia de
# bootstrap"): (1) un MI recortado a 0 por el estimador KSG podía colarse en
# la Config. C si acumulaba frecuencia alta por puro azar de desempate entre
# ceros; (2) no existía un umbral de significancia frente al ruido del
# estimador con n ~ 47. Toda la suite usa datos sintéticos y semillas fijas,
# y `n_permutations` pequeño para no encarecer CI.


def _ar1_pair(
    n: int, seed: int, phi: float = 0.7, independent: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Genera dos series AR(1) (autocorrelacionadas), independientes entre sí
    si `independent=True`, o con `y` derivada de `x` si es `False`."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(scale=1.0)

    if independent:
        y = np.zeros(n)
        for t in range(1, n):
            y[t] = phi * y[t - 1] + rng.normal(scale=1.0)
    else:
        y = 3.0 * x + rng.normal(scale=0.05, size=n)
    return x, y


class TestZeroMiIsNeverEligible:
    def test_zero_mi_indicators_are_never_selected(self):
        """Defecto 1, convertido en test de regresión: un MI de 0.0 exacto
        (empate KSG) es inelegible SIN IMPORTAR cuán bajo sea su p-valor ni
        cuán alta su frecuencia de bootstrap — el punto de partida del
        defecto original era justo un indicador con MI=0 y frecuencia
        altísima colándose en el top-10."""
        indicators = [
            {
                "column": "fred_ZERO",
                "mi": 0.0,
                "p_value": 0.001,  # deliberadamente "significativo" en p
                "selection_frequency": 0.99,  # y con frecuencia altísima
            },
            {
                "column": "fred_GOOD",
                "mi": 0.5,
                "p_value": 0.01,
                "selection_frequency": 0.40,
            },
        ]

        selected = select_config_c(indicators, alpha=0.05, top_k=10)

        assert "fred_ZERO" not in selected, (
            "Un MI de 0.0 significa que el estimador KSG no detectó "
            "dependencia alguna: ningún p-valor bajo ni frecuencia de "
            "bootstrap debe poder colarlo en la Config. C."
        )
        assert selected == ["fred_GOOD"]


class TestPermutationNullPreservesSerialDependence:
    def test_permutation_null_preserves_serial_dependence(self):
        """El nulo por bloques debe tener MAYOR dispersión que un nulo i.i.d.
        sobre la misma serie autocorrelacionada: una permutación i.i.d.
        destruye la autocorrelación de `y` y por tanto simula la nula de dos
        RUIDOS BLANCOS independientes, cuya MI esperada es más baja y más
        concentrada que la de dos series AR(1) independientes. Si el
        esquema de bloques no importara para nada, ambas dispersiones
        serían indistinguibles."""
        x, y = _ar1_pair(n=60, seed=RANDOM_SEED, independent=True)

        block_null = permutation_null_mi(
            x, y, n_permutations=150, block=12, seed=RANDOM_SEED
        )

        iid_rng = np.random.default_rng(RANDOM_SEED)
        x_col = x.reshape(-1, 1)
        iid_null = np.array(
            [
                mutual_information_vector(
                    x_col, iid_rng.permutation(y), random_state=RANDOM_SEED
                )[0]
                for _ in range(150)
            ]
        )

        assert block_null.std() > iid_null.std(), (
            "El nulo por bloques debe ser más disperso que el nulo i.i.d. "
            "sobre la misma serie: si no lo fuera, el esquema de bloques "
            "no estaría preservando ninguna dependencia serial adicional."
        )


class TestPermutationSignificance:
    def test_independent_series_are_not_significant(self):
        """Dos series AR(1) generadas de forma INDEPENDIENTE (semilla fija)
        deben dar p >= alpha: el test no debe tener inflación de falsos
        positivos frente a dos series autocorrelacionadas sin relación
        real entre sí."""
        x, y = _ar1_pair(n=48, seed=123, independent=True)

        observed_mi = mutual_information_vector(x.reshape(-1, 1), y)[0]
        null_mi = permutation_null_mi(x, y, n_permutations=200, block=12, seed=123)
        p_value = permutation_p_value(observed_mi, null_mi)

        assert p_value >= MACRO_SIGNIFICANCE_ALPHA, (
            "Dos series independientes no deben resultar significativas: "
            f"p={p_value:.3f} indicaría un falso positivo del test."
        )

    def test_strongly_dependent_series_are_significant(self):
        """`y = f(x) + ruido pequeño` debe dar p < alpha: verifica que el
        test tiene potencia suficiente para detectar una dependencia fuerte
        y no solo evitar falsos positivos."""
        x, y = _ar1_pair(n=48, seed=7, independent=False)

        observed_mi = mutual_information_vector(x.reshape(-1, 1), y)[0]
        null_mi = permutation_null_mi(x, y, n_permutations=200, block=12, seed=7)
        p_value = permutation_p_value(observed_mi, null_mi)

        assert p_value < MACRO_SIGNIFICANCE_ALPHA, (
            "Una dependencia fuerte (y = 3x + ruido pequeño) debe resultar "
            f"significativa: p={p_value:.3f} indicaría falta de potencia."
        )


class TestConfigCDeficit:
    def test_config_c_reports_a_deficit_when_fewer_than_top_k_are_significant(
        self, caplog
    ):
        """Con 3 indicadores significativos y `top_k=10`, la Config. C debe
        devolver solo esos 3 (no rellenar con indicadores no
        significativos) y registrar un WARNING explícito con el déficit."""
        indicators = [
            {"column": f"fred_SIG_{i}", "mi": 0.5, "p_value": 0.01} for i in range(3)
        ] + [{"column": f"fred_NOISE_{i}", "mi": 0.2, "p_value": 0.5} for i in range(5)]

        with caplog.at_level(logging.WARNING):
            selected = select_config_c(indicators, alpha=0.05, top_k=10)

        assert len(selected) == 3
        assert set(selected) == {"fred_SIG_0", "fred_SIG_1", "fred_SIG_2"}
        assert any(
            "éficit" in record.message for record in caplog.records
        ), "Debe registrarse un WARNING explícito anunciando el déficit."


class TestPValueNeverExactlyZero:
    def test_p_value_is_never_exactly_zero(self):
        """La corrección +1 (numerador y denominador) evita un p-valor
        exactamente 0 aunque NINGUNA réplica nula alcance el MI observado."""
        null_mi = np.zeros(50)  # ninguna réplica nula alcanza el observado

        p_value = permutation_p_value(observed_mi=10.0, null_mi=null_mi)

        assert p_value > 0.0
        assert p_value == pytest.approx(1.0 / 51.0)
