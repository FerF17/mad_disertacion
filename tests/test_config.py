"""
Tests de sanidad para el módulo de configuración.

Verifican que las constantes críticas del proyecto tienen los valores
correctos y que las rutas de directorios son accesibles.
"""

from datetime import datetime, timedelta
from pathlib import Path

import src.config as cfg


class TestProjectPaths:
    """Verifica que los paths del proyecto son accesibles y coherentes."""

    def test_project_root_exists(self):
        assert cfg.PROJECT_ROOT.exists(), f"PROJECT_ROOT no existe: {cfg.PROJECT_ROOT}"

    def test_data_subdirectories_exist(self):
        for path_attr in ["DATA_DIR", "RAW_DATA_DIR", "PROCESSED_DATA_DIR"]:
            path = getattr(cfg, path_attr)
            assert isinstance(path, Path), f"{path_attr} debe ser Path, es {type(path)}"


class TestM5Constants:
    """Verifica las constantes temporales del M5 Competition."""

    def test_forecast_horizon(self):
        assert (
            cfg.M5_FORECAST_HORIZON == 28
        ), "El horizonte debe ser 28 días según la especificación oficial del M5"

    def test_hierarchical_levels(self):
        assert cfg.M5_N_HIERARCHICAL_LEVELS == 12

    def test_temporal_split_order(self):
        """El split temporal debe ser estrictamente cronológico."""
        assert cfg.M5_TRAIN_END < cfg.M5_VAL_START
        assert cfg.M5_VAL_END < cfg.M5_TEST_START
        assert cfg.M5_TEST_START < cfg.M5_TEST_END

    def test_no_data_leakage_in_split_definition(self):
        """
        Verifica que el test set no se solapa con training ni validación.
        Esta es la condición mínima para garantizar la ausencia de look-ahead
        bias en la evaluación final (Bergmeir et al., 2018).
        """
        assert cfg.M5_TEST_START > cfg.M5_VAL_END


class TestFredIndicators:
    """Verifica la integridad del catálogo de indicadores FRED."""

    def test_core_indicators_not_empty(self):
        assert (
            len(cfg.FRED_CORE_INDICATORS) == 8
        ), "Deben existir exactamente 8 indicadores core (Tabla 2 del plan)"

    def test_core_indicators_are_subset_of_extended(self):
        core_keys = set(cfg.FRED_CORE_INDICATORS.keys())
        extended_keys = set(cfg.FRED_EXTENDED_INDICATORS.keys())
        assert core_keys.issubset(
            extended_keys
        ), "Todos los indicadores core deben estar incluidos en el set extendido"

    def test_required_fred_series_present(self):
        """Verifica que las series de mayor justificación teórica están presentes."""
        required = {"CPIAUCSL", "UNRATE", "UMCSENT", "PCE", "RSXFS"}
        assert required.issubset(set(cfg.FRED_CORE_INDICATORS.keys()))


class TestDataCoverage:
    """Verifica las constantes de cobertura real de los datos M5 (Sprint S1).

    Los archivos públicos de Kaggle contienen ventas hasta d_1941 (2016-05-22),
    mientras que calendar.csv llega a d_1969 (2016-06-19). Confundir ambos
    rangos produciría un test set con 28 días sin ground truth.
    """

    def test_sales_end_precedes_calendar_end(self):
        assert cfg.M5_SALES_END < cfg.M5_CALENDAR_END, (
            "M5_SALES_END debe ser anterior a M5_CALENDAR_END: los últimos 28 "
            "días del calendario son el conjunto de evaluación oculto del M5"
        )

    def test_available_test_window_is_not_empty(self):
        """El test set configurado debe solaparse con datos observados."""
        assert (
            cfg.M5_TEST_START < cfg.M5_SALES_END
        ), "No hay ningún día de test con ventas observadas: revisar los splits"

    def test_sales_last_day_index(self):
        assert cfg.M5_SALES_LAST_D == 1941

    def test_day_one_matches_m5_specification(self):
        assert cfg.M5_DAY_ONE == "2011-01-29"


class TestMacroAlignment:
    """Verifica los parámetros de alineación temporal anti look-ahead (R07)."""

    def test_align_lag_is_at_least_one_month(self):
        """Un rezago de 0 meses introduciría look-ahead bias directo.

        El dato macro del mes t se publica durante el mes t+1; usarlo el mismo
        mes t equivale a que el modelo conozca el futuro.
        """
        assert cfg.FRED_ALIGN_LAG_MONTHS >= 1

    def test_macro_prefixes_are_distinct(self):
        assert cfg.FRED_COLUMN_PREFIX != cfg.CENSUS_COLUMN_PREFIX

    def test_partition_keys_are_declared(self):
        assert cfg.PARQUET_PARTITION_KEYS == ("year", "store_id")


class TestFeatureConstants:
    """Verifica las constantes de feature engineering del Sprint S2.

    Estas constantes fijan la regla anti look-ahead de `src/features/
    temporal.py` (offsets, warmup) y la ventana de entrenamiento común a
    todos los modelos de la comparativa del Cap. 4. Un valor incorrecto aquí
    se propagaría en silencio a cada spec del registro de features.
    """

    def test_lags_are_at_least_one_and_strictly_increasing(self):
        assert all(
            lag >= 1 for lag in cfg.FEATURE_LAGS
        ), "Un lag < 1 incluiría la propia observación y(t) o el futuro"
        assert list(cfg.FEATURE_LAGS) == sorted(set(cfg.FEATURE_LAGS)), (
            "Los lags deben ser estrictamente crecientes y sin duplicados: "
            "el orden documenta la granularidad creciente de cada feature"
        )

    def test_rolling_windows_are_at_least_one_and_strictly_increasing(self):
        assert all(
            w >= 1 for w in cfg.FEATURE_ROLLING_WINDOWS
        ), "Una ventana rolling < 1 no tiene interpretación estadística"
        assert list(cfg.FEATURE_ROLLING_WINDOWS) == sorted(
            set(cfg.FEATURE_ROLLING_WINDOWS)
        ), "Las ventanas rolling deben ser estrictamente crecientes y sin duplicados"

    def test_horizon_safe_offset_matches_forecast_horizon(self):
        """El offset "seguro a horizonte" debe coincidir con h=28 del M5.

        Si difiriera, la familia H28 del registro dejaría de ser válida para
        el último paso del pronóstico directo (o sería más conservadora de lo
        necesario para los primeros pasos).
        """
        assert cfg.FEATURE_HORIZON_SAFE_OFFSET == cfg.M5_FORECAST_HORIZON

    def test_warmup_equals_max_lag(self):
        assert cfg.FEATURE_WARMUP_DAYS == max(cfg.FEATURE_LAGS), (
            "El warmup debe ser exactamente el lag más largo (lag_365): es el "
            "número de días nulos que introduce en cada serie"
        )

    def test_model_train_start_is_day_one_plus_warmup(self):
        """`MODEL_TRAIN_START` no debe hardcodearse de forma independiente.

        Se calcula aquí con datetime, no se compara contra el mismo literal
        que en config.py, para detectar una desincronización real entre
        M5_DAY_ONE, FEATURE_WARMUP_DAYS y MODEL_TRAIN_START.
        """
        day_one = datetime.strptime(cfg.M5_DAY_ONE, "%Y-%m-%d")
        expected = day_one + timedelta(days=cfg.FEATURE_WARMUP_DAYS)
        actual = datetime.strptime(cfg.MODEL_TRAIN_START, "%Y-%m-%d")
        assert actual == expected, (
            f"MODEL_TRAIN_START={cfg.MODEL_TRAIN_START} debería ser "
            f"{expected:%Y-%m-%d} (M5_DAY_ONE + FEATURE_WARMUP_DAYS días)"
        )

    def test_features_final_dirs_are_distinct_and_under_processed(self):
        assert cfg.FEATURES_FINAL_DIR != cfg.FEATURES_FINAL_DEV_DIR, (
            "El artefacto full y el subset de desarrollo deben vivir en "
            "directorios distintos para no pisarse entre sí"
        )
        for path in (cfg.FEATURES_FINAL_DIR, cfg.FEATURES_FINAL_DEV_DIR):
            assert path.is_relative_to(cfg.PROCESSED_DATA_DIR), (
                f"{path} debe estar bajo PROCESSED_DATA_DIR, junto al resto "
                "de artefactos de la capa processed"
            )

    def test_macro_top_k_is_smaller_than_the_available_catalog(self):
        """MACRO_TOP_K selecciona un subconjunto: debe ser < al catálogo total."""
        n_available = len(cfg.FRED_EXTENDED_INDICATORS) + len(
            cfg.CENSUS_MARTS_CATEGORIES
        )
        assert cfg.MACRO_TOP_K < n_available, (
            f"MACRO_TOP_K={cfg.MACRO_TOP_K} debe ser menor que las "
            f"{n_available} covariables macro disponibles (FRED extendido + "
            "Census); de lo contrario la selección no selecciona nada"
        )

    def test_macro_zscore_ddof_is_a_valid_degrees_of_freedom_choice(self):
        assert cfg.MACRO_ZSCORE_DDOF in (0, 1), (
            "ddof solo tiene dos convenciones razonables: 0 (sklearn, "
            "estimador de máxima verosimilitud) o 1 (polars/pandas, "
            "estimador insesgado)"
        )
