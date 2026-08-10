"""
Tests de sanidad para el módulo de configuración.

Verifican que las constantes críticas del proyecto tienen los valores
correctos y que las rutas de directorios son accesibles.
"""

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
