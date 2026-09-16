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


class TestModelConstants:
    """Verifica las constantes de diseño experimental congeladas en Sprint S3.

    Estas constantes cierran H-01 (cobertura efectiva del test) y H-09
    (disponibilidad macro a horizonte) y fijan el protocolo de backtesting y
    los hiperparámetros de LightGBM compartidos por las configs A/B/C. Un
    valor incorrecto aquí invalidaría la comparabilidad del [GATE] de S3.
    """

    def test_effective_test_end_matches_observed_sales_coverage(self):
        """H-01: el test declarado debe terminar donde terminan los datos.

        `M5_TEST_END` (especificación oficial) no se toca, pero el test set
        *efectivamente evaluable* debe coincidir con la última fecha con
        ventas observadas, no con `M5_CALENDAR_END`.
        """
        assert cfg.M5_TEST_END_EFFECTIVE == cfg.M5_SALES_END, (
            f"M5_TEST_END_EFFECTIVE={cfg.M5_TEST_END_EFFECTIVE} debería "
            f"coincidir con M5_SALES_END={cfg.M5_SALES_END}: el test set no "
            "puede extenderse más allá de los datos públicos de Kaggle"
        )

    def test_test_n_days_is_derived_from_the_effective_range(self):
        """`M5_TEST_N_DAYS` no debe hardcodearse de forma independiente.

        Se recalcula aquí con datetime, ambos extremos inclusive, para
        detectar una desincronización real entre M5_TEST_START,
        M5_TEST_END_EFFECTIVE y M5_TEST_N_DAYS si alguno cambiara sin
        actualizar los otros.
        """
        start = datetime.strptime(cfg.M5_TEST_START, "%Y-%m-%d")
        end = datetime.strptime(cfg.M5_TEST_END_EFFECTIVE, "%Y-%m-%d")
        expected_days = (end - start).days + 1
        assert cfg.M5_TEST_N_DAYS == expected_days, (
            f"M5_TEST_N_DAYS={cfg.M5_TEST_N_DAYS} debería ser "
            f"{expected_days} días: {cfg.M5_TEST_START} a "
            f"{cfg.M5_TEST_END_EFFECTIVE}, ambos extremos inclusive"
        )

    def test_test_origins_fit_within_the_effective_test_window(self):
        """Los orígenes de backtest de test no pueden exceder los días reales.

        Si `BACKTEST_N_ORIGINS_TEST * M5_FORECAST_HORIZON` superara
        `M5_TEST_N_DAYS`, al menos un origen exigiría ventas que no existen
        en el artefacto (H-01).
        """
        used_days = cfg.BACKTEST_N_ORIGINS_TEST * cfg.M5_FORECAST_HORIZON
        assert used_days <= cfg.M5_TEST_N_DAYS, (
            f"BACKTEST_N_ORIGINS_TEST × M5_FORECAST_HORIZON = {used_days} "
            f"días excede M5_TEST_N_DAYS={cfg.M5_TEST_N_DAYS}: sobran "
            "orígenes que caerían fuera de la cobertura real de datos"
        )

    def test_validation_origins_fit_within_2015(self):
        """Análogo al test anterior, pero sobre la ventana de validación.

        `M5_VAL_START`..`M5_VAL_END` sí está completamente cubierta por los
        datos (no hay un H-01 de validación), pero los orígenes de backtest
        igualmente no pueden exceder los días calendario disponibles en 2015.
        """
        start = datetime.strptime(cfg.M5_VAL_START, "%Y-%m-%d")
        end = datetime.strptime(cfg.M5_VAL_END, "%Y-%m-%d")
        val_n_days = (end - start).days + 1
        used_days = cfg.BACKTEST_N_ORIGINS_VAL * cfg.M5_FORECAST_HORIZON
        assert used_days <= val_n_days, (
            f"BACKTEST_N_ORIGINS_VAL × M5_FORECAST_HORIZON = {used_days} "
            f"días excede los {val_n_days} días de la ventana de validación "
            f"{cfg.M5_VAL_START}..{cfg.M5_VAL_END}"
        )

    def test_macro_model_lag_is_stricter_than_the_alignment_lag(self):
        """H-09: el rezago de modelado debe ser MÁS conservador que el de
        alineación.

        `FRED_ALIGN_LAG_MONTHS` garantiza que el dato de la fecha t sea
        CAUSAL respecto de t (proviene de mes(t) − FRED_ALIGN_LAG_MONTHS),
        pero un pronóstico directo a h=28 se emite desde un origen T, no
        desde t: los días del horizonte que caen en mes(T) + 1 reciben, con
        el rezago de alineación, un dato que en T aún no se ha publicado.
        `MACRO_MODEL_LAG_MONTHS` es el rezago adicional que sí garantiza
        disponibilidad EN EL ORIGEN T, no solo causalidad respecto de t.
        """
        assert cfg.MACRO_MODEL_LAG_MONTHS > cfg.FRED_ALIGN_LAG_MONTHS, (
            f"MACRO_MODEL_LAG_MONTHS={cfg.MACRO_MODEL_LAG_MONTHS} debe ser "
            f"estrictamente mayor que FRED_ALIGN_LAG_MONTHS="
            f"{cfg.FRED_ALIGN_LAG_MONTHS}: el rezago de alineación solo "
            "garantiza que el dato de la fecha t sea causal respecto de t "
            "(D-02), no que esté disponible en el origen T de un pronóstico "
            "directo a horizonte h=28 (H-09) — son dos garantías distintas "
            "y la segunda exige un rezago estrictamente mayor que la primera"
        )

    def test_macro_model_lag_covers_the_full_forecast_horizon(self):
        """H-09: el rezago de modelado debe bastar para TODO el horizonte.

        Desde un origen T, el día más lejano del horizonte es T + h. Si h no
        excede un mes calendario (h <= 31), ese día cae a lo sumo en
        mes(T) + 1. Con un rezago de alineación de FRED_ALIGN_LAG_MONTHS, el
        dato usado en ese día proviene de mes(T) + 1 − FRED_ALIGN_LAG_MONTHS;
        para que ese mes ya se haya publicado en T (que solo conoce hasta
        mes(T) − FRED_ALIGN_LAG_MONTHS + 1, el mes recién publicado) hace
        falta un rezago de modelado de al menos FRED_ALIGN_LAG_MONTHS + 1.
        El argumento solo es válido si el horizonte no excede un mes
        calendario: por eso se verifica también M5_FORECAST_HORIZON <= 31.
        """
        assert cfg.MACRO_MODEL_LAG_MONTHS >= cfg.FRED_ALIGN_LAG_MONTHS + 1, (
            f"MACRO_MODEL_LAG_MONTHS={cfg.MACRO_MODEL_LAG_MONTHS} no cubre "
            f"el peor caso: hace falta al menos FRED_ALIGN_LAG_MONTHS + 1 = "
            f"{cfg.FRED_ALIGN_LAG_MONTHS + 1} para que ningún día del "
            "horizonte reciba un mes macro todavía no publicado en el "
            "origen T"
        )
        assert cfg.M5_FORECAST_HORIZON <= 31, (
            f"M5_FORECAST_HORIZON={cfg.M5_FORECAST_HORIZON} excede un mes "
            "calendario: el argumento de disponibilidad de H-09 asume que "
            "T + h cae a lo sumo en mes(T) + 1, lo cual deja de valer si el "
            "horizonte supera los 31 días"
        )

    def test_effective_train_start_is_not_earlier_than_the_canonical_one(self):
        """`MODEL_TRAIN_START_EFFECTIVE` es el MÁXIMO de dos warm-ups: el de
        `sales_lag_365` (D-14, `MODEL_TRAIN_START`) y el de la macro `_yoy`
        bajo el rezago de modelado (H-09). Nunca puede ser anterior al
        canónico, o dejaría de cubrir el warm-up de `sales_lag_365` que
        `MODEL_TRAIN_START` existe para garantizar.
        """
        canonical = datetime.strptime(cfg.MODEL_TRAIN_START, "%Y-%m-%d")
        effective = datetime.strptime(cfg.MODEL_TRAIN_START_EFFECTIVE, "%Y-%m-%d")
        assert effective >= canonical, (
            f"MODEL_TRAIN_START_EFFECTIVE={cfg.MODEL_TRAIN_START_EFFECTIVE} "
            f"no puede ser anterior a MODEL_TRAIN_START="
            f"{cfg.MODEL_TRAIN_START}: es el máximo de los dos warm-ups "
            "(sales_lag_365 y la macro _yoy bajo H-09), nunca puede relajar "
            "el primero"
        )

    def test_effective_train_start_covers_the_macro_yoy_warmup(self):
        """2012-02-01 debe ser el MÍNIMO que cubre el warm-up de `_yoy`.

        Se verifica de forma derivacional (no contra el mismo literal de
        `config.py`): con `MACRO_MODEL_LAG_MONTHS` de rezago, el mes fuente
        que pide `MODEL_TRAIN_START_EFFECTIVE` debe alcanzar ya el primer mes
        con `_yoy` no nulo del artefacto real (2011-12-01, verificado sobre
        `features_final`) — y el día INMEDIATAMENTE ANTERIOR no debe
        alcanzarlo, para descartar que sea un valor arbitrario con margen de
        sobra en vez del mínimo que efectivamente funciona.
        """
        first_yoy_month = datetime(2011, 12, 1)

        def month_start_minus(dt: datetime, months: int) -> datetime:
            total_months = dt.year * 12 + (dt.month - 1) - months
            year, month = divmod(total_months, 12)
            return datetime(year, month + 1, 1)

        effective = datetime.strptime(cfg.MODEL_TRAIN_START_EFFECTIVE, "%Y-%m-%d")
        target_month = month_start_minus(effective, cfg.MACRO_MODEL_LAG_MONTHS)
        assert target_month >= first_yoy_month, (
            f"MODEL_TRAIN_START_EFFECTIVE={cfg.MODEL_TRAIN_START_EFFECTIVE} "
            f"no cubre el warm-up de la macro _yoy: mes(EFFECTIVE) - "
            f"MACRO_MODEL_LAG_MONTHS = {target_month:%Y-%m-%d}, anterior al "
            f"primer mes con _yoy no nulo ({first_yoy_month:%Y-%m-%d})"
        )

        day_before = effective - timedelta(days=1)
        target_month_before = month_start_minus(day_before, cfg.MACRO_MODEL_LAG_MONTHS)
        assert target_month_before < first_yoy_month, (
            f"El día anterior a MODEL_TRAIN_START_EFFECTIVE "
            f"({day_before:%Y-%m-%d}) YA cubriría el warm-up de _yoy (mes "
            f"objetivo {target_month_before:%Y-%m-%d} >= "
            f"{first_yoy_month:%Y-%m-%d}): MODEL_TRAIN_START_EFFECTIVE="
            f"{cfg.MODEL_TRAIN_START_EFFECTIVE} no sería el mínimo que "
            "funciona, sino un valor con margen de sobra"
        )

    def test_lgbm_params_are_shared_by_all_configurations(self):
        """Config. A/B/C deben compartir exactamente los mismos hiperparámetros.

        `objective` se inyecta aparte de `LGBM_PARAMS` precisamente para que
        el mismo diccionario sirva para entrenar tanto el objetivo tweedie
        como el de robustez (L2) sin tener que declarar dos copias casi
        idénticas que podrían divergir en silencio.
        """
        assert "objective" not in cfg.LGBM_PARAMS, (
            "LGBM_PARAMS no debe fijar 'objective': se inyecta aparte "
            "(LGBM_OBJECTIVE_PRIMARY / LGBM_OBJECTIVE_ROBUSTNESS) para que "
            "tweedie y L2 compartan literalmente el mismo diccionario de "
            "hiperparámetros restantes"
        )
        assert cfg.LGBM_PARAMS["seed"] == cfg.RANDOM_SEED, (
            f"LGBM_PARAMS['seed']={cfg.LGBM_PARAMS.get('seed')} debe "
            f"coincidir con RANDOM_SEED={cfg.RANDOM_SEED}: una semilla "
            "propia y distinta rompería la reproducibilidad centralizada "
            "que RANDOM_SEED garantiza para el resto del proyecto"
        )

    def test_s3_artifact_paths_live_under_results(self):
        """Los artefactos auditables de S3 deben vivir bajo RESULTS_DIR.

        Es la misma convención que S2 aplicó a `macro_scaler.json` y
        similares (ver .gitignore y DECISIONS.md): S4/S5 deben poder leerlos
        sin tener que buscarlos fuera del árbol de resultados versionado.
        """
        s3_artifact_paths = (
            cfg.WRMSSE_WEIGHTS_PATH,
            cfg.BASELINE_RESULTS_PATH,
            cfg.BASELINE_METRICS_PATH,
            cfg.SHAP_BASELINE_PATH,
        )
        for path in s3_artifact_paths:
            assert path.is_relative_to(cfg.RESULTS_DIR), (
                f"{path} debe estar bajo RESULTS_DIR={cfg.RESULTS_DIR}, "
                "junto al resto de artefactos auditables del proyecto"
            )
