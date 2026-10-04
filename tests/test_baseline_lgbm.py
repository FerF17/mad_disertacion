"""
Tests del baseline LightGBM (`src/models/baseline_lgbm.py`) y de su envoltorio
de tracking (`src/evaluation/tracking.py`), Sprint S3 — Fase 4.

Todos los datos son SINTÉTICOS y minúsculos (pocas filas, pocas rondas de
boosting, `num_leaves` pequeño): la suite no depende de `features_final/`
(completo ni `--dev`) para poder correr en cualquier máquina. Se logra
monkeypatcheando `dataset.load_modeling_frame`/`dataset.resolve_feature_columns`
tal como el propio `_fit_booster` fue separado de `train()` para permitirlo
(ver su docstring) — nunca se monkeypatchea un valor por DEFECTO ligado en
tiempo de definición (la lección de `features_env`,
`tests/test_build_features.py`): `LGBM_PARAMS`/`SHAP_BASELINE_PATH` se leen
como nombres GLOBALES dentro de los cuerpos de `_params_for`/`shap_importance`,
así que parchear el atributo del módulo SÍ surte efecto en la siguiente
llamada.

Se cubren, en este orden:

1. Determinismo de `_fit_booster` con `RANDOM_SEED` fijo (`TestDeterminism`).
2. Invariancia de hiperparámetros entre A/B/C
   (`TestHyperparameterConfigInvariance`) — la salvaguarda del [GATE] de S3.
3. Ninguna configuración A/B/C contiene columnas H1 ni banderas de régimen
   (`TestNoLeakyOrRegimeColumnsInAnyConfig`) — sobre el registro real, sin
   tocar el feature store.
4. Predicciones siempre no negativas, incluso con `objective="regression"`
   (`TestNonNegativeClip`).
5. Aprendizaje real: el pipeline completo (`train` + `predict_windows`)
   recupera una señal trivialmente aprendible (`TestLearnsARealSignal`).
6. El camino por defecto nunca toca el test set (`TestDefaultPathNeverTouchesTheTestSet`).
7. `verify_forecasts`: una corrupción inyectada por test (`TestVerifyForecastsDetectsCorruption`).
8. `save_booster`/`load_booster`: round-trip exacto (`TestBoosterPersistence`).
9. `feature_importance` (`TestFeatureImportance`).
10. `shap_importance`, determinista con la semilla (`TestShapImportance`).
11. `run_experiment`: orquestación completa con el resto de dependencias
    (WRMSSE, MLflow) sustituidas por dobles de test (`TestRunExperiment`).
12. CLI (`main`) — camino `--check-only` (`TestCli`).
13. `src/evaluation/tracking.py`: SIEMPRE con `tracking_uri` bajo `tmp_path`,
    nunca sobre el `./mlruns` real (`TestTracking`).
"""

from __future__ import annotations

import contextlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.config import (
    LGBM_OBJECTIVE_PRIMARY,
    LGBM_OBJECTIVE_ROBUSTNESS,
    M5_TEST_START,
    RANDOM_SEED,
)
from src.evaluation import tracking
from src.models import baseline_lgbm as blgbm
from src.models import dataset, splits
from src.models.splits import ForecastWindow

_TEST_START_DATE = date.fromisoformat(M5_TEST_START)

# Hiperparámetros MINÚSCULOS para que la suite siga siendo rápida sobre datos
# sintéticos: `num_threads=1` además elimina la única fuente real de
# no-determinismo de LightGBM (reducción paralela de histogramas).
_SMALL_PARAMS: dict = {
    "learning_rate": 0.3,
    "num_leaves": 7,
    "min_data_in_leaf": 3,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "bagging_freq": 1,
    "lambda_l2": 0.0,
    "max_bin": 63,
    "verbosity": -1,
    "seed": RANDOM_SEED,
    "num_threads": 1,
}


@pytest.fixture()
def small_params(monkeypatch):
    """Sustituye `LGBM_PARAMS` por una versión minúscula para toda la suite.

    `_params_for` lee `LGBM_PARAMS` como nombre GLOBAL del módulo en tiempo de
    LLAMADA (no es un valor por defecto ligado a la firma de una función), así
    que parchear `blgbm.LGBM_PARAMS` aquí sí cambia lo que usan `_fit_booster`/
    `train` en el resto del test.
    """
    monkeypatch.setattr(blgbm, "LGBM_PARAMS", dict(_SMALL_PARAMS))
    return _SMALL_PARAMS


# ─── Constructores de datos sintéticos ─────────────────────────────────────────


def _make_window(origin_date: date) -> ForecastWindow:
    return ForecastWindow(
        origin_d=splits.d_from_date(origin_date),
        origin_date=origin_date,
        target_start=origin_date + timedelta(days=1),
        target_end=origin_date + timedelta(days=28),
    )


def _toy_matrices(n_rows: int = 40, seed: int = 0):
    """Matriz de features minúscula (1 numérica + 1 categórica) y su target."""
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(
        {
            "num_feat": rng.normal(size=n_rows).astype("float32"),
            "cat_feat": rng.randint(0, 3, size=n_rows).astype("int32"),
        }
    )
    y = (2.0 * X["num_feat"].to_numpy() + 0.1 * rng.normal(size=n_rows)).astype(
        "float32"
    )
    return X, y


def _fit_toy_booster(objective: str = LGBM_OBJECTIVE_ROBUSTNESS, seed: int = 0):
    X, y = _toy_matrices(seed=seed)
    X_val, y_val = _toy_matrices(seed=seed + 1)
    return blgbm._fit_booster(
        X,
        y,
        X_val,
        y_val,
        categorical_feature=["cat_feat"],
        objective=objective,
        num_boost_round=20,
        early_stopping_rounds=10,
    )


def _synthetic_learnable_panel(window: ForecastWindow, n_train_days: int = 150):
    """Panel con `sales = 3 * sales_lag_28 + ruido pequeño`, 2 series.

    `sales_lag_28` se genera como una covariable i.i.d. por fila (no como un
    `shift` real de `sales`): lo que este test quiere discriminar es un bug de
    DESALINEACIÓN entre `X`/`y` dentro de `train()`/`predict_windows()` (p.
    ej. un `select`/`join` que reordenara una matriz sin la otra), no la
    corrección del cómputo de lags de `src/features/` (ya cubierta en otros
    módulos). Con `sales_lag_28` i.i.d., CUALQUIER desalineación por fila
    destruye la correlación observado/pronosticado de forma inmediata y
    detectable; una relación recursiva (`sales(t) = 3*sales(t-28)`) generada
    vía `shift()` fue probada primero y descartada: el crecimiento exponencial
    compuesto a lo largo de muchos periodos de 28 días produce un rango
    dinámico tan amplio (order de 10^3) que ni siquiera un ajuste CORRECTO
    supera una correlación de ~0.78 con `num_leaves` pequeño — un falso
    negativo que habría penalizado al pipeline por un problema de la
    generación de datos del test, no del código bajo prueba.

    Genera, para cada serie, `n_train_days + 28` días terminando en
    `window.target_end`: los primeros `n_train_days` son el periodo de train
    (hasta `window.origin_date`), los últimos 28 caen exactamente en
    `window.target_start..target_end`.

    Returns:
        `(train_lazy, val_lazy, feature_columns)`.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    total_days = n_train_days + 28
    start = window.target_end - timedelta(days=total_days - 1)

    frames = []
    for item_id, store_id in (("ITEM_A", "S1"), ("ITEM_B", "S1")):
        lag = rng.uniform(0.0, 10.0, size=total_days)
        noise = rng.normal(scale=0.3, size=total_days)
        sales = 3.0 * lag + noise
        dates = [start + timedelta(days=i) for i in range(total_days)]
        frames.append(
            pl.DataFrame(
                {
                    "item_id": [item_id] * total_days,
                    "store_id": [store_id] * total_days,
                    "date": dates,
                    "sales": sales,
                    "sales_lag_28": lag,
                }
            )
        )
    panel = pl.concat(frames)

    train_frame = panel.filter(pl.col("date") <= window.origin_date)
    val_frame = panel.filter(
        (pl.col("date") >= window.target_start) & (pl.col("date") <= window.target_end)
    )
    feature_columns = ["item_id", "store_id", "sales_lag_28"]
    return train_frame.lazy(), val_frame.lazy(), feature_columns


def _patch_dataset_frames(monkeypatch, train_lazy, val_lazy, feature_columns):
    """Sustituye `dataset.load_modeling_frame`/`resolve_feature_columns`.

    Se parchea el módulo `dataset` (no un `import ... from`): `baseline_lgbm`
    llama a estas funciones vía `dataset.xxx(...)`, resuelto por atributo en
    cada invocación, así que el monkeypatch surte efecto sin tocar
    `src/models/baseline_lgbm.py`.
    """

    def _fake_load(split, config, dev=False):
        return train_lazy if split == "train" else val_lazy

    monkeypatch.setattr(dataset, "load_modeling_frame", _fake_load)
    monkeypatch.setattr(
        dataset, "resolve_feature_columns", lambda config: feature_columns
    )


# ─── 1. Determinismo ────────────────────────────────────────────────────────────


class TestDeterminism:
    def test_same_synthetic_data_gives_identical_predictions(self, small_params):
        """Dos entrenamientos con el mismo `RANDOM_SEED` (vía `LGBM_PARAMS`)
        deben producir el MISMO booster: ninguno de los hiperparámetros de S3
        tiene un componente estocástico no sembrado, y `num_threads=1`
        elimina la única fuente real de no-determinismo de LightGBM."""
        X_test, _ = _toy_matrices(n_rows=10, seed=99)

        first = _fit_toy_booster()
        second = _fit_toy_booster()

        preds_first = first.predict(X_test)
        preds_second = second.predict(X_test)
        assert np.array_equal(preds_first, preds_second), (
            "dos entrenamientos con los mismos datos y `RANDOM_SEED` deberían "
            "dar predicciones IDÉNTICAS, no solo aproximadas"
        )


# ─── 2. Invariancia de hiperparámetros: el [GATE] de S3 ───────────────────────


class TestHyperparameterConfigInvariance:
    def test_accepts_identical_params_across_a_b_c(self):
        params = blgbm._params_for(LGBM_OBJECTIVE_PRIMARY)
        by_config = {"A": dict(params), "B": dict(params), "C": dict(params)}
        assert blgbm.assert_hyperparameters_are_config_invariant(by_config) is None

    def test_raises_when_one_configuration_has_different_hyperparameters(self):
        """Si B tuviera, p. ej., otro `num_leaves`, una diferencia de WRMSSE
        entre A y B dejaría de poder atribuirse limpiamente al conjunto de
        features — exactamente lo que esta verificación existe para impedir."""
        base = blgbm._params_for(LGBM_OBJECTIVE_PRIMARY)
        tampered = dict(base, num_leaves=base["num_leaves"] + 1)
        by_config = {"A": dict(base), "B": tampered, "C": dict(base)}

        with pytest.raises(blgbm.BaselineLgbmError, match="num_leaves"):
            blgbm.assert_hyperparameters_are_config_invariant(by_config)

    def test_a_single_configuration_is_never_compared_against_itself(self):
        assert blgbm.assert_hyperparameters_are_config_invariant({"A": {}}) is None

    def test_params_for_rejects_an_unknown_objective(self):
        with pytest.raises(blgbm.BaselineLgbmError, match="objective"):
            blgbm._params_for("not_an_objective")

    def test_params_for_never_accepts_a_config_argument(self):
        """Salvaguarda estructural: `_params_for` toma un único argumento
        posicional (`objective`); si alguien le añadiera `config` en el
        futuro, este test lo detectaría."""
        import inspect

        signature = inspect.signature(blgbm._params_for)
        assert list(signature.parameters) == ["objective"]


# ─── 3. Ninguna config contiene columnas H1 ni banderas de régimen ───────────


class TestNoLeakyOrRegimeColumnsInAnyConfig:
    """Repite, desde la óptica del baseline LightGBM (que es quien consume
    `resolve_feature_columns` para construir su matriz de entrenamiento), la
    verificación de `tests/test_dataset.py`: ninguna de las tres
    configuraciones que `train()` puede recibir debe incluir una familia H1
    ni una bandera de régimen como input del modelo."""

    _H1_FAMILY_NAMES = (
        "sales_lag_1",
        "sales_lag_7",
        "sales_lag_14",
        *(f"sales_roll_mean_{w}" for w in (7, 14, 28)),
        *(f"sales_roll_std_{w}" for w in (7, 14, 28)),
        *(f"sales_roll_min_{w}" for w in (7, 14, 28)),
        *(f"sales_roll_max_{w}" for w in (7, 14, 28)),
    )

    @pytest.mark.parametrize("config", ["A", "B", "C"])
    def test_no_h1_family_column_reaches_the_model(self, config):
        columns = set(dataset.resolve_feature_columns(config))
        offending = columns & set(self._H1_FAMILY_NAMES)
        assert not offending, (
            f"config {config}: columna(s) de familia H1 llegarían al "
            f"entrenamiento del baseline LightGBM: {offending}"
        )

    @pytest.mark.parametrize("config", ["A", "B", "C"])
    def test_no_regime_flag_reaches_the_model(self, config):
        columns = set(dataset.resolve_feature_columns(config))
        offending = columns & {"is_active", "has_full_history"}
        assert not offending, (
            f"config {config}: bandera(s) de régimen llegarían al "
            f"entrenamiento como si fueran input: {offending}"
        )


# ─── 4. Predicciones siempre no negativas ─────────────────────────────────────


class _StubBooster:
    """Doble de `lgb.Booster`: `.predict()` devuelve un array FIJO (con
    negativos), sin entrenar nada — aísla el chequeo del clip del resto del
    pipeline de entrenamiento."""

    def __init__(self, raw_predictions: np.ndarray, meta: dict):
        self._raw = np.asarray(raw_predictions, dtype="float64")
        self._baseline_meta = meta

    def predict(self, X):
        return self._raw[: len(X)]


class TestNonNegativeClip:
    def test_predict_windows_clips_negative_raw_predictions_to_zero(self, monkeypatch):
        """`objective="regression"` (L2) no garantiza signo: se fuerza un
        booster cuya salida CRUDA trae negativos y se comprueba que
        `predict_windows` los recorta SIEMPRE — ver docstring del módulo,
        "Predicciones no negativas": la comparación tweedie vs. L2 solo es
        limpia si el clip se aplica incondicionalmente."""
        window = splits.validation_windows()[0]
        frame = pl.DataFrame(
            {
                "item_id": ["ITEM_A", "ITEM_A"],
                "store_id": ["S1", "S1"],
                "date": [window.target_start, window.target_start + timedelta(days=1)],
                "sales": [1.0, 2.0],
                "num_feat": [0.1, 0.2],
            }
        ).lazy()
        monkeypatch.setattr(
            dataset, "load_modeling_frame", lambda split, config, dev=False: frame
        )
        monkeypatch.setattr(
            dataset, "resolve_feature_columns", lambda config: ["num_feat"]
        )

        raw = np.array([-5.0, 3.0])
        assert raw.min() < 0, "el doble debe producir al menos un valor negativo crudo"
        booster = _StubBooster(
            raw,
            meta={"categorical_mapping": {}, "objective": LGBM_OBJECTIVE_ROBUSTNESS},
        )

        forecasts = blgbm.predict_windows(booster, "A", [window])

        assert forecasts["forecast"].min() >= 0.0, (
            "predict_windows debe recortar TODA predicción a >= 0, "
            f"incluso con objective='regression'; se obtuvo {forecasts['forecast'].to_list()}"
        )
        assert forecasts["forecast"].to_list() == [0.0, 3.0]


# ─── 5. Aprendizaje real: el pipeline conecta features y target ─────────────


class TestLearnsARealSignal:
    def test_train_and_predict_recover_a_trivially_learnable_relationship(
        self, small_params, monkeypatch
    ):
        window = splits.validation_windows()[0]
        train_lazy, val_lazy, feature_columns = _synthetic_learnable_panel(window)
        _patch_dataset_frames(monkeypatch, train_lazy, val_lazy, feature_columns)

        booster = blgbm.train(
            "A",
            LGBM_OBJECTIVE_ROBUSTNESS,
            val_windows=[window],
            num_boost_round=100,
            early_stopping_rounds=20,
        )
        forecasts = blgbm.predict_windows(booster, "A", [window])

        observed = forecasts.sort(["item_id", "date"])["sales"].to_numpy()
        predicted = forecasts.sort(["item_id", "date"])["forecast"].to_numpy()
        correlation = np.corrcoef(observed, predicted)[0, 1]

        assert correlation > 0.9, (
            "el booster entrenado sobre `sales = 3*sales_lag_28 + ruido` "
            f"debería recuperar esa relación (corr(observado, pronóstico) > 0.9); "
            f"se obtuvo {correlation:.4f}. Una desalineación silenciosa entre "
            "features y target en `train()`/`predict_windows()` produciría "
            "justo este síntoma: un modelo que no aprende nada útil."
        )


# ─── 6. El camino por defecto nunca toca el test set ──────────────────────────


class TestDefaultPathNeverTouchesTheTestSet:
    def test_validation_windows_never_reach_the_test_set(self):
        for window in splits.validation_windows():
            assert window.target_end < _TEST_START_DATE

    def test_train_rejects_test_windows_without_allow_test(self):
        """El guardia se evalúa ANTES de tocar `dataset` (ver el orden de
        `train()`): pasar ventanas de test sin `allow_test=True` debe lanzar
        sin necesidad de ningún dato ni monkeypatch."""
        with pytest.raises(blgbm.BaselineLgbmError, match="TEST"):
            blgbm.train("A", LGBM_OBJECTIVE_PRIMARY, val_windows=splits.test_windows())

    def test_predict_windows_rejects_test_windows_without_allow_test(self):
        with pytest.raises(blgbm.BaselineLgbmError, match="TEST"):
            blgbm.predict_windows(None, "A", splits.test_windows())

    def test_allow_test_true_resolves_to_the_test_split_with_a_warning(self, caplog):
        import logging

        with caplog.at_level(logging.WARNING, logger="src.models.baseline_lgbm"):
            split = blgbm._assert_test_access_is_explicit(
                splits.test_windows(), allow_test=True, caller="test"
            )
        assert split == "test"
        assert any("TEST SET" in record.getMessage() for record in caplog.records)


# ─── 7. verify_forecasts detecta corrupción inyectada ──────────────────────────


def _valid_forecasts(window: ForecastWindow) -> pl.DataFrame:
    rows = []
    for item_id, store_id in [("ITEM_A", "S1"), ("ITEM_B", "S2")]:
        for day in window.target_days:
            rows.append(
                ("A", "tweedie", window.origin_d, item_id, store_id, day, 4.0, 3.5)
            )
    return pl.DataFrame(
        rows,
        schema=[
            "config",
            "objective",
            "origin_d",
            "item_id",
            "store_id",
            "date",
            "sales",
            "forecast",
        ],
        orient="row",
    )


class TestVerifyForecastsDetectsCorruption:
    def test_a_valid_frame_passes_verification(self):
        window = _make_window(date(2015, 4, 1))
        assert blgbm.verify_forecasts(_valid_forecasts(window), [window]) is True

    def test_detects_an_injected_null_forecast(self):
        window = _make_window(date(2015, 4, 1))
        frame = _valid_forecasts(window)
        corrupted = frame.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(None)
            .otherwise(pl.col("forecast"))
            .alias("forecast")
        )
        assert blgbm.verify_forecasts(corrupted, [window]) is False

    def test_detects_an_injected_negative_forecast(self):
        window = _make_window(date(2015, 4, 1))
        frame = _valid_forecasts(window)
        corrupted = frame.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(-1.0)
            .otherwise(pl.col("forecast"))
            .alias("forecast")
        )
        assert blgbm.verify_forecasts(corrupted, [window]) is False

    def test_detects_an_incorrect_row_count(self):
        window = _make_window(date(2015, 4, 1))
        frame = _valid_forecasts(window)[:-1]
        assert blgbm.verify_forecasts(frame, [window]) is False

    def test_detects_a_date_outside_its_window(self):
        window = _make_window(date(2015, 4, 1))
        frame = _valid_forecasts(window)
        corrupted = frame.with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(pl.col("date") + timedelta(days=100))
            .otherwise(pl.col("date"))
            .alias("date")
        )
        assert blgbm.verify_forecasts(corrupted, [window]) is False

    def test_detects_missing_required_columns(self):
        window = _make_window(date(2015, 4, 1))
        frame = _valid_forecasts(window).drop("sales")
        assert blgbm.verify_forecasts(frame, [window]) is False

    def test_detects_an_injected_duplicate_row(self):
        """Corrupción: una fila duplicada exacta (mismo `origin_d`/serie/fecha)
        no cambia el CONTEO global de series ni las fechas, así que solo el
        chequeo de duplicados dedicado puede atraparla."""
        window = _make_window(date(2015, 4, 1))
        frame = _valid_forecasts(window)
        corrupted = pl.concat([frame, frame[:1]])
        assert blgbm.verify_forecasts(corrupted, [window]) is False

    def test_partial_series_coverage_across_windows_is_valid(self):
        """Regresión del bug real encontrado corriendo `--dev` sobre datos
        reales: la fórmula ORIGINAL (`n_series_GLOBAL x horizonte_total`)
        asumía que las 13 ventanas de validación comparten el mismo universo
        de series, falso bajo el filtro `is_active` (D-13) — un ítem dado de
        alta a mitad de año aparece en las ventanas posteriores, no en las
        anteriores. Aquí dos ventanas con conjuntos de series DISTINTOS
        (ITEM_B solo cubre la segunda) deben pasar la verificación: cada
        ventana es internamente consistente aunque el global no lo sea."""
        window_1 = _make_window(date(2015, 2, 1))
        window_2 = _make_window(window_1.target_end)
        rows = []
        for day in window_1.target_days:
            rows.append(
                ("A", "tweedie", window_1.origin_d, "ITEM_A", "S1", day, 4.0, 3.5)
            )
        for item_id in ("ITEM_A", "ITEM_B"):
            for day in window_2.target_days:
                rows.append(
                    ("A", "tweedie", window_2.origin_d, item_id, "S1", day, 4.0, 3.5)
                )
        frame = pl.DataFrame(
            rows,
            schema=[
                "config",
                "objective",
                "origin_d",
                "item_id",
                "store_id",
                "date",
                "sales",
                "forecast",
            ],
            orient="row",
        )
        assert blgbm.verify_forecasts(frame, [window_1, window_2]) is True


# ─── 8. Persistencia: round-trip exacto ────────────────────────────────────────


class TestBoosterPersistence:
    def test_save_and_load_preserve_predictions_exactly(
        self, small_params, tmp_path: Path
    ):
        booster = _fit_toy_booster()
        booster._baseline_meta = {
            "config": "A",
            "objective": LGBM_OBJECTIVE_ROBUSTNESS,
            "categorical_mapping": {"cat_feat": {"0": 0, "1": 1, "2": 2}},
            "n_rows_train": 40,
            "train_start": "2012-02-01",
            "train_end": "2014-12-31",
            "train_seconds": 1.23,
            "peak_ram_mb": 456.0,
        }
        X_test, _ = _toy_matrices(n_rows=8, seed=123)
        expected = booster.predict(X_test)

        model_path = tmp_path / "lgbm_A_regression.txt"
        blgbm.save_booster(booster, model_path)
        assert model_path.exists()
        assert blgbm._sidecar_path(model_path).exists()

        reloaded = blgbm.load_booster(model_path)
        actual = reloaded.predict(X_test)

        assert np.array_equal(expected, actual), (
            "el round-trip save_booster -> load_booster debe preservar las "
            "predicciones EXACTAMENTE, no solo de forma aproximada"
        )
        assert reloaded._baseline_meta["categorical_mapping"] == {
            "cat_feat": {"0": 0, "1": 1, "2": 2}
        }
        assert reloaded._baseline_meta["n_rows_train"] == 40

    def test_load_booster_raises_when_the_path_does_not_exist(self, tmp_path: Path):
        with pytest.raises(blgbm.BaselineLgbmError, match="No existe"):
            blgbm.load_booster(tmp_path / "no_existe.txt")

    def test_load_booster_without_a_sidecar_has_no_baseline_meta(
        self, small_params, tmp_path: Path
    ):
        """Un booster guardado SIN `_baseline_meta` (nunca se le asignó) no
        debe dejar un sidecar, y `load_booster` no debe fallar por su
        ausencia — simplemente no habrá metadatos que reasociar."""
        booster = _fit_toy_booster()
        model_path = tmp_path / "no_meta.txt"
        blgbm.save_booster(booster, model_path)
        assert not blgbm._sidecar_path(model_path).exists()

        reloaded = blgbm.load_booster(model_path)
        assert getattr(reloaded, "_baseline_meta", None) is None


# ─── 9. Importancia de features ────────────────────────────────────────────────


class TestFeatureImportance:
    def test_returns_one_row_per_feature_with_gain_and_split(self, small_params):
        booster = _fit_toy_booster()
        result = blgbm.feature_importance(booster)

        assert set(result.columns) == {"feature", "gain", "split"}
        assert sorted(result["feature"]) == ["cat_feat", "num_feat"]
        assert (result["gain"] >= 0).all()
        assert (result["split"] >= 0).all()
        # `num_feat` es, por construcción, la ÚNICA variable causal
        # (y = 2*num_feat + ruido): debería concentrar el gain.
        top_feature = result.sort_values("gain", ascending=False).iloc[0]["feature"]
        assert top_feature == "num_feat"


# ─── 10. Importancia SHAP ───────────────────────────────────────────────────────


class TestShapImportance:
    def test_returns_one_row_per_feature_and_is_deterministic(
        self, small_params, monkeypatch, tmp_path: Path
    ):
        window = splits.validation_windows()[0]
        train_lazy, val_lazy, feature_columns = _synthetic_learnable_panel(
            window, n_train_days=60
        )
        _patch_dataset_frames(monkeypatch, train_lazy, val_lazy, feature_columns)
        monkeypatch.setattr(
            blgbm, "SHAP_BASELINE_PATH", tmp_path / "shap_baseline_lgbm.csv"
        )

        booster = blgbm.train(
            "A",
            LGBM_OBJECTIVE_ROBUSTNESS,
            val_windows=[window],
            num_boost_round=30,
            early_stopping_rounds=10,
        )

        first = blgbm.shap_importance(booster, "A", sample_size=20)
        second = blgbm.shap_importance(booster, "A", sample_size=20)

        assert set(first["feature"]) == set(feature_columns)
        assert len(first) == len(feature_columns)
        assert np.array_equal(
            first.sort_values("feature")["mean_abs_shap"].to_numpy(),
            second.sort_values("feature")["mean_abs_shap"].to_numpy(),
        ), "shap_importance debe ser determinista bajo el mismo RANDOM_SEED"
        assert (tmp_path / "shap_baseline_lgbm.csv").exists(), (
            "shap_importance debe persistir su resultado en SHAP_BASELINE_PATH "
            "(parcheado aquí a tmp_path, nunca al artefacto real)"
        )

    def test_raises_without_baseline_meta(self, small_params):
        booster = _fit_toy_booster()
        # Nunca se le asignó `_baseline_meta`.
        with pytest.raises(blgbm.BaselineLgbmError, match="mapeo categórico"):
            blgbm.shap_importance(booster, "A")


# ─── 11. run_experiment: orquestación completa ────────────────────────────────


class _StubEvaluator:
    """Doble de `WrmsseEvaluator`: WRMSSE fijo, sin leer ningún artefacto."""

    def evaluate(self, forecasts, value_col="sales", forecast_col="forecast"):
        return {
            "wrmsse": 0.5,
            "wrmsse_by_level": {level: 0.5 for level in range(1, 13)},
        }


@contextlib.contextmanager
def _fake_start_baseline_run(name, tags=None, tracking_uri=None, experiment=None):
    """Doble de `tracking.start_baseline_run`: no toca MLflow en absoluto.

    `run_experiment` llama a `tracking.start_baseline_run(name=...)` SIN
    `tracking_uri` explícito, así que reutiliza el valor por DEFECTO
    (`MLFLOW_TRACKING_URI`, ligado en tiempo de definición de
    `start_baseline_run` — la misma razón por la que este test no puede
    limitarse a parchear `tracking.MLFLOW_TRACKING_URI`): se sustituye la
    función completa para que ningún test escriba jamás sobre el `./mlruns`
    real.
    """
    yield None


class TestRunExperiment:
    def test_full_pipeline_produces_a_result_without_touching_real_artifacts(
        self, small_params, monkeypatch, tmp_path: Path
    ):
        window = splits.validation_windows()[0]
        train_lazy, val_lazy, feature_columns = _synthetic_learnable_panel(
            window, n_train_days=60
        )
        _patch_dataset_frames(monkeypatch, train_lazy, val_lazy, feature_columns)
        monkeypatch.setattr(splits, "validation_windows", lambda: [window])

        monkeypatch.setattr(blgbm, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(blgbm, "FORECASTS_DIR", tmp_path / "forecasts")
        monkeypatch.setattr(blgbm, "SHAP_BASELINE_PATH", tmp_path / "shap.csv")
        monkeypatch.setattr(
            blgbm.WrmsseEvaluator,
            "from_artifact",
            classmethod(lambda cls, scope="validation": _StubEvaluator()),
        )
        monkeypatch.setattr(
            blgbm.tracking, "start_baseline_run", _fake_start_baseline_run
        )
        monkeypatch.setattr(blgbm.tracking, "log_design", lambda **kw: None)
        monkeypatch.setattr(blgbm.tracking, "log_wrmsse", lambda *a, **kw: None)
        monkeypatch.setattr(blgbm.tracking, "log_artifact_file", lambda path: None)

        result = blgbm.run_experiment(
            "A", LGBM_OBJECTIVE_ROBUSTNESS, dev=False, shap=False
        )

        assert result["config"] == "A"
        assert result["objective"] == LGBM_OBJECTIVE_ROBUSTNESS
        assert result["wrmsse"] == pytest.approx(0.5)
        assert len(result["wrmsse_by_level"]) == 12
        assert Path(result["model_path"]).exists()
        assert Path(result["forecasts_path"]).exists()
        # Ningún archivo real del repo debió tocarse: todo vive bajo tmp_path.
        assert str(tmp_path) in result["model_path"]
        assert str(tmp_path) in result["forecasts_path"]

    def test_raises_when_verify_forecasts_fails(
        self, small_params, monkeypatch, tmp_path: Path
    ):
        """Corrupción inyectada: un `forecast` negativo colado en el pronóstico
        (p. ej. si el clip se rompiera) debe abortar `run_experiment` ANTES de
        evaluar o guardar nada, con un mensaje que remita a `verify_forecasts`."""
        window = splits.validation_windows()[0]
        train_lazy, val_lazy, feature_columns = _synthetic_learnable_panel(
            window, n_train_days=60
        )
        _patch_dataset_frames(monkeypatch, train_lazy, val_lazy, feature_columns)
        monkeypatch.setattr(splits, "validation_windows", lambda: [window])
        monkeypatch.setattr(blgbm, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(blgbm, "FORECASTS_DIR", tmp_path / "forecasts")

        original_predict_windows = blgbm.predict_windows

        def _corrupting_predict_windows(*args, **kwargs):
            forecasts = original_predict_windows(*args, **kwargs)
            return forecasts.with_columns(
                pl.when(pl.int_range(pl.len()) == 0)
                .then(-1.0)
                .otherwise(pl.col("forecast"))
                .alias("forecast")
            )

        monkeypatch.setattr(blgbm, "predict_windows", _corrupting_predict_windows)

        with pytest.raises(blgbm.BaselineLgbmError, match="verify_forecasts"):
            blgbm.run_experiment("A", LGBM_OBJECTIVE_ROBUSTNESS, dev=False, shap=False)


# ─── 12. CLI ────────────────────────────────────────────────────────────────────


class TestCli:
    def test_check_only_exits_with_error_when_the_model_is_missing(
        self, monkeypatch, tmp_path: Path
    ):
        monkeypatch.setattr(blgbm, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(
            "sys.argv", ["baseline_lgbm.py", "--config", "A", "--check-only"]
        )
        with pytest.raises(SystemExit) as exc_info:
            blgbm.main()
        assert exc_info.value.code == 1

    def test_check_only_exits_cleanly_when_the_model_exists(
        self, small_params, monkeypatch, tmp_path: Path
    ):
        booster = _fit_toy_booster()
        model_path = tmp_path / "models" / "lgbm_A_tweedie.txt"
        blgbm.save_booster(booster, model_path)
        monkeypatch.setattr(blgbm, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(
            "sys.argv", ["baseline_lgbm.py", "--config", "A", "--check-only"]
        )
        with pytest.raises(SystemExit) as exc_info:
            blgbm.main()
        assert exc_info.value.code == 0

    def test_skips_training_when_the_model_already_exists_without_force(
        self, small_params, monkeypatch, tmp_path: Path
    ):
        booster = _fit_toy_booster()
        model_path = tmp_path / "models" / "lgbm_A_tweedie.txt"
        blgbm.save_booster(booster, model_path)
        monkeypatch.setattr(blgbm, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr("sys.argv", ["baseline_lgbm.py", "--config", "A"])

        with pytest.raises(SystemExit) as exc_info:
            blgbm.main()
        assert exc_info.value.code == 0


# ─── 13. src/evaluation/tracking.py ────────────────────────────────────────────


class TestTracking:
    """`tracking_uri` SIEMPRE apunta a `tmp_path`: ningún test de esta clase
    debe poder escribir sobre el `./mlruns` real commiteado (ver docstring del
    módulo). A diferencia de `run_experiment` (que no pasa `tracking_uri`
    explícito y por eso necesita un doble completo), aquí se pasa siempre
    explícitamente porque es exactamente el contrato que `start_baseline_run`
    documenta para los tests."""

    def _uri(self, tmp_path: Path) -> str:
        return (tmp_path / "mlruns").as_uri()

    def test_start_baseline_run_opens_a_run_under_tmp_path(self, tmp_path: Path):
        with tracking.start_baseline_run(
            name="test_run", tracking_uri=self._uri(tmp_path), experiment="test_exp"
        ) as run:
            assert run is not None
            assert run.info.run_id

    def test_log_design_records_the_feature_set_hash(self, tmp_path: Path):
        import mlflow

        with tracking.start_baseline_run(
            name="design_run", tracking_uri=self._uri(tmp_path), experiment="test_exp"
        ) as run:
            tracking.log_design(
                config="A",
                model="lightgbm",
                objective=LGBM_OBJECTIVE_PRIMARY,
                feature_columns=["b_feat", "a_feat"],
                train_start="2012-02-01",
                train_end="2014-12-31",
                n_rows=1000,
            )
            run_id = run.info.run_id

        params = mlflow.get_run(run_id).data.params
        expected_hash = tracking._feature_set_hash(["a_feat", "b_feat"])
        assert params["feature_set_hash"] == expected_hash
        assert params["n_features"] == "2"
        assert params["config"] == "A"

    def test_different_feature_sets_produce_different_hashes(self, tmp_path: Path):
        import mlflow

        uri = self._uri(tmp_path)
        run_ids = {}
        for config, columns in (
            ("A", ["feat_1", "feat_2"]),
            ("B", ["feat_1", "feat_2", "feat_3"]),
        ):
            with tracking.start_baseline_run(
                name=f"design_{config}", tracking_uri=uri, experiment="test_exp"
            ) as run:
                tracking.log_design(
                    config=config,
                    model="lightgbm",
                    objective=LGBM_OBJECTIVE_PRIMARY,
                    feature_columns=columns,
                    train_start="2012-02-01",
                    train_end="2014-12-31",
                    n_rows=1000,
                )
                run_ids[config] = run.info.run_id

        hash_a = mlflow.get_run(run_ids["A"]).data.params["feature_set_hash"]
        hash_b = mlflow.get_run(run_ids["B"]).data.params["feature_set_hash"]
        assert hash_a != hash_b, (
            "config A (2 features) y config B (3 features) deberían producir "
            "hashes DISTINTOS: es lo que permite demostrar a posteriori que "
            "cada run usó el conjunto de features que declaró"
        )

    def test_feature_set_hash_ignores_input_order(self):
        assert tracking._feature_set_hash(
            ["x", "y", "z"]
        ) == tracking._feature_set_hash(["z", "x", "y"])

    def test_log_wrmsse_records_the_overall_and_all_12_levels(self, tmp_path: Path):
        import mlflow

        by_level = {level: 0.1 * level for level in range(1, 13)}
        with tracking.start_baseline_run(
            name="wrmsse_run", tracking_uri=self._uri(tmp_path), experiment="test_exp"
        ) as run:
            tracking.log_wrmsse(by_level, overall=0.65)
            run_id = run.info.run_id

        metrics = mlflow.get_run(run_id).data.metrics
        assert metrics["wrmsse"] == pytest.approx(0.65)
        for level in range(1, 13):
            assert metrics[f"wrmsse_l{level}"] == pytest.approx(0.1 * level)

    def test_log_artifact_file_raises_when_the_file_does_not_exist(
        self, tmp_path: Path
    ):
        with pytest.raises(tracking.TrackingError, match="No existe"):
            tracking.log_artifact_file(tmp_path / "no_existe.txt")

    def test_log_artifact_file_attaches_an_existing_file(self, tmp_path: Path):
        artifact = tmp_path / "model.txt"
        artifact.write_text("contenido de prueba", encoding="utf-8")

        with tracking.start_baseline_run(
            name="artifact_run", tracking_uri=self._uri(tmp_path), experiment="test_exp"
        ):
            tracking.log_artifact_file(artifact)  # no debe lanzar


# ─── 14. Aislamiento dev/full y SHAP sin reentrenar (H-18, H-19) ───────────────


class TestArtifactIsolation:
    def test_dev_and_full_never_share_paths(self, monkeypatch, tmp_path: Path):
        monkeypatch.setattr(blgbm, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(blgbm, "FORECASTS_DIR", tmp_path / "forecasts")
        full = blgbm.artifact_paths("B", "tweedie", dev=False)
        dev = blgbm.artifact_paths("B", "tweedie", dev=True)
        assert full[0] != dev[0] and full[1] != dev[1]
        assert full[1].parent == tmp_path / "forecasts"
        assert dev[1].parent == tmp_path / "forecasts_dev"
        assert dev[0].name == "lgbm_B_tweedie_dev.txt"

    def test_shap_only_uses_the_existing_booster_without_retraining(
        self, small_params, monkeypatch, tmp_path: Path
    ):
        booster = _fit_toy_booster()
        model_path = tmp_path / "models" / "lgbm_B_tweedie.txt"
        blgbm.save_booster(booster, model_path)
        before = model_path.read_bytes()
        monkeypatch.setattr(blgbm, "MODELS_DIR", tmp_path / "models")

        calls: list[str] = []
        monkeypatch.setattr(
            blgbm, "run_experiment", lambda *a, **kw: calls.append("train")
        )
        monkeypatch.setattr(
            blgbm, "shap_importance", lambda b, config, dev=False: calls.append("shap")
        )
        monkeypatch.setattr(
            "sys.argv", ["baseline_lgbm.py", "--config", "B", "--shap-only"]
        )
        with pytest.raises(SystemExit) as exc_info:
            blgbm.main()
        assert exc_info.value.code == 0
        assert calls == ["shap"]
        assert model_path.read_bytes() == before

    def test_shap_only_fails_when_the_booster_is_missing(
        self, monkeypatch, tmp_path: Path
    ):
        monkeypatch.setattr(blgbm, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(
            "sys.argv", ["baseline_lgbm.py", "--config", "B", "--shap-only"]
        )
        with pytest.raises(SystemExit) as exc_info:
            blgbm.main()
        assert exc_info.value.code == 1


def test_lgbm_params_are_deterministic():
    """H-19: sin `deterministic` LightGBM multihilo no reproduce el modelo."""
    from src.config import LGBM_PARAMS

    assert LGBM_PARAMS["deterministic"] is True
    assert LGBM_PARAMS["force_row_wise"] is True
