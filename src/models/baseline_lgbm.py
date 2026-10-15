"""
Baseline LightGBM directo a h=28 y comparación A/B/C (Sprint S3, Fase 4).

Esquema de pronóstico: DIRECTO a h=28 con tabla única
---------------------------------------------------------
La familia H28 de `src/features/registry.py` (Sprint S2, y su verificación
`assert_horizon_safe` en `src/models/dataset.py`, Fase 2) está construida con
`offset >= M5_FORECAST_HORIZON`: para cualquier objetivo `t` dentro de un
horizonte `T+1 .. T+28` emitido desde un origen `T`, sus features solo
dependen de observaciones `<= T`. Esto significa que un ÚNICO modelo
`features_H28(t) -> sales(t)` es válido para los 28 pasos del horizonte y NO
necesita ni 28 modelos separados (uno por paso) ni una cadena recursiva
paso-a-paso — a diferencia de un esquema autoregresivo H1, que sí lo
requeriría. Con H-09 resuelto (`MACRO_MODEL_LAG_MONTHS = 2`,
`src/models/dataset.py::apply_macro_model_lag`), la misma garantía se
extiende a las covariables macro de las Config. B/C. `resolve_feature_columns`
ya llama a `assert_horizon_safe` internamente y lanza `CausalityError` si
alguna columna insegura se colara — este módulo no la reimplementa, confía en
esa verificación ya hecha en la Fase 2.

En la práctica: `train()` ajusta UN booster por (config, objetivo) sobre TODO
el rango de entrenamiento, y `predict_windows()` lo reutiliza, sin reentrenar,
para emitir el pronóstico de cada una de las 13 ventanas de validación (o de
las 5 de test, bajo `allow_test=True`) — el mismo booster, aplicado 13 veces
a bloques de 28 días distintos.

Hiperparámetros fijos, idénticos en A/B/C — el [GATE] debe ser interpretable
-------------------------------------------------------------------------------
`_params_for(objective)` es deliberadamente una función de `objective`
SOLAMENTE — no recibe `config` como argumento. Es la salvaguarda estructural
de §1.2/§5.2 del plan maestro ("manteniendo constante la arquitectura base"):
el único factor que puede variar entre los brazos A/B/C es el conjunto de
features que `resolve_feature_columns(config)` resuelve, nunca los
hiperparámetros de `LGBM_PARAMS` (`src/config.py`). Si los hiperparámetros
también variaran por configuración, una diferencia de WRMSSE entre A y B ya
no podría atribuirse limpiamente al conjunto de covariables — se confundiría
con un efecto de tuning distinto por brazo. `assert_hyperparameters_are_
config_invariant` expone esa misma garantía como una verificación explícita,
para que un orquestador que sí itere sobre las tres configuraciones (Fase 5)
pueda comprobarla sobre los params efectivamente usados en cada run.

S3 NO toca el test set
---------------------------
Decisión de sprint: toda la comparación A/B/C de S3 se hace sobre las 13
ventanas de validación de 2015 (`src/models/splits.py::validation_windows`).
`train`/`predict_windows`/`run_experiment` reciben un flag `allow_test`
(por defecto `False`); si las ventanas recibidas caen en el rango de test
(`M5_TEST_START..M5_TEST_END_EFFECTIVE`) y `allow_test` sigue en `False`, se
lanza `BaselineLgbmError` ANTES de tocar ningún dato de test. Con
`allow_test=True` se emite además un `WARNING` ruidoso: tocar test fuera de
la evaluación final de S4+ sería inconsistente con el protocolo de
backtesting que el resto del proyecto respeta.

Predicciones no negativas: decisión metodológica, no un detalle
--------------------------------------------------------------------
Las ventas son conteos >= 0. Con el objetivo `tweedie` (dominio de la
distribución) la salida del booster ya es no negativa; con `regression` (L2)
no hay ninguna garantía de signo. `predict_windows` aplica `clip(lower=0)` a
TODA predicción, independientemente del objetivo (`_clip_non_negative`), y lo
hace siempre — no solo cuando `objective="regression"` — para que la
comparación tweedie vs. L2 sea limpia: si el clip solo se aplicara al
objetivo L2, cualquier diferencia de WRMSSE observada mezclaría el efecto de
la función de pérdida con el de la corrección de signo, exactamente lo que
esta decisión evita.

Memoria: por qué `float32`, `free_raw_data=True` y `del` explícitos
------------------------------------------------------------------------
El M5 completo son ~25,9 M filas de train x hasta 82 columnas (Config. B).
En `float64` (el default al pasar de polars a pandas/numpy sin casteo
explícito) esa matriz sola pesaría ~17 GB, antes de sumar la copia binaria
que LightGBM construye internamente al crear el `Dataset` — inviable en una
máquina de 31 GB si además hay que mantener viva la copia de origen. Este
módulo, por tanto: (1) castea toda columna no categórica a `float32` y las
categóricas a `Int32` con `fill_null(-1)` (evita que una categoría con nulos
promueva la columna entera a `float64` al pasar por pandas, que es lo que
ocurriría con el `Int32` NULLABLE nativo de polars); (2) crea los
`lgb.Dataset` con `free_raw_data=True`, que libera la copia binaria interna
tan pronto LightGBM construye sus histogramas; (3) libera explícitamente
(`del` + `gc.collect()`) tanto el `LazyFrame`/`DataFrame` de polars como la
matriz pandas intermedia en cuanto deja de necesitarse, en vez de confiar en
que el recolector de basura de Python lo haga a tiempo antes del pico de uso
del entrenamiento. `train()` instrumenta y devuelve (vía `_baseline_meta`) el
tiempo de entrenamiento y el pico de RSS del proceso (`_peak_memory_mb`,
mejor esfuerzo vía `psutil`), para poder extrapolar del run de `--dev`
(subset `FOODS_3`) al M5 completo sin tener que ejecutarlo.

Categóricas: un único mapeo, compartido entre A/B/C
--------------------------------------------------------
`dataset.encode_categoricals` ya garantiza (Fase 2) que el mapeo entero de
las columnas categóricas es determinista y no depende de qué otras columnas
acompañen al frame — se ajusta UNA vez sobre el frame de TRAIN de cada
run y se REUTILIZA, sin reajustar, sobre el frame de validación/test
(`_apply_categorical_mapping`): si cada split recalculara su propio mapeo,
un mismo entero podría significar una categoría distinta en train que en
validación (p. ej. si un `event_name_1` presente en train no aparece en el
rango de 2015), lo que corrompería silenciosamente cualquier árbol que
partiera sobre esa columna.

Uso desde CLI:
    python -m src.models.baseline_lgbm --dev --config A
    python -m src.models.baseline_lgbm --dev --config B --objective regression
    python -m src.models.baseline_lgbm --config C --shap
    python -m src.models.baseline_lgbm --dev --config A --check-only
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from datetime import date
from pathlib import Path
from typing import Mapping, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import psutil
import shap

from src.config import (
    FEATURES_FINAL_DEV_DIR,
    FEATURES_FINAL_DIR,
    FORECASTS_DIR,
    LGBM_EARLY_STOPPING_ROUNDS,
    LGBM_NUM_BOOST_ROUND,
    LGBM_OBJECTIVE_PRIMARY,
    LGBM_OBJECTIVE_ROBUSTNESS,
    LGBM_PARAMS,
    LGBM_TWEEDIE_VARIANCE_POWER,
    M5_TEST_END_EFFECTIVE,
    M5_TEST_START,
    M5_VAL_END,
    M5_VAL_START,
    MODEL_TRAIN_START_EFFECTIVE,
    MODELS_DIR,
    RANDOM_SEED,
    SHAP_BASELINE_PATH,
)
from src.evaluation import tracking
from src.evaluation.metrics import WrmsseEvaluator
from src.features.build_features import load_features_final
from src.features.scaling import macro_columns
from src.models import dataset, splits
from src.models.splits import ForecastWindow

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
_VALID_OBJECTIVES: tuple[str, ...] = (LGBM_OBJECTIVE_PRIMARY, LGBM_OBJECTIVE_ROBUSTNESS)

# Muestra usada por `shap_importance`: SHAP sobre las ~25,9 M filas del M5
# completo es inviable (TreeExplainer es O(muestras x árboles x hojas)); una
# muestra de este tamaño, con semilla fija, es suficiente para estimar el
# ranking de importancia de RQ3 sin recorrer el dataset completo.
_SHAP_DEFAULT_SAMPLE_SIZE = 5_000

# Código de categoría "no vista"/nula tras `_apply_categorical_mapping`: -1
# nunca coincide con un código real (`encode_categoricals` asigna 0..n-1), así
# que LightGBM lo trata como su propio bucket categórico sin promover la
# columna a float64 (ver docstring del módulo, sección de memoria).
_UNSEEN_CATEGORY_CODE = -1


class BaselineLgbmError(RuntimeError):
    """Error del baseline LightGBM.

    Cubre configuración inválida, acceso al test set sin `allow_test=True`,
    booster sin metadatos de mapeo categórico, o verificación de forecasts
    fallida.
    """


# ─── Hiperparámetros: función pura de `objective`, nunca de `config` ──────────


def _params_for(objective: str) -> dict:
    """Construye los params de LightGBM para `objective`, IDÉNTICOS en A/B/C.

    Deliberadamente no recibe `config`: es la salvaguarda estructural de que
    los hiperparámetros nunca pueden variar por configuración (ver docstring
    del módulo). `LGBM_PARAMS` se copia (nunca se muta) y se le añade
    `objective` — que vive fuera de `LGBM_PARAMS` a propósito, para poder
    entrenar `tweedie` y `regression` con el resto de hiperparámetros
    exactamente iguales — y, si corresponde, `tweedie_variance_power`.

    Args:
        objective: `LGBM_OBJECTIVE_PRIMARY` ("tweedie") o
            `LGBM_OBJECTIVE_ROBUSTNESS` ("regression").

    Returns:
        Diccionario de params listo para `lgb.train`.

    Raises:
        BaselineLgbmError: si `objective` no es uno de los dos válidos.
    """
    if objective not in _VALID_OBJECTIVES:
        raise BaselineLgbmError(
            f"objective={objective!r} inválido; debe ser uno de {_VALID_OBJECTIVES}."
        )
    params = dict(LGBM_PARAMS)
    params["objective"] = objective
    if objective == LGBM_OBJECTIVE_PRIMARY:
        params["tweedie_variance_power"] = LGBM_TWEEDIE_VARIANCE_POWER
    return params


def assert_hyperparameters_are_config_invariant(
    params_by_config: Mapping[str, dict]
) -> None:
    """Verifica que los hiperparámetros son IDÉNTICOS entre configuraciones.

    `_params_for` ya lo garantiza por construcción (no acepta `config`), pero
    esta función existe para que un orquestador que sí itere sobre A/B/C
    (p. ej. la Fase 5) pueda comprobarlo explícitamente sobre los params
    efectivamente usados en cada run, en vez de confiar únicamente en la
    ausencia de un parámetro en la firma de otra función.

    Args:
        params_by_config: `{config: params_dict}` de los params realmente
            pasados a `lgb.train` en cada run (típicamente uno por A/B/C).

    Raises:
        BaselineLgbmError: si algún par de configuraciones difiere en algún
            hiperparámetro. El mensaje identifica las claves discrepantes.
    """
    configs = list(params_by_config)
    if len(configs) < 2:
        return
    reference_config = configs[0]
    reference_params = params_by_config[reference_config]
    for config in configs[1:]:
        other = params_by_config[config]
        if other != reference_params:
            diff_keys = sorted(
                k
                for k in {*reference_params, *other}
                if reference_params.get(k) != other.get(k)
            )
            raise BaselineLgbmError(
                f"Los hiperparámetros de config={config!r} difieren de "
                f"config={reference_config!r} en: {diff_keys}. Los "
                "hiperparámetros deben ser IDÉNTICOS entre A/B/C (§1.2/§5.2 "
                "del plan maestro: 'manteniendo constante la arquitectura "
                "base'); solo el conjunto de features puede variar entre "
                "configuraciones."
            )


# ─── Ventanas: inferencia de split y guardia de acceso al test set ────────────


def _infer_split_for_windows(windows: Sequence[ForecastWindow]) -> str:
    """Determina si `windows` cae enteramente en validación o en test.

    Returns:
        `"val"` si todas las ventanas están dentro de
        `M5_VAL_START..M5_VAL_END`; `"test"` si todas están dentro de
        `M5_TEST_START..M5_TEST_END_EFFECTIVE`.

    Raises:
        BaselineLgbmError: si `windows` está vacío, o si mezcla fechas de
            ambos splits, o de ninguno.
    """
    if not windows:
        raise BaselineLgbmError("Se recibió una lista vacía de ventanas.")

    val_start, val_end = date.fromisoformat(M5_VAL_START), date.fromisoformat(
        M5_VAL_END
    )
    test_start = date.fromisoformat(M5_TEST_START)
    test_end = date.fromisoformat(M5_TEST_END_EFFECTIVE)

    in_val = all(
        val_start <= w.target_start and w.target_end <= val_end for w in windows
    )
    in_test = all(
        test_start <= w.target_start and w.target_end <= test_end for w in windows
    )
    if in_val:
        return "val"
    if in_test:
        return "test"
    raise BaselineLgbmError(
        "Las ventanas recibidas no caen enteramente dentro de validación "
        f"({M5_VAL_START}..{M5_VAL_END}) ni de test "
        f"({M5_TEST_START}..{M5_TEST_END_EFFECTIVE})."
    )


def _assert_test_access_is_explicit(
    windows: Sequence[ForecastWindow], allow_test: bool, caller: str
) -> str:
    """Resuelve el split de `windows` y bloquea el acceso a test sin permiso.

    Ver docstring del módulo, "S3 NO toca el test set". El camino por
    defecto de `train`/`predict_windows`/`run_experiment` usa
    `validation_windows()`, que `_infer_split_for_windows` siempre resuelve
    a `"val"` — nunca puede disparar esta guardia sin que el llamador pase
    explícitamente `test_windows()`.

    Raises:
        BaselineLgbmError: si `windows` resuelve a `"test"` y
            `allow_test=False`.
    """
    split = _infer_split_for_windows(windows)
    if split == "test":
        if not allow_test:
            raise BaselineLgbmError(
                f"{caller}: se solicitaron ventanas de TEST sin "
                "allow_test=True. La decisión de S3 es no tocar el test set "
                "(ver docstring del módulo); pasar allow_test=True "
                "explícitamente si de verdad se quiere evaluar sobre test."
            )
        logger.warning(
            "  ⚠ %s: evaluando sobre el TEST SET (allow_test=True). Esto NO "
            "debería ocurrir durante S3 salvo verificación explícita.",
            caller,
        )
    return split


def _filter_to_windows(
    frame: pl.DataFrame, windows: Sequence[ForecastWindow]
) -> pl.DataFrame:
    """Filtra `frame` a la unión de fechas cubiertas por `windows`."""
    condition = (pl.col("date") >= windows[0].target_start) & (
        pl.col("date") <= windows[0].target_end
    )
    for window in windows[1:]:
        condition = condition | (
            (pl.col("date") >= window.target_start)
            & (pl.col("date") <= window.target_end)
        )
    return frame.filter(condition)


# ─── Categóricas: ajustar una vez, aplicar el mismo mapeo siempre ─────────────


def _apply_categorical_mapping(
    frame: pl.DataFrame, mapping: Mapping[str, Mapping[str, int]]
) -> pl.DataFrame:
    """Aplica un mapeo categórico YA AJUSTADO (no lo recalcula) a `frame`.

    Complementa a `dataset.encode_categoricals` (que AJUSTA y aplica en un
    solo paso): esta función solo APLICA un mapeo que ya se ajustó sobre otro
    frame (típicamente el de train), para que validación/test usen
    exactamente los mismos códigos enteros que train — ver docstring del
    módulo, "Categóricas: un único mapeo, compartido entre A/B/C". Un valor
    no visto en el ajuste original queda como nulo (`default=None`).
    """
    encoded = frame
    for col, col_map in mapping.items():
        if col not in frame.columns:
            continue
        encoded = encoded.with_columns(
            pl.col(col)
            .cast(pl.Utf8)
            .replace_strict(dict(col_map), default=None, return_dtype=pl.Int32)
            .alias(col)
        )
    return encoded


def _finalize_dtypes(
    frame: pl.DataFrame, feature_columns: Sequence[str]
) -> pd.DataFrame:
    """Matriz de features en pandas, con dtypes económicos en memoria.

    Categóricas (ya codificadas a enteros por `encode_categoricals`/
    `_apply_categorical_mapping`): nulos rellenados con
    `_UNSEEN_CATEGORY_CODE` y casteadas a `Int32` — evita que un nulo
    promueva la columna a `float64` al convertir a pandas (ver docstring del
    módulo, sección de memoria). El resto: `Float32`.
    """
    cat_present = [c for c in dataset.CATEGORICAL_COLUMNS if c in feature_columns]
    numeric_present = [c for c in feature_columns if c not in cat_present]
    typed = frame.select(feature_columns).with_columns(
        [pl.col(c).fill_null(_UNSEEN_CATEGORY_CODE).cast(pl.Int32) for c in cat_present]
        + [pl.col(c).cast(pl.Float32) for c in numeric_present]
    )
    return typed.select(feature_columns).to_pandas()


def _clip_non_negative(preds: np.ndarray) -> np.ndarray:
    """Recorta un vector de predicciones a `>= 0` (ventas son conteos).

    Ver docstring del módulo, "Predicciones no negativas": se aplica siempre,
    con independencia del objetivo, para que la comparación tweedie vs. L2
    no confunda el efecto de la pérdida con el de la corrección de signo.
    """
    return np.clip(preds, a_min=0.0, a_max=None)


# ─── Memoria y tiempo ───────────────────────────────────────────────────────────


def _peak_memory_mb() -> float:
    """Mejor esfuerzo del pico de RAM (RSS) del proceso actual, en MB.

    En Windows usa `peak_wset` (pico del working set) si `psutil` lo expone;
    en el resto de plataformas cae al RSS actual (subestima el pico real,
    pero no requiere el módulo `resource`, no disponible en Windows). Nunca
    lanza: un fallo de instrumentación no debe interrumpir el entrenamiento.
    """
    try:
        mem = psutil.Process().memory_info()
        peak = getattr(mem, "peak_wset", None)
        return float(peak if peak is not None else mem.rss) / (1024**2)
    except Exception:  # noqa: BLE001 — la instrumentación nunca debe romper el flujo
        return float("nan")


def load_refit_frame(config: str, dev: bool = False) -> pl.LazyFrame:
    """Frame de reajuste para la evaluación en test: train + validación 2015 (D-21).

    Equivale a `dataset.load_modeling_frame("train", config)` pero extendido hasta
    `M5_VAL_END` (2015-12-31): mismo rezago macro de H-09, mismo arranque
    (`MODEL_TRAIN_START_EFFECTIVE`) y MISMO filtro `is_active == 1` (D-17) sobre
    todo el rango, de modo que 2015 se trata como parte de train y no como
    validación sin filtrar. Nunca contiene fechas `>= M5_TEST_START`. Lo comparten
    LightGBM (`run_test_baselines`) y el TFT (`tft.prepare_train_panel`,
    `split="test"`); vive aquí porque `dataset.py` no expone un split de
    reajuste y duplicar el ensamblado en dos módulos invitaría a divergir.

    Raises:
        DatasetError: si quedan nulos macro en la ventana, o si la configuración
            pide columnas que el artefacto no tiene.
    """
    base_dir = FEATURES_FINAL_DEV_DIR if dev else FEATURES_FINAL_DIR
    start_date = date.fromisoformat(MODEL_TRAIN_START_EFFECTIVE)
    end_date = date.fromisoformat(M5_VAL_END)
    feature_columns = dataset.resolve_feature_columns(config)

    # 2011 como margen del rezago macro, igual que `_SPLIT_YEARS["train"]`.
    lazy = load_features_final(
        years=list(range(2011, end_date.year + 1)), base_dir=base_dir
    )
    lazy = dataset.apply_macro_model_lag(lazy)
    lazy = lazy.filter(
        (pl.col("date") >= start_date) & (pl.col("date") <= end_date)
    ).filter(pl.col("is_active") == 1)

    names = lazy.collect_schema().names()
    relevant_macro = [c for c in feature_columns if c in macro_columns(names)]
    dataset._assert_no_macro_nulls_in_window(lazy, start_date, end_date, relevant_macro)
    missing = [c for c in feature_columns if c not in names]
    if missing:
        raise dataset.DatasetError(
            f"La configuración {config!r} pide {len(missing)} columna(s) que no "
            f"existen en el artefacto: {missing}."
        )
    keep = list(dict.fromkeys([*feature_columns, *dataset._KEY_AND_TARGET_COLUMNS]))
    return lazy.select([c for c in keep if c in names])


# ─── Entrenamiento ──────────────────────────────────────────────────────────────


def _fit_booster(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    categorical_feature: Sequence[str],
    objective: str,
    num_boost_round: int = LGBM_NUM_BOOST_ROUND,
    early_stopping_rounds: int = LGBM_EARLY_STOPPING_ROUNDS,
) -> lgb.Booster:
    """Núcleo de entrenamiento, sin I/O: recibe matrices ya construidas.

    Separado de `train()` para que los tests puedan ejercitarlo sobre datos
    sintéticos minúsculos (pocas filas, pocas rondas) sin pasar por
    `dataset.load_modeling_frame`, que requiere el artefacto real en disco.

    Args:
        X_train/y_train: matriz y objetivo de entrenamiento.
        X_val/y_val: matriz y objetivo de validación (early stopping).
        categorical_feature: nombres de columna categórica presentes en `X_*`.
        objective: `LGBM_OBJECTIVE_PRIMARY` o `LGBM_OBJECTIVE_ROBUSTNESS`.
        num_boost_round: cota superior de árboles.
        early_stopping_rounds: paciencia del early stopping.

    Returns:
        El `lgb.Booster` entrenado (sin metadatos adicionales — `train()` es
        quien adjunta `_baseline_meta`).
    """
    params = _params_for(objective)
    cat = list(categorical_feature) if categorical_feature else "auto"

    train_set = lgb.Dataset(
        X_train, label=y_train, categorical_feature=cat, free_raw_data=True
    )
    valid_set = lgb.Dataset(
        X_val,
        label=y_val,
        categorical_feature=cat,
        reference=train_set,
        free_raw_data=True,
    )

    booster = lgb.train(
        params,
        train_set,
        num_boost_round=num_boost_round,
        valid_sets=[valid_set],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )
    return booster


def train(
    config: str,
    objective: str,
    dev: bool = False,
    val_windows: Sequence[ForecastWindow] | None = None,
    allow_test: bool = False,
    num_boost_round: int = LGBM_NUM_BOOST_ROUND,
    early_stopping_rounds: int = LGBM_EARLY_STOPPING_ROUNDS,
) -> lgb.Booster:
    """Entrena UN booster directo a h=28 para `config`/`objective` sobre M5.

    Ver docstring del módulo: los hiperparámetros (`_params_for`) son
    idénticos en A/B/C — solo cambia el conjunto de columnas que resuelve
    `dataset.resolve_feature_columns(config)`.

    Args:
        config: `"A"`, `"B"` o `"C"`.
        objective: `LGBM_OBJECTIVE_PRIMARY` o `LGBM_OBJECTIVE_ROBUSTNESS`.
        dev: si es `True`, usa el feature store de desarrollo (FOODS_3).
        val_windows: ventanas usadas como conjunto de validación del early
            stopping. Por defecto `splits.validation_windows()` — el camino
            por defecto NUNCA toca el test set (ver `allow_test`).
        allow_test: debe ser `True` explícitamente para poder pasar ventanas
            de test en `val_windows`; en ese caso se emite un `WARNING`.
        num_boost_round/early_stopping_rounds: cotas del boosting; los
            defaults son `LGBM_NUM_BOOST_ROUND`/`LGBM_EARLY_STOPPING_ROUNDS`,
            pero los tests pueden pasar valores minúsculos sobre datos
            sintéticos para mantener la suite rápida.

    Returns:
        El `lgb.Booster` entrenado, con un atributo `_baseline_meta` (dict)
        que registra `config`, `objective`, el mapeo categórico ajustado
        sobre train (`categorical_mapping`), `n_rows_train`,
        `train_start`/`train_end`, `train_seconds` y `peak_ram_mb`.

    Raises:
        BaselineLgbmError: si `val_windows` cae en test sin `allow_test=True`.
        DatasetError: propagado desde `dataset.resolve_feature_columns`/
            `dataset.load_modeling_frame` si `config` es inválida.
    """
    if val_windows is None:
        val_windows = splits.validation_windows()
    split = _assert_test_access_is_explicit(val_windows, allow_test, "train")

    feature_columns = dataset.resolve_feature_columns(config)
    cat_present = [c for c in dataset.CATEGORICAL_COLUMNS if c in feature_columns]

    t0 = time.perf_counter()
    logger.info(
        "  [%s/%s] Cargando frame de entrenamiento (dev=%s)...", config, objective, dev
    )
    raw_train = dataset.load_modeling_frame("train", config, dev=dev).collect()
    train_start = str(raw_train.select(pl.col("date").min()).item())
    train_end = str(raw_train.select(pl.col("date").max()).item())
    train_frame, mapping = dataset.encode_categoricals(raw_train)
    n_rows = train_frame.height

    X_train = _finalize_dtypes(train_frame, feature_columns)
    y_train = train_frame["sales"].cast(pl.Float32).to_numpy()
    del raw_train, train_frame
    gc.collect()

    logger.info(
        "  [%s/%s] Cargando frame de validación (early stopping)...", config, objective
    )
    raw_val = dataset.load_modeling_frame(split, config, dev=dev).collect()
    raw_val = _filter_to_windows(raw_val, val_windows)
    val_frame = _apply_categorical_mapping(raw_val, mapping)
    X_val = _finalize_dtypes(val_frame, feature_columns)
    y_val = val_frame["sales"].cast(pl.Float32).to_numpy()
    del raw_val, val_frame
    gc.collect()

    logger.info(
        "  [%s/%s] Entrenando: %s fila(s) de train, %s de validación, %d feature(s)...",
        config,
        objective,
        f"{len(y_train):,}",
        f"{len(y_val):,}",
        len(feature_columns),
    )
    peak_before = _peak_memory_mb()
    booster = _fit_booster(
        X_train,
        y_train,
        X_val,
        y_val,
        cat_present,
        objective,
        num_boost_round=num_boost_round,
        early_stopping_rounds=early_stopping_rounds,
    )
    elapsed = time.perf_counter() - t0
    peak_after = _peak_memory_mb()
    peak_ram_mb = (
        max(peak_before, peak_after)
        if not (np.isnan(peak_before) or np.isnan(peak_after))
        else float("nan")
    )
    del X_train, y_train, X_val, y_val
    gc.collect()

    booster._baseline_meta = {
        "config": config,
        "objective": objective,
        "categorical_mapping": mapping,
        "n_rows_train": n_rows,
        "train_start": train_start,
        "train_end": train_end,
        "train_seconds": elapsed,
        "peak_ram_mb": peak_ram_mb,
    }
    logger.info(
        "  ✓ [%s/%s] Entrenamiento completo: %d árbol(es) | %.1fs | pico RAM≈%.0f MB",
        config,
        objective,
        booster.num_trees(),
        elapsed,
        peak_ram_mb,
    )
    return booster


# ─── Predicción ─────────────────────────────────────────────────────────────────


def predict_windows(
    booster: lgb.Booster,
    config: str,
    windows: Sequence[ForecastWindow],
    dev: bool = False,
    allow_test: bool = False,
) -> pl.DataFrame:
    """Genera el pronóstico bottom-level del `booster` sobre `windows`.

    Reutiliza el MISMO booster para las 13 (o 5) ventanas recibidas — ver
    docstring del módulo, "Esquema de pronóstico: DIRECTO a h=28".

    Args:
        booster: booster entrenado por `train()` (debe traer
            `_baseline_meta["categorical_mapping"]`).
        config: `"A"`, `"B"` o `"C"` — debe coincidir con la config usada al
            entrenar `booster` (no se verifica aquí; ver `run_experiment`).
        windows: ventanas a predecir (típicamente `splits.validation_windows()`).
        dev: si es `True`, usa el feature store de desarrollo.
        allow_test: ver `train`/docstring del módulo.

    Returns:
        `DataFrame` bottom-level con columnas `config`, `objective`,
        `origin_d`, `item_id`, `store_id`, `state_id`, `cat_id`, `dept_id`,
        `date`, `sales` (observado) y `forecast` (pronosticado, recortado a
        `>= 0`). Se incluyen `state_id`/`cat_id`/`dept_id`/`sales` además de
        las columnas mínimas documentadas en el plan porque
        `evaluate()`/`WrmsseEvaluator.evaluate` los necesita para agregar a
        los 12 niveles de la jerarquía sin tener que volver a leer el
        feature store.

    Raises:
        BaselineLgbmError: si `booster` no tiene metadatos de mapeo
            categórico, si `windows` cae en test sin `allow_test=True`, o si
            ninguna ventana produjo filas.
    """
    split = _assert_test_access_is_explicit(windows, allow_test, "predict_windows")
    meta = getattr(booster, "_baseline_meta", None)
    if not meta or "categorical_mapping" not in meta:
        raise BaselineLgbmError(
            "El booster recibido no tiene un mapeo categórico asociado "
            "(`_baseline_meta`). ¿Se entrenó con `train()` de este módulo, o "
            "se cargó con `load_booster` sin su sidecar de metadatos?"
        )
    mapping = meta["categorical_mapping"]
    objective = meta.get("objective", "unknown")
    feature_columns = dataset.resolve_feature_columns(config)

    frame = dataset.load_modeling_frame(split, config, dev=dev).collect()

    identity_columns = [
        "item_id",
        "store_id",
        "state_id",
        "cat_id",
        "dept_id",
        "date",
        "sales",
    ]
    identity_columns = [c for c in identity_columns if c in frame.columns]

    results: list[pl.DataFrame] = []
    for window in windows:
        mask = (pl.col("date") >= window.target_start) & (
            pl.col("date") <= window.target_end
        )
        sub = frame.filter(mask)
        if sub.height == 0:
            continue

        sub_encoded = _apply_categorical_mapping(sub, mapping)
        X = _finalize_dtypes(sub_encoded, feature_columns)
        preds = _clip_non_negative(booster.predict(X))

        out = sub.select(identity_columns).with_columns(
            pl.Series("forecast", preds.astype("float64")),
            pl.lit(config).alias("config"),
            pl.lit(objective).alias("objective"),
            pl.lit(window.origin_d).alias("origin_d"),
        )
        results.append(out)

    if not results:
        raise BaselineLgbmError(
            "Ninguna de las ventanas recibidas produjo filas para predecir."
        )

    ordered = ["config", "objective", "origin_d", *identity_columns, "forecast"]
    return pl.concat(results).select(ordered)


# ─── Evaluación ─────────────────────────────────────────────────────────────────


def evaluate(forecasts: pl.DataFrame, evaluator: WrmsseEvaluator) -> dict:
    """WRMSSE global + por nivel del pronóstico, vía el evaluador precomputado.

    Delgado a propósito: reutiliza `WrmsseEvaluator.evaluate` (Fase 1) tal
    cual, sin reimplementar ninguna parte de la métrica.

    Args:
        forecasts: salida de `predict_windows` (o con el mismo esquema).
        evaluator: `WrmsseEvaluator` ya construido (típicamente
            `WrmsseEvaluator.from_artifact(scope="validation")`).

    Returns:
        `{"wrmsse": float, "wrmsse_by_level": {nivel: float}}`.
    """
    return evaluator.evaluate(forecasts, value_col="sales", forecast_col="forecast")


# ─── Verificación de integridad de los forecasts ──────────────────────────────


def verify_forecasts(
    forecasts: pl.DataFrame, windows: Sequence[ForecastWindow]
) -> bool:
    """Verifica la integridad de un `DataFrame` de pronósticos bottom-level.

    Comprueba, en este orden: columnas requeridas presentes; ningún
    `forecast` nulo; ningún `forecast` negativo (ver docstring del módulo,
    "Predicciones no negativas"); ninguna fila duplicada por
    `(origin_d, item_id, store_id, date)`; el conteo de filas de CADA ventana
    coincide con `n_series_de_esa_ventana x su_horizonte`; todo `origin_d`
    pertenece a alguna de las `windows` recibidas; y, para cada ventana, sus
    fechas caen dentro de `target_start..target_end`.

    BUG encontrado al correr `--dev` sobre datos reales (Fase 4, tests): la
    versión original comprobaba `forecasts.height == n_series_GLOBAL x
    sum(horizonte de TODAS las ventanas)`, asumiendo que las 13 ventanas de
    validación comparten exactamente el mismo conjunto de series. Es FALSO en
    el M5 real: `dataset.load_modeling_frame` filtra `is_active == 1` (D-13),
    y un ítem introducido a mitad de 2015 aparece en las ventanas
    posteriores a su alta pero no en las anteriores — el conteo global
    subestima las filas "perdidas" y la verificación fallaba SIEMPRE sobre
    datos reales (measured: 2.979.468 filas producidas vs. 2.993.172
    esperadas bajo la fórmula global, para 8223 series x 13 ventanas de
    FOODS_3 en `--dev`), aunque el pronóstico fuera correcto. La comprobación
    ahora es POR VENTANA: cada `origin_d` debe tener exactamente
    `(series presentes en ESA ventana) x su horizonte` filas — sigue
    detectando filas faltantes/duplicadas DENTRO de una ventana, sin asumir
    que todas las ventanas comparten el mismo universo de series.

    Args:
        forecasts: salida de `predict_windows` (o con el mismo esquema).
        windows: ventanas que se esperan cubiertas.

    Returns:
        `True` si todas las comprobaciones pasan; en caso contrario, `False`
        (cada fallo se registra como `ERROR`, no lanza excepción, para que un
        `--check-only` de CLI decida el código de salida sin `try/except`).
    """
    required = {
        "config",
        "objective",
        "origin_d",
        "item_id",
        "store_id",
        "date",
        "sales",
        "forecast",
    }
    missing = required - set(forecasts.columns)
    if missing:
        logger.error("  ✗ Faltan columnas en `forecasts`: %s", sorted(missing))
        return False

    ok = True

    n_null = forecasts.filter(pl.col("forecast").is_null()).height
    if n_null:
        logger.error("  ✗ %d valor(es) de `forecast` nulos.", n_null)
        ok = False

    n_negative = forecasts.filter(pl.col("forecast") < 0).height
    if n_negative:
        logger.error("  ✗ %d valor(es) de `forecast` negativos.", n_negative)
        ok = False

    n_series = forecasts.select(["item_id", "store_id"]).unique().height

    n_duplicates = (
        forecasts.height
        - forecasts.select(["origin_d", "item_id", "store_id", "date"]).unique().height
    )
    if n_duplicates:
        logger.error(
            "  ✗ %d fila(s) duplicada(s) por (origin_d, item_id, store_id, date).",
            n_duplicates,
        )
        ok = False

    windows_by_origin = {w.origin_d: w for w in windows}
    unknown_origins = forecasts.filter(
        ~pl.col("origin_d").is_in(list(windows_by_origin))
    ).height
    if unknown_origins:
        logger.error(
            "  ✗ %d fila(s) con `origin_d` fuera de las ventanas recibidas.",
            unknown_origins,
        )
        ok = False

    for origin_d, window in windows_by_origin.items():
        window_rows = forecasts.filter(pl.col("origin_d") == origin_d)
        n_series_window = window_rows.select(["item_id", "store_id"]).unique().height
        expected_window_rows = n_series_window * window.horizon
        if window_rows.height != expected_window_rows:
            logger.error(
                "  ✗ origin_d=%d: %d fila(s) (se esperaban %d = %d serie(s) x "
                "%d día(s) de horizonte de esta ventana).",
                origin_d,
                window_rows.height,
                expected_window_rows,
                n_series_window,
                window.horizon,
            )
            ok = False

        out_of_range = window_rows.filter(
            (pl.col("date") < window.target_start)
            | (pl.col("date") > window.target_end)
        ).height
        if out_of_range:
            logger.error(
                "  ✗ %d fecha(s) fuera de rango para origin_d=%d (se esperaba "
                "%s..%s).",
                out_of_range,
                origin_d,
                window.target_start,
                window.target_end,
            )
            ok = False

    if ok:
        logger.info(
            "  ✓ Forecasts íntegros: %d fila(s), %d serie(s), %d ventana(s).",
            forecasts.height,
            n_series,
            len(windows),
        )
    return ok


# ─── Importancia de features ────────────────────────────────────────────────────


def feature_importance(booster: lgb.Booster) -> pd.DataFrame:
    """Importancia por `gain` y por número de `split`, ordenada por `gain`."""
    names = booster.feature_name()
    frame = pd.DataFrame(
        {
            "feature": names,
            "gain": booster.feature_importance(importance_type="gain"),
            "split": booster.feature_importance(importance_type="split"),
        }
    )
    return frame.sort_values("gain", ascending=False).reset_index(drop=True)


def shap_importance(
    booster: lgb.Booster,
    config: str,
    sample_size: int = _SHAP_DEFAULT_SAMPLE_SIZE,
    dev: bool = False,
) -> pd.DataFrame:
    """Importancia SHAP media (RQ3), sobre una MUESTRA del train, no las 25,9 M filas.

    `shap.TreeExplainer` es `O(muestras x árboles x hojas)`: evaluarlo sobre
    el M5 completo es inviable. Se muestrea `sample_size` filas (o todas si
    hay menos) del frame de train de `config`, con semilla `RANDOM_SEED`, y
    se persiste el resultado en `SHAP_BASELINE_PATH`.

    Args:
        booster: booster entrenado por `train()` (para su mapeo categórico).
        config: `"A"`, `"B"` o `"C"`.
        sample_size: nº de filas muestreadas (por defecto
            `_SHAP_DEFAULT_SAMPLE_SIZE = 5000`).
        dev: si es `True`, usa el feature store de desarrollo.

    Returns:
        `DataFrame` con `feature`/`mean_abs_shap`, ordenado descendente.

    Raises:
        BaselineLgbmError: si `booster` no tiene `_baseline_meta`.
    """
    meta = getattr(booster, "_baseline_meta", None)
    if not meta or "categorical_mapping" not in meta:
        raise BaselineLgbmError(
            "El booster recibido no tiene un mapeo categórico asociado; no "
            "se puede construir la matriz de features para SHAP."
        )
    mapping = meta["categorical_mapping"]
    feature_columns = dataset.resolve_feature_columns(config)

    frame = dataset.load_modeling_frame("train", config, dev=dev).collect()
    encoded = _apply_categorical_mapping(frame, mapping)
    n_sample = min(sample_size, encoded.height)
    sampled = encoded.sample(n=n_sample, seed=RANDOM_SEED)
    X = _finalize_dtypes(sampled, feature_columns)
    del frame, encoded, sampled
    gc.collect()

    explainer = shap.TreeExplainer(booster)
    shap_values = np.asarray(explainer.shap_values(X))
    mean_abs = np.abs(shap_values).mean(axis=0)

    result = (
        pd.DataFrame({"feature": feature_columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    SHAP_BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(SHAP_BASELINE_PATH, index=False)
    logger.info(
        "  ✓ Importancia SHAP calculada sobre %d fila(s) muestreadas (seed=%d); "
        "guardada en %s",
        n_sample,
        RANDOM_SEED,
        SHAP_BASELINE_PATH,
    )
    return result


# ─── Persistencia del booster ───────────────────────────────────────────────────


def _sidecar_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta.json")


def save_booster(booster: lgb.Booster, path: Path) -> None:
    """Guarda `booster` (formato nativo de LightGBM) y su `_baseline_meta`.

    Los metadatos (mapeo categórico, ventana de train, tiempo/RAM) se
    persisten en un sidecar `<path>.meta.json`: el formato de texto nativo de
    LightGBM no tiene un lugar estándar para adjuntar metadatos de dominio
    propios, así que se guardan aparte y `load_booster` los reasocia.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))

    meta = getattr(booster, "_baseline_meta", None)
    if meta is not None:
        with open(_sidecar_path(path), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False)
    logger.info("  ✓ Booster guardado en %s", path)


def load_booster(path: Path) -> lgb.Booster:
    """Carga un booster guardado por `save_booster`, con su `_baseline_meta`.

    Raises:
        BaselineLgbmError: si `path` no existe.
    """
    path = Path(path)
    if not path.exists():
        raise BaselineLgbmError(f"No existe el booster en {path}.")

    booster = lgb.Booster(model_file=str(path))
    sidecar = _sidecar_path(path)
    if sidecar.exists():
        with open(sidecar, encoding="utf-8") as fh:
            booster._baseline_meta = json.load(fh)
    logger.info("  ✓ Booster cargado desde %s", path)
    return booster


# ─── Resumen legible ────────────────────────────────────────────────────────────


def print_summary(result: dict) -> None:
    """Imprime, por nivel, el WRMSSE de un resultado de `run_experiment`."""
    print(f"\n  config={result['config']} | objective={result['objective']}")
    print(f"    WRMSSE global: {result['wrmsse']:.6f}")
    for level in sorted(result["wrmsse_by_level"]):
        print(f"    L{level:2d}: {result['wrmsse_by_level'][level]:.6f}")
    print(
        f"    n_rows_train={result['n_rows_train']:,} | "
        f"train={result['train_seconds']:.1f}s | "
        f"pico RAM≈{result['peak_ram_mb']:.0f} MB"
    )


# ─── Orquestación de un experimento completo ───────────────────────────────────


def artifact_paths(config: str, objective: str, dev: bool = False) -> tuple[Path, Path]:
    """Rutas del booster y del parquet de pronósticos de un `(config, objective)`.

    Dev y full NO comparten nombre (H-18): antes ambos escribían
    `models/lgbm_{config}_{objective}.txt` y
    `forecasts/lgbm_{config}_{objective}_val.parquet`, de modo que un run
    `--dev` local sobrescribía en silencio los artefactos del M5 completo
    importados del servidor. En dev el booster lleva sufijo `_dev` y los
    pronósticos van a `forecasts_dev/`, el mismo directorio que ya usa
    `baseline_stats.py` (`_DEV_FORECASTS_DIR`). Se resuelven en tiempo de
    llamada desde `MODELS_DIR`/`FORECASTS_DIR` para que los tests puedan
    redirigirlos con `monkeypatch`.

    Returns:
        `(model_path, forecasts_path)`.
    """
    suffix = "_dev" if dev else ""
    forecasts_dir = FORECASTS_DIR.parent / "forecasts_dev" if dev else FORECASTS_DIR
    return (
        MODELS_DIR / f"lgbm_{config}_{objective}{suffix}.txt",
        forecasts_dir / f"lgbm_{config}_{objective}_val.parquet",
    )


def run_experiment(
    config: str, objective: str, dev: bool = False, shap: bool = False
) -> dict:
    """Entrena, predice, evalúa y loguea en MLflow un (config, objective) del sprint.

    Camino de S3: SIEMPRE sobre `splits.validation_windows()` (nunca test —
    ver docstring del módulo). Es lo que llamará la Fase 5 para completar la
    tabla comparativa A/B/C.

    Args:
        config: `"A"`, `"B"` o `"C"`.
        objective: `LGBM_OBJECTIVE_PRIMARY` o `LGBM_OBJECTIVE_ROBUSTNESS`.
        dev: si es `True`, usa el feature store de desarrollo (FOODS_3).
        shap: si es `True`, calcula además la importancia SHAP (RQ3) y la
            adjunta al run de MLflow.

    Returns:
        Diccionario con `config`, `objective`, `wrmsse`, `wrmsse_by_level`,
        `n_rows_train`, `train_seconds`, `peak_ram_mb`, `model_path`,
        `forecasts_path` y, si `shap=True`, `shap_path`.

    Raises:
        BaselineLgbmError: si `verify_forecasts` falla sobre el pronóstico
            generado.
    """
    windows = splits.validation_windows()
    logger.info(
        "=== run_experiment: config=%s | objective=%s | dev=%s ===",
        config,
        objective,
        dev,
    )

    booster = train(config, objective, dev=dev, val_windows=windows)
    forecasts = predict_windows(booster, config, windows, dev=dev)
    if not verify_forecasts(forecasts, windows):
        raise BaselineLgbmError(
            "Los forecasts generados no pasaron `verify_forecasts`; ver los "
            "ERROR anteriores para el detalle."
        )

    evaluator = WrmsseEvaluator.from_artifact(scope="validation")
    metrics = evaluate(forecasts, evaluator)

    model_path, forecasts_path = artifact_paths(config, objective, dev=dev)
    save_booster(booster, model_path)

    forecasts_path.parent.mkdir(parents=True, exist_ok=True)
    forecasts.write_parquet(forecasts_path, compression="snappy")

    meta = booster._baseline_meta
    result: dict = {
        "config": config,
        "objective": objective,
        "wrmsse": metrics["wrmsse"],
        "wrmsse_by_level": metrics["wrmsse_by_level"],
        "n_rows_train": meta["n_rows_train"],
        "train_seconds": meta["train_seconds"],
        "peak_ram_mb": meta["peak_ram_mb"],
        "model_path": str(model_path),
        "forecasts_path": str(forecasts_path),
    }

    shap_path: Path | None = None
    if shap:
        shap_importance(booster, config, dev=dev)
        shap_path = SHAP_BASELINE_PATH
        result["shap_path"] = str(shap_path)

    with tracking.start_baseline_run(name=f"lgbm_{config}_{objective}"):
        tracking.log_design(
            config=config,
            model="lightgbm",
            objective=objective,
            feature_columns=dataset.resolve_feature_columns(config),
            train_start=meta["train_start"],
            train_end=meta["train_end"],
            n_rows=meta["n_rows_train"],
        )
        tracking.log_wrmsse(metrics["wrmsse_by_level"], metrics["wrmsse"])
        tracking.log_artifact_file(model_path)
        if shap_path is not None:
            tracking.log_artifact_file(shap_path)

    logger.info(
        "  ✓ run_experiment completo: config=%s | objective=%s | WRMSSE=%.6f | "
        "train=%.1fs | pico RAM≈%.0f MB",
        config,
        objective,
        metrics["wrmsse"],
        meta["train_seconds"],
        meta["peak_ram_mb"],
    )
    return result


# ─── CLI ────────────────────────────────────────────────────────────────────────


def main() -> None:
    """Entrena (o verifica) el baseline LightGBM de una configuración A/B/C."""
    parser = argparse.ArgumentParser(
        description="Baseline LightGBM directo a h=28 (Sprint S3, Fase 4)."
    )
    parser.add_argument(
        "--config",
        choices=("A", "B", "C"),
        default="A",
        help="configuración de features",
    )
    parser.add_argument(
        "--objective",
        choices=_VALID_OBJECTIVES,
        default=LGBM_OBJECTIVE_PRIMARY,
        help="objetivo de LightGBM",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="usa el feature store de desarrollo (FOODS_3)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="solo verifica que el modelo ya entrenado existe y es cargable",
    )
    parser.add_argument(
        "--force", action="store_true", help="reentrena aunque el modelo ya exista"
    )
    parser.add_argument(
        "--shap", action="store_true", help="calcula también la importancia SHAP (RQ3)"
    )
    parser.add_argument(
        "--shap-only",
        action="store_true",
        help="calcula SHAP sobre el booster YA entrenado, sin reentrenar ni "
        "tocar sus pronósticos (H-19)",
    )
    args = parser.parse_args()

    model_path, _ = artifact_paths(args.config, args.objective, dev=args.dev)

    if args.shap_only:
        # H-19: `--shap --force` reentrenaba el modelo para calcular SHAP y
        # sobrescribía el booster y los pronósticos del run principal con un
        # reentrenamiento no idéntico (LightGBM multihilo no era determinista).
        # SHAP describe el modelo evaluado: debe calcularse sobre ESE booster.
        try:
            booster = load_booster(model_path)
            shap_importance(booster, args.config, dev=args.dev)
        except (BaselineLgbmError, dataset.DatasetError) as exc:
            logger.error(str(exc))
            sys.exit(1)
        sys.exit(0)

    if args.check_only:
        try:
            load_booster(model_path)
        except BaselineLgbmError as exc:
            logger.error(str(exc))
            sys.exit(1)
        sys.exit(0)

    if model_path.exists() and not args.force:
        logger.info("%s ya existe. Usar --force para reentrenar.", model_path)
        sys.exit(0)

    try:
        result = run_experiment(
            args.config, args.objective, dev=args.dev, shap=args.shap
        )
    except (BaselineLgbmError, dataset.DatasetError) as exc:
        logger.error(str(exc))
        sys.exit(1)

    print_summary(result)
    sys.exit(0)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/⚠ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
