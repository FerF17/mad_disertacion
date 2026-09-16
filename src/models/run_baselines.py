"""
Orquestador de la comparativa baseline completa (Sprint S3, Fase 5).

Este módulo es el ÚNICO punto de entrada que ejecuta los 12 runs del sprint
en un solo comando y produce la tabla comparativa del Cap. 4: los 7 modelos
estadísticos de `src/models/baseline_stats.py` (Fase 3) más los 5 runs de
LightGBM de `src/models/baseline_lgbm.py` (Fase 4) — `{A, B, C} × tweedie` y
`{A, B} × regression` (L2), dejando fuera `C × regression` porque la Config.
C (macro seleccionada) solo tiene sentido evaluarla bajo el objetivo primario
del sprint; el chequeo de robustez L2 se acota a los dos brazos que
responden a la pregunta de investigación central (¿ayuda la macro?, A vs.
B). `RUN_MATRIX` es la única fuente de verdad de qué runs componen el
sprint: ni este módulo ni sus tests deben enumerar los runs por otro lado.

El [GATE] de S3
------------------
`evaluate_gate` decide la pregunta central del sprint: ¿mejora la Config. B
(macro completa) sobre la Config. A (solo sales + calendario) bajo el mismo
objetivo (`tweedie`) y los MISMOS hiperparámetros (garantizado por
`baseline_lgbm._params_for`, que nunca varía por `config`)? La respuesta es
un booleano — `WRMSSE_val(B) < WRMSSE_val(A)` — pero el plan maestro
(riesgo R04) contempla EXPLÍCITAMENTE que la respuesta sea "no": la macro
puede no aportar señal medible a este horizonte y ese es un resultado
publicable de la disertación, no un fallo del pipeline ni del sprint. Por
eso `evaluate_gate` nunca lanza por un resultado negativo del gate — solo
por no poder EVALUARLO (falta la fila de A o de B, o su WRMSSE no es un
número válido), que es una situación distinta y sí indica un problema real
(un run que no corrió o que falló).

Por qué el orquestador vuelve a leer los forecasts de LightGBM ya escritos
---------------------------------------------------------------------------
`baseline_lgbm.run_experiment` ya calcula y devuelve el WRMSSE oficial (vía
`WrmsseEvaluator`, delgado, sin reimplementar la métrica) — este módulo no
lo recalcula. Pero el resultado de `run_experiment` no incluye ni el MAE
bottom-level ni un RMSSE medio SIN ponderar por peso dólar (`rmsse_mean`,
ver abajo), dos columnas que exige la tabla comparativa del sprint. En vez
de pedirle a `baseline_lgbm.py` que calcule columnas que ese módulo no
necesita para su propio [GATE] interno, este orquestador relee el parquet
de forecasts que `run_experiment` ya persistió (`result["forecasts_path"]`)
— trabajo adicional mínimo (un parquet ya en disco, no un reentrenamiento —
y calcula esas dos columnas aquí, que es donde realmente se necesitan.

`rmsse_mean`: un diagnóstico deliberadamente distinto del WRMSSE oficial
-----------------------------------------------------------------------------
El WRMSSE pondera cada serie por su peso en dólares dentro de su nivel: una
mejora en las series de alto volumen puede enmascarar un deterioro en las de
cola larga. `rmsse_mean` (`_bottom_level_rmsse_mean`) es el promedio SIMPLE
(sin ponderar) del RMSSE de las ~30.490 series hoja (L12) — cada serie pesa
lo mismo, sin importar su relevancia comercial. Se calcula reutilizando
ÚNICAMENTE bloques públicos ya existentes (`hierarchy.aggregate_to_levels`,
`metrics.rmsse`, `WrmsseEvaluator.scales`), nunca reimplementando la
ponderación oficial del WRMSSE — es exactamente la misma filosofía que
`baseline_lgbm.evaluate()` ya sigue ("delgado a propósito").

S3 NO toca el test set — sin flag de escape en este módulo
------------------------------------------------------------
A diferencia de `baseline_stats.py`/`baseline_lgbm.py` (que sí exponen un
camino explícito y ruidoso hacia el test set, reservado para S4/S5), este
orquestador NO expone ningún flag para tocarlo: su única responsabilidad es
cerrar el sprint S3, que se evalúa íntegramente sobre `validation_windows()`
y `WrmsseEvaluator.from_artifact(scope="validation")`, ambos hardcodeados.
Añadir un `--split test` aquí solo replicaría, sin necesidad, una superficie
de riesgo que S4 ya resolverá con su propio orquestador.

Robustez: un modelo que falla no tumba el sprint
-----------------------------------------------------
`AutoARIMA` sobre 30.490 series × 13 ventanas es la pieza más costosa y
frágil del catálogo estadístico (ver docstring de `baseline_stats.py`); un
run de LightGBM puede agotar memoria en una máquina distinta a la de
desarrollo. Ninguno de esos fallos debe impedir que los otros 11 runs
completen y se reporten: `run_all` captura cualquier excepción POR RUN,
registra el traceback completo y escribe una fila con WRMSSE nulo en vez de
abortar. `verify_results`/`evaluate_gate` son quienes deciden, después, si
esa fila nula es tolerable (nunca lo es para `verify_results`; para
`evaluate_gate` solo importa si la fila nula es la de A o B).

Idempotencia (patrón de `build_features`)
------------------------------------------------
Si `results/baseline_results.csv` ya existe y `verify_results` lo declara
íntegro (12 filas, sin nulos, todos los WRMSSE finitos y positivos),
`run_all` omite TODO el trabajo y devuelve el CSV ya escrito — un sprint que
falla en el run #11 no debería obligar a repetir los 10 anteriores; con
`--force` se recalculan los 12 runs seleccionados de cero.

Uso desde CLI:
    python -m src.models.run_baselines
    python -m src.models.run_baselines --dev
    python -m src.models.run_baselines --check-only
    python -m src.models.run_baselines --force
    python -m src.models.run_baselines --models Naive,SeasonalNaive
    python -m src.models.run_baselines --models lightgbm --configs A,B
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import polars as pl

from src.config import (
    BASELINE_METRICS_PATH,
    BASELINE_RESULTS_PATH,
    FEATURES_FINAL_DEV_DIR,
    FEATURES_FINAL_DIR,
    LGBM_OBJECTIVE_PRIMARY,
    LGBM_OBJECTIVE_ROBUSTNESS,
    M5_N_HIERARCHICAL_LEVELS,
    M5_VAL_END,
    M5_VAL_START,
    MODEL_TRAIN_START_EFFECTIVE,
    N_JOBS,
    RANDOM_SEED,
)
from src.evaluation import hierarchy
from src.evaluation.metrics import WrmsseEvaluator
from src.evaluation.metrics import rmsse as _rmsse_fn
from src.features.build_features import load_features_final
from src.features.scaling import git_commit_hash, library_versions
from src.models import dataset, splits
from src.models.baseline_lgbm import run_experiment
from src.models.baseline_stats import MODEL_CATALOG, build_panel, fit_predict

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
# Rutas de desarrollo, análogas a `_DEV_FORECASTS_DIR` en `baseline_stats.py`:
# no viven en `src/config.py` porque son un detalle interno de la CLI de este
# módulo, no un path que otro módulo necesite importar.
_DEV_BASELINE_RESULTS_PATH: Path = (
    BASELINE_RESULTS_PATH.parent / "baseline_results_dev.csv"
)
_DEV_BASELINE_METRICS_PATH: Path = (
    BASELINE_METRICS_PATH.parent / "baseline_metrics_dev.json"
)

_LGBM_MODEL_LABEL = "lightgbm"
_LGBM_CONFIGS: tuple[str, ...] = ("A", "B", "C")

# El [GATE] de S3: Config. B (macro completa) vs. Config. A (sin macro),
# ambas bajo el objetivo PRIMARIO (tweedie) — ver docstring del módulo.
_GATE_MODEL = _LGBM_MODEL_LABEL
_GATE_OBJECTIVE = LGBM_OBJECTIVE_PRIMARY
_GATE_CONFIG_TREATMENT = "B"
_GATE_CONFIG_BASELINE = "A"

_NA_LABEL = "n/a"  # config/objective de los 7 modelos estadísticos (univariados)

# Columnas mínimas (además del identity de la jerarquía) que la evaluación de
# un modelo estadístico necesita del feature store para poder alinear su
# forecast contra `sales` observado — ver `_run_stats_model`.
_BOTTOM_COLUMNS: tuple[str, ...] = (
    "item_id",
    "store_id",
    "state_id",
    "cat_id",
    "dept_id",
    "date",
    "sales",
)

_RESULT_COLUMNS: tuple[str, ...] = (
    "model",
    "config",
    "objective",
    "wrmsse",
    *[f"wrmsse_l{level}" for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1)],
    "rmsse_mean",
    "mae",
    "n_features",
    "train_seconds",
    "n_train_rows",
    "error",
)


class RunBaselinesError(RuntimeError):
    """Error del orquestador de la comparativa baseline.

    Cubre un filtro `--models`/`--configs` vacío o desconocido, y el [GATE]
    solicitado sin poder evaluarse (falta la fila de A o de B, o su WRMSSE
    no es un número válido). Esto último nunca se traduce silenciosamente en
    `False`, porque sería indistinguible de un [GATE] genuinamente no
    superado.
    """


# ─── RUN_MATRIX: única fuente de verdad de los 12 runs del sprint ─────────────


@dataclass(frozen=True)
class RunSpec:
    """Un run declarado del sprint: qué modelo, con qué config/objetivo.

    Attributes:
        model: nombre del modelo. Uno de `MODEL_CATALOG`
            (`baseline_stats.py`) para los 7 runs estadísticos, o
            `"lightgbm"` para los 5 runs de LightGBM.
        config: `"A"`/`"B"`/`"C"` para LightGBM; `None` para los modelos
            estadísticos (son univariados — no tienen configuración de
            features, ven solo su propia historia de `sales`).
        objective: `LGBM_OBJECTIVE_PRIMARY`/`LGBM_OBJECTIVE_ROBUSTNESS` para
            LightGBM; `None` para los modelos estadísticos.
    """

    model: str
    config: str | None
    objective: str | None


def _build_run_matrix() -> tuple[RunSpec, ...]:
    """Construye los 12 `RunSpec` del sprint.

    Los 7 runs estadísticos se derivan de `MODEL_CATALOG` (single source of
    truth de `baseline_stats.py`) en vez de retipear los 7 nombres a mano:
    así un modelo añadido/quitado del catálogo se refleja aquí sin
    necesidad de mantener dos listas sincronizadas. Los 5 runs de LightGBM
    SÍ se declaran de forma literal — son la decisión experimental
    (§4.4 del plan maestro), no una propiedad derivable de otro módulo.
    """
    stats_runs = tuple(
        RunSpec(model=name, config=None, objective=None) for name in MODEL_CATALOG
    )
    lgbm_runs = (
        RunSpec(model=_LGBM_MODEL_LABEL, config="A", objective=LGBM_OBJECTIVE_PRIMARY),
        RunSpec(model=_LGBM_MODEL_LABEL, config="B", objective=LGBM_OBJECTIVE_PRIMARY),
        RunSpec(model=_LGBM_MODEL_LABEL, config="C", objective=LGBM_OBJECTIVE_PRIMARY),
        RunSpec(
            model=_LGBM_MODEL_LABEL, config="A", objective=LGBM_OBJECTIVE_ROBUSTNESS
        ),
        RunSpec(
            model=_LGBM_MODEL_LABEL, config="B", objective=LGBM_OBJECTIVE_ROBUSTNESS
        ),
    )
    return stats_runs + lgbm_runs


RUN_MATRIX: tuple[RunSpec, ...] = _build_run_matrix()


def _filter_run_matrix(
    models: Sequence[str] | None, configs: Sequence[str] | None
) -> tuple[RunSpec, ...]:
    """Resuelve el subconjunto de `RUN_MATRIX` pedido por `--models`/`--configs`.

    Args:
        models: nombres de modelo (`MODEL_CATALOG` o `"lightgbm"`) a incluir.
            `None` = todos.
        configs: `"A"`/`"B"`/`"C"` a incluir — filtra SOLO los runs de
            LightGBM; los 7 runs estadísticos (`config=None`) nunca se ven
            afectados por este filtro. `None` = todas.

    Returns:
        Subconjunto de `RUN_MATRIX`, en el mismo orden.

    Raises:
        RunBaselinesError: si algún nombre/config pedido es desconocido, o
            si el filtro resultante no selecciona ningún run.
    """
    selected = RUN_MATRIX

    if models is not None:
        available = {spec.model for spec in RUN_MATRIX}
        unknown = set(models) - available
        if unknown:
            raise RunBaselinesError(
                f"modelo(s) desconocido(s) en --models: {sorted(unknown)}. "
                f"Disponibles: {sorted(available)}."
            )
        selected = tuple(spec for spec in selected if spec.model in set(models))

    if configs is not None:
        unknown_cfg = set(configs) - set(_LGBM_CONFIGS)
        if unknown_cfg:
            raise RunBaselinesError(
                f"config(s) desconocida(s) en --configs: {sorted(unknown_cfg)}. "
                f"Disponibles: {_LGBM_CONFIGS}."
            )
        selected = tuple(
            spec
            for spec in selected
            if spec.config is None or spec.config in set(configs)
        )

    if not selected:
        raise RunBaselinesError(
            "El filtro --models/--configs no selecciona ningún run de RUN_MATRIX."
        )
    return selected


# ─── Filas de resultado ─────────────────────────────────────────────────────────


def _base_row(spec: RunSpec) -> dict[str, Any]:
    """Columnas de identidad de una fila de resultado (siempre presentes)."""
    return {
        "model": spec.model,
        "config": spec.config if spec.config is not None else _NA_LABEL,
        "objective": spec.objective if spec.objective is not None else _NA_LABEL,
    }


def _null_metrics_row() -> dict[str, Any]:
    """Columnas de métrica en `NaN`: la fila de un run que falló."""
    row: dict[str, Any] = {"wrmsse": float("nan")}
    row.update(
        {
            f"wrmsse_l{level}": float("nan")
            for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1)
        }
    )
    row.update(
        {
            "rmsse_mean": float("nan"),
            "mae": float("nan"),
            "n_features": float("nan"),
            "train_seconds": float("nan"),
            "n_train_rows": float("nan"),
            "error": None,
        }
    )
    return row


# ─── Diagnóstico complementario: RMSSE medio sin ponderar (solo L12) ──────────


def _bottom_level_rmsse_mean(
    forecast_bottom: pl.DataFrame,
    evaluator: WrmsseEvaluator,
    value_col: str = "sales",
    forecast_col: str = "forecast",
) -> float:
    """RMSSE medio SIN ponderar por peso dólar, solo al nivel hoja (L12).

    Ver docstring del módulo, "`rmsse_mean`: un diagnóstico deliberadamente
    distinto del WRMSSE oficial". Reutiliza únicamente bloques PÚBLICOS de
    `src.evaluation.hierarchy`/`src.evaluation.metrics`
    (`aggregate_to_levels`, `rmsse`, `evaluator.scales`) — nunca reimplementa
    la ponderación oficial del WRMSSE, solo el promedio simple por serie.

    Args:
        forecast_bottom: filas a nivel hoja con `value_col` (observado) y
            `forecast_col` (pronosticado), más las columnas de identidad de
            la jerarquía.
        evaluator: evaluador ya construido (se usa su `scales[12]`).
        value_col: columna observada.
        forecast_col: columna pronosticada.

    Returns:
        Promedio simple del RMSSE de las series hoja con escala válida
        (`NaN` si ninguna serie tiene escala válida o el frame está vacío).

    Raises:
        RunBaselinesError: si el horizonte de pronóstico no es uniforme
            entre series (nº de filas no divisible entre nº de series).
    """
    bottom_level = M5_N_HIERARCHICAL_LEVELS
    true_l12 = hierarchy.aggregate_to_levels(forecast_bottom, value_col=value_col)[
        bottom_level
    ]
    pred_l12 = hierarchy.aggregate_to_levels(forecast_bottom, value_col=forecast_col)[
        bottom_level
    ]
    pred_l12 = pred_l12.rename({forecast_col: value_col})

    merged = true_l12.join(pred_l12, on=["series_id", "date"], suffix="_pred").sort(
        ["series_id", "date"]
    )
    n_series = merged.select(pl.col("series_id").n_unique()).item()
    if n_series == 0 or merged.height == 0:
        return float("nan")
    if merged.height % n_series != 0:
        raise RunBaselinesError(
            "rmsse_mean: el horizonte de pronóstico no es uniforme entre "
            "series (nº de filas no divisible entre nº de series)."
        )
    horizon = merged.height // n_series

    y_true = merged[value_col].cast(pl.Float64).to_numpy().reshape(n_series, horizon)
    y_pred = (
        merged[f"{value_col}_pred"]
        .cast(pl.Float64)
        .to_numpy()
        .reshape(n_series, horizon)
    )

    ordered_ids = merged.select("series_id").unique(maintain_order=True)
    scale_frame = ordered_ids.join(
        evaluator.scales[bottom_level], on="series_id", how="left"
    )
    scale_arr = scale_frame["scale"].to_numpy().astype(np.float64)
    scale_safe = np.where(np.isnan(scale_arr) | (scale_arr <= 0), np.nan, scale_arr)

    with np.errstate(invalid="ignore", divide="ignore"):
        series_rmsse = _rmsse_fn(y_true, y_pred, scale_safe)
    return float(np.nanmean(series_rmsse))


# ─── Un run estadístico ─────────────────────────────────────────────────────────


def _run_stats_model(
    spec: RunSpec,
    panel: pd.DataFrame,
    bottom: pl.DataFrame,
    windows: Sequence[splits.ForecastWindow],
    evaluator: WrmsseEvaluator,
) -> dict[str, Any]:
    """Ejecuta y evalúa un modelo estadístico de `MODEL_CATALOG`.

    `fit_predict` (Fase 3) devuelve solo `(model, origin_d, item_id,
    store_id, date, forecast)` — no incluye `sales` observado ni las
    columnas de identidad `state_id`/`cat_id`/`dept_id` que
    `WrmsseEvaluator.evaluate` necesita para reconstruir los 12 niveles.
    `bottom` (identidad + `sales`, ya recortado a la ventana de validación)
    se une aquí por `(item_id, store_id, date)` antes de evaluar — es la
    diferencia de contrato con `baseline_lgbm.predict_windows`, que ya
    devuelve esas columnas listas para `WrmsseEvaluator` sin este join
    adicional (ver el reporte de incoherencias de la Fase 5).

    Nunca lanza: cualquier fallo (del modelo o de la evaluación) se captura,
    se registra con traceback completo, y se devuelve como una fila con
    métricas nulas — ver docstring del módulo, "Robustez".
    """
    logger.info("=== run: modelo=%s (estadístico) ===", spec.model)
    row = _base_row(spec)
    t0 = time.perf_counter()
    try:
        forecast = fit_predict(
            {spec.model: MODEL_CATALOG[spec.model]}, panel, windows, n_jobs=N_JOBS
        )
        enriched = forecast.join(
            bottom, on=["item_id", "store_id", "date"], how="inner"
        )
        if enriched.height != forecast.height:
            logger.warning(
                "  ⚠ modelo=%s: %d fila(s) del forecast sin match de identidad/"
                "sales en `bottom` — se excluyen de la evaluación.",
                spec.model,
                forecast.height - enriched.height,
            )

        metrics = evaluator.evaluate(
            enriched, value_col="sales", forecast_col="forecast"
        )
        rmsse_mean = _bottom_level_rmsse_mean(enriched, evaluator)
        mae = float(
            (enriched["sales"].cast(pl.Float64) - enriched["forecast"].cast(pl.Float64))
            .abs()
            .mean()
        )
        elapsed = time.perf_counter() - t0

        row.update(
            wrmsse=metrics["wrmsse"],
            **{
                f"wrmsse_l{level}": value
                for level, value in metrics["wrmsse_by_level"].items()
            },
            rmsse_mean=rmsse_mean,
            mae=mae,
            n_features=1,  # univariado: solo ve su propia historia de `sales`
            train_seconds=elapsed,
            n_train_rows=int(panel.shape[0]),
            error=None,
        )
        logger.info(
            "  ✓ modelo=%s: WRMSSE=%.6f (%.1fs)", spec.model, metrics["wrmsse"], elapsed
        )
    except Exception as exc:  # noqa: BLE001 — un modelo que falla no tumba el resto
        logger.error("  ✗ modelo=%s falló: %s", spec.model, exc)
        logger.error(traceback.format_exc())
        row.update(_null_metrics_row())
        row["error"] = str(exc)
    return row


# ─── Un run de LightGBM ─────────────────────────────────────────────────────────


def _run_lgbm_model(
    spec: RunSpec, dev: bool, evaluator: WrmsseEvaluator
) -> dict[str, Any]:
    """Ejecuta (`run_experiment`) y completa un run de LightGBM.

    `run_experiment` (Fase 4) ya calcula el WRMSSE oficial vía
    `WrmsseEvaluator`; este helper solo añade `mae`/`rmsse_mean` releyendo el
    parquet de forecasts que `run_experiment` ya persistió (ver docstring
    del módulo). `n_features` se resuelve ANTES del `try` que envuelve el
    entrenamiento: es una propiedad estática de `config` (nº de columnas de
    `dataset.resolve_feature_columns`), no una medición del entrenamiento —
    conviene que sobreviva incluso si el run falla.

    Nunca lanza: ver docstring del módulo, "Robustez".
    """
    logger.info(
        "=== run: lightgbm config=%s objective=%s ===", spec.config, spec.objective
    )
    row = _base_row(spec)
    try:
        n_features: float | int = len(dataset.resolve_feature_columns(spec.config))
    except Exception:  # noqa: BLE001 — mejor un NaN que tumbar la fila entera
        n_features = float("nan")

    try:
        result = run_experiment(spec.config, spec.objective, dev=dev)
        forecasts = pl.read_parquet(result["forecasts_path"])
        mae = float(
            (
                forecasts["sales"].cast(pl.Float64)
                - forecasts["forecast"].cast(pl.Float64)
            )
            .abs()
            .mean()
        )
        rmsse_mean = _bottom_level_rmsse_mean(forecasts, evaluator)

        row.update(
            wrmsse=result["wrmsse"],
            **{
                f"wrmsse_l{level}": value
                for level, value in result["wrmsse_by_level"].items()
            },
            rmsse_mean=rmsse_mean,
            mae=mae,
            n_features=n_features,
            train_seconds=result["train_seconds"],
            n_train_rows=result["n_rows_train"],
            error=None,
        )
        logger.info(
            "  ✓ lightgbm config=%s objective=%s: WRMSSE=%.6f",
            spec.config,
            spec.objective,
            result["wrmsse"],
        )
    except Exception as exc:  # noqa: BLE001 — un modelo que falla no tumba el resto
        logger.error(
            "  ✗ lightgbm config=%s objective=%s falló: %s",
            spec.config,
            spec.objective,
            exc,
        )
        logger.error(traceback.format_exc())
        row.update(_null_metrics_row())
        row["n_features"] = n_features
        row["error"] = str(exc)
    return row


# ─── Orquestación completa ──────────────────────────────────────────────────────


def run_all(
    dev: bool = False,
    models: Sequence[str] | None = None,
    configs: Sequence[str] | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Ejecuta el subconjunto pedido de `RUN_MATRIX` y devuelve la tabla de resultados.

    Camino de S3: SIEMPRE `splits.validation_windows()` y
    `WrmsseEvaluator.from_artifact(scope="validation")` — nunca el test set
    (ver docstring del módulo). Idempotente: si el CSV de resultados de este
    modo (`dev`/no-`dev`) ya existe y `verify_results` lo declara íntegro,
    se omite todo el trabajo y se devuelve ese CSV leído, sin invocar ningún
    modelo — `--force` fuerza el recálculo.

    Args:
        dev: si es `True`, usa el feature store de desarrollo (FOODS_3) para
            los modelos estadísticos y `dev=True` en `run_experiment` para
            LightGBM; también selecciona el CSV de resultados de desarrollo.
        models: subconjunto de nombres de modelo a ejecutar (`MODEL_CATALOG`
            o `"lightgbm"`). `None` = los 12 runs completos.
        configs: subconjunto de `"A"`/`"B"`/`"C"` — filtra solo los runs de
            LightGBM. `None` = las tres.
        force: recalcula aunque el CSV de resultados ya sea íntegro.

    Returns:
        `DataFrame` con una fila por run ejecutado (o leído del CSV
        existente si se omitió el trabajo), columnas de `_RESULT_COLUMNS`.

    Raises:
        RunBaselinesError: si el filtro `--models`/`--configs` no selecciona
            ningún run, o pide un nombre desconocido.
    """
    results_path = _DEV_BASELINE_RESULTS_PATH if dev else BASELINE_RESULTS_PATH
    if results_path.exists() and not force and verify_results(results_path):
        logger.info(
            "  %s ya existe e íntegro (%d runs). Usar --force para recalcular.",
            results_path,
            len(RUN_MATRIX),
        )
        return pd.read_csv(results_path)

    run_specs = _filter_run_matrix(models, configs)
    stats_specs = [spec for spec in run_specs if spec.config is None]
    lgbm_specs = [spec for spec in run_specs if spec.config is not None]

    windows = splits.validation_windows()
    evaluator = WrmsseEvaluator.from_artifact(scope="validation")

    rows: list[dict[str, Any]] = []

    if stats_specs:
        features_dir = FEATURES_FINAL_DEV_DIR if dev else FEATURES_FINAL_DIR
        years = list(
            range(
                date.fromisoformat(MODEL_TRAIN_START_EFFECTIVE).year,
                date.fromisoformat(M5_VAL_END).year + 1,
            )
        )
        lazy = load_features_final(years=years, base_dir=features_dir)
        panel = build_panel(lazy, split="validation")
        bottom = (
            lazy.select(list(_BOTTOM_COLUMNS))
            .filter(
                (pl.col("date") >= date.fromisoformat(M5_VAL_START))
                & (pl.col("date") <= date.fromisoformat(M5_VAL_END))
            )
            .collect()
        )
        for spec in stats_specs:
            rows.append(_run_stats_model(spec, panel, bottom, windows, evaluator))

    for spec in lgbm_specs:
        rows.append(_run_lgbm_model(spec, dev, evaluator))

    df = pd.DataFrame(rows).reindex(columns=list(_RESULT_COLUMNS))
    return df


# ─── Persistencia ───────────────────────────────────────────────────────────────


def write_results(df: pd.DataFrame, path: Path = BASELINE_RESULTS_PATH) -> None:
    """Escribe la tabla de resultados a `results/baseline_results.csv`.

    Reordena las columnas a `_RESULT_COLUMNS` (dejando al final cualquier
    columna adicional que el llamador hubiera añadido) antes de escribir,
    para que el CSV tenga siempre el mismo orden con independencia del orden
    de inserción de `run_all`.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = [c for c in _RESULT_COLUMNS if c in df.columns]
    extra = [c for c in df.columns if c not in _RESULT_COLUMNS]
    df.reindex(columns=ordered + extra).to_csv(path, index=False)
    logger.info("  ✓ Resultados escritos en %s (%d fila(s)).", path, len(df))


def _sanitize_for_json(value: Any) -> Any:
    """Reemplaza `NaN`/`inf` por `None` recursivamente (JSON estándar no los admite)."""
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    if isinstance(value, dict):
        return {k: _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_for_json(v) for v in value]
    return value


def write_metrics_json(
    df: pd.DataFrame,
    gate_passed: bool | None,
    gate_note: str | None = None,
    path: Path = BASELINE_METRICS_PATH,
) -> None:
    """Escribe `results/baseline_metrics.json` con la cabecera de procedencia estándar.

    Sigue la misma convención que `src/features/macro_selection.py::save_selection`
    (`generated_at`, `git_commit`, `random_seed`, `library_versions`), más el
    veredicto del [GATE] y los 12 runs en forma de registros.

    Args:
        df: tabla de resultados (salida de `run_all`).
        gate_passed: veredicto de `evaluate_gate`, o `None` si no pudo
            evaluarse (p. ej. porque `--models`/`--configs` excluyó a A o B).
        gate_note: mensaje explicativo del veredicto (obligatorio, ruidoso,
            cuando `gate_passed` es `False` o `None` — ver docstring del
            módulo).
        path: destino del JSON.
    """
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit_hash(),
        "random_seed": RANDOM_SEED,
        "library_versions": library_versions(),
        "gate": {
            "name": (
                f"WRMSSE_val({_GATE_MODEL}, config={_GATE_CONFIG_TREATMENT}, "
                f"{_GATE_OBJECTIVE}) < WRMSSE_val({_GATE_MODEL}, "
                f"config={_GATE_CONFIG_BASELINE}, {_GATE_OBJECTIVE})"
            ),
            "passed": gate_passed,
            "note": gate_note,
        },
        "runs": df.to_dict(orient="records"),
    }
    payload = _sanitize_for_json(payload)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    logger.info("  ✓ Métricas escritas en %s.", path)


# ─── El [GATE] de S3 ────────────────────────────────────────────────────────────


def evaluate_gate(results: pd.DataFrame) -> bool:
    """Evalúa el [GATE] de S3, esto es, si la Config. B mejora a la A.

    `WRMSSE_val(LGBM, config=B, tweedie) < WRMSSE_val(LGBM, config=A, tweedie)`.
    Ver docstring del módulo: un resultado `False` NO es un error del sprint
    — es un null finding explícitamente contemplado (riesgo R04) y se
    reporta como tal, ruidosamente, nunca como una excepción. Lo que SÍ es un
    error es no poder evaluar el gate en absoluto.

    Args:
        results: tabla de resultados (salida de `run_all`), con al menos las
            columnas `model`, `config`, `objective`, `wrmsse`.

    Returns:
        `True` si `WRMSSE_val(B) < WRMSSE_val(A)`; `False` en caso
        contrario (incluida la igualdad).

    Raises:
        RunBaselinesError: si falta la fila de A o de B, o su WRMSSE no es
            un número finito (el run correspondiente probablemente falló).
            Nunca devuelve `True`/`False` por ausencia de datos.
    """

    def _wrmsse_for(config: str) -> float:
        match = results[
            (results["model"] == _GATE_MODEL)
            & (results["config"] == config)
            & (results["objective"] == _GATE_OBJECTIVE)
        ]
        if match.empty:
            raise RunBaselinesError(
                f"No hay fila para model={_GATE_MODEL!r} config={config!r} "
                f"objective={_GATE_OBJECTIVE!r} en los resultados: el [GATE] de "
                "S3 no puede evaluarse sin ambos brazos (A y B)."
            )
        value = match["wrmsse"].iloc[0]
        if value is None or pd.isna(value) or not np.isfinite(float(value)):
            raise RunBaselinesError(
                f"La fila de config={config!r} tiene WRMSSE nulo/no finito "
                f"({value!r}) — ese run probablemente falló y el [GATE] de S3 "
                "no puede evaluarse sobre un resultado inválido."
            )
        return float(value)

    wrmsse_a = _wrmsse_for(_GATE_CONFIG_BASELINE)
    wrmsse_b = _wrmsse_for(_GATE_CONFIG_TREATMENT)
    passed = wrmsse_b < wrmsse_a

    if passed:
        logger.info(
            "  ✓ [GATE] S3 CUMPLE: WRMSSE_val(B)=%.6f < WRMSSE_val(A)=%.6f — la "
            "Config. B (macro completa) mejora sobre la Config. A.",
            wrmsse_b,
            wrmsse_a,
        )
    else:
        logger.warning(
            "  ⚠⚠⚠ [GATE] S3 NO CUMPLE: WRMSSE_val(B)=%.6f >= WRMSSE_val(A)=%.6f. "
            "Esto NO es un error del sprint ni del pipeline: el plan maestro "
            "contempla EXPLÍCITAMENTE este null finding como un resultado "
            "publicable de la disertación (riesgo R04) — la ausencia de mejora "
            "medible de la macro sobre el baseline es en sí misma una respuesta "
            "válida a la pregunta de investigación, no un fallo que corregir.",
            wrmsse_b,
            wrmsse_a,
        )
    return passed


# ─── Verificación de integridad del CSV de resultados ─────────────────────────


def verify_results(path: Path = BASELINE_RESULTS_PATH) -> bool:
    """Verifica el CSV de resultados ya escrito en disco.

    Comprueba: que exista y tenga exactamente `len(RUN_MATRIX)` (12) filas,
    que ninguna sea nula en `wrmsse`, y que todos los valores de `wrmsse`
    sean finitos y estrictamente positivos (un WRMSSE es una raíz cuadrada
    de una cantidad no negativa; solo puede ser exactamente 0 en un caso
    degenerado sin ninguna serie con escala/peso válidos, que ya se trataría
    como una anomalía del artefacto de pesos, no de un run legítimo).

    No lanza: cualquier fallo se registra como `ERROR` y la función devuelve
    `False`.

    Args:
        path: ruta del CSV a verificar.

    Returns:
        `True` si todas las comprobaciones pasan.
    """
    if not path.exists():
        logger.error("  ✗ No existe %s.", path)
        return False

    df = pd.read_csv(path)
    ok = True

    expected_rows = len(RUN_MATRIX)
    if len(df) != expected_rows:
        logger.error(
            "  ✗ %d fila(s) en %s (se esperaban %d = len(RUN_MATRIX)).",
            len(df),
            path,
            expected_rows,
        )
        ok = False

    if "wrmsse" not in df.columns:
        logger.error("  ✗ Falta la columna 'wrmsse' en %s.", path)
        return False

    wrmsse_col = df["wrmsse"]
    n_null = int(wrmsse_col.isna().sum())
    if n_null:
        logger.error("  ✗ %d valor(es) nulo(s) en 'wrmsse'.", n_null)
        ok = False

    valid = wrmsse_col.dropna().astype(float)
    finite_mask = np.isfinite(valid.to_numpy())
    n_infinite = int((~finite_mask).sum())
    if n_infinite:
        logger.error(
            "  ✗ %d valor(es) no finito(s) (inf/-inf) en 'wrmsse'.", n_infinite
        )
        ok = False

    finite_valid = valid[finite_mask]
    n_non_positive = int((finite_valid <= 0).sum())
    if n_non_positive:
        logger.error(
            "  ✗ %d valor(es) <= 0 en 'wrmsse' (el WRMSSE debe ser estrictamente "
            "positivo).",
            n_non_positive,
        )
        ok = False

    if ok:
        logger.info("  ✓ verify_results: %d fila(s) íntegras en %s.", len(df), path)
    return ok


# ─── Resumen legible ────────────────────────────────────────────────────────────


def print_summary(path: Path = BASELINE_RESULTS_PATH) -> None:
    """Imprime la tabla de resultados y el veredicto del [GATE], destacado."""
    if not path.exists():
        print(f"  {path} no existe.")
        return

    df = pd.read_csv(path)
    print(f"\n  {path}")
    print(f"  {'─' * 78}")
    print(
        f"  {'modelo':<16s}{'config':<8s}{'objetivo':<12s}{'WRMSSE':>12s}{'train (s)':>12s}"
    )
    print(f"  {'─' * 78}")
    for _, row in df.sort_values("wrmsse", na_position="last").iterrows():
        wrmsse_str = f"{row['wrmsse']:.6f}" if pd.notna(row["wrmsse"]) else "FALLÓ"
        train_str = (
            f"{row['train_seconds']:.1f}"
            if pd.notna(row.get("train_seconds"))
            else "n/a"
        )
        print(
            f"  {str(row['model']):<16s}{str(row['config']):<8s}"
            f"{str(row['objective']):<12s}{wrmsse_str:>12s}{train_str:>12s}"
        )

    print(f"\n  {'═' * 78}")
    try:
        passed = evaluate_gate(df)
        verdict = (
            "CUMPLE" if passed else "NO CUMPLE — null finding publicable (riesgo R04)"
        )
        print(f"  [GATE] S3 — WRMSSE(B, tweedie) < WRMSSE(A, tweedie): {verdict}")
    except RunBaselinesError as exc:
        print(f"  [GATE] S3 — no evaluable: {exc}")
    print(f"  {'═' * 78}\n")


# ─── CLI ────────────────────────────────────────────────────────────────────────


def _parse_csv_arg(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    """Orquesta (o verifica) la comparativa baseline completa del Sprint S3."""
    parser = argparse.ArgumentParser(
        description=(
            "Orquesta los 12 runs baseline del Sprint S3 (Fase 5): 7 modelos "
            "estadísticos + 5 runs de LightGBM ({A,B,C}xtweedie + {A,B}xL2), "
            "evalúa el [GATE] S3 (B < A) y escribe results/baseline_results.csv."
        )
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="usa el feature store de desarrollo (FOODS_3) en vez del completo",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="solo verifica los resultados ya escritos",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="recalcula aunque el CSV de resultados ya sea íntegro",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="subconjunto de modelos separado por comas (MODEL_CATALOG o 'lightgbm')",
    )
    parser.add_argument(
        "--configs",
        type=str,
        default=None,
        help="subconjunto de configuraciones LightGBM separado por comas (A,B,C)",
    )
    args = parser.parse_args()

    results_path = _DEV_BASELINE_RESULTS_PATH if args.dev else BASELINE_RESULTS_PATH
    metrics_path = _DEV_BASELINE_METRICS_PATH if args.dev else BASELINE_METRICS_PATH

    if args.check_only:
        ok = verify_results(results_path)
        print_summary(results_path)
        sys.exit(0 if ok else 1)

    models = _parse_csv_arg(args.models)
    configs = _parse_csv_arg(args.configs)

    try:
        df = run_all(dev=args.dev, models=models, configs=configs, force=args.force)
    except RunBaselinesError as exc:
        logger.error(str(exc))
        sys.exit(1)

    write_results(df, results_path)
    ok = verify_results(results_path)

    try:
        gate_passed = evaluate_gate(df)
        gate_note = None
    except RunBaselinesError as exc:
        gate_passed = None
        gate_note = str(exc)
        logger.warning("  ⚠ [GATE] S3 no evaluable: %s", exc)
    write_metrics_json(df, gate_passed, gate_note, metrics_path)

    print_summary(results_path)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/⚠/─/═ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
