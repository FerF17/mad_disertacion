"""
Baselines en test 2016: LightGBM A/B × {tweedie, regression} y SeasonalNaive (Fase 5, D-21).

Contexto
--------
D-21 reservó el test set para UNA evaluación final. Este módulo produce los
pronósticos de test de los baselines con el mismo protocolo que el TFT
(`tft.py --split test`): reajuste con datos hasta `M5_VAL_END` (2015-12-31) y
predicción de las 5 `splits.test_windows()` (`allow_test=True`); evaluación con
`WrmsseEvaluator.from_artifact(scope="test")`. Es un módulo APARTE de
`run_baselines.py` a propósito: ese orquestador es el de validación (S3) y
nunca debe poder tocar test; aquí el flag `--allow-test` es obligatorio.

LightGBM: `num_boost_round` FIJO, sin early stopping (H-15)
------------------------------------------------------------
En S3 el early stopping de LightGBM se hizo sobre las ventanas de validación
(H-15). En test eso sería fuga: elegiría el número de árboles viendo el propio
test. Por eso el reajuste NO usa `valid_sets` ni `lgb.early_stopping`: entrena
exactamente `num_boost_round` árboles, tomado del run de validación
correspondiente. Ese número sale del booster guardado en
`models/lgbm_{config}_{objective}.txt` (`baseline_lgbm.artifact_paths`):
`lgb.Booster.save_model` persiste solo hasta la mejor iteración, de modo que
`Booster.current_iteration()` del modelo cargado ES el `best_iteration` del
run de validación (verificado contra los 4 boosters A/B × {tweedie,
regression}; `best_iteration` no se restaura al cargar desde archivo, por eso
se usa `current_iteration()`). No se reentrena en validación para obtenerlo
(demasiado caro) ni se reescala por el año extra de datos: se conserva el valor
tal cual, lo que es conservador (con más datos el óptimo podría ser algo
mayor) y mantiene la selección ciega al test. Si falta el booster de
validación se lanza `RunTestBaselinesError`: no hay una ruta silenciosa.

Hiperparámetros idénticos al run de validación (`baseline_lgbm._params_for`) y
mismo conjunto de filas de train que el TFT (`baseline_lgbm.load_refit_frame`:
`MODEL_TRAIN_START_EFFECTIVE..M5_VAL_END`, `is_active == 1`, D-17).

SeasonalNaive
-------------
Univariado: para cada origen de `test_windows()` usa la historia real hasta ese
origen (`baseline_stats.build_panel(split="test")` + `fit_predict`, que recorta
a `ds <= T` y verifica la ausencia de fuga). Se escribe con el MISMO esquema que
los parquet de LightGBM (incluye `config`/`objective`); `config="n/a"` y
`objective="seasonal_naive"` (la misma etiqueta "n/a" que `baseline_results.csv`
usa para el modelo univariado).

Salidas
-------
    forecasts/lgbm_{config}_{objective}_test.parquet
    forecasts/snaive_test.parquet
    models/lgbm_{config}_{objective}_test.txt (+ `.meta.json`)
    results/baseline_results_test.csv   (NUNCA toca baseline_results.csv)
En `--dev`: `forecasts_dev/`, sufijo `_dev` en el booster y en el CSV.

Uso desde CLI:
    python -m src.models.run_test_baselines --allow-test
    python -m src.models.run_test_baselines --allow-test --dev --models snaive
    python -m src.models.run_test_baselines --allow-test --force --models lgbm
"""

from __future__ import annotations

import argparse
import gc
import logging
import sys
import time
import traceback
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from src.config import (
    FEATURES_FINAL_DEV_DIR,
    FEATURES_FINAL_DIR,
    FORECASTS_DIR,
    LGBM_OBJECTIVE_PRIMARY,
    LGBM_OBJECTIVE_ROBUSTNESS,
    M5_N_HIERARCHICAL_LEVELS,
    M5_TEST_END_EFFECTIVE,
    MODEL_TRAIN_START_EFFECTIVE,
    MODELS_DIR,
    N_JOBS,
    RESULTS_DIR,
)
from src.evaluation.metrics import WrmsseEvaluator
from src.features.build_features import load_features_final
from src.models import baseline_lgbm, baseline_stats, dataset, splits
from src.models.splits import ForecastWindow

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
_NA_LABEL = "n/a"  # config del modelo univariado (igual que baseline_results.csv)
_SNAIVE_OBJECTIVE = "seasonal_naive"
_SNAIVE_MODEL_NAME = "SeasonalNaive"  # clave de `baseline_stats.MODEL_CATALOG`
_LGBM_MODEL_LABEL = "lightgbm"
_LGBM_CONFIGS: tuple[str, ...] = ("A", "B")
_LGBM_OBJECTIVES: tuple[str, ...] = (
    LGBM_OBJECTIVE_PRIMARY,
    LGBM_OBJECTIVE_ROBUSTNESS,
)
_VALID_MODELS: tuple[str, ...] = ("lgbm", "snaive")

_IDENTITY_COLUMNS: tuple[str, ...] = (
    "item_id",
    "store_id",
    "state_id",
    "cat_id",
    "dept_id",
    "date",
    "sales",
)
_OUTPUT_COLUMNS: tuple[str, ...] = (
    "config",
    "objective",
    "origin_d",
    *_IDENTITY_COLUMNS,
    "forecast",
)
_RESULT_COLUMNS: tuple[str, ...] = (
    "model",
    "config",
    "objective",
    "scope",
    "wrmsse",
    *[f"wrmsse_l{level}" for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1)],
    "mae",
    "num_boost_round",
    "n_train_rows",
    "train_seconds",
    "error",
)


class RunTestBaselinesError(RuntimeError):
    """Error de los baselines de test: sin `allow_test`, sin booster de validación, etc."""


# ─── Guardia y rutas ────────────────────────────────────────────────────────────


def _require_allow_test(allow_test: bool, caller: str) -> None:
    """D-21: tocar test exige `allow_test=True` explícito; con él, avisa ruidosamente."""
    if not allow_test:
        raise RunTestBaselinesError(
            f"{caller}: se solicitó la evaluación sobre TEST sin allow_test=True. "
            "D-21: el test set se evalúa una sola vez; pasar --allow-test."
        )
    logger.warning(
        "  ⚠⚠⚠ %s: evaluando sobre el TEST SET (allow_test=True). Evaluación ÚNICA "
        "de D-21: no repetir ni ajustar nada con estos resultados.",
        caller,
    )


def _forecasts_dir(dev: bool) -> Path:
    # Se resuelve en tiempo de llamada para que los tests puedan redirigirlo.
    return FORECASTS_DIR.parent / "forecasts_dev" if dev else FORECASTS_DIR


def lgbm_test_paths(
    config: str, objective: str, dev: bool = False
) -> tuple[Path, Path]:
    """`(booster, parquet)` del reajuste de test de un `(config, objective)`.

    `models/lgbm_{config}_{objective}_test[_dev].txt` y
    `forecasts[_dev]/lgbm_{config}_{objective}_test.parquet`.
    """
    suffix = "_dev" if dev else ""
    return (
        MODELS_DIR / f"lgbm_{config}_{objective}_test{suffix}.txt",
        _forecasts_dir(dev) / f"lgbm_{config}_{objective}_test.parquet",
    )


def snaive_test_path(dev: bool = False) -> Path:
    """Parquet de SeasonalNaive en test (`forecasts[_dev]/snaive_test.parquet`)."""
    return _forecasts_dir(dev) / "snaive_test.parquet"


def results_test_path(dev: bool = False) -> Path:
    """`results/baseline_results_test[_dev].csv`; nunca `baseline_results.csv`."""
    return RESULTS_DIR / f"baseline_results_test{'_dev' if dev else ''}.csv"


# ─── LightGBM: número de árboles del run de validación ─────────────────────────


def val_boost_rounds(config: str, objective: str, dev: bool = False) -> int:
    """`best_iteration` del run de validación de `(config, objective)`.

    Lo lee del booster guardado en validación (`baseline_lgbm.artifact_paths`):
    `save_model` persiste solo hasta la mejor iteración, así que
    `current_iteration()` del modelo cargado es ese `best_iteration` (ver
    docstring del módulo).

    Raises:
        RunTestBaselinesError: si el booster de validación no existe o no tiene
            árboles.
    """
    model_path, _ = baseline_lgbm.artifact_paths(config, objective, dev=dev)
    if not Path(model_path).exists():
        raise RunTestBaselinesError(
            f"Falta el booster de validación {model_path}: es la única fuente del "
            "número de árboles del reajuste de test (sin early stopping sobre "
            "test, H-15). Ejecutar antes `make baselines` (run de validación)."
        )
    n_rounds = int(lgb.Booster(model_file=str(model_path)).current_iteration())
    if n_rounds < 1:
        raise RunTestBaselinesError(f"El booster {model_path} no tiene árboles.")
    return n_rounds


def _fit_fixed_booster(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    categorical_feature: Sequence[str],
    objective: str,
    num_boost_round: int,
) -> lgb.Booster:
    """Entrena EXACTAMENTE `num_boost_round` árboles, SIN validación ni early stopping.

    Mismos hiperparámetros que el run de validación (`_params_for`). Es la
    contraparte de `baseline_lgbm._fit_booster` sin `valid_sets`: en test no
    existe conjunto sobre el que parar sin fugar.
    """
    params = baseline_lgbm._params_for(objective)
    cat = list(categorical_feature) if categorical_feature else "auto"
    train_set = lgb.Dataset(
        X_train, label=y_train, categorical_feature=cat, free_raw_data=True
    )
    return lgb.train(
        params,
        train_set,
        num_boost_round=num_boost_round,
        callbacks=[lgb.log_evaluation(period=0)],
    )


def train_refit(
    config: str,
    objective: str,
    num_boost_round: int,
    dev: bool = False,
    allow_test: bool = False,
) -> lgb.Booster:
    """Reajusta LightGBM con train + 2015 (`load_refit_frame`) y `num_boost_round` fijo.

    Returns:
        Booster con `_baseline_meta` (mismo contenido que `baseline_lgbm.train`
        más `num_boost_round`), listo para `baseline_lgbm.predict_windows`.
    """
    _require_allow_test(allow_test, "train_refit")
    feature_columns = dataset.resolve_feature_columns(config)
    cat_present = [c for c in dataset.CATEGORICAL_COLUMNS if c in feature_columns]

    t0 = time.perf_counter()
    logger.info(
        "  [%s/%s] Cargando frame de reajuste (hasta 2015-12-31)...", config, objective
    )
    raw = baseline_lgbm.load_refit_frame(config, dev=dev).collect()
    train_start = str(raw["date"].min())
    train_end = str(raw["date"].max())
    frame, mapping = dataset.encode_categoricals(raw)
    n_rows = frame.height
    X_train = baseline_lgbm._finalize_dtypes(frame, feature_columns)
    y_train = frame["sales"].cast(pl.Float32).to_numpy()
    del raw, frame
    gc.collect()

    logger.info(
        "  [%s/%s] Reajustando: %s fila(s), %d feature(s), %d árbol(es) fijos "
        "(sin early stopping)...",
        config,
        objective,
        f"{n_rows:,}",
        len(feature_columns),
        num_boost_round,
    )
    booster = _fit_fixed_booster(
        X_train, y_train, cat_present, objective, num_boost_round
    )
    elapsed = time.perf_counter() - t0
    del X_train, y_train
    gc.collect()
    booster._baseline_meta = {
        "config": config,
        "objective": objective,
        "categorical_mapping": mapping,
        "n_rows_train": n_rows,
        "train_start": train_start,
        "train_end": train_end,
        "train_seconds": elapsed,
        "num_boost_round": num_boost_round,
        "peak_ram_mb": baseline_lgbm._peak_memory_mb(),
    }
    return booster


# ─── Evaluación de un parquet ───────────────────────────────────────────────────


def _evaluate_file(path: Path, evaluator: WrmsseEvaluator) -> dict[str, Any]:
    """WRMSSE global, por nivel y MAE de un parquet de pronósticos de test."""
    forecasts = pl.read_parquet(path)
    metrics = baseline_lgbm.evaluate(forecasts, evaluator)
    mae = float(
        (forecasts["sales"].cast(pl.Float64) - forecasts["forecast"].cast(pl.Float64))
        .abs()
        .mean()
    )
    row: dict[str, Any] = {"wrmsse": metrics["wrmsse"], "mae": mae}
    row.update({f"wrmsse_l{lv}": v for lv, v in metrics["wrmsse_by_level"].items()})
    return row


def _write_checked(
    forecasts: pl.DataFrame, windows: Sequence[ForecastWindow], path: Path
) -> None:
    """`verify_forecasts` y escritura del parquet; falla si el pronóstico no es íntegro."""
    if not baseline_lgbm.verify_forecasts(forecasts, windows):
        raise RunTestBaselinesError(
            f"Los pronósticos para {path.name} no pasaron `verify_forecasts`; ver "
            "los ERROR anteriores."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    forecasts.write_parquet(path, compression="snappy")


# ─── Un run de LightGBM ─────────────────────────────────────────────────────────


def run_lgbm(
    config: str,
    objective: str,
    dev: bool = False,
    force: bool = False,
    allow_test: bool = False,
) -> dict[str, Any]:
    """Reajusta, predice `test_windows()` y escribe el parquet de un `(config, objective)`.

    Idempotente: si el parquet existe y no hay `force`, no recalcula (devuelve
    solo `num_boost_round`/`skipped`).

    Returns:
        `{"num_boost_round", "n_train_rows", "train_seconds", "forecasts_path",
        "skipped"}`.
    """
    _require_allow_test(allow_test, "run_lgbm")
    model_path, forecasts_path = lgbm_test_paths(config, objective, dev=dev)
    if forecasts_path.exists() and not force:
        logger.info("  %s ya existe. Usar --force para recalcular.", forecasts_path)
        return {
            "num_boost_round": None,
            "n_train_rows": None,
            "train_seconds": None,
            "forecasts_path": str(forecasts_path),
            "skipped": True,
        }

    n_rounds = val_boost_rounds(config, objective, dev=dev)
    windows = splits.test_windows()
    logger.info(
        "=== lgbm TEST: config=%s | objective=%s | árboles=%d (del run de validación) ===",
        config,
        objective,
        n_rounds,
    )
    booster = train_refit(config, objective, n_rounds, dev=dev, allow_test=allow_test)
    forecasts = baseline_lgbm.predict_windows(
        booster, config, windows, dev=dev, allow_test=True
    )
    _write_checked(forecasts, windows, forecasts_path)
    baseline_lgbm.save_booster(booster, model_path)
    meta = booster._baseline_meta
    return {
        "num_boost_round": n_rounds,
        "n_train_rows": meta["n_rows_train"],
        "train_seconds": meta["train_seconds"],
        "forecasts_path": str(forecasts_path),
        "skipped": False,
    }


# ─── SeasonalNaive ──────────────────────────────────────────────────────────────


def run_snaive(
    dev: bool = False, force: bool = False, allow_test: bool = False
) -> dict[str, Any]:
    """SeasonalNaive sobre `test_windows()` con historia real hasta cada origen.

    Escribe `forecasts/snaive_test.parquet` con el esquema de los parquet de
    LightGBM. Idempotente como `run_lgbm`.
    """
    _require_allow_test(allow_test, "run_snaive")
    path = snaive_test_path(dev)
    if path.exists() and not force:
        logger.info("  %s ya existe. Usar --force para recalcular.", path)
        return {
            "n_train_rows": None,
            "train_seconds": None,
            "forecasts_path": str(path),
            "skipped": True,
        }

    windows = splits.test_windows()
    features_dir = FEATURES_FINAL_DEV_DIR if dev else FEATURES_FINAL_DIR
    years = list(
        range(
            date.fromisoformat(MODEL_TRAIN_START_EFFECTIVE).year,
            date.fromisoformat(M5_TEST_END_EFFECTIVE).year + 1,
        )
    )
    t0 = time.perf_counter()
    lazy = load_features_final(years=years, base_dir=features_dir)
    panel = baseline_stats.build_panel(lazy, split="test")
    bottom = (
        lazy.select(list(_IDENTITY_COLUMNS))
        .filter(
            (pl.col("date") >= windows[0].target_start)
            & (pl.col("date") <= windows[-1].target_end)
        )
        .collect()
    )
    raw = baseline_stats.fit_predict(
        {_SNAIVE_MODEL_NAME: baseline_stats.MODEL_CATALOG[_SNAIVE_MODEL_NAME]},
        panel,
        windows,
        n_jobs=N_JOBS,
    )
    forecasts = (
        raw.join(bottom, on=["item_id", "store_id", "date"], how="inner")
        .with_columns(
            pl.lit(_NA_LABEL).alias("config"),
            pl.lit(_SNAIVE_OBJECTIVE).alias("objective"),
            pl.col("origin_d").cast(pl.Int32),
            pl.col("forecast").cast(pl.Float64).fill_nan(0.0).clip(lower_bound=0.0),
        )
        .select(_OUTPUT_COLUMNS)
        .sort(["origin_d", "item_id", "store_id", "date"])
    )
    if forecasts.height != raw.height:
        logger.warning(
            "  ⚠ SeasonalNaive: %d fila(s) del forecast sin match de identidad/sales.",
            raw.height - forecasts.height,
        )
    n_train_rows = int(panel.shape[0])
    del lazy, panel, bottom, raw
    gc.collect()
    _write_checked(forecasts, windows, path)
    return {
        "n_train_rows": n_train_rows,
        "train_seconds": time.perf_counter() - t0,
        "forecasts_path": str(path),
        "skipped": False,
    }


# ─── Orquestación ───────────────────────────────────────────────────────────────


def _row_base(model: str, config: str, objective: str) -> dict[str, Any]:
    row: dict[str, Any] = {c: float("nan") for c in _RESULT_COLUMNS}
    row.update(
        model=model, config=config, objective=objective, scope="test", error=None
    )
    return row


def _run_one(
    model: str,
    config: str,
    objective: str,
    runner,
    evaluator: WrmsseEvaluator,
) -> dict[str, Any]:
    """Ejecuta `runner()` y evalúa su parquet. Nunca lanza: un fallo es una fila con `error`."""
    row = _row_base(model, config, objective)
    try:
        info = runner()
        row.update(_evaluate_file(Path(info["forecasts_path"]), evaluator))
        for key in ("num_boost_round", "n_train_rows", "train_seconds"):
            if info.get(key) is not None:
                row[key] = info[key]
        logger.info(
            "  ✓ %s config=%s objective=%s: WRMSSE test=%.6f",
            model,
            config,
            objective,
            row["wrmsse"],
        )
    except Exception as exc:  # noqa: BLE001 — un modelo que falla no tumba el resto
        logger.error(
            "  ✗ %s config=%s objective=%s falló: %s", model, config, objective, exc
        )
        logger.error(traceback.format_exc())
        row["error"] = str(exc)
    return row


def run_all(
    dev: bool = False,
    models: Sequence[str] | None = None,
    force: bool = False,
    allow_test: bool = False,
) -> pd.DataFrame:
    """Ejecuta los baselines de test pedidos y devuelve la tabla de resultados.

    Args:
        dev: feature store de desarrollo (FOODS_3).
        models: subconjunto de `{"lgbm", "snaive"}`; `None` = ambos.
        force: recalcula aunque los parquet existan.
        allow_test: obligatorio (D-21).

    Raises:
        RunTestBaselinesError: sin `allow_test`, o `models` desconocido.
    """
    _require_allow_test(allow_test, "run_all")
    selected = list(models) if models else list(_VALID_MODELS)
    unknown = sorted(set(selected) - set(_VALID_MODELS))
    if unknown:
        raise RunTestBaselinesError(
            f"modelo(s) desconocido(s) en --models: {unknown}. Disponibles: {_VALID_MODELS}."
        )

    evaluator = WrmsseEvaluator.from_artifact(scope="test")
    rows: list[dict[str, Any]] = []
    if "snaive" in selected:
        rows.append(
            _run_one(
                _SNAIVE_MODEL_NAME,
                _NA_LABEL,
                _SNAIVE_OBJECTIVE,
                lambda: run_snaive(dev=dev, force=force, allow_test=allow_test),
                evaluator,
            )
        )
    if "lgbm" in selected:
        for config in _LGBM_CONFIGS:
            for objective in _LGBM_OBJECTIVES:
                rows.append(
                    _run_one(
                        _LGBM_MODEL_LABEL,
                        config,
                        objective,
                        lambda c=config, o=objective: run_lgbm(
                            c, o, dev=dev, force=force, allow_test=allow_test
                        ),
                        evaluator,
                    )
                )
    return pd.DataFrame(rows).reindex(columns=list(_RESULT_COLUMNS))


def write_results(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Escribe `df` en `path`, conservando las filas previas de otros modelos.

    La clave de fila es `(model, config, objective)`: re-ejecutar un subconjunto
    (`--models`) reemplaza solo sus filas. Devuelve la tabla final escrita.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["model", "config", "objective"]
    out = df
    if path.exists():
        previous = pd.read_csv(path)
        merged = pd.concat([previous, df], ignore_index=True)
        out = merged.drop_duplicates(subset=keys, keep="last")
    out = out.reindex(columns=list(_RESULT_COLUMNS))
    out.to_csv(path, index=False)
    logger.info("  ✓ Resultados de test escritos en %s (%d fila(s)).", path, len(out))
    return out


def print_summary(df: pd.DataFrame) -> None:
    """Imprime el WRMSSE de test por modelo/config/objetivo."""
    print("\n  WRMSSE en TEST 2016 (D-21)")
    for _, r in df.iterrows():
        failed = isinstance(r["error"], str) and r["error"] != ""
        value = "ERROR" if failed else f"{r['wrmsse']:.6f}"
        print(f"    {r['model']:<14} {r['config']:<4} {r['objective']:<16} {value}")


def main() -> None:
    """CLI: baselines de test (LightGBM y SeasonalNaive), exige `--allow-test`."""
    parser = argparse.ArgumentParser(
        description="Baselines en test 2016: LightGBM A/B x {tweedie,regression} "
        "y SeasonalNaive (Fase 5, D-21)."
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="autoriza explícitamente tocar el test set (obligatorio, D-21)",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="usa el feature store de desarrollo (FOODS_3)",
    )
    parser.add_argument(
        "--force", action="store_true", help="recalcula aunque los parquet existan"
    )
    parser.add_argument(
        "--models",
        default=None,
        help="subconjunto separado por comas de {lgbm,snaive} (default: ambos)",
    )
    args = parser.parse_args()

    if not args.allow_test:
        parser.error(
            "se requiere --allow-test (D-21: el test set se evalúa una sola vez)."
        )
    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else None
    )

    try:
        df = run_all(
            dev=args.dev, models=models, force=args.force, allow_test=args.allow_test
        )
    except RunTestBaselinesError as exc:
        logger.error(str(exc))
        sys.exit(1)
    final = write_results(df, results_test_path(args.dev))
    print_summary(final)
    sys.exit(1 if df["error"].notna().any() else 0)


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
