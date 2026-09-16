"""
Envoltorio fino sobre MLflow para el tracking homogéneo del Sprint S3 (Fase 4).

El sprint produce del orden de una decena de runs (LightGBM baseline sobre
las tres configuraciones A/B/C, cada una con el objetivo `tweedie` y, como
chequeo de robustez, `regression`): sin una convención común, cada run
terminaría logueando un subconjunto distinto de parámetros y sería imposible
reconstruir, meses después, con qué conjunto exacto de features se entrenó
cada uno. Este módulo fija esa convención en un solo lugar — un run de MLflow
homogéneo, con los mismos parámetros y las mismas métricas siempre en el
mismo formato — para que `src/models/baseline_lgbm.py` (Fase 4) y la Fase 5
(comparación final) no tengan que redecidir qué loguear cada vez.

Por qué el hash de features y no solo el conteo
--------------------------------------------------
`resolve_feature_columns` (Sprint S3, Fase 2) garantiza que las
configuraciones A/B/C están anidadas (`cols(A) ⊂ cols(C) ⊂ cols(B)`), pero un
run de MLflow no puede, por sí solo, demostrar a posteriori que un run
etiquetado `config=B` usó EXACTAMENTE las 82 columnas declaradas — un
`n_features=82` coincidente es necesario pero no suficiente (dos conjuntos
distintos de 82 columnas comparten ese conteo). `log_design` calcula un hash
estable (SHA-256) sobre la lista de nombres de columna, ORDENADA
alfabéticamente antes de concatenarse — el orden de `resolve_feature_columns`
no es parte del contrato que se quiere auditar, solo el CONJUNTO de columnas
— y lo loguea como parámetro adicional. Dos ejecuciones con el mismo
conjunto de columnas producen siempre el mismo hash, sin importar en qué
orden las haya devuelto el llamador; dos conjuntos distintos (p. ej. A vs.
B) producen, con probabilidad práctica 1, hashes distintos. Es la misma
idea que ya usan `git_commit_hash()`/`library_versions()`
(`src/features/scaling.py`, reutilizadas aquí sin reimplementar) para dejar
un run auditable sin tener que volver a ejecutar el pipeline que lo generó.

Tracking URI inyectable, no una constante congelada en tiempo de import
---------------------------------------------------------------------------
El repo ya sufrió este problema exacto en S2: `scaling.load_scaler`/
`save_scaler` reciben su ruta como valor por DEFECTO ligado en tiempo de
definición del módulo, así que monkeypatchear la constante después de
importado NO cambia ese default ya congelado (ver el docstring del fixture
`features_env` en `tests/test_build_features.py`). Aquí la solución es la
misma que allí: `start_baseline_run` recibe `tracking_uri`/`experiment` como
PARÁMETROS con default `MLFLOW_TRACKING_URI`/`MLFLOW_EXPERIMENT_BASELINE`,
nunca como una llamada a `mlflow.set_tracking_uri` hecha una sola vez al
importar el módulo. Los tests de este archivo pasan un `tracking_uri`
apuntando a `tmp_path`, y ningún test de la suite escribe jamás sobre el
`./mlruns` real commiteado en `.gitignore`.

Uso desde CLI:
    Este módulo no tiene CLI propia — es una librería de soporte que
    `src/models/baseline_lgbm.py` importa para loguear cada run de
    entrenamiento. Ver `python -m src.models.baseline_lgbm`.
"""

from __future__ import annotations

import hashlib
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import mlflow

from src.config import MLFLOW_EXPERIMENT_BASELINE, MLFLOW_TRACKING_URI, RANDOM_SEED
from src.features.scaling import git_commit_hash, library_versions

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class TrackingError(RuntimeError):
    """Errores de inicialización o registro de un run de MLflow.

    Cubre el fallo al fijar el `tracking_uri`/experimento (p. ej. una ruta
    sin permisos de escritura) — nunca envuelve excepciones lanzadas DENTRO
    del bloque `with start_baseline_run(...)`, que deben propagarse tal cual
    para que el llamador (típicamente `run_experiment` en
    `src/models/baseline_lgbm.py`) las maneje.
    """


# ─── Ciclo de vida del run ──────────────────────────────────────────────────────


@contextmanager
def start_baseline_run(
    name: str,
    tags: Mapping[str, str] | None = None,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment: str = MLFLOW_EXPERIMENT_BASELINE,
) -> Iterator["mlflow.ActiveRun"]:
    """Abre un run de MLflow sobre el experimento y backend homogéneos del sprint.

    Args:
        name: nombre legible del run (p. ej. `"lgbm_B_tweedie"`).
        tags: etiquetas adicionales de MLflow (opcional).
        tracking_uri: backend de MLflow. Por defecto `MLFLOW_TRACKING_URI`
            (`./mlruns`); los tests SIEMPRE deben pasar una ruta bajo
            `tmp_path` aquí — ver el docstring del módulo.
        experiment: experimento de MLflow. Por defecto
            `MLFLOW_EXPERIMENT_BASELINE`.

    Yields:
        El `mlflow.ActiveRun` ya abierto, listo para `log_design`/
        `log_wrmsse`/`log_artifact_file`.

    Raises:
        TrackingError: si no se puede fijar el `tracking_uri` o resolver el
            experimento (p. ej. ruta sin permisos de escritura). Cualquier
            excepción lanzada DENTRO del bloque `with` (por el código del
            llamador) se propaga sin envolver.
    """
    # BUG encontrado en la Fase 4 (tests): `mlflow==3.15.1` (fijado en
    # `environment.yml`) puso el backend de archivos ("./mlruns", el default
    # real de `MLFLOW_TRACKING_URI` y de cualquier `tracking_uri` bajo
    # `tmp_path` en los tests) en "maintenance mode": desde esa versión,
    # `FileStore.__init__` lanza `MlflowException` a menos que la variable de
    # entorno `MLFLOW_ALLOW_FILE_STORE` esté en `"true"`. Sin este fix,
    # CUALQUIER llamada a `start_baseline_run` con el backend de archivos
    # (el único que usa este sprint) fallaba de inmediato — incluida la CLI
    # real (`python -m src.models.baseline_lgbm`) y todos los tests de este
    # módulo. `setdefault` para no pisar una preferencia explícita de quien
    # llame (p. ej. alguien que ya migró a un backend de base de datos y puso
    # la variable en `"false"` a propósito).
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)
    except Exception as exc:  # noqa: BLE001 — se traduce a la excepción propia
        raise TrackingError(
            f"No se pudo inicializar MLflow (tracking_uri={tracking_uri!r}, "
            f"experiment={experiment!r}): {exc}"
        ) from exc

    with mlflow.start_run(run_name=name, tags=dict(tags) if tags else None) as run:
        logger.info(
            "  ✓ Run MLflow abierto: name=%s | experiment=%s | run_id=%s",
            name,
            experiment,
            run.info.run_id,
        )
        yield run


# ─── Hash estable del conjunto de features ─────────────────────────────────────


def _feature_set_hash(feature_columns: Sequence[str]) -> str:
    """SHA-256 de la lista de features ORDENADA alfabéticamente (ver docstring).

    Ordenar antes de concatenar hace que el hash dependa únicamente del
    CONJUNTO de columnas, nunca del orden en que `resolve_feature_columns`
    (o cualquier otro llamador) las haya devuelto.
    """
    joined = ",".join(sorted(feature_columns))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


# ─── Parámetros de diseño del experimento ──────────────────────────────────────


def log_design(
    config: str,
    model: str,
    objective: str,
    feature_columns: Sequence[str],
    train_start: str,
    train_end: str,
    n_rows: int,
) -> None:
    """Loguea, como parámetros de MLflow, el diseño completo del experimento.

    Debe llamarse dentro de un `with start_baseline_run(...)` ya abierto.

    Args:
        config: `"A"`, `"B"` o `"C"` (diseño experimental §4.4 del plan).
        model: nombre del modelo (p. ej. `"lightgbm"`).
        objective: objetivo de LightGBM efectivamente usado
            (`LGBM_OBJECTIVE_PRIMARY` o `LGBM_OBJECTIVE_ROBUSTNESS`).
        feature_columns: columnas de entrada REALMENTE usadas (salida de
            `resolve_feature_columns(config)`), para poder auditar a
            posteriori que el run usó el conjunto declarado.
        train_start: primera fecha (ISO) de la ventana de entrenamiento.
        train_end: última fecha (ISO) de la ventana de entrenamiento.
        n_rows: número de filas de entrenamiento efectivamente usadas.
    """
    params: dict[str, object] = {
        "config": config,
        "model": model,
        "objective": objective,
        "random_seed": RANDOM_SEED,
        "git_commit": git_commit_hash(),
        "train_start": str(train_start),
        "train_end": str(train_end),
        "n_rows": n_rows,
        "n_features": len(feature_columns),
        "feature_set_hash": _feature_set_hash(feature_columns),
    }
    for lib, version in library_versions().items():
        params[f"lib_{lib}"] = version

    mlflow.log_params(params)
    logger.info(
        "  ✓ Diseño logueado: config=%s | modelo=%s | objetivo=%s | "
        "n_features=%d | feature_set_hash=%s",
        config,
        model,
        objective,
        len(feature_columns),
        params["feature_set_hash"][:12],
    )


# ─── Métricas WRMSSE ────────────────────────────────────────────────────────────


def log_wrmsse(by_level: Mapping[int, float], overall: float) -> None:
    """Loguea el WRMSSE global y sus 12 componentes por nivel.

    Debe llamarse dentro de un `with start_baseline_run(...)` ya abierto.

    Args:
        by_level: `{nivel (1..12): wrmsse_parcial}`, salida de
            `WrmsseEvaluator.evaluate(...)["wrmsse_by_level"]`.
        overall: WRMSSE global (media aritmética de los 12 niveles).
    """
    metrics: dict[str, float] = {"wrmsse": overall}
    for level, value in by_level.items():
        metrics[f"wrmsse_l{level}"] = value

    mlflow.log_metrics(metrics)
    logger.info(
        "  ✓ WRMSSE logueado: overall=%.6f (%d nivel(es)).", overall, len(by_level)
    )


# ─── Artefactos ─────────────────────────────────────────────────────────────────


def log_artifact_file(path: Path) -> None:
    """Adjunta un archivo ya existente en disco como artefacto del run activo.

    Debe llamarse dentro de un `with start_baseline_run(...)` ya abierto.

    Args:
        path: ruta del archivo a adjuntar (p. ej. un booster serializado, un
            CSV de importancia de features).

    Raises:
        TrackingError: si `path` no existe.
    """
    path = Path(path)
    if not path.exists():
        raise TrackingError(f"No existe el artefacto a loguear: {path}")
    mlflow.log_artifact(str(path))
    logger.info("  ✓ Artefacto logueado: %s", path)
