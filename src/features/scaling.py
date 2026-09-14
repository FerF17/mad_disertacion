"""
Escalado z-score de las covariables macro, ajustado exclusivamente sobre train.

Este módulo cierra uno de los dos vectores de fuga de información del
Sprint S2 (el otro es la selección de features de `src/features/macro_
selection.py`): el §4.3 del plan maestro exige que el vector de indicadores
FRED/Census se normalice "con z-score calculado exclusivamente sobre el
conjunto de entrenamiento (sin data leakage)". Igual que `src/data/align.py`
con R07, la garantía vive en un solo sitio (`fit_macro_scaler`), tiene su
propia excepción (`MacroScalerLeakError`) y se VERIFICA sobre el dato
recibido en vez de suponerse correcta a partir de cómo se construyó.

Ponderación por día, no por fila ni por mes
--------------------------------------------
El feature store tiene 30.490 filas por cada día del M5 (una por SKU), así
que la media aritmética ponderada por FILA y la ponderada por DÍA coinciden
exactamente: cada día pesa lo mismo (30.490 filas) en cualquiera de las dos
cuentas. El escalador se ajusta entonces sobre el frame macro DIARIO
(`build_daily_macro_frame`, ~1.433 filas en el M5 completo, 1 por fecha) y no
sobre las 43,7 M filas de train del store — es ~30.000× más barato y,
crucialmente, es el objeto conceptualmente correcto: pondera por día porque
esa es la distribución que el modelo ve efectivamente en cada paso de
entrenamiento (cada fecha, sin importar cuántos SKUs tenga train ese día,
aporta un único valor macro).

Adviértase que esto NO es lo mismo que ponderar por MES: los meses tienen
entre 28 y 31 días, de modo que la media por día y la media mensual simple
(un valor por mes, sin ponderar por su longitud) difieren en general. La
elección aquí es deliberadamente la primera.

Filtrar dentro de la función, no exigir que el llamador ya haya filtrado
------------------------------------------------------------------------
`fit_macro_scaler` filtra internamente a `date <= train_end` y registra en el
artefacto el rango de fechas efectivamente usado. Recibir un frame que se
extiende más allá de `train_end` NO es, por tanto, un error: es el caso de
uso normal (p. ej. pasar el frame macro diario completo del M5 y dejar que la
función seleccione su propio subconjunto). `MacroScalerLeakError` se reserva
para cuando, tras filtrar, el resultado es inválido — el frame queda vacío,
o el propio filtrado no logra excluir fechas posteriores a `train_end` (lo
que indicaría un error de tipos o de comparación, no de intención del
llamador). Esta decisión es la contraparte, en este módulo, de la verificación
`_assert_no_look_ahead` de `align.py`: la regla se comprueba sobre el
resultado, no se confía en la construcción.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import polars as pl
import scipy
import sklearn
import statsmodels

from src.config import (
    CENSUS_COLUMN_PREFIX,
    FEATURE_STORE_DEV_DIR,
    FEATURE_STORE_DIR,
    FRED_COLUMN_PREFIX,
    M5_TRAIN_END,
    MACRO_SCALER_PATH,
    MACRO_ZSCORE_DDOF,
    RANDOM_SEED,
)

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
# Columnas de procedencia: documentan de qué mes proviene el dato de cada fila
# (ver `src/data/align.py` y `src/data/build_feature_store.py`), no son
# covariables y deben excluirse explícitamente del escalado.
_PROVENANCE_COLUMNS = frozenset(
    {
        "macro_source_month",
        f"{FRED_COLUMN_PREFIX}source_month",
        f"{CENSUS_COLUMN_PREFIX}source_month",
    }
)

# Umbral por debajo del cual una desviación estándar se considera "cero
# numérico": una serie constante en train dividiría por ~0 en el z-score.
_MIN_STD = 1e-12

# El YoY se calcula sobre el frame MENSUAL (una fila por mes de origen), no
# sobre "365 días atrás" en el frame diario: un shift de 365 días calendario
# no equivale a "12 meses atrás" en años bisiestos, y además compararía de
# forma inconsistente según en qué día del mes caiga cada fecha. Desplazar
# 12 FILAS de un frame en el que cada fila es un mes distinto no tiene esa
# ambigüedad.
_YOY_SHIFT_MONTHS = 12


class MacroScalerError(RuntimeError):
    """Se lanza cuando el escalador no puede ajustarse de forma segura.

    Cubre columnas ausentes, un frame que no es el diario deduplicado
    esperado, o una columna constante (std ~ 0) en el rango de entrenamiento.
    """


class MacroScalerLeakError(MacroScalerError):
    """Se lanza cuando el ajuste del escalador podría haber visto val/test.

    Ver el docstring del módulo: no se lanza por recibir un frame largo (eso
    se filtra internamente), sino cuando, tras filtrar, el resultado sigue
    sin poder acotarse a `train_end` — frame vacío o filtrado inefectivo.
    """


# ─── Selección de columnas macro ──────────────────────────────────────────────


def macro_columns(names: Sequence[str]) -> list[str]:
    """Columnas macro (`fred_*` y `census_*`), excluyendo las de procedencia.

    Args:
        names: nombres de columna disponibles (p. ej. el esquema del feature
            store, `lazy.collect_schema().names()`).

    Returns:
        Lista de columnas macro, en el mismo orden en que aparecen en `names`.
    """
    return [
        name
        for name in names
        if (
            name.startswith(FRED_COLUMN_PREFIX) or name.startswith(CENSUS_COLUMN_PREFIX)
        )
        and name not in _PROVENANCE_COLUMNS
    ]


# ─── Extracción del frame diario ──────────────────────────────────────────────


def build_daily_macro_frame(
    lazy: pl.LazyFrame,
    columns: Sequence[str],
    date_col: str = "date",
    provenance_col: str = "macro_source_month",
) -> pl.DataFrame:
    """Extrae el frame macro diario (1 fila por fecha) desde el feature store.

    Las covariables macro son NACIONALES: deben tomar el mismo valor en todas
    las filas (SKU) de un mismo día. Esto no se supone — se verifica sobre el
    dato recibido antes de deduplicar, porque un `join` mal alineado en
    `build_feature_store.py` podría, en teoría, mezclar valores de distintos
    días para el mismo `date` sin que el conteo de filas lo delate.

    Args:
        lazy: feature store (o una porción de él) en forma perezosa.
        columns: columnas macro a extraer (ver `macro_columns`).
        date_col: columna de fecha.
        provenance_col: columna de procedencia a conservar junto a las macro.

    Returns:
        DataFrame con una fila por fecha distinta, ordenado por fecha.

    Raises:
        MacroScalerError: si alguna columna macro varía dentro de un mismo
            día (violación de la invariancia nacional).
    """
    per_day = (
        lazy.group_by(date_col)
        .agg([pl.col(c).n_unique().alias(c) for c in columns])
        .collect()
    )
    offending = per_day.filter(pl.any_horizontal([pl.col(c) > 1 for c in columns]))
    if offending.height > 0:
        first = offending.row(0, named=True)
        raise MacroScalerError(
            f"Al menos {offending.height} día(s) tienen una covariable macro "
            f"con más de un valor distinto entre filas (primer caso: "
            f"{first[date_col]}). Las macro deben ser nacionales — constantes "
            "dentro de cada día. Revisar el join de `build_feature_store.py`."
        )

    daily = (
        lazy.select([date_col, provenance_col, *columns])
        .unique(subset=[date_col], keep="first")
        .sort(date_col)
        .collect()
    )
    return daily


# ─── Ajuste del escalador ──────────────────────────────────────────────────────


def fit_macro_scaler(
    macro_daily: pl.DataFrame,
    columns: list[str],
    train_end: str = M5_TRAIN_END,
) -> dict:
    """Ajusta media y desviación estándar de cada columna macro solo con train.

    Filtra internamente a `date <= train_end` (ver docstring del módulo:
    recibir un frame más largo no es un error) y calcula, por columna, la
    media y la desviación estándar ponderadas por DÍA sobre ese subconjunto,
    con `ddof=MACRO_ZSCORE_DDOF`.

    Args:
        macro_daily: frame diario deduplicado (salida de
            `build_daily_macro_frame`): exactamente una fila por fecha.
        columns: columnas macro a ajustar.
        train_end: última fecha (inclusive) admitida en el ajuste.

    Returns:
        Diccionario serializable con, por columna, `{"mean", "std"}` bajo la
        clave `"columns"`, más metadatos de procedencia y reproducibilidad
        (`train_end`, `ddof`, `n_days`, `weighting`, `date_range_used`,
        `random_seed`, `git_commit`, `library_versions`, `generated_at`).

    Raises:
        MacroScalerError: si faltan columnas, si `macro_daily` no es el frame
            diario deduplicado (tiene más de una fila para alguna fecha), o
            si alguna columna es constante (std < 1e-12) en train.
        MacroScalerLeakError: si, tras filtrar a `date <= train_end`, el
            frame queda vacío, o si el filtrado no logró acotar las fechas
            (no debería poder ocurrir; se revalida por el mismo motivo que
            `align.py::_assert_no_look_ahead`).
    """
    if "date" not in macro_daily.columns:
        raise MacroScalerError("`macro_daily` debe tener una columna 'date'.")

    missing = [c for c in columns if c not in macro_daily.columns]
    if missing:
        raise MacroScalerError(
            f"Columnas ausentes en `macro_daily`: {missing}. Verificar "
            "`macro_columns()` frente al frame recibido."
        )

    n_total = macro_daily.height
    n_unique_dates = macro_daily.select(pl.col("date").n_unique()).item()
    if n_unique_dates != n_total:
        raise MacroScalerError(
            f"`macro_daily` tiene {n_total} filas pero solo {n_unique_dates} "
            "fechas distintas: debe ser el frame diario ya deduplicado (una "
            "fila por fecha) que produce `build_daily_macro_frame`, no el "
            "feature store completo."
        )

    train_end_date = date.fromisoformat(train_end)
    train_frame = macro_daily.filter(pl.col("date") <= train_end_date)

    if train_frame.height == 0:
        raise MacroScalerLeakError(
            f"Tras filtrar a date <= {train_end} el frame quedó vacío: no "
            "hay observaciones de entrenamiento sobre las que ajustar el "
            "escalador. Revisar el rango de fechas de `macro_daily`."
        )

    observed_min = train_frame.select(pl.col("date").min()).item()
    observed_max = train_frame.select(pl.col("date").max()).item()
    if observed_max > train_end_date:
        raise MacroScalerLeakError(
            f"El filtrado interno no logró acotar el frame: la fecha máxima "
            f"tras filtrar es {observed_max}, posterior a "
            f"train_end={train_end}. No ajustar el escalador sobre este "
            "resultado."
        )

    stats: dict[str, dict[str, float]] = {}
    for col in columns:
        row = train_frame.select(
            pl.col(col).mean().alias("mean"),
            pl.col(col).std(ddof=MACRO_ZSCORE_DDOF).alias("std"),
        ).row(0, named=True)
        mean_val, std_val = row["mean"], row["std"]
        if std_val is None or std_val < _MIN_STD:
            raise MacroScalerError(
                f"'{col}' es constante (o casi) en el rango de "
                f"entrenamiento usado ({observed_min} → {observed_max}, "
                f"std={std_val}): el z-score dividiría por un valor cercano "
                "a cero. Excluir esta columna de `columns` o auditar su "
                "fuente de datos."
            )
        stats[col] = {"mean": float(mean_val), "std": float(std_val)}

    return {
        "columns": stats,
        "train_end": train_end,
        "ddof": MACRO_ZSCORE_DDOF,
        "n_days": train_frame.height,
        "weighting": "daily",
        "date_range_used": {
            "min": observed_min.isoformat(),
            "max": observed_max.isoformat(),
        },
        "random_seed": RANDOM_SEED,
        "git_commit": git_commit_hash(),
        "library_versions": library_versions(),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }


def zscore_exprs(stats: dict) -> list[pl.Expr]:
    """Expresiones polars `(col - mean) / std` para cada columna del artefacto.

    Args:
        stats: artefacto producido por `fit_macro_scaler` (o cargado con
            `load_scaler`).

    Returns:
        Lista de expresiones, una por columna, con alias `f"{col}_z"`.
    """
    return [
        ((pl.col(col) - params["mean"]) / params["std"]).alias(f"{col}_z")
        for col, params in stats["columns"].items()
    ]


# ─── Cambio interanual (YoY) ───────────────────────────────────────────────────


def is_log_safe(macro_daily: pl.DataFrame, column: str) -> bool:
    """Determina si `column` admite log-diferencia (todos sus valores > 0).

    Varias macro pueden ser <= 0 — `T10Y2Y` es un spread de tasas que cambia
    de signo con regularidad — y el logaritmo no está definido en ese rango.
    Se decide por columna, a partir del propio dato (no de una lista
    hardcodeada de series "problemáticas"), para que la detección siga siendo
    válida si el catálogo de indicadores cambia.

    Args:
        macro_daily: frame que contiene `column` (diario o mensual).
        column: columna a evaluar.

    Returns:
        True si el mínimo observado es estrictamente positivo (log seguro);
        False si puede ser cero o negativo (usar diferencia simple).
    """
    min_val = macro_daily.select(pl.col(column).min()).item()
    if min_val is None:
        return True  # columna completamente nula: la elección es irrelevante
    return min_val > 0


def monthly_macro_frame(
    macro_daily: pl.DataFrame, provenance_col: str = "macro_source_month"
) -> pl.DataFrame:
    """Colapsa el frame diario al mensual real (una fila por mes de origen).

    Las macro son series mensuales expandidas a diario por forward-fill
    (`src/data/align.py`): dentro de un mismo `macro_source_month` todas las
    filas comparten valor. Deduplicar por esa columna reconstruye la serie en
    su resolución nativa sin necesidad de volver a leer `fred_daily.parquet`.

    Args:
        macro_daily: frame diario deduplicado por fecha.
        provenance_col: columna de procedencia usada para agrupar por mes.

    Returns:
        Frame con una fila por mes de origen, ordenado ascendentemente.
    """
    if provenance_col not in macro_daily.columns:
        raise MacroScalerError(f"Falta la columna de procedencia '{provenance_col}'.")
    return macro_daily.unique(subset=[provenance_col], keep="first").sort(
        provenance_col
    )


def yoy_exprs(columns: Sequence[str], transforms: dict[str, str]) -> list[pl.Expr]:
    """Expresiones de cambio interanual, a aplicar sobre un frame MENSUAL.

    Se asume un frame ordenado por mes de origen (`monthly_macro_frame`), en
    el que cada fila es un mes distinto: `.shift(12)` retrocede exactamente
    12 MESES, sin la ambigüedad de "365 días atrás" en años bisiestos.

    Args:
        columns: columnas sobre las que calcular el YoY.
        transforms: mapeo `columna -> "log" | "diff"` (salida de
            `is_log_safe`, ya resuelta por columna): `"log"` usa
            `log(x_t) - log(x_{t-12})`; `"diff"` usa `x_t - x_{t-12}` para
            las series que pueden ser <= 0 (p. ej. `T10Y2Y`).

    Returns:
        Lista de expresiones con alias `f"{col}_yoy"`.

    Raises:
        MacroScalerError: si `transforms[col]` no es `"log"` ni `"diff"`.
    """
    exprs: list[pl.Expr] = []
    for col in columns:
        kind = transforms.get(col, "log")
        previous = pl.col(col).shift(_YOY_SHIFT_MONTHS)
        if kind == "log":
            expr = (pl.col(col).log() - previous.log()).alias(f"{col}_yoy")
        elif kind == "diff":
            expr = (pl.col(col) - previous).alias(f"{col}_yoy")
        else:
            raise MacroScalerError(
                f"transform desconocido para '{col}': {kind!r} (se esperaba "
                "'log' o 'diff')."
            )
        exprs.append(expr)
    return exprs


# ─── Persistencia ──────────────────────────────────────────────────────────────


def save_scaler(stats: dict, path: Path = MACRO_SCALER_PATH) -> None:
    """Serializa el artefacto del escalador a JSON (se commitea al repo)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False, sort_keys=False)
        fh.write("\n")


def load_scaler(path: Path = MACRO_SCALER_PATH) -> dict:
    """Carga el artefacto del escalador desde JSON.

    Raises:
        FileNotFoundError: con un mensaje que nombra el comando a ejecutar.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}. Ejecutar: python -m src.features.scaling"
        )
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ─── Metadatos de reproducibilidad ─────────────────────────────────────────────


def git_commit_hash() -> str:
    """Hash corto del commit actual, o 'unknown' si no hay repo git disponible."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 — cualquier fallo degrada a "unknown"
        return "unknown"


def library_versions() -> dict[str, str]:
    """Versiones de las librerías cuyo comportamiento afecta al artefacto."""
    return {
        "polars": pl.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
        "scipy": scipy.__version__,
    }


# ─── CLI ────────────────────────────────────────────────────────────────────────


def main() -> None:
    """Ajusta el escalador macro sobre el feature store real y lo persiste."""
    parser = argparse.ArgumentParser(
        description="Ajusta el escalador z-score de covariables macro (solo train)."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="solo verifica que el artefacto ya existe y es legible",
    )
    parser.add_argument(
        "--force", action="store_true", help="recalcula aunque el artefacto ya exista"
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="usa el feature store de desarrollo (FOODS_3) en vez del completo",
    )
    args = parser.parse_args()

    if args.check_only:
        try:
            stats = load_scaler()
        except FileNotFoundError as exc:
            logger.error(str(exc))
            sys.exit(1)
        logger.info(
            "Escalador OK: %d columnas | train_end=%s | n_days=%d | "
            "ddof=%d | git=%s",
            len(stats["columns"]),
            stats["train_end"],
            stats["n_days"],
            stats["ddof"],
            stats.get("git_commit", "?"),
        )
        sys.exit(0)

    if MACRO_SCALER_PATH.exists() and not args.force:
        logger.info("%s ya existe. Usar --force para recalcular.", MACRO_SCALER_PATH)
        sys.exit(0)

    from src.data.build_feature_store import load_feature_store

    base_dir = FEATURE_STORE_DEV_DIR if args.dev else FEATURE_STORE_DIR
    lazy = load_feature_store(base_dir=base_dir)
    columns = macro_columns(lazy.collect_schema().names())
    if not columns:
        logger.error(
            "No se encontraron columnas macro (fred_*/census_*) en %s.", base_dir
        )
        sys.exit(1)

    logger.info("Extrayendo frame macro diario de %d columnas...", len(columns))
    macro_daily = build_daily_macro_frame(lazy, columns)
    logger.info("Frame macro diario: %d fechas distintas.", macro_daily.height)

    stats = fit_macro_scaler(macro_daily, columns)

    transforms = {
        col: ("log" if is_log_safe(macro_daily, col) else "diff") for col in columns
    }
    stats["yoy_transform"] = transforms

    save_scaler(stats)

    diff_cols = sorted(c for c, kind in transforms.items() if kind == "diff")
    logger.info(
        "Escalador ajustado: %d días de train (%s -> %s), ddof=%d.",
        stats["n_days"],
        stats["date_range_used"]["min"],
        stats["date_range_used"]["max"],
        stats["ddof"],
    )
    logger.info(
        "YoY por diferencia simple (columnas que pueden ser <= 0, %d): %s",
        len(diff_cols),
        diff_cols,
    )
    logger.info("Artefacto guardado en %s", MACRO_SCALER_PATH)
    sys.exit(0)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/→/─ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
