"""
Construcción de la capa gold del Feature Store (Sprint S2, Fase 6).

Extiende el feature store base de S1 (M5 + macro alineada) con el catálogo
completo de features derivadas de `src/features/registry.py`:

    feature_store/year=YYYY/store_id=XX/part-0.parquet   (S1, 42 columnas)
        ↓ + sales causales (29) + calendario (12) + banderas (3)
          + macro derivada (2 × N columnas macro)
    features_final/year=YYYY/store_id=XX/part-0.parquet  (S2, 132 columnas
    con las 23 macro FRED+Census del entorno real)

Este módulo NO calcula ninguna fórmula de feature: `causal_expr`
(`src/features/temporal.py`), `calendar_exprs` (`calendar.py`), `flag_exprs`
(`flags.py`) y `zscore_exprs`/`yoy_exprs` (`scaling.py`) son las únicas
implementaciones permitidas. Aquí solo se orquesta CÓMO leer, aplicar y
volver a escribir esas expresiones sobre el store completo, tienda por
tienda, y cómo verificar el resultado ya escrito en disco.

Por qué se lee la tienda ENTERA (todos los años) antes de derivar
------------------------------------------------------------------
El feature store base está particionado por `year`, lo que PARTE las
series: la serie de un ítem en una tienda tiene filas en `year=2011`,
`year=2012`, …, `year=2016`. Un lag o un rolling calculado leyendo solo
`year=2013` no vería los últimos días de `year=2012`, así que produciría
nulos espurios en todos los eneros — indistinguibles de warm-up legítimo
salvo por su conteo exacto (`n_series * spec.warmup`, ver
`temporal.py::causal_expr`). Es un error silencioso: ni cambia el número de
filas ni produce valores fuera de rango, solo corrompe el warm-up de forma
sistemática y solo en la frontera de año.

La regla general, que vale para cualquier partición temporal de una serie:

    Particionar por ÍTEM (o por serie) siempre es exacto, porque las series
    son independientes entre sí — ningún lag ni rolling cruza esa frontera.
    Particionar por TIEMPO nunca lo es cuando hay lags/rolling, porque estos
    cruzan la frontera temporal por construcción.

Por eso la estrategia aquí es: leer TODOS los años de UNA tienda con
`load_feature_store(stores=[store_id], years=None)`, ordenar por
`(*SERIES_KEYS, "d")`, calcular todas las derivadas sobre ese frame completo
y re-particionar por año SOLO al escribir (`write_store_partitions`,
idéntico en forma a `build_feature_store.write_store_partitions`). El pico
de memoria por tienda (~2,8 GB con las 132 columnas finales) es aceptable en
esta máquina (31 GB RAM); si no lo fuera, el escape hatch correcto es partir
la tienda por `item_id` en LOTES (exacto, porque las series son
independientes), nunca por año ni por rango de fechas.

La capa macro derivada (z-score + YoY) se calcula UNA SOLA VEZ, antes del
bucle de tiendas, sobre el frame macro diario (~1.969 filas): es una tabla
nacional, constante entre tiendas, y recalcularla por tienda sería 10×
trabajo redundante para el mismo resultado.

Verificación sobre el artefacto ya escrito, no sobre el código que lo generó
------------------------------------------------------------------------------
`verify_integrity` no confía en que este módulo esté bien escrito: relee el
Parquet ya particionado por año y aplica tres mecanismos independientes
entre sí (ver su docstring) más las comprobaciones estructurales estándar
(conteo de filas, composición, contrato pandera). Es la misma filosofía que
`build_feature_store.verify_integrity`, aplicada a un artefacto con una
superficie de fuga mucho mayor: 29 features causales que si estuvieran mal
desplazadas (un off-by-one en un `shift`) inflarían en silencio el
desempeño reportado en el Cap. 4 de la disertación.

Uso desde CLI:
    python -m src.features.build_features               # store completo
    python -m src.features.build_features --dev          # solo FOODS_3
    python -m src.features.build_features --check-only   # verifica
    python -m src.features.build_features --force        # reconstruye
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from src.config import (
    CENSUS_COLUMN_PREFIX,
    FEATURE_STORE_DEV_DIR,
    FEATURE_STORE_DIR,
    FEATURES_FINAL_DEV_DIR,
    FEATURES_FINAL_DIR,
    FRED_COLUMN_PREFIX,
    M5_N_SERIES,
    M5_SALES_LAST_D,
    RANDOM_SEED,
    SERIES_KEYS,
)
from src.data.build_feature_store import load_feature_store
from src.data.schemas import SchemaValidationError, features_final_schema, validate
from src.features.calendar import calendar_exprs
from src.features.flags import flag_exprs
from src.features.registry import (
    CALENDAR_SPECS,
    FLAG_SPECS,
    MACRO_DERIVED_SUFFIXES,
    SALES_SPECS,
)
from src.features.scaling import (
    build_daily_macro_frame,
    fit_macro_scaler,
    is_log_safe,
    load_scaler,
    macro_columns,
    monthly_macro_frame,
    save_scaler,
    yoy_exprs,
    zscore_exprs,
)
from src.features.temporal import FeatureSpec, assert_series_ordered, causal_expr

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ──────────────────────────────────────────────────────────────
_MACRO_PROVENANCE_COL = "macro_source_month"
_VALIDATION_SAMPLE = 50_000
_V2_N_SAMPLES = 200  # tamaño de muestra de la recomputación numpy (V2)
_ZSCORE_TOLERANCE = 1e-3
_NUMPY_RTOL = 1e-4
_NUMPY_ATOL = 1e-4


# ─── Utilidades de columnas macro ─────────────────────────────────────────────


def _split_macro_columns(names: list[str]) -> tuple[list[str], list[str]]:
    """Separa las columnas macro presentes en `names` por procedencia.

    Se detectan por prefijo directamente sobre el artefacto ya construido —
    igual que `build_feature_store.print_summary` — en vez de asumir el
    catálogo fijo de `src/config.py`, porque el conjunto de columnas macro
    efectivamente presentes es una propiedad del feature store base, no de
    la configuración nominal.

    Se excluyen las columnas macro DERIVADAS (`MACRO_DERIVED_SUFFIXES`).
    Sobre la capa base da igual, porque allí no existen; pero esta misma
    función se llama sobre la capa final de 132 columnas para reconstruir su
    contrato, y allí `fred_PCE_z` y `fred_PCE_yoy` también empiezan por
    `fred_`. Sin la exclusión se derivaría sobre las derivadas y el contrato
    exigiría columnas inexistentes como `fred_PCE_z_z`.
    """

    def _raw(prefix: str) -> list[str]:
        return [
            c
            for c in names
            if c.startswith(prefix) and not c.endswith(MACRO_DERIVED_SUFFIXES)
        ]

    return _raw(FRED_COLUMN_PREFIX), _raw(CENSUS_COLUMN_PREFIX)


# ─── Capa macro derivada (z-score + YoY) ──────────────────────────────────────


def build_macro_derived(source_dir: Path = FEATURE_STORE_DIR) -> pl.DataFrame:
    """Construye el frame diario de covariables macro derivadas.

    Se calcula UNA sola vez, antes del bucle de tiendas: es una tabla
    nacional (~1.969 filas, una por fecha del feature store), y repetir el
    cálculo por tienda sería trabajo redundante — el resultado sería
    idéntico en las 10 tiendas.

    Ajusta el escalador z-score si no hay uno persistido en
    `MACRO_SCALER_PATH` (reutilizando `src/features/scaling.py`, la única
    implementación permitida de z-score y YoY) y lo reutiliza si ya existe,
    para no invalidar un ajuste hecho previamente sobre exactamente el mismo
    `train_end`.

    Args:
        source_dir: raíz del feature store base (S1) del que se deriva la
            capa macro diaria.

    Returns:
        DataFrame con `date` + `{col}_z` + `{col}_yoy` por cada columna
        macro (`fred_*`/`census_*`) presente en `source_dir`. NO incluye las
        columnas macro crudas ni la de procedencia: esas ya viven en el
        feature store base y se conservan al unir por `date`.

    Raises:
        RuntimeError: si no hay columnas macro en `source_dir`.
    """
    lazy = load_feature_store(base_dir=source_dir)
    columns = macro_columns(lazy.collect_schema().names())
    if not columns:
        raise RuntimeError(
            f"No se encontraron columnas macro (fred_*/census_*) en {source_dir}."
        )

    macro_daily = build_daily_macro_frame(lazy, columns)

    stats: dict
    try:
        stats = load_scaler()
        missing = [c for c in columns if c not in stats.get("columns", {})]
        if missing:
            raise FileNotFoundError(
                f"El escalador persistido no cubre las columnas {missing}."
            )
    except FileNotFoundError as exc:
        logger.warning(
            "Sin escalador macro reutilizable (%s) — ajustando uno nuevo sobre " "%s.",
            exc,
            source_dir,
        )
        stats = fit_macro_scaler(macro_daily, columns)
        transforms = {
            col: ("log" if is_log_safe(macro_daily, col) else "diff") for col in columns
        }
        stats["yoy_transform"] = transforms
        save_scaler(stats)

    daily_z = macro_daily.with_columns(zscore_exprs(stats))

    monthly = monthly_macro_frame(macro_daily)
    monthly_yoy = monthly.with_columns(yoy_exprs(columns, stats["yoy_transform"]))
    yoy_cols = [f"{c}_yoy" for c in columns]

    # El YoY vive naturalmente en la resolución mensual (`yoy_exprs` desplaza
    # 12 FILAS de un frame en el que cada fila es un mes distinto — ver
    # `scaling.py`); se propaga a diario uniendo por la columna de
    # procedencia, el mismo mecanismo de forward-fill implícito que ya usa
    # `align.monthly_to_daily` para las columnas crudas.
    derived = daily_z.select(
        "date", _MACRO_PROVENANCE_COL, *[f"{c}_z" for c in columns]
    ).join(
        monthly_yoy.select(_MACRO_PROVENANCE_COL, *yoy_cols),
        on=_MACRO_PROVENANCE_COL,
        how="left",
    )

    n_missing_yoy = derived.select(
        pl.sum_horizontal([pl.col(c).is_null().sum() for c in yoy_cols])
    ).item()
    if n_missing_yoy > 0:
        logger.info(
            "  Nota: %s valores YoY nulos (primeros 12 meses de historia "
            "macro, sin mes de referencia interanual).",
            f"{n_missing_yoy:,}",
        )

    return derived.drop(_MACRO_PROVENANCE_COL)


# ─── Transformación por tienda ────────────────────────────────────────────────


def build_store_features(
    store_id: str,
    macro_derived: pl.DataFrame,
    source_dir: Path = FEATURE_STORE_DIR,
) -> pl.DataFrame:
    """Construye `features_final` de una tienda, con TODOS sus años a la vez.

    Leer la tienda completa (en vez de año por año) es la precondición que
    hace exactos los lags y rolling de `sales_lag_365` y compañía: ver el
    docstring del módulo. `assert_series_ordered` no se supone —se verifica—
    justo antes de aplicar `causal_expr`, porque `shift`/`rolling_*` operan
    sobre el ORDEN DE FILAS, no sobre `date`.

    Args:
        store_id: identificador de tienda.
        macro_derived: frame diario de `build_macro_derived` (calculado una
            sola vez fuera del bucle de tiendas).
        source_dir: raíz del feature store base (S1) a consumir.

    Returns:
        DataFrame con las columnas base de S1 más las derivadas de S2, en
        un orden todavía sin fijar al contrato (lo fija `build_features` con
        `.select(output_columns)`).

    Raises:
        CausalityError: si la tienda no viene ordenada por serie y día.
        RuntimeError: si el join con `macro_derived` altera el número de
            filas (indicaría que `macro_derived` no cubre alguna fecha del
            feature store base).
    """
    frame = (
        load_feature_store(stores=[store_id], base_dir=source_dir)
        .sort([*SERIES_KEYS, "d"])
        .collect()
    )
    assert_series_ordered(frame)

    out = (
        frame.lazy()
        .with_columns([causal_expr(spec) for spec in SALES_SPECS])
        .with_columns(calendar_exprs())
        .with_columns(flag_exprs())
        # INNER join: si `macro_derived` no cubriera alguna fecha del store,
        # esa fila quedaría descartada en silencio. Se verifica explícitamente
        # abajo (igual que `build_feature_store.build_store_frame` hace con
        # el join macro de S1) en vez de suponer que el rango coincide.
        .join(macro_derived.lazy(), on="date", how="inner")
        .collect()
    )
    if out.height != frame.height:
        raise RuntimeError(
            f"El join con la macro derivada alteró el número de filas de "
            f"'{store_id}': {frame.height:,} -> {out.height:,}. "
            "`macro_derived` debe cubrir TODAS las fechas del feature store "
            "base."
        )
    return out


# ─── Escritura ────────────────────────────────────────────────────────────────


def write_store_partitions(frame: pl.DataFrame, store_id: str, out_dir: Path) -> int:
    """Re-particiona por año y escribe el `features_final` de una tienda.

    Idéntico en forma a `build_feature_store.write_store_partitions`: el
    frame ya se calculó completo (todos los años a la vez, ver docstring del
    módulo) y aquí solo se reparte de vuelta en la estructura de disco
    `year=YYYY/store_id=XX/part-0.parquet` que consumen S3–S6.
    """
    written = 0
    for key, part in frame.partition_by("year", as_dict=True).items():
        year = key[0] if isinstance(key, tuple) else key
        target = out_dir / f"year={year}" / f"store_id={store_id}"
        target.mkdir(parents=True, exist_ok=True)
        part.write_parquet(
            target / "part-0.parquet", compression="snappy", statistics=True
        )
        written += 1
    return written


# ─── Pipeline completo ────────────────────────────────────────────────────────


def build_features(
    out_dir: Path = FEATURES_FINAL_DIR,
    source_dir: Path = FEATURE_STORE_DIR,
    force: bool = False,
    expect_full: bool | None = None,
) -> bool:
    """Construye la capa gold `features_final` completa, tienda por tienda.

    Args:
        out_dir: destino del Parquet particionado.
        source_dir: raíz del feature store base (S1) a consumir.
        force: reconstruye aunque el destino ya sea válido.
        expect_full: exige el conteo exacto del M5. Por defecto se deduce de
            que la fuente sea el feature store completo.

    Returns:
        True si el destino quedó en estado íntegro (`verify_integrity`).
    """
    if expect_full is None:
        expect_full = source_dir == FEATURE_STORE_DIR

    if out_dir.exists() and not force:
        if verify_integrity(out_dir, source_dir, expect_full=expect_full):
            logger.info("features_final ya existe y es íntegro — omitiendo.")
            return True
        logger.warning(
            "features_final existe pero no pasa la verificación — rehaciendo."
        )

    stores = sorted(
        {p.name.split("=")[1] for p in source_dir.glob("year=*/store_id=*")}
    )
    if not stores:
        logger.error(
            "No hay particiones en %s. Ejecutar antes: make feature-store",
            source_dir,
        )
        return False

    base_names = load_feature_store(base_dir=source_dir).collect_schema().names()
    fred_cols, census_cols = _split_macro_columns(base_names)
    schema = features_final_schema(fred_columns=fred_cols, census_columns=census_cols)
    output_columns = list(schema.columns)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Calculando la capa macro derivada (z-score + YoY)...")
    macro_derived = build_macro_derived(source_dir)

    started = time.perf_counter()
    logger.info(
        "Construyendo features_final de %d tienda(s) → %s", len(stores), out_dir
    )

    total_rows = 0
    for i, store_id in enumerate(stores, start=1):
        store_started = time.perf_counter()
        frame = build_store_features(store_id, macro_derived, source_dir).select(
            output_columns
        )
        validate(frame, schema, f"features_final/{store_id}", sample=_VALIDATION_SAMPLE)
        files = write_store_partitions(frame, store_id, out_dir)
        total_rows += frame.height
        logger.info(
            "  [%d/%d] %s → %s filas en %d archivos (%.1f s)",
            i,
            len(stores),
            store_id,
            f"{frame.height:,}",
            files,
            time.perf_counter() - store_started,
        )

    elapsed = time.perf_counter() - started
    logger.info(
        "features_final completado: %s filas × %d columnas en %.1f s (%.1f min).",
        f"{total_rows:,}",
        len(output_columns),
        elapsed,
        elapsed / 60,
    )
    return verify_integrity(out_dir, source_dir, expect_full=expect_full)


# ─── Verificación (sobre el Parquet ya escrito) ───────────────────────────────


def _numpy_stat(spec: FeatureSpec, window: np.ndarray) -> float:
    """Recalcula a mano, con numpy, el estadístico rolling declarado por `spec`.

    Es una implementación DELIBERADAMENTE independiente de `causal_expr`:
    slicing explícito de numpy en vez de `rolling_*` de polars. Coincidir en
    muchas muestras descarta un off-by-one sistemático en cualquiera de las
    dos implementaciones.
    """
    if spec.window == 1:
        return float(window[-1])
    if spec.stat == "mean":
        return float(window.mean())
    if spec.stat == "std":
        return float(window.std(ddof=1))
    if spec.stat == "q25":
        return float(np.quantile(window, 0.25))
    if spec.stat == "q75":
        return float(np.quantile(window, 0.75))
    raise ValueError(f"Estadístico no soportado en la verificación V2: {spec.stat!r}")


def _verify_null_count_invariant(lazy: pl.LazyFrame) -> bool:
    """(V1) `null_count(feature) == n_series * spec.warmup`, para las 29 de sales.

    Es el invariante MÁS BARATO y más discriminante disponible: como todas
    las series tienen los 1.941 días completos, un off-by-one en cualquier
    `shift` desplaza el conteo en exactamente `n_series`, y Parquet ya
    guarda `null_count` en los metadatos de cada column chunk.
    """
    n_series = lazy.select(pl.struct(SERIES_KEYS).n_unique()).collect().item()
    null_counts = (
        lazy.select(
            [pl.col(spec.name).is_null().sum().alias(spec.name) for spec in SALES_SPECS]
        )
        .collect()
        .row(0, named=True)
    )

    ok = True
    for spec in SALES_SPECS:
        expected = n_series * spec.warmup
        actual = null_counts[spec.name]
        if actual != expected:
            logger.error(
                "  ✗ V1: '%s' tiene %s nulos, se esperaban exactamente %s "
                "(%d series × warmup=%d)",
                spec.name,
                f"{actual:,}",
                f"{expected:,}",
                n_series,
                spec.warmup,
            )
            ok = False
    if ok:
        logger.info(
            "  ✓ V1: conteo de nulos exacto en las %d features causales de "
            "sales (n_series × warmup)",
            len(SALES_SPECS),
        )
    return ok


def _verify_numpy_recomputation(
    out_dir: Path,
    source_dir: Path,
    files: list[Path],
    n_samples: int = _V2_N_SAMPLES,
    seed: int = RANDOM_SEED,
) -> bool:
    """(V2) Recomputa N muestras (serie, feature, día) con numpy puro.

    Lee el historial CRUDO de `sales` desde `feature_store/` —otro artefacto,
    producido por S1, no por este módulo— y recalcula el valor con un slice
    de numpy escrito a mano, comparándolo contra lo que quedó escrito en
    `features_final`. Slicing de numpy y `rolling_*` de polars son dos
    implementaciones genuinamente distintas del mismo estadístico; coincidir
    en `n_samples` puntos descarta un off-by-one sistemático que ninguna
    verificación estructural vería.
    """
    stores = sorted({p.parent.name.split("=")[1] for p in files})
    if not stores:
        logger.error("  ✗ V2: no hay tiendas sobre las que muestrear")
        return False

    all_series = (
        load_feature_store(stores=stores, base_dir=source_dir)
        .select(*SERIES_KEYS)
        .unique()
        .collect()
    )
    n_series = all_series.height
    if n_series == 0:
        logger.error("  ✗ V2: no se encontraron series en el feature store base")
        return False

    rng = np.random.default_rng(seed)
    series_idx = rng.integers(0, n_series, size=n_samples)
    spec_idx = rng.integers(0, len(SALES_SPECS), size=n_samples)

    samples: list[tuple[str, str, FeatureSpec, int]] = []
    for i in range(n_samples):
        item_id, store_id = all_series.row(int(series_idx[i]))
        spec = SALES_SPECS[int(spec_idx[i])]
        pos = int(rng.integers(spec.warmup, M5_SALES_LAST_D))
        samples.append((store_id, item_id, spec, pos))

    base_cache: dict[str, pl.DataFrame] = {}
    final_cache: dict[str, pl.DataFrame] = {}
    mismatches = 0

    for store_id, item_id, spec, pos in samples:
        if store_id not in base_cache:
            base_cache[store_id] = (
                load_feature_store(stores=[store_id], base_dir=source_dir)
                .select(*SERIES_KEYS, "d", "sales")
                .sort([*SERIES_KEYS, "d"])
                .collect()
            )
        if store_id not in final_cache:
            final_cache[store_id] = (
                load_features_final(stores=[store_id], base_dir=out_dir)
                .select(*SERIES_KEYS, "d", *[s.name for s in SALES_SPECS])
                .sort([*SERIES_KEYS, "d"])
                .collect()
            )

        y = (
            base_cache[store_id]
            .filter(pl.col("item_id") == item_id)["sales"]
            .to_numpy()
        )
        window = y[pos - spec.offset - spec.window + 1 : pos - spec.offset + 1]
        expected = _numpy_stat(spec, window)

        actual = final_cache[store_id].filter(pl.col("item_id") == item_id)[spec.name][
            pos
        ]
        if actual is None or not np.isclose(
            float(actual), expected, rtol=_NUMPY_RTOL, atol=_NUMPY_ATOL
        ):
            mismatches += 1
            logger.error(
                "  ✗ V2: %s en %s/%s día %d: escrito=%s, recomputado con " "numpy=%s",
                spec.name,
                store_id,
                item_id,
                pos + 1,
                actual,
                expected,
            )

    if mismatches:
        logger.error("  ✗ V2: %d/%d muestras no coinciden", mismatches, n_samples)
        return False
    logger.info(
        "  ✓ V2: %d muestras recomputadas con numpy coinciden con el artefacto",
        n_samples,
    )
    return True


def _verify_causal_bound_on_disk(lazy: pl.LazyFrame) -> bool:
    """(V3) `sales_lag_k(t) == sales(t-k)`, re-desplazando la propia columna.

    Se recalcula re-desplazando `sales` DEL PROPIO ARTEFACTO YA ESCRITO
    (`.over(SERIES_KEYS)`, después del re-particionado por año), no del
    feature store base: revalida la garantía causal en el punto exacto
    donde vive el riesgo (el Parquet que van a leer S3–S6), no en el paso
    intermedio del pipeline que la produjo.
    """
    pure_lags = [spec for spec in SALES_SPECS if spec.window == 1]
    ordered = lazy.sort([*SERIES_KEYS, "d"])
    checks = (
        ordered.select(
            [
                pl.col("sales")
                .shift(spec.offset)
                .over(SERIES_KEYS)
                .eq_missing(pl.col(spec.name))
                .all()
                .alias(spec.name)
                for spec in pure_lags
            ]
        )
        .collect()
        .row(0, named=True)
    )

    ok = True
    for spec in pure_lags:
        if not checks[spec.name]:
            logger.error(
                "  ✗ V3: '%s' no coincide con sales(t-%d) re-desplazada sobre "
                "el artefacto escrito",
                spec.name,
                spec.offset,
            )
            ok = False

    look_ahead = (
        lazy.select(
            (pl.col(_MACRO_PROVENANCE_COL) >= pl.col("date").dt.month_start())
            .sum()
            .alias("n")
        )
        .collect()
        .item()
    )
    if look_ahead > 0:
        logger.error(
            "  ✗ V3: %s filas con look-ahead bias (R07) tras el "
            "re-particionado por año",
            f"{look_ahead:,}",
        )
        ok = False

    if ok:
        logger.info(
            "  ✓ V3: %d lags puros reproducen sales(t-k) y R07 se sostiene "
            "tras el re-particionado por año",
            len(pure_lags),
        )
    return ok


def _verify_zscore_reproducibility(lazy: pl.LazyFrame) -> bool:
    """Verifica que las columnas `{col}_z` sean recomputables.

    Se recomputan desde la columna macro cruda y el escalador persistido
    (`MACRO_SCALER_PATH`).
    """
    try:
        stats = load_scaler()
    except FileNotFoundError as exc:
        logger.error("  ✗ no se pudo cargar el escalador macro: %s", exc)
        return False

    names = lazy.collect_schema().names()
    cols = [c for c in stats["columns"] if c in names and f"{c}_z" in names]
    if not cols:
        logger.error(
            "  ✗ ninguna columna macro del escalador está presente en el artefacto"
        )
        return False

    diffs = (
        lazy.select(
            [
                (
                    (pl.col(c) - stats["columns"][c]["mean"])
                    / stats["columns"][c]["std"]
                    - pl.col(f"{c}_z")
                )
                .abs()
                .max()
                .alias(c)
                for c in cols
            ]
        )
        .collect()
        .row(0, named=True)
    )

    ok = True
    for c in cols:
        diff = diffs[c]
        if diff is not None and diff > _ZSCORE_TOLERANCE:
            logger.error(
                "  ✗ '%s_z' no es recomputable desde '%s' y el escalador "
                "(diferencia máxima %.6f)",
                c,
                c,
                diff,
            )
            ok = False
    if ok:
        logger.info(
            "  ✓ %d columnas '_z' recomputables desde el escalador persistido",
            len(cols),
        )
    return ok


def verify_integrity(
    out_dir: Path = FEATURES_FINAL_DIR,
    source_dir: Path = FEATURE_STORE_DIR,
    expect_full: bool = True,
) -> bool:
    """Verifica `features_final` sobre el Parquet YA ESCRITO en disco.

    Ninguno de los mecanismos siguientes confía en el código que generó el
    artefacto — todos releen el Parquet particionado por año:

        (V1) Invariante EXACTO de nulos: `null_count == n_series * warmup`
             para las 29 features de `sales` (ver
             `_verify_null_count_invariant`).
        (V2) Recomputación independiente con numpy sobre una muestra de
             `RANDOM_SEED`-reproducible de (serie, feature, día), leyendo el
             historial crudo desde `feature_store/` (ver
             `_verify_numpy_recomputation`).
        (V3) Cota de causalidad sobre disco: `sales_lag_k(t) == sales(t-k)`
             re-desplazando la propia columna `sales` del artefacto ya
             re-particionado, más la revalidación de R07 (ver
             `_verify_causal_bound_on_disk`).

    Más las comprobaciones estructurales: existencia de particiones, conteo
    exacto de filas (igual al feature store base y, si `expect_full`, igual
    al M5 completo), composición `(item_id, store_id, d)` idéntica a la del
    feature store base, contrato pandera (`features_final_schema`,
    `strict=True`, muestreado) y reproducibilidad de las columnas `{col}_z`
    desde el escalador persistido.

    Args:
        out_dir: raíz de `features_final`.
        source_dir: raíz del feature store base (S1), usado como referencia
            de comparación (conteo, composición, historial crudo de V2).
        expect_full: exige el conteo exacto del M5 completo.

    Returns:
        True si el artefacto es utilizable por S3–S6.
    """
    if not out_dir.exists():
        logger.error("No existe %s", out_dir)
        return False

    files = sorted(out_dir.glob("year=*/store_id=*/*.parquet"))
    if not files:
        logger.error("No hay archivos Parquet bajo %s", out_dir)
        return False

    source_files = sorted(source_dir.glob("year=*/store_id=*/*.parquet"))
    if not source_files:
        logger.error("No hay feature store base en %s con el que comparar.", source_dir)
        return False

    lazy = pl.scan_parquet(files, hive_partitioning=False)
    base_lazy = pl.scan_parquet(source_files, hive_partitioning=False)
    names = lazy.collect_schema().names()
    fred_cols, census_cols = _split_macro_columns(names)

    ok = True

    # ── Conteo de filas ──
    final_rows = lazy.select(pl.len()).collect().item()
    base_rows = base_lazy.select(pl.len()).collect().item()
    if final_rows != base_rows:
        logger.error(
            "  ✗ %s filas en features_final vs %s en el feature store base "
            "(el pipeline de features perdió o duplicó filas)",
            f"{final_rows:,}",
            f"{base_rows:,}",
        )
        ok = False
    else:
        logger.info(
            "  ✓ conteo de filas coincide con el feature store base (%s)",
            f"{final_rows:,}",
        )

    if expect_full:
        expected = M5_N_SERIES * M5_SALES_LAST_D
        if final_rows != expected:
            logger.error(
                "  ✗ %s filas, se esperaban %s (conteo completo del M5)",
                f"{final_rows:,}",
                f"{expected:,}",
            )
            ok = False

    # ── Composición (item_id, store_id, d) idéntica a la capa base ──
    base_keys = base_lazy.select(*SERIES_KEYS, "d")
    final_keys = lazy.select(*SERIES_KEYS, "d")
    missing_in_final = (
        base_keys.join(final_keys, on=[*SERIES_KEYS, "d"], how="anti")
        .select(pl.len())
        .collect()
        .item()
    )
    extra_in_final = (
        final_keys.join(base_keys, on=[*SERIES_KEYS, "d"], how="anti")
        .select(pl.len())
        .collect()
        .item()
    )
    if missing_in_final > 0 or extra_in_final > 0:
        logger.error(
            "  ✗ composición (item_id, store_id, d) distinta de la capa base: "
            "%s fila(s) faltan, %s fila(s) sobran",
            f"{missing_in_final:,}",
            f"{extra_in_final:,}",
        )
        ok = False
    else:
        logger.info("  ✓ composición (item_id, store_id, d) idéntica a la capa base")

    # ── Contrato pandera (strict=True, muestreado) ──
    schema = features_final_schema(fred_columns=fred_cols, census_columns=census_cols)
    try:
        validate(lazy, schema, "features_final", sample=_VALIDATION_SAMPLE)
    except SchemaValidationError as exc:
        logger.error("  ✗ el artefacto incumple su contrato: %s", exc)
        ok = False

    # ── V1, V2, V3 ──
    if not _verify_null_count_invariant(lazy):
        ok = False
    if not _verify_numpy_recomputation(out_dir, source_dir, files):
        ok = False
    if not _verify_causal_bound_on_disk(lazy):
        ok = False
    if not _verify_zscore_reproducibility(lazy):
        ok = False

    if ok:
        logger.info(
            "  ✓ features_final íntegro: %s filas × %d columnas",
            f"{final_rows:,}",
            len(names),
        )
    return ok


# ─── Lectura ──────────────────────────────────────────────────────────────────


def load_features_final(
    years: list[int] | None = None,
    stores: list[str] | None = None,
    base_dir: Path = FEATURES_FINAL_DIR,
) -> pl.LazyFrame:
    """Punto de entrada de lectura de `features_final` para los Sprints S3–S6.

    Firma idéntica a `build_feature_store.load_feature_store`, a propósito:
    ambos son el mismo patrón de acceso (particionado `year=YYYY/
    store_id=XX/`) sobre dos capas distintas del pipeline, y mantener la
    firma idéntica permite a S3–S6 intercambiar una fuente por otra sin
    tocar el resto del código de carga.

    Args:
        years: años a leer. None = todos.
        stores: tiendas a leer. None = todas.
        base_dir: raíz de `features_final`.

    Returns:
        LazyFrame conforme a `features_final_schema`.

    Example:
        >>> train = load_features_final(years=[2011, 2012, 2013, 2014])
        >>> train.select(pl.len()).collect().item()
    """
    year_glob = [f"year={y}" for y in years] if years else ["year=*"]
    store_glob = [f"store_id={s}" for s in stores] if stores else ["store_id=*"]

    paths: list[Path] = []
    for yg in year_glob:
        for sg in store_glob:
            paths.extend(base_dir.glob(f"{yg}/{sg}/*.parquet"))

    if not paths:
        raise FileNotFoundError(
            f"Ninguna partición coincide en {base_dir} (years={years}, "
            f"stores={stores}). ¿Se ejecutó `make features`?"
        )
    return pl.scan_parquet(sorted(paths), hive_partitioning=False)


def print_summary(out_dir: Path = FEATURES_FINAL_DIR) -> None:
    """Imprime tamaño en disco, particiones y composición de columnas."""
    if not out_dir.exists():
        print(f"  {out_dir} no existe.")
        return

    files = sorted(out_dir.glob("year=*/store_id=*/*.parquet"))
    if not files:
        print(f"  {out_dir} no contiene particiones.")
        return

    names = pl.scan_parquet(files[0], hive_partitioning=False).collect_schema().names()
    # Solo las macro CRUDAS: contar por prefijo sobre las 132 columnas incluiría
    # también las derivadas `_z` y `_yoy`, y el resumen reportaría 60 columnas
    # FRED dentro de un bloque base de 42.
    fred_raw, census_raw = _split_macro_columns(names)
    n_fred, n_census = len(fred_raw), len(census_raw)
    n_sales = sum(1 for spec in SALES_SPECS if spec.name in names)
    n_calendar = sum(1 for spec in CALENDAR_SPECS if spec.name in names)
    n_flags = sum(1 for spec in FLAG_SPECS if spec.name in names)
    n_macro_derived = sum(1 for c in names if c.endswith("_z") or c.endswith("_yoy"))
    n_base = len(names) - n_sales - n_calendar - n_flags - n_macro_derived
    total_mb = sum(f.stat().st_size for f in files) / 1024**2

    print(f"\n  {out_dir}")
    print(f"  {'─' * 58}")
    print(f"  Archivos Parquet     : {len(files)}")
    print(f"  Tamaño en disco      : {total_mb:,.1f} MB")
    print(f"  Columnas             : {len(names)}")
    print(
        f"    base (S1)          : {n_base} (incl. {n_fred} FRED + {n_census} Census)"
    )
    print(f"    sales causales     : {n_sales}")
    print(f"    calendario         : {n_calendar}")
    print(f"    banderas de régimen: {n_flags}")
    print(f"    macro derivada     : {n_macro_derived}")
    print()


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """Punto de entrada de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Construye la capa gold de features derivadas (Sprint S2)."
    )
    parser.add_argument(
        "--check-only", action="store_true", help="solo verifica el artefacto existente"
    )
    parser.add_argument(
        "--force", action="store_true", help="reconstruye aunque ya exista"
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="construye el subset de desarrollo desde feature_store_dev (FOODS_3)",
    )
    args = parser.parse_args()

    out_dir = FEATURES_FINAL_DEV_DIR if args.dev else FEATURES_FINAL_DIR
    source_dir = FEATURE_STORE_DEV_DIR if args.dev else FEATURE_STORE_DIR

    if args.check_only:
        ok = verify_integrity(out_dir, source_dir, expect_full=not args.dev)
        print_summary(out_dir)
        sys.exit(0 if ok else 1)

    ok = build_features(out_dir=out_dir, source_dir=source_dir, force=args.force)
    print_summary(out_dir)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/→/─ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
