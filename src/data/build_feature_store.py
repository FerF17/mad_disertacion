"""
Construcción de la capa base del Feature Store (Sprint S1).

Une las tres fuentes procesadas en un único artefacto particionado:

    m5_long/            ventas SKU × día + calendario + precio
    fred_daily.parquet  20 indicadores macro alineados con rezago
    census_retail_daily ventas minoristas del Census (o su espejo FRED)
        ↓
    feature_store/year=YYYY/store_id=XX/part-0.parquet

Qué NO hace este módulo
-----------------------
No calcula features derivados. Los lags, rolling stats y features de
calendario del §4.3 del plan pertenecen al Sprint S2 y se construyen sobre
este artefacto. La separación es deliberada: el contrato `feature_store_schema`
declara `strict=True`, de modo que si el feature engineering intentara escribir
sus columnas en esta capa la validación fallaría. Así la capa base permanece
reproducible con independencia de cómo evolucione la ingeniería de features.

Lo único que sí deriva es `snap`: la resolución de `snap_CA`/`snap_TX`/`snap_WI`
según el `state_id` de cada fila. Es una operación relacional pura — elegir la
columna correcta de una tabla de dimensiones — y no una decisión de modelado.

Estrategia de memoria
---------------------
Igual que en `etl_m5`, el join se hace tienda por tienda. Materializar las
59,2 M de filas con 21 columnas macro adicionales superaría la RAM de una
máquina de desarrollo; procesando por tienda el pico queda acotado a ~5,9 M
filas. Las columnas macro son constantes dentro de cada día, por lo que el
codificado RLE de Parquet las comprime casi por completo pese a la redundancia
aparente de repetirlas en cada SKU.

Uso desde CLI:
    python src/data/build_feature_store.py               # store completo
    python src/data/build_feature_store.py --dev         # solo FOODS_3
    python src/data/build_feature_store.py --check-only  # verifica
    python src/data/build_feature_store.py --force       # reconstruye
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import polars as pl

from src.config import (
    CENSUS_COLUMN_PREFIX,
    CENSUS_DAILY_PATH,
    FEATURE_STORE_DEV_DIR,
    FEATURE_STORE_DIR,
    FRED_COLUMN_PREFIX,
    FRED_DAILY_PATH,
    M5_LONG_DEV_DIR,
    M5_LONG_DIR,
    M5_N_SERIES,
    M5_SALES_LAST_D,
    M5_STATES,
)
from src.data.etl_m5 import load_m5_long
from src.data.schemas import feature_store_schema, validate

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ──────────────────────────────────────────────────────────────
FRED_PROVENANCE_COL = f"{FRED_COLUMN_PREFIX}source_month"
CENSUS_PROVENANCE_COL = f"{CENSUS_COLUMN_PREFIX}source_month"
MACRO_PROVENANCE_COL = "macro_source_month"

_VALIDATION_SAMPLE = 50_000


class MacroAlignmentMismatch(RuntimeError):
    """Las fuentes macro no comparten el mismo rezago temporal."""


# ─── Carga de la capa macro ───────────────────────────────────────────────────


def _read_daily_macro(path: Path, provenance_col: str) -> pl.DataFrame:
    """Lee una capa macro diaria y la convierte a polars con tipos compactos.

    Args:
        path: Parquet de la capa diaria (índice = fecha).
        provenance_col: nombre de su columna de procedencia.

    Returns:
        DataFrame polars con `date` (Date), indicadores Float32 y la columna
        de procedencia como Date.
    """
    frame = pd.read_parquet(path).reset_index()
    frame = frame.rename(columns={frame.columns[0]: "date"})

    indicators = [c for c in frame.columns if c not in {"date", provenance_col}]
    return pl.from_pandas(frame).with_columns(
        pl.col("date").cast(pl.Date),
        pl.col(provenance_col).cast(pl.Date),
        *[pl.col(c).cast(pl.Float32) for c in indicators],
    )


def load_macro_layer() -> tuple[pl.DataFrame, list[str], list[str]]:
    """Combina FRED y Census en una única tabla diaria de covariables macro.

    Ambas fuentes se alinean con la misma función y el mismo rezago, por lo
    que sus columnas de procedencia deben coincidir día a día. Se verifica en
    lugar de suponerlo: una divergencia significaría que una de las dos capas
    se generó con otro `lag_months` y que el feature store mezclaría dos
    criterios anti look-ahead distintos.

    Returns:
        Tupla (tabla macro diaria, columnas FRED, columnas Census).

    Raises:
        FileNotFoundError: si falta alguna de las dos capas procesadas.
        MacroAlignmentMismatch: si los rezagos no coinciden.
    """
    for path, target in (
        (FRED_DAILY_PATH, "make etl-fred-daily"),
        (CENSUS_DAILY_PATH, "make etl-census"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Falta {path}. Ejecutar antes: {target}")

    fred = _read_daily_macro(FRED_DAILY_PATH, FRED_PROVENANCE_COL)
    census = _read_daily_macro(CENSUS_DAILY_PATH, CENSUS_PROVENANCE_COL)

    fred_cols = [
        c
        for c in fred.columns
        if c.startswith(FRED_COLUMN_PREFIX) and c != FRED_PROVENANCE_COL
    ]
    census_cols = [
        c
        for c in census.columns
        if c.startswith(CENSUS_COLUMN_PREFIX) and c != CENSUS_PROVENANCE_COL
    ]

    macro = fred.join(census, on="date", how="inner")

    mismatches = macro.filter(
        pl.col(FRED_PROVENANCE_COL) != pl.col(CENSUS_PROVENANCE_COL)
    )
    if mismatches.height > 0:
        first = mismatches.row(0, named=True)
        raise MacroAlignmentMismatch(
            f"{mismatches.height} día(s) con rezagos distintos entre FRED y "
            f"Census. Primer caso: {first['date']} → FRED "
            f"{first[FRED_PROVENANCE_COL]} vs Census {first[CENSUS_PROVENANCE_COL]}. "
            "Reconstruir ambas capas con el mismo lag_months."
        )

    macro = macro.rename({FRED_PROVENANCE_COL: MACRO_PROVENANCE_COL}).drop(
        CENSUS_PROVENANCE_COL
    )
    logger.info(
        "Capa macro: %d días | %d indicadores FRED | %d del Census",
        macro.height,
        len(fred_cols),
        len(census_cols),
    )
    return macro, fred_cols, census_cols


# ─── Transformación ───────────────────────────────────────────────────────────


def resolve_snap() -> pl.Expr:
    """Colapsa las tres banderas SNAP en la que corresponde al estado de la fila.

    El calendario M5 publica una bandera por estado para todos los días; solo
    la del estado de la tienda es relevante para esa serie. Es una resolución
    relacional, no un feature aprendido, por lo que pertenece a esta capa.
    """
    expr = pl.when(pl.col("state_id") == M5_STATES[0]).then(
        pl.col(f"snap_{M5_STATES[0]}")
    )
    for state in M5_STATES[1:-1]:
        expr = expr.when(pl.col("state_id") == state).then(pl.col(f"snap_{state}"))
    return expr.otherwise(pl.col(f"snap_{M5_STATES[-1]}")).cast(pl.Int8).alias("snap")


def build_store_frame(
    store_id: str,
    macro: pl.DataFrame,
    output_columns: list[str],
    source_dir: Path,
) -> pl.DataFrame:
    """Construye el feature store de una tienda.

    Args:
        store_id: identificador de tienda.
        macro: tabla macro diaria de `load_macro_layer`.
        output_columns: orden de columnas exigido por el contrato.
        source_dir: raíz del `m5_long` a consumir.

    Returns:
        DataFrame conforme a `feature_store_schema`.
    """
    sales = load_m5_long(stores=[store_id], base_dir=source_dir)
    return (
        sales.with_columns(resolve_snap())
        .drop([f"snap_{state}" for state in M5_STATES])
        # INNER join: si un día del M5 no tuviera contraparte macro quedaría
        # con covariables nulas y el modelo entrenaría sobre filas mudas. El
        # rango macro cubre todo el M5, así que en la práctica no descarta
        # nada; verify_integrity comprueba que el conteo de filas se conserva.
        .join(macro.lazy(), on="date", how="inner")
        .select(output_columns)
        .collect()
    )


# ─── Escritura ────────────────────────────────────────────────────────────────


def write_store_partitions(frame: pl.DataFrame, store_id: str, out_dir: Path) -> int:
    """Escribe el feature store de una tienda repartido por año."""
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


def build_feature_store(
    out_dir: Path = FEATURE_STORE_DIR,
    source_dir: Path = M5_LONG_DIR,
    force: bool = False,
    expect_full: bool | None = None,
) -> bool:
    """Construye el feature store base completo.

    Args:
        out_dir: destino del Parquet particionado.
        source_dir: raíz del `m5_long` a consumir.
        force: reconstruye aunque el destino ya sea válido.
        expect_full: exige el conteo exacto del M5. Por defecto se deduce de
            que la fuente sea el `m5_long` completo.

    Returns:
        True si el destino quedó en estado válido.
    """
    if expect_full is None:
        expect_full = source_dir == M5_LONG_DIR

    if out_dir.exists() and not force:
        if verify_integrity(out_dir, expect_full=expect_full):
            logger.info("feature_store ya existe y es íntegro — omitiendo.")
            return True
        logger.warning(
            "feature_store existe pero no pasa la verificación — rehaciendo."
        )

    macro, fred_cols, census_cols = load_macro_layer()
    schema = feature_store_schema(fred_columns=fred_cols, census_columns=census_cols)
    output_columns = list(schema.columns)

    stores = sorted(
        {p.name.split("=")[1] for p in source_dir.glob("year=*/store_id=*")}
    )
    if not stores:
        logger.error(
            "No hay particiones en %s. Ejecutar antes: make etl-m5", source_dir
        )
        return False

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    logger.info("Construyendo feature store de %d tienda(s) → %s", len(stores), out_dir)

    total_rows = 0
    for i, store_id in enumerate(stores, start=1):
        store_started = time.perf_counter()
        frame = build_store_frame(store_id, macro, output_columns, source_dir)
        validate(frame, schema, f"feature_store/{store_id}", sample=_VALIDATION_SAMPLE)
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
        "Feature store completado: %s filas × %d columnas en %.1f s (%.1f min).",
        f"{total_rows:,}",
        len(output_columns),
        elapsed,
        elapsed / 60,
    )
    return verify_integrity(out_dir, expect_full=expect_full)


# ─── Verificación y lectura ───────────────────────────────────────────────────


def verify_integrity(
    out_dir: Path = FEATURE_STORE_DIR, expect_full: bool = True
) -> bool:
    """Verifica el feature store sobre el artefacto ya escrito en disco.

    Comprueba cuatro cosas: que existan particiones, que el join macro no haya
    perdido filas, que las covariables macro no sean nulas, y que la columna
    de procedencia siga siendo anterior al mes de cada fecha. Lo último es la
    misma garantía de R07, revalidada después del join por si este la hubiera
    roto al desalinear las fechas.

    Args:
        out_dir: raíz del feature store.
        expect_full: exige el conteo exacto del M5 completo.

    Returns:
        True si el artefacto es utilizable por el Sprint S2.
    """
    if not out_dir.exists():
        logger.error("No existe %s", out_dir)
        return False

    files = sorted(out_dir.glob("year=*/store_id=*/*.parquet"))
    if not files:
        logger.error("No hay archivos Parquet bajo %s", out_dir)
        return False

    lazy = pl.scan_parquet(files, hive_partitioning=False)
    macro_cols = [
        c
        for c in lazy.collect_schema().names()
        if c.startswith((FRED_COLUMN_PREFIX, CENSUS_COLUMN_PREFIX))
    ]

    stats = lazy.select(
        pl.len().alias("rows"),
        pl.col("d").n_unique().alias("days"),
        pl.col("store_id").n_unique().alias("stores"),
        pl.col("snap").is_null().sum().alias("null_snap"),
        pl.sum_horizontal([pl.col(c).is_null().sum() for c in macro_cols]).alias(
            "null_macro"
        ),
        (pl.col(MACRO_PROVENANCE_COL) >= pl.col("date").dt.month_start())
        .sum()
        .alias("look_ahead"),
    ).collect()
    row = stats.to_dicts()[0]

    ok = True
    if row["look_ahead"] > 0:
        logger.error(
            "  ✗ %s filas con look-ahead bias tras el join macro", row["look_ahead"]
        )
        ok = False
    if row["null_macro"] > 0:
        logger.error(
            "  ✗ %s valores macro nulos: el join dejó filas sin covariables",
            f"{row['null_macro']:,}",
        )
        ok = False
    if row["null_snap"] > 0:
        logger.error("  ✗ %s filas con snap nulo", row["null_snap"])
        ok = False
    if row["days"] != M5_SALES_LAST_D:
        logger.error(
            "  ✗ %d días distintos, se esperaban %d", row["days"], M5_SALES_LAST_D
        )
        ok = False
    if expect_full:
        expected = M5_N_SERIES * M5_SALES_LAST_D
        if row["rows"] != expected:
            logger.error(
                "  ✗ %s filas, se esperaban %s (el join macro perdió filas)",
                f"{row['rows']:,}",
                f"{expected:,}",
            )
            ok = False

    if ok:
        logger.info(
            "  ✓ %s filas | %d tiendas × %d días | %d covariables macro | "
            "sin nulos ni look-ahead",
            f"{row['rows']:,}",
            row["stores"],
            row["days"],
            len(macro_cols),
        )
    return ok


def load_feature_store(
    years: list[int] | None = None,
    stores: list[str] | None = None,
    base_dir: Path = FEATURE_STORE_DIR,
) -> pl.LazyFrame:
    """Punto de entrada de lectura del feature store para los Sprints S2–S6.

    Args:
        years: años a leer. None = todos.
        stores: tiendas a leer. None = todas.
        base_dir: raíz del feature store.

    Returns:
        LazyFrame conforme a `feature_store_schema`.

    Example:
        >>> train = load_feature_store(years=[2011, 2012, 2013, 2014])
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
            f"stores={stores}). ¿Se ejecutó `make feature-store`?"
        )
    return pl.scan_parquet(sorted(paths), hive_partitioning=False)


def print_summary(out_dir: Path = FEATURE_STORE_DIR) -> None:
    """Imprime tamaño en disco, particiones y composición de columnas."""
    if not out_dir.exists():
        print(f"  {out_dir} no existe.")
        return

    files = sorted(out_dir.glob("year=*/store_id=*/*.parquet"))
    if not files:
        print(f"  {out_dir} no contiene particiones.")
        return

    schema_names = (
        pl.scan_parquet(files[0], hive_partitioning=False).collect_schema().names()
    )
    n_fred = sum(1 for c in schema_names if c.startswith(FRED_COLUMN_PREFIX))
    n_census = sum(1 for c in schema_names if c.startswith(CENSUS_COLUMN_PREFIX))
    total_mb = sum(f.stat().st_size for f in files) / 1024**2

    print(f"\n  {out_dir}")
    print(f"  {'─' * 58}")
    print(f"  Archivos Parquet : {len(files)}")
    print(f"  Tamaño en disco  : {total_mb:,.1f} MB")
    print(f"  Columnas         : {len(schema_names)}")
    print(f"    endógenas      : {len(schema_names) - n_fred - n_census}")
    print(f"    macro FRED     : {n_fred}")
    print(f"    macro Census   : {n_census}")
    print()


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """Punto de entrada de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Construye la capa base del Feature Store (M5 + macro)."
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
        help="construye el subset de desarrollo desde m5_long_dev (R06)",
    )
    args = parser.parse_args()

    out_dir = FEATURE_STORE_DEV_DIR if args.dev else FEATURE_STORE_DIR
    source_dir = M5_LONG_DEV_DIR if args.dev else M5_LONG_DIR

    if args.check_only:
        ok = verify_integrity(out_dir, expect_full=not args.dev)
        print_summary(out_dir)
        sys.exit(0 if ok else 1)

    ok = build_feature_store(out_dir=out_dir, source_dir=source_dir, force=args.force)
    print_summary(out_dir)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/→/─ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
