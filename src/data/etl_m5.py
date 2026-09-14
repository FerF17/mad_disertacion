"""
Pipeline ETL del M5 Walmart Dataset: formato wide → long particionado.

Transforma `sales_train_evaluation.csv` (30.490 filas × 1.941 columnas de día)
en una tabla long de 59.181.090 filas — una por SKU × día — enriquecida con el
calendario y el precio de venta semanal vigente. El resultado se escribe en
Parquet particionado bajo `data/processed/m5_long/`.

Estrategia de memoria
---------------------
El pivot completo no cabe cómodamente en RAM en una máquina de desarrollo, así
que el ETL procesa **una tienda a la vez** (3.049 ítems × 1.941 días ≈ 5,9 M
filas por tienda). Cada tienda se materializa, valida y escribe antes de pasar
a la siguiente, de modo que el pico de memoria es independiente del tamaño
total del dataset. El CSV se re-escanea por tienda: parsearlo diez veces cuesta
segundos y evita mantener 59 M de filas vivas.

Particionado
------------
    data/processed/m5_long/year=YYYY/store_id=XX/part-0.parquet

`year` permite leer solo el rango temporal de cada split (train/val/test) y
`store_id` habilita el subsetting por tienda de la contingencia R06. Las dos
columnas se conservan también DENTRO de los archivos y la lectura se hace con
`hive_partitioning=False`: así los tipos provienen del Parquet (year → Int16)
y no de la inferencia sobre los nombres de directorio (que daría Int64).

Uso desde CLI:
    python src/data/etl_m5.py                  # dataset completo
    python src/data/etl_m5.py --dev            # solo FOODS_3 (desarrollo)
    python src/data/etl_m5.py --check-only     # verifica sin reconstruir
    python src/data/etl_m5.py --force          # reconstruye desde cero
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

import polars as pl

from src.config import (
    DEV_SUBSET_DEPT,
    M5_LONG_DEV_DIR,
    M5_LONG_DIR,
    M5_N_SERIES,
    M5_SALES_LAST_D,
    RAW_M5_DIR,
)
from src.data.schemas import CALENDAR_SCHEMA, M5_LONG_SCHEMA, validate

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ──────────────────────────────────────────────────────────────
SALES_FILE = RAW_M5_DIR / "sales_train_evaluation.csv"
CALENDAR_FILE = RAW_M5_DIR / "calendar.csv"
PRICES_FILE = RAW_M5_DIR / "sell_prices.csv"

# sales_train_evaluation.csv trae d_1 … d_1941. Se usa este archivo y no
# sales_train_validation.csv (d_1 … d_1913) porque los 28 días adicionales
# caen dentro del test set definido en config (2016-01-01 en adelante).
DAY_COLUMNS: list[str] = [f"d_{i}" for i in range(1, M5_SALES_LAST_D + 1)]

# Forzar Int16 en el parseo evita que polars infiera Int64 para las 1.941
# columnas de día, lo que cuadruplicaría la memoria del scan.
_SALES_DTYPES: dict[str, pl.DataType] = {col: pl.Int16 for col in DAY_COLUMNS}

_ID_COLUMNS: list[str] = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]

# El orden de columnas se deriva del contrato, no se declara aparte: si el
# esquema cambia, el ETL sigue produciendo exactamente lo que aquél exige.
_OUTPUT_COLUMNS: list[str] = list(M5_LONG_SCHEMA.columns)

# Filas validadas por partición. Validar 5,9 M de filas por tienda costaría más
# que la propia transformación; una muestra de este tamaño detecta cualquier
# error sistemático de tipos o de join.
_VALIDATION_SAMPLE = 50_000


# ─── Carga de las fuentes ─────────────────────────────────────────────────────


def load_calendar() -> pl.DataFrame:
    """Carga y normaliza `calendar.csv`, validándolo contra su contrato.

    Convierte `d` de texto ("d_123") a entero y descarta `weekday`, cuyo
    contenido ya está en `wday` en forma numérica.

    Returns:
        Calendario de 1.969 días con tipos conformes a CALENDAR_SCHEMA.
    """
    calendar = pl.read_csv(CALENDAR_FILE).select(
        pl.col("date").str.to_date(),
        pl.col("wm_yr_wk").cast(pl.Int32),
        pl.col("wday").cast(pl.Int8),
        pl.col("month").cast(pl.Int8),
        pl.col("year").cast(pl.Int16),
        pl.col("d").str.slice(2).cast(pl.Int16),
        pl.col("event_name_1").cast(pl.String),
        pl.col("event_type_1").cast(pl.String),
        pl.col("event_name_2").cast(pl.String),
        pl.col("event_type_2").cast(pl.String),
        pl.col("snap_CA").cast(pl.Int8),
        pl.col("snap_TX").cast(pl.Int8),
        pl.col("snap_WI").cast(pl.Int8),
    )
    validate(calendar, CALENDAR_SCHEMA, "calendar")
    return calendar


def list_stores() -> list[str]:
    """Devuelve los identificadores de tienda presentes en el archivo de ventas."""
    stores = (
        pl.scan_csv(SALES_FILE, schema_overrides=_SALES_DTYPES)
        .select("store_id")
        .unique()
        .collect()
        .get_column("store_id")
        .sort()
        .to_list()
    )
    return list(stores)


def _scan_prices(store_id: str) -> pl.LazyFrame:
    """Precios semanales de una tienda, sin la columna `store_id`.

    Se descarta `store_id` porque el frame ya está filtrado por tienda y el
    join posterior se hace solo por `item_id` × `wm_yr_wk`.
    """
    return (
        pl.scan_csv(PRICES_FILE)
        .filter(pl.col("store_id") == store_id)
        .select(
            pl.col("item_id"),
            pl.col("wm_yr_wk").cast(pl.Int32),
            pl.col("sell_price").cast(pl.Float32),
        )
    )


# ─── Transformación ───────────────────────────────────────────────────────────


def build_store_frame(
    store_id: str,
    calendar: pl.DataFrame,
    depts: list[str] | None = None,
) -> pl.DataFrame:
    """Construye la tabla long de una tienda.

    Args:
        store_id: identificador de tienda (p. ej. "CA_1").
        calendar: calendario normalizado devuelto por `load_calendar`.
        depts: si se indica, restringe a esos departamentos (p. ej. ["FOODS_3"]).

    Returns:
        DataFrame conforme a M5_LONG_SCHEMA con las ventas de esa tienda.

    Note:
        El join con precios es LEFT deliberadamente: un ítem no tiene precio
        publicado antes de ser introducido en la tienda, y esos días deben
        conservarse con `sell_price` nulo. Un INNER join descartaría ~19% de
        las filas y truncaría el histórico de ventas cero, que es información
        legítima para el modelo.
    """
    sales = pl.scan_csv(SALES_FILE, schema_overrides=_SALES_DTYPES).filter(
        pl.col("store_id") == store_id
    )
    if depts:
        sales = sales.filter(pl.col("dept_id").is_in(depts))

    frame = (
        sales.unpivot(
            index=_ID_COLUMNS,
            on=DAY_COLUMNS,
            variable_name="d",
            value_name="sales",
        )
        # "d_123" → 123. El slice(2) descarta el prefijo "d_".
        .with_columns(pl.col("d").str.slice(2).cast(pl.Int16))
        .join(calendar.lazy(), on="d", how="left")
        .join(_scan_prices(store_id), on=["item_id", "wm_yr_wk"], how="left")
        .select(_OUTPUT_COLUMNS)
    )
    return frame.collect()


# ─── Escritura ────────────────────────────────────────────────────────────────


def write_store_partitions(frame: pl.DataFrame, store_id: str, out_dir: Path) -> int:
    """Escribe la tabla de una tienda repartida por año.

    Returns:
        Número de archivos Parquet escritos (uno por año presente).
    """
    written = 0
    for key, part in frame.partition_by("year", as_dict=True).items():
        year = key[0] if isinstance(key, tuple) else key
        target = out_dir / f"year={year}" / f"store_id={store_id}"
        target.mkdir(parents=True, exist_ok=True)
        part.write_parquet(
            target / "part-0.parquet",
            compression="snappy",
            statistics=True,
        )
        written += 1
    return written


def run_etl(
    out_dir: Path = M5_LONG_DIR,
    depts: list[str] | None = None,
    stores: list[str] | None = None,
    force: bool = False,
    expect_full: bool | None = None,
) -> bool:
    """Ejecuta el ETL completo M5 wide → long.

    Es idempotente: si el destino ya existe y supera la verificación de
    integridad, no reconstruye nada salvo que `force=True`.

    Args:
        out_dir: directorio raíz del Parquet particionado.
        depts: departamentos a incluir. None = todos.
        stores: tiendas a incluir. None = todas.
        force: reconstruye aunque el destino ya sea válido.
        expect_full: si el resultado debe cumplir el conteo exacto del M5
            (30.490 × 1.941). Por defecto se deduce de que no se haya pedido
            ningún subset. Se separa de `depts`/`stores` porque "construir
            todo lo que hay en la fuente" y "exigir el M5 completo" son
            afirmaciones distintas: sobre una fuente reducida la primera es
            cierta y la segunda no.

    Returns:
        True si el destino quedó en estado válido.
    """
    if expect_full is None:
        expect_full = depts is None and stores is None

    if out_dir.exists() and not force:
        if verify_integrity(out_dir, expect_full=expect_full):
            logger.info("m5_long ya existe y es íntegro — omitiendo reconstrucción.")
            return True
        logger.warning("m5_long existe pero no pasa la verificación — reconstruyendo.")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not SALES_FILE.exists():
        logger.error("No se encuentra %s. Ejecutar antes: make data-m5", SALES_FILE)
        return False

    started = time.perf_counter()
    calendar = load_calendar()
    targets = stores or list_stores()
    logger.info(
        "Transformando %d tienda(s)%s → %s",
        len(targets),
        f" (departamentos: {', '.join(depts)})" if depts else "",
        out_dir,
    )

    total_rows = 0
    for i, store_id in enumerate(targets, start=1):
        store_started = time.perf_counter()
        frame = build_store_frame(store_id, calendar, depts=depts)
        if frame.height == 0:
            logger.warning(
                "  [%d/%d] %s sin filas — omitida.", i, len(targets), store_id
            )
            continue
        validate(
            frame, M5_LONG_SCHEMA, f"m5_long/{store_id}", sample=_VALIDATION_SAMPLE
        )
        files = write_store_partitions(frame, store_id, out_dir)
        total_rows += frame.height
        logger.info(
            "  [%d/%d] %s → %s filas en %d archivos (%.1f s)",
            i,
            len(targets),
            store_id,
            f"{frame.height:,}",
            files,
            time.perf_counter() - store_started,
        )

    elapsed = time.perf_counter() - started
    logger.info(
        "ETL M5 completado: %s filas en %.1f s (%.1f min).",
        f"{total_rows:,}",
        elapsed,
        elapsed / 60,
    )
    return verify_integrity(out_dir, expect_full=expect_full)


# ─── Verificación y lectura ───────────────────────────────────────────────────


def verify_integrity(out_dir: Path = M5_LONG_DIR, expect_full: bool = True) -> bool:
    """Verifica que el Parquet particionado está completo y bien tipado.

    Args:
        out_dir: directorio raíz a verificar.
        expect_full: si True, exige el conteo exacto del dataset completo
            (30.490 series × 1.941 días). Se desactiva para los subsets.

    Returns:
        True si el artefacto es utilizable por los sprints siguientes.
    """
    if not out_dir.exists():
        logger.error("No existe %s", out_dir)
        return False

    files = sorted(out_dir.glob("year=*/store_id=*/*.parquet"))
    if not files:
        logger.error("No hay archivos Parquet bajo %s", out_dir)
        return False

    lazy = pl.scan_parquet(files, hive_partitioning=False)
    stats = lazy.select(
        pl.len().alias("rows"),
        pl.col("item_id").n_unique().alias("items"),
        pl.col("store_id").n_unique().alias("stores"),
        pl.col("d").n_unique().alias("days"),
        pl.col("sales").null_count().alias("null_sales"),
        pl.col("date").min().alias("date_min"),
        pl.col("date").max().alias("date_max"),
    ).collect()
    row = stats.to_dicts()[0]

    ok = True
    if row["null_sales"] > 0:
        logger.error(
            "  ✗ %s ventas nulas: un día sin venta debe ser 0 explícito",
            row["null_sales"],
        )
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
                "  ✗ %s filas, se esperaban %s", f"{row['rows']:,}", f"{expected:,}"
            )
            ok = False
        if row["stores"] != 10:
            logger.error("  ✗ %d tiendas, se esperaban 10", row["stores"])
            ok = False

    if ok:
        logger.info(
            "  ✓ %s filas | %d ítems × %d tiendas × %d días | %s → %s",
            f"{row['rows']:,}",
            row["items"],
            row["stores"],
            row["days"],
            row["date_min"],
            row["date_max"],
        )
    return ok


def load_m5_long(
    years: list[int] | None = None,
    stores: list[str] | None = None,
    base_dir: Path = M5_LONG_DIR,
) -> pl.LazyFrame:
    """Punto de entrada de lectura para los sprints S2–S5.

    Selecciona particiones por ruta en lugar de filtrar tras la lectura, de
    modo que los archivos descartados nunca se abren.

    Args:
        years: años a leer. None = todos.
        stores: tiendas a leer. None = todas.
        base_dir: raíz del Parquet particionado.

    Returns:
        LazyFrame con el esquema de M5_LONG_SCHEMA.

    Example:
        >>> test = load_m5_long(years=[2016], stores=["CA_1"])
        >>> test.select(pl.len()).collect().item()
    """
    year_glob = [f"year={y}" for y in years] if years else ["year=*"]
    store_glob = [f"store_id={s}" for s in stores] if stores else ["store_id=*"]

    paths: list[Path] = []
    for yg in year_glob:
        for sg in store_glob:
            paths.extend(base_dir.glob(f"{yg}/{sg}/*.parquet"))

    if not paths:
        raise FileNotFoundError(
            f"Ninguna partición coincide en {base_dir} "
            f"(years={years}, stores={stores}). ¿Se ejecutó `make etl-m5`?"
        )
    return pl.scan_parquet(sorted(paths), hive_partitioning=False)


def print_summary(out_dir: Path = M5_LONG_DIR) -> None:
    """Imprime el tamaño en disco y el reparto de particiones."""
    if not out_dir.exists():
        print(f"  {out_dir} no existe.")
        return

    files = sorted(out_dir.glob("year=*/store_id=*/*.parquet"))
    total_mb = sum(f.stat().st_size for f in files) / 1024**2
    print(f"\n  {out_dir}")
    print(f"  {'─' * 58}")
    print(f"  Archivos Parquet : {len(files)}")
    print(f"  Tamaño en disco  : {total_mb:,.1f} MB")

    by_year: dict[str, int] = {}
    for f in files:
        year = f.parent.parent.name.split("=")[1]
        by_year[year] = by_year.get(year, 0) + f.stat().st_size
    print(f"  {'─' * 58}")
    for year in sorted(by_year):
        print(f"  year={year}  {by_year[year] / 1024**2:>8,.1f} MB")
    print()


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """Punto de entrada de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="ETL del M5: formato wide → long particionado en Parquet."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="solo verifica la integridad del artefacto existente",
    )
    parser.add_argument(
        "--force", action="store_true", help="reconstruye aunque ya exista"
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help=f"construye solo {DEV_SUBSET_DEPT} en {M5_LONG_DEV_DIR.name}/ (R06)",
    )
    parser.add_argument(
        "--dept",
        action="append",
        metavar="DEPT_ID",
        help="restringe a un departamento; repetible",
    )
    parser.add_argument(
        "--stores",
        metavar="CA_1,TX_2",
        help="lista de tiendas separadas por coma",
    )
    args = parser.parse_args()

    out_dir = M5_LONG_DEV_DIR if args.dev else M5_LONG_DIR
    depts = args.dept or ([DEV_SUBSET_DEPT] if args.dev else None)
    stores = args.stores.split(",") if args.stores else None
    expect_full = depts is None and stores is None

    if args.check_only:
        ok = verify_integrity(out_dir, expect_full=expect_full)
        print_summary(out_dir)
        sys.exit(0 if ok else 1)

    ok = run_etl(out_dir=out_dir, depts=depts, stores=stores, force=args.force)
    print_summary(out_dir)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/→/─ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
