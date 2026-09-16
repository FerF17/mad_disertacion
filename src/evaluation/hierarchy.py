"""
Jerarquía oficial de 12 niveles del M5 (Sprint S3, Fase 1).

Este módulo es la ÚNICA fuente de verdad de la estructura jerárquica que
`src/evaluation/metrics.py` usa para el WRMSSE: los 12 niveles de agregación
oficiales de la competencia M5 (Makridakis, Spiliotis & Assimakopoulos,
2022), desde el total nacional (nivel 1) hasta la serie hoja ítem × tienda
(nivel 12). Ningún otro módulo debe redeclarar `LEVEL_KEYS` ni recalcular a
mano cuántas series tiene cada nivel — un desacuerdo ahí invalidaría
silenciosamente cualquier WRMSSE reportado en la disertación, porque el
promedio final pondera los 12 niveles por igual (ver
`src/evaluation/metrics.py::wrmsse`).

Los conteos de `LEVEL_EXPECTED_SERIES` están verificados contra el artefacto
real de `features_final/` (30.490 combinaciones ítem × tienda, 3 estados,
10 tiendas, 3 categorías, 7 departamentos) y son la aserción central de
`verify_hierarchy`: si el feature store cambiara de forma (p. ej. una
tienda nueva, un ítem descontinuado que desaparece de golpe) esta función
lo señalaría antes de que ningún modelo se entrene sobre datos con una
jerarquía distinta a la esperada.

Numeración pública 1..12 vs. tuplas internas 0-indexadas
---------------------------------------------------------
`LEVEL_KEYS`, `LEVEL_EXPECTED_SERIES` y los diccionarios que devuelven
`aggregate_to_levels`/`compute_scales`/`compute_weights` usan la numeración
OFICIAL del M5, en la que el nivel 1 es el total nacional y el nivel 12 es
la serie hoja — es la convención que aparece en toda la literatura del M5 y
en `M5_N_HIERARCHICAL_LEVELS` (`src/config.py`). Las tuplas Python que
respaldan esa numeración (`LEVEL_KEYS`, `LEVEL_EXPECTED_SERIES`) están
indexadas en base 0, así que el nivel público `l` corresponde siempre a
`LEVEL_KEYS[l - 1]`. Toda función pública de este módulo recibe y devuelve
`level` en la numeración pública (1..12); la resta de 1 para indexar la
tupla es un detalle interno y nunca se filtra a la API.

Identificador de serie
------------------------
`series_id(level, keys)` construye un identificador legible y único ENTRE
niveles (no solo dentro de uno): el prefijo `L{level}/` evita que, por
ejemplo, `L2/CA` (el estado California agregado, nivel 2) se confunda con
`L3/CA_1` (la tienda CA_1, nivel 3) aunque ambos compartan parte del nombre.
Es el mismo identificador que persiste `src/evaluation/metrics.py` en
`results/wrmsse_weights.parquet` y que usan los forecasts para unirse con
sus escalas y pesos.

Uso desde CLI:
    Este módulo no tiene CLI propia — es una librería de soporte que
    `src/evaluation/metrics.py` importa. Ver `python -m src.evaluation.metrics`.
"""

from __future__ import annotations

import logging
import math

import polars as pl

from src.config import M5_N_HIERARCHICAL_LEVELS

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes: los 12 niveles oficiales del M5 ───────────────────────────────
# Claves de agrupación por nivel, en numeración pública 1..12 (ver docstring
# del módulo). El orden de las claves dentro de cada tupla es significativo:
# `series_id` las concatena en ese mismo orden.
LEVEL_KEYS: tuple[tuple[str, ...], ...] = (
    (),  # L1  — total nacional
    ("state_id",),  # L2  — estado
    ("store_id",),  # L3  — tienda
    ("cat_id",),  # L4  — categoría
    ("dept_id",),  # L5  — departamento
    ("state_id", "cat_id"),  # L6  — estado × categoría
    ("state_id", "dept_id"),  # L7  — estado × departamento
    ("store_id", "cat_id"),  # L8  — tienda × categoría
    ("store_id", "dept_id"),  # L9  — tienda × departamento
    ("item_id",),  # L10 — ítem
    ("item_id", "state_id"),  # L11 — ítem × estado
    ("item_id", "store_id"),  # L12 — ítem × tienda (serie hoja)
)

# Nº de series esperado por nivel, verificado contra el artefacto real de
# `features_final/`: 3 estados, 10 tiendas, 3 categorías, 7 departamentos,
# 3.049 ítems, 30.490 combinaciones ítem × tienda.
LEVEL_EXPECTED_SERIES: tuple[int, ...] = (
    1,
    3,
    10,
    3,
    7,
    9,
    21,
    30,
    70,
    3_049,
    9_147,
    30_490,
)

# Suma de LEVEL_EXPECTED_SERIES — el total de series distintas que existen
# en la jerarquía completa del M5, sumando las 12 vistas de agregación.
M5_N_HIERARCHY_SERIES: int = 42_840

# Columnas mínimas que identifican una serie hoja y permiten derivar los 12
# niveles sin volver a tocar el feature store.
_IDENTITY_COLUMNS: tuple[str, ...] = (
    "item_id",
    "store_id",
    "state_id",
    "cat_id",
    "dept_id",
)


class HierarchyError(RuntimeError):
    """Errores de la jerarquía: columnas ausentes o `level` fuera de 1..12."""


# ─── Identificador de serie ─────────────────────────────────────────────────────


def series_id(level: int, keys: tuple[str, ...]) -> str:
    """Identificador estable y legible de una serie dentro de la jerarquía.

    Determinista (mismos `level`/`keys` producen siempre el mismo id) y
    único ENTRE niveles gracias al prefijo `L{level}/`: dos series de
    niveles distintos nunca comparten id aunque sus claves de valor
    coincidan como subcadena (p. ej. `L2/CA` vs. `L6/CA__FOODS`).

    Args:
        level: nivel oficial del M5, en `1..12` (ver docstring del módulo).
        keys: valores de las claves de ese nivel, en el mismo orden que
            `LEVEL_KEYS[level - 1]`. Vacío para el nivel 1 (total nacional).

    Returns:
        `"L{level}/total"` para el nivel 1, o
        `"L{level}/valor1__valor2"` (unidos con `"__"`) para el resto.

    Raises:
        HierarchyError: si `level` no está en `1..12` o si `keys` no tiene
            la longitud esperada para ese nivel.
    """
    if not 1 <= level <= M5_N_HIERARCHICAL_LEVELS:
        raise HierarchyError(
            f"level={level} fuera de rango: debe estar en 1..{M5_N_HIERARCHICAL_LEVELS} "
            "(numeración oficial del M5)."
        )
    expected_n_keys = len(LEVEL_KEYS[level - 1])
    if len(keys) != expected_n_keys:
        raise HierarchyError(
            f"El nivel L{level} espera {expected_n_keys} clave(s) "
            f"({LEVEL_KEYS[level - 1]}), se recibieron {len(keys)}: {keys}."
        )
    if not keys:
        return f"L{level}/total"
    return f"L{level}/" + "__".join(keys)


def _series_id_expr(level: int, keys: tuple[str, ...]) -> pl.Expr:
    """Versión vectorizada de `series_id`, para construir la columna en polars.

    Debe producir EXACTAMENTE el mismo string que `series_id(level, keys)`
    con los valores de esas columnas fila a fila — es lo que garantiza que
    `aggregate_to_levels` y cualquier llamador que construya un id "a mano"
    (p. ej. para alinear un forecast) nunca diverjan.
    """
    if not keys:
        return pl.lit(f"L{level}/total")
    return pl.concat_str(
        [pl.lit(f"L{level}/"), pl.concat_str([pl.col(k) for k in keys], separator="__")]
    )


# ─── Índice estático de series ──────────────────────────────────────────────────


def build_series_index(lazy: pl.LazyFrame) -> pl.DataFrame:
    """Mapa estático `(item_id, store_id)` → claves de los 12 niveles.

    Cada fila hoja del M5 pertenece a exactamente una combinación de
    `state_id`/`cat_id`/`dept_id` (determinada por `store_id` e `item_id`
    respectivamente): este índice materializa esa correspondencia una sola
    vez, sin tocar `date` ni `sales`, para que `verify_hierarchy` pueda
    contar series por nivel sin reagregar el feature store completo.

    Args:
        lazy: feature store o `features_final` en forma perezosa, con al
            menos las columnas `item_id`, `store_id`, `state_id`, `cat_id`,
            `dept_id`.

    Returns:
        `DataFrame` con una fila por combinación distinta de esas 5
        columnas, ordenado por `(item_id, store_id)`.

    Raises:
        HierarchyError: si falta alguna de las 5 columnas de identidad.
    """
    available = set(lazy.collect_schema().names())
    missing = set(_IDENTITY_COLUMNS) - available
    if missing:
        raise HierarchyError(
            f"Faltan columnas de identidad para construir el índice jerárquico: "
            f"{sorted(missing)}. ¿Se pasó `features_final` completo?"
        )
    return (
        lazy.select(list(_IDENTITY_COLUMNS))
        .unique()
        .sort(["item_id", "store_id"])
        .collect()
    )


# ─── Agregación a los 12 niveles ────────────────────────────────────────────────


def aggregate_to_levels(
    bottom: pl.DataFrame, value_col: str = "sales"
) -> dict[int, pl.DataFrame]:
    """Agrega la serie hoja (nivel 12) a los 12 niveles oficiales del M5.

    Una sola pasada por nivel sobre el `bottom` YA MATERIALIZADO en memoria
    (12 `group_by` sobre el mismo `DataFrame`, sin volver a leer parquet):
    el costo de I/O ya se pagó una vez al construir `bottom`, y repetir la
    lectura 12 veces (una por nivel) sería 12× más lento sin aportar nada,
    porque las 12 vistas son agregaciones distintas del MISMO dato base.

    Args:
        bottom: filas al nivel hoja, con las columnas de identidad
            (`item_id`, `store_id`, `state_id`, `cat_id`, `dept_id`),
            `date` y `value_col`. Puede traer más columnas (se ignoran).
        value_col: columna a sumar en cada nivel (p. ej. `"sales"` o
            `"dollars"`).

    Returns:
        Diccionario `{nivel (1..12): DataFrame(series_id, date, value_col)}`.

    Raises:
        HierarchyError: si falta alguna columna requerida en `bottom`.
    """
    required = {*_IDENTITY_COLUMNS, "date", value_col}
    missing = required - set(bottom.columns)
    if missing:
        raise HierarchyError(
            f"Faltan columnas requeridas en `bottom`: {sorted(missing)}."
        )

    result: dict[int, pl.DataFrame] = {}
    for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1):
        keys = LEVEL_KEYS[level - 1]
        group_cols = [*keys, "date"]
        grouped = bottom.group_by(group_cols).agg(pl.col(value_col).sum())
        grouped = grouped.with_columns(_series_id_expr(level, keys).alias("series_id"))
        result[level] = grouped.select(["series_id", "date", value_col])
    return result


# ─── Verificación de integridad ─────────────────────────────────────────────────


def verify_hierarchy(lazy: pl.LazyFrame, value_col: str = "sales") -> bool:
    """Verifica la jerarquía completa contra los conteos oficiales del M5.

    Comprueba, en este orden: (1) que `(item_id, store_id)` sea único en el
    índice de series — una fila duplicada inflaría el conteo de series hoja
    sin que ningún otro chequeo lo note; (2) que cada `item_id` mapee a una
    única `cat_id`/`dept_id` — el caso concreto que este chequeo detecta es
    un ítem "duplicado" en dos categorías, que rompería la partición
    jerárquica (la suma de niveles ya no sería una partición del total);
    (3) el conteo exacto de series por nivel contra `LEVEL_EXPECTED_SERIES`;
    y (4), si `value_col` está presente en `lazy`, la coherencia
    `suma(L1) == suma(L12)` sobre los valores agregados — el total nacional
    y la suma de las 30.490 series hoja deben coincidir exactamente, porque
    ambos son la misma cantidad de ventas vista desde dos agregaciones
    distintas de la misma partición.

    No lanza: cualquier fallo (columnas ausentes, jerarquía corrupta) se
    registra como `ERROR` y la función devuelve `False`, para que un
    llamador (p. ej. un `--check-only` de CLI) pueda decidir el código de
    salida sin envolver la llamada en `try/except`.

    Args:
        lazy: feature store o `features_final` en forma perezosa.
        value_col: columna de valor para el chequeo de coherencia L1==L12.
            Si no está presente en `lazy`, ese chequeo se omite con un
            `WARNING` (no cuenta como fallo).

    Returns:
        `True` si todas las comprobaciones aplicables pasan.
    """
    try:
        index = build_series_index(lazy)
    except HierarchyError as exc:
        logger.error("  ✗ %s", exc)
        return False

    ok = True

    dup_mask = index.select(
        pl.struct(["item_id", "store_id"]).is_duplicated().alias("_dup")
    )["_dup"]
    n_dup = int(dup_mask.sum())
    if n_dup > 0:
        logger.error(
            "  ✗ (item_id, store_id) NO es único: %d fila(s) duplicada(s) en "
            "el índice de series.",
            n_dup,
        )
        ok = False
    else:
        logger.info("  ✓ (item_id, store_id) es único: %d series hoja.", index.height)

    item_scope = index.group_by("item_id").agg(
        pl.col("cat_id").n_unique().alias("n_cat"),
        pl.col("dept_id").n_unique().alias("n_dept"),
    )
    bad_items = item_scope.filter((pl.col("n_cat") > 1) | (pl.col("n_dept") > 1))
    if bad_items.height > 0:
        logger.error(
            "  ✗ %d item(s) mapean a más de una categoría/departamento "
            "(jerarquía corrupta): %s",
            bad_items.height,
            bad_items["item_id"].to_list(),
        )
        ok = False
    else:
        logger.info("  ✓ cada item_id mapea a una única categoría y departamento.")

    for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1):
        keys = LEVEL_KEYS[level - 1]
        n_series = index.select(list(keys)).unique().height if keys else 1
        expected = LEVEL_EXPECTED_SERIES[level - 1]
        if n_series != expected:
            logger.error(
                "  ✗ Nivel L%d: %d series (se esperaban %d).",
                level,
                n_series,
                expected,
            )
            ok = False
        else:
            logger.info("  ✓ Nivel L%d: %d series.", level, n_series)

    schema_names = set(lazy.collect_schema().names())
    if value_col in schema_names:
        bottom = lazy.select([*_IDENTITY_COLUMNS, "date", value_col]).collect()
        try:
            levels = aggregate_to_levels(bottom, value_col=value_col)
            total_l1 = levels[1].select(pl.col(value_col).sum()).item()
            total_l12 = (
                levels[M5_N_HIERARCHICAL_LEVELS].select(pl.col(value_col).sum()).item()
            )
        except HierarchyError as exc:
            logger.error("  ✗ No se pudo verificar la coherencia L1==L12: %s", exc)
            ok = False
        else:
            total_l1 = 0.0 if total_l1 is None else float(total_l1)
            total_l12 = 0.0 if total_l12 is None else float(total_l12)
            if not math.isclose(total_l1, total_l12, rel_tol=1e-9, abs_tol=1e-6):
                logger.error(
                    "  ✗ suma(L1)=%.4f != suma(L12)=%.4f: la jerarquía no es "
                    "una partición consistente del total.",
                    total_l1,
                    total_l12,
                )
                ok = False
            else:
                logger.info("  ✓ suma(L1) == suma(L12) == %.4f.", total_l1)
    else:
        logger.warning(
            "  '%s' no está en el frame recibido: se omite el chequeo de "
            "coherencia suma(L1) == suma(L12).",
            value_col,
        )

    return ok
