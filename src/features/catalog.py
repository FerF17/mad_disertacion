"""
Generador de `docs/feature_catalog.md` desde el registro de features (S2).

El catálogo se RENDERIZA, no se escribe a mano: cada fila proviene de un
`FeatureSpec` de `src/features/registry.py` (nombre, tipo, familia, offset,
window, `min_available_lag`, `warmup`, rationale) más el `% de nulos` medido
directamente sobre `features_final/` ya escrito en disco. Es la misma
filosofía que `src/data/schemas.py::features_final_schema`: una sola fuente de
verdad (el registro) para el contrato, el código que lo produce y el
documento que lo describe, de modo que no puedan divergir en silencio — si
`FEATURE_LAGS` o el catálogo macro cambian, el catálogo generado cambia con
ellos sin tocar este módulo.

Por qué agrupar el rationale en vez de repetirlo por columna
--------------------------------------------------------------
Muchas `FeatureSpec` comparten literalmente el mismo texto de
`rationale` (las 3 ventanas de `roll_mean` H1, por ejemplo, comparten
`_STAT_RATIONALE["mean"]`). Repetir el mismo párrafo una vez por columna en
una tabla habría producido un documento de cientos de líneas redundantes sin
añadir información. En vez de eso, cada sección agrupa las columnas por texto
de rationale ÚNICO y lo expone una sola vez, con la lista de columnas a las
que aplica — la trazabilidad por columna se conserva, la redundancia no.

Por qué `offset`/`window`/`warmup` solo se muestran para las familias H1/H28
-------------------------------------------------------------------------------
Para calendario, banderas y macro derivada, `FeatureSpec.window`/`.offset`
son un metadato INERTE (`window=1, offset=1` como convención — ver la nota de
diseño en `registry.py`): esas features no son una ventana causal sobre
`sales`, así que un `warmup` derivado de esos valores sería una cifra
correcta en aritmética pero sin significado, y mostrarla induciría a leer una
propiedad causal donde no la hay. Solo se documentan donde son reales.

Uso desde CLI:
    python -m src.features.catalog               # genera sobre el store real
    python -m src.features.catalog --check-only  # regenera y compara con lo commiteado
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import polars as pl

from src.config import (
    CENSUS_COLUMN_PREFIX,
    FEATURE_CATALOG_PATH,
    FEATURES_FINAL_DIR,
    FRED_COLUMN_PREFIX,
)
from src.features.registry import (
    CALENDAR_SPECS,
    FLAG_SPECS,
    MACRO_DERIVED_SUFFIXES,
    SALES_SPECS,
    macro_derived_specs,
)
from src.features.temporal import FeatureSpec

# ─── Descubrimiento de columnas macro sobre el artefacto ──────────────────────


def _raw_macro_columns(names: list[str]) -> list[str]:
    """Columnas macro CRUDAS (`fred_*`/`census_*`) presentes en `names`.

    Excluye las derivadas (`MACRO_DERIVED_SUFFIXES`): sobre `features_final`
    tanto `fred_PCE` como `fred_PCE_z`/`fred_PCE_yoy` empiezan por `fred_`, y
    sin la exclusión se generaría un `FeatureSpec` derivado de una derivada
    (`fred_PCE_z_z`). Misma lógica que
    `src.features.build_features._split_macro_columns`, duplicada aquí
    deliberadamente: es la única función de este módulo que necesita mirar
    los nombres de columna del artefacto, y no justifica un import cruzado
    de un helper privado de otro módulo.
    """
    return [
        name
        for name in names
        if (
            name.startswith(FRED_COLUMN_PREFIX) or name.startswith(CENSUS_COLUMN_PREFIX)
        )
        and not name.endswith(MACRO_DERIVED_SUFFIXES)
    ]


# ─── Medición de nulos sobre el artefacto ya escrito ──────────────────────────


def measure_null_percentages(
    names: list[str], base_dir: Path = FEATURES_FINAL_DIR
) -> dict[str, float]:
    """Mide el % de nulos de cada columna de `names` sobre `features_final`.

    Se mide sobre el ARTEFACTO, no se deriva de `spec.warmup`: el catálogo
    documenta lo que hay en disco, no lo que la fórmula predice, para que un
    desajuste (p. ej. una versión vieja del artefacto con menos warm-up del
    declarado) sea visible en el propio documento en vez de quedar oculto por
    una cifra teórica.

    Args:
        names: columnas a medir (deben existir en el artefacto).
        base_dir: raíz de `features_final`.

    Returns:
        Diccionario `{nombre_columna: porcentaje_de_nulos}`.

    Raises:
        FileNotFoundError: si no hay particiones en `base_dir`.
    """
    files = sorted(base_dir.glob("year=*/store_id=*/*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No hay particiones en {base_dir}. Ejecutar antes: make features"
        )
    lazy = pl.scan_parquet(files, hive_partitioning=False)
    total = lazy.select(pl.len()).collect().item()
    row = (
        lazy.select([pl.col(name).is_null().sum().alias(name) for name in names])
        .collect()
        .row(0, named=True)
    )
    return {name: 100.0 * row[name] / total for name in names}


# ─── Renderizado ───────────────────────────────────────────────────────────────

_FAMILY_TITLES: dict[str, str] = {
    "H1": "Sales causales — familia H1 (autoregresivo, un paso)",
    "H28": "Sales causales — familia H28 (pronóstico directo h=28)",
    "known": "Calendario — known future covariates",
    "mask": "Banderas de régimen",
}


def _dtype_name(spec: FeatureSpec) -> str:
    return str(spec.dtype)


def _causal_table(specs: list[FeatureSpec], null_pct: dict[str, float]) -> str:
    lines = [
        "| Columna | Tipo | Offset | Window | min_available_lag | Warmup | % nulos |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for spec in specs:
        lines.append(
            f"| `{spec.name}` | {_dtype_name(spec)} | {spec.offset} | {spec.window} "
            f"| {spec.min_available_lag} | {spec.warmup} "
            f"| {null_pct.get(spec.name, float('nan')):.4f}% |"
        )
    return "\n".join(lines)


def _plain_table(specs: list[FeatureSpec], null_pct: dict[str, float]) -> str:
    lines = ["| Columna | Tipo | % nulos |", "|---|---|---:|"]
    for spec in specs:
        lines.append(
            f"| `{spec.name}` | {_dtype_name(spec)} "
            f"| {null_pct.get(spec.name, float('nan')):.4f}% |"
        )
    return "\n".join(lines)


def _rationale_groups(specs: list[FeatureSpec]) -> str:
    """Agrupa columnas por texto de rationale único (ver docstring del módulo)."""
    seen: dict[str, list[str]] = {}
    order: list[str] = []
    for spec in specs:
        if spec.rationale not in seen:
            seen[spec.rationale] = []
            order.append(spec.rationale)
        seen[spec.rationale].append(f"`{spec.name}`")

    blocks = []
    for rationale in order:
        cols = ", ".join(seen[rationale])
        blocks.append(f"**{cols}**\n\n{rationale}")
    return "\n\n".join(blocks)


def _render_sales_section(family: str, null_pct: dict[str, float]) -> str:
    specs = [s for s in SALES_SPECS if s.family == family]
    return (
        f"## {_FAMILY_TITLES[family]}\n\n"
        f"{_causal_table(specs, null_pct)}\n\n"
        f"### Justificación\n\n{_rationale_groups(specs)}\n"
    )


def _render_plain_section(title: str, specs: list[FeatureSpec], null_pct) -> str:
    return (
        f"## {title}\n\n"
        f"{_plain_table(specs, null_pct)}\n\n"
        f"### Justificación\n\n{_rationale_groups(specs)}\n"
    )


def render_catalog(
    macro_columns: list[str],
    null_pct: dict[str, float],
    generated_at: str | None = None,
) -> str:
    """Renderiza el catálogo completo a Markdown.

    Args:
        macro_columns: columnas macro crudas (`fred_*`/`census_*`)
            efectivamente presentes en el artefacto (ver `_raw_macro_columns`).
        null_pct: `{nombre_columna: % de nulos}` para TODAS las columnas
            derivadas del catálogo (salida de `measure_null_percentages`).
        generated_at: timestamp a estampar en la cabecera. `None` usa
            `datetime.now()` — se permite fijarlo para que el snapshot test
            pueda comparar el resto del documento ignorando esta línea.

    Returns:
        Contenido Markdown completo del catálogo.
    """
    if generated_at is None:
        generated_at = datetime.now().isoformat(timespec="seconds")

    macro_specs = macro_derived_specs(macro_columns)
    n_total = (
        len(SALES_SPECS) + len(CALENDAR_SPECS) + len(FLAG_SPECS) + len(macro_specs)
    )

    header = (
        "# Catálogo de Features — `features_final` (Sprint S2)\n\n"
        "> Generado automáticamente por `python -m src.features.catalog` desde "
        "`src/features/registry.py`. **No editar a mano**: cualquier cambio "
        "debe hacerse en el registro y regenerarse con `make feature-catalog`.\n"
        f">\n> Generado: {generated_at} · {n_total} columnas derivadas "
        f"({len(SALES_SPECS)} sales + {len(CALENDAR_SPECS)} calendario + "
        f"{len(FLAG_SPECS)} banderas + {len(macro_specs)} macro derivada).\n"
    )

    sections = [
        header,
        _render_sales_section("H1", null_pct),
        _render_sales_section("H28", null_pct),
        _render_plain_section(
            "Calendario — known future covariates", CALENDAR_SPECS, null_pct
        ),
        _render_plain_section("Banderas de régimen", FLAG_SPECS, null_pct),
        _render_plain_section("Macro derivada (z-score + YoY)", macro_specs, null_pct),
    ]
    return "\n".join(sections)


# ─── CLI ──────────────────────────────────────────────────────────────────────


def _measure_from_artifact(base_dir: Path) -> tuple[list[str], dict[str, float]]:
    """Descubre las columnas macro y mide los nulos sobre `base_dir`.

    Returns:
        `(macro_columns, null_pct)`: columnas macro crudas presentes y el
        diccionario de nulos de TODAS las derivadas (`measure_null_percentages`).

    Raises:
        FileNotFoundError: si no hay particiones en `base_dir`.
    """
    files = sorted(base_dir.glob("year=*/store_id=*/*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No hay particiones en {base_dir}. Ejecutar antes: make features"
        )
    names = pl.scan_parquet(files[0], hive_partitioning=False).collect_schema().names()
    macro_columns = _raw_macro_columns(names)
    macro_specs = macro_derived_specs(macro_columns)
    all_specs = [*SALES_SPECS, *CALENDAR_SPECS, *FLAG_SPECS, *macro_specs]
    null_pct = measure_null_percentages([s.name for s in all_specs], base_dir)
    return macro_columns, null_pct


def build_and_write(
    base_dir: Path = FEATURES_FINAL_DIR, path: Path = FEATURE_CATALOG_PATH
) -> str:
    """Mide, renderiza y escribe el catálogo. Devuelve el contenido escrito."""
    macro_columns, null_pct = _measure_from_artifact(base_dir)
    content = render_catalog(macro_columns, null_pct)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return content


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera docs/feature_catalog.md desde el registro de features."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="regenera en memoria y compara con el archivo commiteado, sin escribir",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="mide los nulos sobre features_final_dev en vez del store completo",
    )
    args = parser.parse_args()

    from src.config import FEATURES_FINAL_DEV_DIR

    base_dir = FEATURES_FINAL_DEV_DIR if args.dev else FEATURES_FINAL_DIR

    if args.check_only:
        if not FEATURE_CATALOG_PATH.exists():
            print(f"  No existe {FEATURE_CATALOG_PATH}. Ejecutar: make feature-catalog")
            sys.exit(1)
        try:
            macro_columns, null_pct = _measure_from_artifact(base_dir)
        except FileNotFoundError as exc:
            print(f"  {exc}")
            sys.exit(1)

        committed = FEATURE_CATALOG_PATH.read_text(encoding="utf-8")
        committed_body = committed.split("> Generado:", 1)[0]
        regenerated_body = render_catalog(macro_columns, null_pct).split(
            "> Generado:", 1
        )[0]
        if committed_body != regenerated_body:
            print(
                "  El catálogo commiteado difiere del regenerado. Ejecutar: "
                "make feature-catalog"
            )
            sys.exit(1)
        print(f"  OK: {FEATURE_CATALOG_PATH} está sincronizado con el registro.")
        sys.exit(0)

    content = build_and_write(base_dir=base_dir)
    print(f"  {FEATURE_CATALOG_PATH} generado ({len(content.splitlines())} líneas).")


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
