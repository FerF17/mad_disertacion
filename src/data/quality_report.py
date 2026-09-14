"""
Reporte de calidad de datos del Feature Store (entregable de la Tabla 5, S1).

Genera `results/data_quality_report.html`, un documento autocontenido — sin CSS
ni scripts externos — que audita el artefacto que consumirán los Sprints S2–S6.

Qué audita y por qué
--------------------
Cada sección responde a una pregunta que, de contestarse mal, invalidaría los
resultados aguas abajo:

    Gates            ¿el artefacto cumple las condiciones bloqueantes de S1?
    Cobertura        ¿los splits train/val/test tienen los días que declaran?
    Tasa de ceros    ¿coincide con el 78,4% del EDA inicial? El denominador del
                     RMSSE depende de ella, así que un cambio silencioso aquí
                     desplazaría la métrica objetivo de toda la disertación.
    Nulos            ¿los únicos nulos son los legítimos (sell_price antes de
                     la introducción del ítem)?
    Macro            ¿las 21 covariables tienen rangos plausibles y proceden
                     del mes correcto?

El reporte no decide nada: mide y muestra. Las condiciones bloqueantes las
evalúa `verify_integrity` de cada módulo; aquí se recogen y se presentan juntas.

Uso desde CLI:
    python src/data/quality_report.py            # sobre el store completo
    python src/data/quality_report.py --dev      # sobre el subset FOODS_3
    python src/data/quality_report.py --open     # genera y abre en el navegador
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import sys
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from src.config import (
    CENSUS_COLUMN_PREFIX,
    DATA_QUALITY_REPORT_PATH,
    FEATURE_STORE_DEV_DIR,
    FEATURE_STORE_DIR,
    FRED_COLUMN_PREFIX,
    M5_SALES_END,
    M5_SALES_LAST_D,
    M5_TEST_START,
    M5_TRAIN_END,
    M5_VAL_END,
    M5_VAL_START,
    RAW_CENSUS_DIR,
)
from src.data.build_feature_store import (
    MACRO_PROVENANCE_COL,
    load_feature_store,
    verify_integrity,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Umbral que separa una serie "intermitente" del resto. El EDA inicial reportó
# que el 78,4% de las series supera este umbral; el reporte lo recalcula para
# detectar si alguna transformación del pipeline alteró la señal.
INTERMITTENT_THRESHOLD = 0.5
ZERO_RATE_BINS = 10

# Columnas donde un valor nulo es semánticamente correcto y no un defecto.
# Todo lo demás con nulos señala un fallo del pipeline: la tabla del reporte
# distingue ambos casos en lugar de dejar la interpretación al lector.
EXPECTED_NULL_COLUMNS: dict[str, str] = {
    "sell_price": "el ítem aún no se vendía en esa tienda",
    "event_name_1": "la mayoría de los días no tiene evento especial",
    "event_type_1": "la mayoría de los días no tiene evento especial",
    "event_name_2": "solo unos pocos días tienen un segundo evento",
    "event_type_2": "solo unos pocos días tienen un segundo evento",
}


# ─── Recolección de métricas ──────────────────────────────────────────────────


def _macro_columns(names: list[str]) -> list[str]:
    """Columnas de covariables macro, excluida la de procedencia."""
    return [
        c
        for c in names
        if c.startswith((FRED_COLUMN_PREFIX, CENSUS_COLUMN_PREFIX))
        and c != MACRO_PROVENANCE_COL
    ]


def _split_counts(store: pl.LazyFrame) -> list[dict[str, Any]]:
    """Filas y días por split temporal, según las fechas fijas de config."""
    splits = [
        ("Entrenamiento", None, M5_TRAIN_END),
        ("Validación (HPO)", M5_VAL_START, M5_VAL_END),
        ("Test", M5_TEST_START, M5_SALES_END),
    ]
    rows = []
    for name, start, end in splits:
        window = store
        if start:
            window = window.filter(pl.col("date") >= pl.lit(start).str.to_date())
        window = window.filter(pl.col("date") <= pl.lit(end).str.to_date())
        stats = window.select(
            pl.len().alias("rows"),
            pl.col("date").n_unique().alias("days"),
            pl.col("date").min().alias("first"),
            pl.col("date").max().alias("last"),
        ).collect()
        record = stats.to_dicts()[0]
        record["name"] = name
        rows.append(record)
    return rows


def _zero_rate_histogram(store: pl.LazyFrame) -> tuple[list[dict[str, Any]], float]:
    """Distribución de la tasa de ceros por serie y proporción intermitente."""
    per_series = (
        store.group_by(["item_id", "store_id"])
        .agg((pl.col("sales") == 0).mean().alias("zero_rate"))
        .collect()
    )

    edges = [i / ZERO_RATE_BINS for i in range(ZERO_RATE_BINS + 1)]
    bins = []
    for i in range(ZERO_RATE_BINS):
        low, high = edges[i], edges[i + 1]
        mask = (pl.col("zero_rate") >= low) & (
            pl.col("zero_rate") < high if i < ZERO_RATE_BINS - 1 else pl.lit(True)
        )
        count = per_series.filter(mask).height
        bins.append({"low": low, "high": high, "count": count})

    intermittent = (
        per_series.filter(pl.col("zero_rate") > INTERMITTENT_THRESHOLD).height
        / per_series.height
    )
    return bins, intermittent


def _null_profile(store: pl.LazyFrame, names: list[str]) -> list[dict[str, Any]]:
    """Conteo y porcentaje de nulos por columna, solo de las que tienen alguno."""
    exprs = [pl.col(c).null_count().alias(c) for c in names]
    counts = store.select(*exprs, pl.len().alias("__total")).collect()
    record = counts.to_dicts()[0]
    total = record.pop("__total")

    profile = []
    for name, nulls in record.items():
        if nulls == 0:
            continue
        profile.append(
            {
                "column": name,
                "nulls": nulls,
                "pct": 100 * nulls / total if total else 0,
                "expected": name in EXPECTED_NULL_COLUMNS,
                "reason": EXPECTED_NULL_COLUMNS.get(
                    name, "no debería contener nulos — revisar el pipeline"
                ),
            }
        )
    return sorted(profile, key=lambda r: r["nulls"], reverse=True), total


def _macro_profile(store: pl.LazyFrame, macro_cols: list[str]) -> list[dict[str, Any]]:
    """Estadísticos de cada covariable macro, calculados una vez por día.

    Se deduplica por fecha antes de agregar: sin eso cada indicador quedaría
    ponderado por el número de SKUs de ese día, lo que no cambia el mínimo ni
    el máximo pero sí distorsionaría la media si la cobertura de series
    variara en el tiempo.
    """
    daily = store.select(["date", *macro_cols]).unique(subset=["date"]).collect()
    profile = []
    for col in macro_cols:
        series = daily[col]
        profile.append(
            {
                "column": col,
                "min": series.min(),
                "mean": series.mean(),
                "max": series.max(),
                "nulls": series.null_count(),
            }
        )
    return profile


def collect_metrics(base_dir: Path = FEATURE_STORE_DIR) -> dict[str, Any]:
    """Recorre el feature store y devuelve todas las métricas del reporte.

    Args:
        base_dir: raíz del feature store particionado.

    Returns:
        Diccionario con las secciones del reporte ya calculadas.
    """
    store = load_feature_store(base_dir=base_dir)
    names = store.collect_schema().names()
    macro_cols = _macro_columns(names)

    logger.info("Calculando métricas de cobertura...")
    overview = (
        store.select(
            pl.len().alias("rows"),
            pl.struct(["item_id", "store_id"]).n_unique().alias("series"),
            pl.col("d").n_unique().alias("days"),
            pl.col("store_id").n_unique().alias("stores"),
            pl.col("item_id").n_unique().alias("items"),
            pl.col("date").min().alias("date_min"),
            pl.col("date").max().alias("date_max"),
            pl.col("sales").mean().alias("sales_mean"),
            pl.col("sales").median().alias("sales_median"),
            pl.col("sales").max().alias("sales_max"),
            (pl.col(MACRO_PROVENANCE_COL) >= pl.col("date").dt.month_start())
            .sum()
            .alias("look_ahead"),
        )
        .collect()
        .to_dicts()[0]
    )

    logger.info("Calculando distribución de la tasa de ceros...")
    zero_bins, intermittent = _zero_rate_histogram(store)

    logger.info("Perfilando nulos y covariables macro...")
    nulls, total_rows = _null_profile(store, names)
    macro = _macro_profile(store, macro_cols)

    provenance_file = RAW_CENSUS_DIR / "provenance.json"
    provenance = (
        json.loads(provenance_file.read_text(encoding="utf-8"))
        if provenance_file.exists()
        else {"source": "desconocida"}
    )

    return {
        "base_dir": base_dir,
        "overview": overview,
        "macro_cols": macro_cols,
        "splits": _split_counts(store),
        "zero_bins": zero_bins,
        "intermittent": intermittent,
        "nulls": nulls,
        "total_rows": total_rows,
        "macro": macro,
        "provenance": provenance,
        "integrity_ok": verify_integrity(
            base_dir, expect_full=base_dir == FEATURE_STORE_DIR
        ),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


# ─── Renderizado ──────────────────────────────────────────────────────────────

_STYLE = """
:root {
  color-scheme: light;
  --surface:        #fcfcfb;
  --plane:          #f9f9f7;
  --ink:            #0b0b0b;
  --ink-secondary:  #52514e;
  --ink-muted:      #898781;
  --grid:           #e1e0d9;
  --axis:           #c3c2b7;
  --border:         rgba(11,11,11,0.10);
  --series-1:       #2a78d6;
  --status-good:    #0ca30c;
  --status-warning: #fab219;
  --status-critical:#d03b3b;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --surface:       #1a1a19;
    --plane:         #0d0d0d;
    --ink:           #ffffff;
    --ink-secondary: #c3c2b7;
    --ink-muted:     #898781;
    --grid:          #2c2c2a;
    --axis:          #383835;
    --border:        rgba(255,255,255,0.10);
    --series-1:      #3987e5;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 2.5rem 1.5rem 4rem;
  background: var(--plane); color: var(--ink);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  font-size: 15px; line-height: 1.55;
}
.wrap { max-width: 1080px; margin: 0 auto; }
h1 { font-size: 1.6rem; margin: 0 0 .25rem; letter-spacing: -.01em; }
h2 { font-size: 1.05rem; margin: 2.5rem 0 .9rem; letter-spacing: -.005em; }
.sub { color: var(--ink-secondary); margin: 0 0 2rem; font-size: .9rem; }
.note { color: var(--ink-secondary); font-size: .85rem; margin: .4rem 0 0; }
section { background: var(--surface); border: 1px solid var(--border);
  border-radius: 10px; padding: 1.25rem 1.4rem 1.5rem; margin-bottom: 1.1rem; }
.tiles { display: grid; gap: .75rem;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
.tile { background: var(--surface); border: 1px solid var(--border);
  border-radius: 10px; padding: .9rem 1rem; }
.tile .label { color: var(--ink-muted); font-size: .75rem;
  text-transform: uppercase; letter-spacing: .04em; }
.tile .value { font-size: 1.55rem; font-weight: 600; margin-top: .15rem; }
.tile .meta { color: var(--ink-secondary); font-size: .8rem; }
table { width: 100%; border-collapse: collapse; font-size: .875rem; }
th { text-align: left; color: var(--ink-muted); font-weight: 500;
  font-size: .75rem; text-transform: uppercase; letter-spacing: .04em;
  padding: 0 .6rem .5rem 0; border-bottom: 1px solid var(--grid); }
td { padding: .45rem .6rem .45rem 0; border-bottom: 1px solid var(--grid);
  vertical-align: middle; }
tr:last-child td { border-bottom: none; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.mono { font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
  font-size: .82rem; }
.status { display: inline-flex; align-items: center; gap: .4rem;
  font-weight: 500; }
.dot { width: 9px; height: 9px; border-radius: 50%; flex: none; }
.good { color: var(--status-good); } .good .dot { background: var(--status-good); }
.warn { color: var(--status-warning); } .warn .dot { background: var(--status-warning); }
.bad  { color: var(--status-critical); } .bad .dot { background: var(--status-critical); }
.chart { display: grid; gap: 2px; margin-top: .3rem; }
.row { display: grid; grid-template-columns: 92px 1fr 118px;
  align-items: center; gap: .7rem; }
.row .cat { color: var(--ink-secondary); font-size: .8rem;
  font-variant-numeric: tabular-nums; }
.track { background: var(--grid); border-radius: 4px; height: 18px; }
.bar { height: 18px; background: var(--series-1);
  border-radius: 0 4px 4px 0; min-width: 2px; }
.row .val { color: var(--ink-secondary); font-size: .8rem;
  font-variant-numeric: tabular-nums; }
footer { color: var(--ink-muted); font-size: .8rem; margin-top: 2rem;
  padding-top: 1rem; border-top: 1px solid var(--grid); }
"""


def _tile(label: str, value: str, meta: str = "") -> str:
    meta_html = f'<div class="meta">{html.escape(meta)}</div>' if meta else ""
    return (
        f'<div class="tile"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(value)}</div>{meta_html}</div>'
    )


def _status(ok: bool, ok_text: str, bad_text: str) -> str:
    """Estado con punto de color Y texto: el color nunca informa por sí solo."""
    cls, text = ("good", ok_text) if ok else ("bad", bad_text)
    return f'<span class="status {cls}"><span class="dot"></span>{html.escape(text)}</span>'


def _bar_rows(bins: list[dict[str, Any]], total: int) -> str:
    peak = max((b["count"] for b in bins), default=1) or 1
    rows = []
    for b in bins:
        width = 100 * b["count"] / peak
        pct = 100 * b["count"] / total if total else 0
        label = f"{b['low']:.0%}–{b['high']:.0%}"
        rows.append(
            f'<div class="row"><span class="cat">{label}</span>'
            f'<div class="track"><div class="bar" style="width:{width:.1f}%"></div></div>'
            f'<span class="val">{b["count"]:,} series · {pct:.1f}%</span></div>'
        )
    return "\n".join(rows)


def render_html(metrics: dict[str, Any]) -> str:
    """Compone el documento HTML autocontenido del reporte."""
    ov = metrics["overview"]
    total = metrics["total_rows"]

    tiles = "".join(
        [
            _tile(
                "Filas",
                f"{ov['rows']:,}",
                f"{ov['stores']} tiendas × {ov['items']} ítems",
            ),
            _tile("Series", f"{ov['series']:,}", "nivel hoja (tienda × ítem)"),
            _tile("Días", f"{ov['days']:,}", f"{ov['date_min']} → {ov['date_max']}"),
            _tile(
                "Covariables macro", f"{len(metrics['macro_cols'])}", "FRED + Census"
            ),
            _tile(
                "Series intermitentes",
                f"{metrics['intermittent']:.1%}",
                f"> {INTERMITTENT_THRESHOLD:.0%} de días en cero",
            ),
            _tile(
                "Venta mediana diaria",
                f"{ov['sales_median']:.0f}",
                f"por SKU-día · media {ov['sales_mean']:.2f} · máx {ov['sales_max']}",
            ),
        ]
    )

    gates = [
        (
            "Cobertura de días completa",
            ov["days"] == M5_SALES_LAST_D,
            f"{ov['days']} de {M5_SALES_LAST_D} días",
        ),
        (
            "Sin look-ahead bias (R07)",
            ov["look_ahead"] == 0,
            f"{ov['look_ahead']:,} filas con mes de origen no anterior",
        ),
        (
            "Sin covariables macro nulas",
            not any(
                r["column"].startswith((FRED_COLUMN_PREFIX, CENSUS_COLUMN_PREFIX))
                for r in metrics["nulls"]
            ),
            "el join macro cubre todas las fechas",
        ),
        (
            "Ventas sin nulos",
            not any(r["column"] == "sales" for r in metrics["nulls"]),
            "un día sin venta es 0 explícito, no nulo",
        ),
        (
            "Verificación de integridad del artefacto",
            metrics["integrity_ok"],
            "build_feature_store.verify_integrity",
        ),
    ]
    gate_rows = "\n".join(
        f"<tr><td>{html.escape(name)}</td>"
        f"<td>{_status(ok, 'Cumple', 'No cumple')}</td>"
        f'<td class="mono">{html.escape(detail)}</td></tr>'
        for name, ok, detail in gates
    )

    split_rows = "\n".join(
        f'<tr><td>{html.escape(s["name"])}</td>'
        f'<td class="mono">{s["first"]} → {s["last"]}</td>'
        f'<td class="num">{s["days"]:,}</td>'
        f'<td class="num">{s["rows"]:,}</td>'
        f'<td class="num">{100 * s["rows"] / ov["rows"]:.1f}%</td></tr>'
        for s in metrics["splits"]
    )

    null_rows = (
        "\n".join(
            f'<tr><td class="mono">{html.escape(r["column"])}</td>'
            f'<td class="num">{r["nulls"]:,}</td>'
            f'<td class="num">{r["pct"]:.2f}%</td>'
            f'<td>{_status(r["expected"], "Esperado", "Inesperado")}</td>'
            f'<td>{html.escape(r["reason"])}</td></tr>'
            for r in metrics["nulls"]
        )
        or '<tr><td colspan="5">Ninguna columna contiene valores nulos.</td></tr>'
    )

    macro_rows = "\n".join(
        f'<tr><td class="mono">{html.escape(m["column"])}</td>'
        f'<td class="num">{m["min"]:,.2f}</td>'
        f'<td class="num">{m["mean"]:,.2f}</td>'
        f'<td class="num">{m["max"]:,.2f}</td>'
        f'<td class="num">{m["nulls"]:,}</td></tr>'
        for m in metrics["macro"]
    )

    prov = metrics["provenance"]
    return f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reporte de calidad de datos — Feature Store S1</title>
<style>{_STYLE}</style>
</head>
<body>
<div class="wrap">

<h1>Reporte de calidad de datos</h1>
<p class="sub">Feature Store base — Sprint S1 · generado el {metrics["generated_at"]}
· <span class="mono">{html.escape(str(metrics["base_dir"]))}</span></p>

<div class="tiles">{tiles}</div>

<h2>Condiciones bloqueantes</h2>
<section>
<table>
<thead><tr><th>Condición</th><th>Estado</th><th>Detalle</th></tr></thead>
<tbody>{gate_rows}</tbody>
</table>
<p class="note">Las condiciones se evalúan sobre el Parquet ya escrito en disco,
no sobre el frame en memoria que lo generó.</p>
</section>

<h2>Cobertura temporal por split</h2>
<section>
<table>
<thead><tr><th>Split</th><th>Rango</th><th class="num">Días</th>
<th class="num">Filas</th><th class="num">Proporción</th></tr></thead>
<tbody>{split_rows}</tbody>
</table>
<p class="note">Fechas fijas de <span class="mono">src/config.py</span>, según la
especificación oficial del M5. El test termina en {M5_SALES_END} y no en
{M5_TEST_START[:4]}-06-19 porque los últimos 28 días son el conjunto de
evaluación oculto de la competición y no están en los archivos públicos.</p>
</section>

<h2>Distribución de la tasa de ceros por serie</h2>
<section>
<div class="chart">{_bar_rows(metrics["zero_bins"], ov["series"])}</div>
<p class="note">Proporción de días con cero ventas en cada serie. El
{metrics["intermittent"]:.1%} de las series supera el
{INTERMITTENT_THRESHOLD:.0%}, lo que confirma el carácter intermitente de la
demanda del M5 y condiciona el denominador del RMSSE.</p>
</section>

<h2>Valores nulos por columna</h2>
<section>
<table>
<thead><tr><th>Columna</th><th class="num">Nulos</th>
<th class="num">% de {total:,} filas</th><th>Diagnóstico</th><th>Motivo</th></tr></thead>
<tbody>{null_rows}</tbody>
</table>
<p class="note">Solo se listan las columnas que contienen algún nulo. Un nulo es
esperado cuando expresa una ausencia real —no había precio publicado, no hubo
evento ese día— y no un dato perdido. Las columnas ausentes de esta tabla
(<span class="mono">sales</span>, <span class="mono">snap</span>, identificadores
y covariables macro) no admiten nulos y su aparición aquí sería un defecto.</p>
</section>

<h2>Covariables macroeconómicas</h2>
<section>
<table>
<thead><tr><th>Indicador</th><th class="num">Mínimo</th><th class="num">Media</th>
<th class="num">Máximo</th><th class="num">Nulos</th></tr></thead>
<tbody>{macro_rows}</tbody>
</table>
<p class="note">Estadísticos calculados una vez por fecha, no por fila: de otro
modo cada indicador quedaría ponderado por el número de SKUs de ese día.</p>
</section>

<footer>
Procedencia de la serie del Census: <strong>{html.escape(str(prov.get("source")))}</strong>
{"— " + html.escape(str(prov.get("fallback_reason")))[:160] if prov.get("fallback_reason") else ""}<br>
Generado por <span class="mono">src/data/quality_report.py</span> —
Marco de Predicción Jerárquica de Demanda con Variables Macroeconómicas Exógenas.
</footer>

</div>
</body>
</html>
"""


def write_report(
    base_dir: Path = FEATURE_STORE_DIR,
    output: Path = DATA_QUALITY_REPORT_PATH,
) -> Path:
    """Calcula las métricas y escribe el reporte HTML.

    Args:
        base_dir: feature store a auditar.
        output: ruta del HTML a generar.

    Returns:
        Ruta del archivo escrito.
    """
    metrics = collect_metrics(base_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html(metrics), encoding="utf-8")
    logger.info("Reporte escrito en %s (%.1f KB)", output, output.stat().st_size / 1024)
    return output


def main() -> None:
    """Punto de entrada de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Genera el reporte de calidad de datos del Feature Store."
    )
    parser.add_argument(
        "--dev", action="store_true", help="audita el subset de desarrollo"
    )
    parser.add_argument(
        "--open", action="store_true", help="abre el reporte en el navegador"
    )
    args = parser.parse_args()

    base_dir = FEATURE_STORE_DEV_DIR if args.dev else FEATURE_STORE_DIR
    if not base_dir.exists():
        logger.error("No existe %s. Ejecutar antes: make feature-store", base_dir)
        sys.exit(1)

    output = write_report(base_dir)
    if args.open:
        webbrowser.open(output.resolve().as_uri())


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/→/─ que este módulo escribe en logs.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
