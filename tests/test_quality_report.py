"""
Tests del reporte de calidad de datos (src/data/quality_report.py).

El reporte se lee, no se ejecuta: su riesgo no es fallar sino afirmar algo
falso con aspecto de dato verificado. Por eso los tests se concentran en la
corrección de lo que el documento declara — que los conteos por split sumen el
total, que un nulo esperado no se presente como defecto y viceversa, y que las
condiciones bloqueantes reflejen el estado real del artefacto.
"""

import html as html_lib
import re

import polars as pl
import pytest

from src.data import build_feature_store as bfs
from src.data import quality_report as qr

pytest_plugins = ["tests.test_build_feature_store"]


@pytest.fixture()
def built_store(store_env):
    """Feature store sintético ya construido, listo para auditar."""
    bfs.build_feature_store(
        out_dir=store_env["out_dir"],
        source_dir=store_env["source_dir"],
        force=True,
        expect_full=False,
    )
    return store_env


def _text(document: str) -> str:
    """Texto plano del HTML, para comprobar lo que el lector realmente ve."""
    return html_lib.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", document)))


# ─── Métricas ─────────────────────────────────────────────────────────────────


class TestCollectMetrics:
    def test_overview_counts_match_the_artifact(self, built_store):
        metrics = qr.collect_metrics(built_store["out_dir"])
        frame = bfs.load_feature_store(base_dir=built_store["out_dir"]).collect()
        assert metrics["overview"]["rows"] == frame.height
        assert (
            metrics["overview"]["series"]
            == frame.select(pl.struct(["item_id", "store_id"]).n_unique()).item()
        )

    def test_splits_partition_the_dataset_without_overlap(self, built_store):
        """Los tres splits deben sumar el total: ni solaparse ni dejar huecos.

        Un solapamiento sería look-ahead bias en la evaluación; un hueco
        significaría que hay días que no entran en ningún conjunto.
        """
        metrics = qr.collect_metrics(built_store["out_dir"])
        total_split_rows = sum(s["rows"] for s in metrics["splits"])
        assert total_split_rows == metrics["overview"]["rows"]

    def test_zero_rate_bins_cover_every_series(self, built_store):
        metrics = qr.collect_metrics(built_store["out_dir"])
        binned = sum(b["count"] for b in metrics["zero_bins"])
        assert binned == metrics["overview"]["series"]

    def test_macro_stats_are_computed_once_per_date(self, built_store):
        """Deduplicar por fecha evita ponderar el indicador por número de SKUs."""
        metrics = qr.collect_metrics(built_store["out_dir"])
        frame = bfs.load_feature_store(base_dir=built_store["out_dir"]).collect()
        daily_mean = frame.unique(subset=["date"])["fred_UNRATE"].mean()

        reported = next(m for m in metrics["macro"] if m["column"] == "fred_UNRATE")
        assert reported["mean"] == pytest.approx(daily_mean)

    def test_provenance_columns_are_not_listed_as_macro(self, built_store):
        metrics = qr.collect_metrics(built_store["out_dir"])
        assert bfs.MACRO_PROVENANCE_COL not in metrics["macro_cols"]


# ─── Clasificación de nulos ───────────────────────────────────────────────────


class TestNullClassification:
    def test_legitimate_nulls_are_marked_as_expected(self, built_store):
        """Los nulos de event_name_* expresan ausencia real, no dato perdido.

        Presentarlos como defecto llevaría a "corregirlos" imputando eventos
        inexistentes.
        """
        metrics = qr.collect_metrics(built_store["out_dir"])
        for record in metrics["nulls"]:
            if record["column"].startswith("event_"):
                assert record["expected"] is True

    def test_unexpected_nulls_are_flagged(self, built_store):
        """Un nulo en una columna que no los admite debe salir como defecto."""
        target = next(built_store["out_dir"].glob("year=*/store_id=*/*.parquet"))
        corrupt = pl.read_parquet(target).with_columns(
            pl.lit(None, dtype=pl.Int16).alias("sales")
        )
        corrupt.write_parquet(target)

        metrics = qr.collect_metrics(built_store["out_dir"])
        sales_record = next(r for r in metrics["nulls"] if r["column"] == "sales")
        assert sales_record["expected"] is False
        assert "revisar el pipeline" in sales_record["reason"]

    def test_columns_without_nulls_are_omitted(self, built_store):
        metrics = qr.collect_metrics(built_store["out_dir"])
        listed = {r["column"] for r in metrics["nulls"]}
        assert "item_id" not in listed
        assert "sales" not in listed


# ─── Documento HTML ───────────────────────────────────────────────────────────


class TestRenderHtml:
    def test_report_is_self_contained(self, built_store):
        """Sin recursos externos: el documento debe abrirse sin red.

        Es un anexo de la disertación; una dependencia externa lo dejaría
        incompleto en cuanto el enlace caducara.
        """
        document = qr.render_html(qr.collect_metrics(built_store["out_dir"]))
        assert "<link" not in document
        assert "<script" not in document
        assert "http://" not in document

    def test_headline_figures_appear_in_the_document(self, built_store):
        metrics = qr.collect_metrics(built_store["out_dir"])
        text = _text(qr.render_html(metrics))
        assert f"{metrics['overview']['rows']:,}" in text
        assert f"{metrics['overview']['series']:,}" in text

    def test_status_is_never_conveyed_by_colour_alone(self, built_store):
        """Cada indicador de estado lleva texto además del punto de color.

        Un lector con daltonismo, en impresión monocroma o con forced-colors
        activado no distingue el punto verde del rojo; la etiqueta es lo que
        hace legible el estado en esos casos.
        """
        document = qr.render_html(qr.collect_metrics(built_store["out_dir"]))
        labels = re.findall(
            r'<span class="status [^"]+"><span class="dot"></span>([^<]*)</span>',
            document,
        )
        assert labels, "el reporte no contiene ningún indicador de estado"
        for label in labels:
            assert label.strip(), "punto de color sin etiqueta de texto"

    def test_failing_gate_is_reported_as_failing(self, built_store):
        """El reporte no puede declarar 'Cumple' sobre un artefacto roto."""
        target = next(built_store["out_dir"].glob("year=*/store_id=*/*.parquet"))
        corrupt = pl.read_parquet(target).with_columns(
            pl.col("date").dt.month_start().alias(bfs.MACRO_PROVENANCE_COL)
        )
        corrupt.write_parquet(target)

        text = _text(qr.render_html(qr.collect_metrics(built_store["out_dir"])))
        assert "No cumple" in text

    def test_all_gates_pass_on_a_healthy_artifact(self, built_store):
        text = _text(qr.render_html(qr.collect_metrics(built_store["out_dir"])))
        assert "No cumple" not in text

    def test_escapes_content_from_external_sources(self, built_store, monkeypatch):
        """La procedencia viene de un JSON en disco: no debe inyectar markup."""
        metrics = qr.collect_metrics(built_store["out_dir"])
        metrics["provenance"] = {
            "source": "<script>alert(1)</script>",
            "fallback_reason": None,
        }
        document = qr.render_html(metrics)
        assert "<script>alert(1)</script>" not in document
        assert "&lt;script&gt;" in document


class TestWriteReport:
    def test_writes_a_readable_file(self, built_store, tmp_path):
        output = qr.write_report(built_store["out_dir"], tmp_path / "reporte.html")
        assert output.exists()
        assert output.read_text(encoding="utf-8").startswith("<!doctype html>")
