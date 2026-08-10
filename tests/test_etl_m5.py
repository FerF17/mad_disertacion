"""
Tests del pipeline ETL M5 (src/data/etl_m5.py).

Los tests construyen un M5 sintético en miniatura — mismo número de días que
el real (1.941) pero solo 4 SKUs — y redirigen las rutas del módulo hacia él.
Así se ejercita el camino completo (unpivot, joins, particionado, lectura)
sin depender de los 476 MB de CSV reales ni de credenciales de Kaggle.
"""

import polars as pl
import pytest

from src.config import M5_SALES_LAST_D
from src.data import etl_m5
from src.data.schemas import M5_LONG_SCHEMA, SchemaValidationError, validate

# ─── Construcción del M5 sintético ────────────────────────────────────────────

_ITEMS = [
    ("FOODS_3_001", "FOODS_3", "FOODS"),
    ("FOODS_3_002", "FOODS_3", "FOODS"),
    ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES"),
    ("HOUSEHOLD_2_001", "HOUSEHOLD_2", "HOUSEHOLD"),
]
_STORES = [("CA_1", "CA"), ("TX_1", "TX")]

# Ítem cuyo precio se omite en las primeras semanas: reproduce el caso real de
# un SKU aún no introducido en la tienda, que debe quedar con sell_price nulo.
_LATE_ITEM = "HOBBIES_1_001"
_LATE_ITEM_FIRST_WEEK = 11150


def _synthetic_calendar() -> pl.DataFrame:
    """Calendario de 1.941 días consecutivos desde 2011-01-29.

    Reproduce la estructura de `calendar.csv` incluida la columna redundante
    `weekday`, que el ETL debe descartar.
    """
    base = pl.DataFrame({"i": list(range(M5_SALES_LAST_D))}).with_columns(
        (pl.date(2011, 1, 29) + pl.duration(days=pl.col("i"))).alias("date")
    )
    return base.select(
        pl.col("date").dt.strftime("%Y-%m-%d").alias("date"),
        # Cualquier valor dentro del rango de CALENDAR_SCHEMA sirve; lo que
        # importa es que sea constante por semana para el join de precios.
        (11101 + pl.col("i") // 7).cast(pl.Int32).alias("wm_yr_wk"),
        pl.lit("Saturday").alias("weekday"),
        (pl.col("i") % 7 + 1).cast(pl.Int8).alias("wday"),
        pl.col("date").dt.month().cast(pl.Int8).alias("month"),
        pl.col("date").dt.year().cast(pl.Int16).alias("year"),
        ("d_" + (pl.col("i") + 1).cast(pl.String)).alias("d"),
        pl.when(pl.col("i") == 5)
        .then(pl.lit("SuperBowl"))
        .otherwise(None)
        .alias("event_name_1"),
        pl.when(pl.col("i") == 5)
        .then(pl.lit("Sporting"))
        .otherwise(None)
        .alias("event_type_1"),
        pl.lit(None, dtype=pl.String).alias("event_name_2"),
        pl.lit(None, dtype=pl.String).alias("event_type_2"),
        (pl.col("i") % 3 == 0).cast(pl.Int8).alias("snap_CA"),
        (pl.col("i") % 4 == 0).cast(pl.Int8).alias("snap_TX"),
        (pl.col("i") % 5 == 0).cast(pl.Int8).alias("snap_WI"),
    )


def _synthetic_sales() -> pl.DataFrame:
    """Ventas en formato wide: 8 series (4 ítems × 2 tiendas) × 1.941 días."""
    rows = []
    for item_id, dept_id, cat_id in _ITEMS:
        for store_id, state_id in _STORES:
            row: dict[str, object] = {
                "id": f"{item_id}_{store_id}_evaluation",
                "item_id": item_id,
                "dept_id": dept_id,
                "cat_id": cat_id,
                "store_id": store_id,
                "state_id": state_id,
            }
            # Patrón determinista con ceros frecuentes, como el M5 real.
            for d in range(1, M5_SALES_LAST_D + 1):
                row[f"d_{d}"] = 0 if d % 3 else (d % 17)
            rows.append(row)
    return pl.DataFrame(rows)


def _synthetic_prices(calendar: pl.DataFrame) -> pl.DataFrame:
    """Precios semanales; _LATE_ITEM no tiene precio en las primeras semanas."""
    weeks = calendar["wm_yr_wk"].unique().sort().to_list()
    rows = []
    for store_id, _ in _STORES:
        for item_id, _, _ in _ITEMS:
            for week in weeks:
                if item_id == _LATE_ITEM and week < _LATE_ITEM_FIRST_WEEK:
                    continue
                rows.append(
                    {
                        "store_id": store_id,
                        "item_id": item_id,
                        "wm_yr_wk": week,
                        "sell_price": 2.50,
                    }
                )
    return pl.DataFrame(rows)


@pytest.fixture()
def m5_raw(tmp_path, monkeypatch):
    """Escribe el M5 sintético y redirige las rutas del módulo hacia él."""
    calendar = _synthetic_calendar()
    calendar.write_csv(tmp_path / "calendar.csv")
    _synthetic_sales().write_csv(tmp_path / "sales_train_evaluation.csv")
    _synthetic_prices(calendar).write_csv(tmp_path / "sell_prices.csv")

    monkeypatch.setattr(etl_m5, "CALENDAR_FILE", tmp_path / "calendar.csv")
    monkeypatch.setattr(etl_m5, "SALES_FILE", tmp_path / "sales_train_evaluation.csv")
    monkeypatch.setattr(etl_m5, "PRICES_FILE", tmp_path / "sell_prices.csv")
    return tmp_path


# ─── Carga de fuentes ─────────────────────────────────────────────────────────


class TestLoadCalendar:
    def test_converts_day_index_to_integer(self, m5_raw):
        """`d` pasa de "d_123" a 123: el join con ventas es numérico."""
        calendar = etl_m5.load_calendar()
        assert calendar["d"].dtype == pl.Int16
        assert calendar["d"].min() == 1
        assert calendar["d"].max() == M5_SALES_LAST_D

    def test_drops_redundant_weekday_column(self, m5_raw):
        """`weekday` es el nombre del día; `wday` ya lo codifica numéricamente."""
        assert "weekday" not in etl_m5.load_calendar().columns

    def test_output_satisfies_contract(self, m5_raw):
        etl_m5.load_calendar()  # valida internamente; lanzaría si fallara


class TestListStores:
    def test_returns_sorted_unique_stores(self, m5_raw):
        assert etl_m5.list_stores() == ["CA_1", "TX_1"]


# ─── Transformación wide → long ───────────────────────────────────────────────


class TestBuildStoreFrame:
    def test_row_count_is_items_times_days(self, m5_raw):
        frame = etl_m5.build_store_frame("CA_1", etl_m5.load_calendar())
        assert frame.height == len(_ITEMS) * M5_SALES_LAST_D

    def test_output_columns_match_contract_exactly(self, m5_raw):
        """El ETL deriva su orden de columnas del contrato, no de una lista propia."""
        frame = etl_m5.build_store_frame("CA_1", etl_m5.load_calendar())
        assert frame.columns == list(M5_LONG_SCHEMA.columns)

    def test_result_validates_against_contract(self, m5_raw):
        frame = etl_m5.build_store_frame("CA_1", etl_m5.load_calendar())
        validate(frame, M5_LONG_SCHEMA, "m5_long")

    def test_only_requested_store_is_included(self, m5_raw):
        frame = etl_m5.build_store_frame("TX_1", etl_m5.load_calendar())
        assert frame["store_id"].unique().to_list() == ["TX_1"]
        assert frame["state_id"].unique().to_list() == ["TX"]

    def test_left_join_preserves_rows_without_price(self, m5_raw):
        """Un SKU sin precio publicado conserva sus filas con sell_price nulo.

        Un INNER join descartaría esas filas y truncaría el histórico de ventas
        cero previo a la introducción del ítem, que es señal legítima.
        """
        frame = etl_m5.build_store_frame("CA_1", etl_m5.load_calendar())
        late = frame.filter(pl.col("item_id") == _LATE_ITEM)
        assert late.height == M5_SALES_LAST_D, "no se perdió ninguna fila"
        assert late["sell_price"].null_count() > 0, "los días sin precio quedan nulos"
        assert late["sales"].null_count() == 0, "las ventas nunca son nulas"

    def test_sales_are_never_null(self, m5_raw):
        frame = etl_m5.build_store_frame("CA_1", etl_m5.load_calendar())
        assert frame["sales"].null_count() == 0

    def test_dept_filter_restricts_output(self, m5_raw):
        frame = etl_m5.build_store_frame(
            "CA_1", etl_m5.load_calendar(), depts=["FOODS_3"]
        )
        assert frame["dept_id"].unique().to_list() == ["FOODS_3"]
        assert frame.height == 2 * M5_SALES_LAST_D

    def test_calendar_join_assigns_correct_date(self, m5_raw):
        """d_1 debe corresponder al 2011-01-29, primer día del M5."""
        frame = etl_m5.build_store_frame("CA_1", etl_m5.load_calendar())
        first = frame.filter(pl.col("d") == 1)["date"].unique().to_list()
        assert [str(d) for d in first] == ["2011-01-29"]


# ─── Escritura y lectura de particiones ───────────────────────────────────────


class TestPartitioning:
    def test_writes_one_file_per_year(self, m5_raw, tmp_path):
        frame = etl_m5.build_store_frame("CA_1", etl_m5.load_calendar())
        out = tmp_path / "out"
        written = etl_m5.write_store_partitions(frame, "CA_1", out)
        assert written == frame["year"].n_unique()

    def test_partition_layout_is_hive_style(self, m5_raw, tmp_path):
        """La ruta debe ser year=YYYY/store_id=XX para permitir selección por glob."""
        frame = etl_m5.build_store_frame("CA_1", etl_m5.load_calendar())
        out = tmp_path / "out"
        etl_m5.write_store_partitions(frame, "CA_1", out)
        assert (out / "year=2011" / "store_id=CA_1" / "part-0.parquet").exists()

    def test_partition_columns_survive_the_round_trip(self, m5_raw, tmp_path):
        """year y store_id se guardan DENTRO del archivo, no solo en la ruta.

        Se leen con hive_partitioning=False para que los tipos vengan del
        Parquet (year → Int16) y no de inferir sobre nombres de directorio.
        """
        frame = etl_m5.build_store_frame("CA_1", etl_m5.load_calendar())
        out = tmp_path / "out"
        etl_m5.write_store_partitions(frame, "CA_1", out)
        back = etl_m5.load_m5_long(base_dir=out).collect()
        assert back["year"].dtype == pl.Int16
        assert back["store_id"].unique().to_list() == ["CA_1"]
        validate(back, M5_LONG_SCHEMA, "m5_long")


class TestLoadM5Long:
    def test_year_filter_reads_only_that_partition(self, m5_raw, tmp_path):
        frame = etl_m5.build_store_frame("CA_1", etl_m5.load_calendar())
        out = tmp_path / "out"
        etl_m5.write_store_partitions(frame, "CA_1", out)
        subset = etl_m5.load_m5_long(years=[2012], base_dir=out).collect()
        assert subset["year"].unique().to_list() == [2012]

    def test_raises_when_no_partition_matches(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="etl-m5"):
            etl_m5.load_m5_long(years=[1999], base_dir=tmp_path)


# ─── ETL completo y verificación ──────────────────────────────────────────────


class TestRunEtl:
    def test_end_to_end_produces_valid_artifact(self, m5_raw, tmp_path):
        out = tmp_path / "m5_long"
        assert etl_m5.run_etl(out_dir=out, force=True, expect_full=False) is True

        back = etl_m5.load_m5_long(base_dir=out).collect()
        assert back.height == len(_ITEMS) * len(_STORES) * M5_SALES_LAST_D
        validate(back, M5_LONG_SCHEMA, "m5_long")

    def test_is_idempotent(self, m5_raw, tmp_path):
        """Una segunda corrida no reconstruye si el artefacto ya es íntegro."""
        out = tmp_path / "m5_long"
        etl_m5.run_etl(out_dir=out, force=True, expect_full=False)
        marker = next(out.glob("year=*/store_id=*/*.parquet"))
        mtime = marker.stat().st_mtime_ns

        etl_m5.run_etl(out_dir=out, force=False, expect_full=False)
        assert marker.stat().st_mtime_ns == mtime, "el archivo fue reescrito"

    def test_rebuilds_when_existing_artifact_fails_verification(self, m5_raw, tmp_path):
        """Un artefacto que no cumple lo exigido se reconstruye sin pedir --force.

        Es la salvaguarda contra quedarse con el subset de una corrida previa
        y entrenar sobre él creyendo que es el dataset completo. La corrida
        devuelve False porque la fuente sintética tampoco alcanza el conteo
        del M5 real, pero el artefacto sí se regeneró con todas las tiendas.
        """
        out = tmp_path / "m5_long"
        etl_m5.run_etl(out_dir=out, stores=["CA_1"], force=True)
        assert etl_m5.load_m5_long(base_dir=out).collect()["store_id"].n_unique() == 1

        assert etl_m5.run_etl(out_dir=out, force=False, expect_full=True) is False
        assert etl_m5.load_m5_long(base_dir=out).collect()["store_id"].n_unique() == 2

    def test_force_rebuilds_from_scratch(self, m5_raw, tmp_path):
        out = tmp_path / "m5_long"
        etl_m5.run_etl(out_dir=out, force=True, expect_full=False)
        stale = out / "year=2011" / "store_id=CA_1" / "stale.parquet"
        stale.touch()

        etl_m5.run_etl(out_dir=out, force=True)
        assert not stale.exists(), "--force debe limpiar el destino previo"

    def test_reports_failure_when_source_is_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(etl_m5, "SALES_FILE", tmp_path / "ausente.csv")
        assert etl_m5.run_etl(out_dir=tmp_path / "out", force=True) is False


class TestVerifyIntegrity:
    def test_rejects_missing_directory(self, tmp_path):
        assert etl_m5.verify_integrity(tmp_path / "no-existe") is False

    def test_rejects_directory_without_parquet(self, tmp_path):
        (tmp_path / "vacio").mkdir()
        assert etl_m5.verify_integrity(tmp_path / "vacio") is False

    def test_rejects_incomplete_day_coverage(self, m5_raw, tmp_path):
        """Faltar días es el síntoma de un unpivot truncado o un join roto."""
        frame = etl_m5.build_store_frame("CA_1", etl_m5.load_calendar()).filter(
            pl.col("d") < 100
        )
        out = tmp_path / "out"
        etl_m5.write_store_partitions(frame, "CA_1", out)
        assert etl_m5.verify_integrity(out, expect_full=False) is False

    def test_accepts_subset_when_full_count_not_required(self, m5_raw, tmp_path):
        out = tmp_path / "out"
        etl_m5.run_etl(out_dir=out, stores=["CA_1"], force=True)
        assert etl_m5.verify_integrity(out, expect_full=False) is True

    def test_rejects_subset_when_full_count_required(self, m5_raw, tmp_path):
        """El conteo exacto protege contra un ETL que omite tiendas en silencio."""
        out = tmp_path / "out"
        etl_m5.run_etl(out_dir=out, stores=["CA_1"], force=True)
        assert etl_m5.verify_integrity(out, expect_full=True) is False


# ─── Contrato como red de seguridad del ETL ───────────────────────────────────


class TestContractCatchesEtlRegressions:
    def test_contract_rejects_frame_with_dropped_column(self, m5_raw):
        """Si una refactorización perdiera una columna, el contrato lo detecta."""
        frame = etl_m5.build_store_frame("CA_1", etl_m5.load_calendar()).drop(
            "sell_price"
        )
        with pytest.raises(SchemaValidationError):
            validate(frame, M5_LONG_SCHEMA, "m5_long")
