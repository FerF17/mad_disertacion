"""
Tests de la construcción del Feature Store (src/data/build_feature_store.py).

El feature store es el artefacto que consumen todos los sprints posteriores,
así que los tests se concentran en lo que puede corromperlo en silencio: que
el join macro pierda o duplique filas, que `snap` se resuelva contra el estado
equivocado, y que el join rompa la garantía anti look-ahead que las capas de
origen sí cumplían por separado.

Todo se construye sobre un M5 sintético con los 1.941 días reales pero solo
4 series, de modo que la suite corra en segundos sin tocar los 312 MB del
artefacto real.
"""

from datetime import date

import pandas as pd
import polars as pl
import pytest

from src.config import M5_SALES_LAST_D
from src.data import build_feature_store as bfs
from src.data import etl_m5
from src.data.align import monthly_to_daily
from src.data.schemas import SchemaValidationError, feature_store_schema, validate

# ─── Construcción del entorno sintético ───────────────────────────────────────

_SERIES = [
    ("FOODS_3_001", "FOODS_3", "FOODS", "CA_1", "CA"),
    ("FOODS_3_002", "FOODS_3", "FOODS", "CA_1", "CA"),
    ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES", "TX_1", "TX"),
    ("HOUSEHOLD_2_001", "HOUSEHOLD_2", "HOUSEHOLD", "TX_1", "TX"),
]

_START = date(2011, 1, 29)
_END = date(2016, 5, 22)


def _synthetic_m5_long() -> pl.DataFrame:
    """Tabla long con los 1.941 días reales del M5 y 4 series."""
    dates = pl.date_range(_START, _END, "1d", eager=True)
    assert len(dates) == M5_SALES_LAST_D

    calendar = pl.DataFrame({"date": dates}).with_columns(
        pl.int_range(1, M5_SALES_LAST_D + 1).cast(pl.Int16).alias("d"),
        (11101 + pl.int_range(0, M5_SALES_LAST_D) // 7)
        .cast(pl.Int32)
        .alias("wm_yr_wk"),
        (pl.int_range(0, M5_SALES_LAST_D) % 7 + 1).cast(pl.Int8).alias("wday"),
        pl.col("date").dt.month().cast(pl.Int8).alias("month"),
        pl.col("date").dt.year().cast(pl.Int16).alias("year"),
        pl.lit(None, dtype=pl.String).alias("event_name_1"),
        pl.lit(None, dtype=pl.String).alias("event_type_1"),
        pl.lit(None, dtype=pl.String).alias("event_name_2"),
        pl.lit(None, dtype=pl.String).alias("event_type_2"),
        # Banderas SNAP distintas por estado: así un cruce equivocado en la
        # resolución de `snap` produce un valor detectablemente incorrecto.
        pl.lit(1, dtype=pl.Int8).alias("snap_CA"),
        pl.lit(0, dtype=pl.Int8).alias("snap_TX"),
        pl.lit(1, dtype=pl.Int8).alias("snap_WI"),
    )

    series = pl.DataFrame(
        {
            "item_id": [s[0] for s in _SERIES],
            "dept_id": [s[1] for s in _SERIES],
            "cat_id": [s[2] for s in _SERIES],
            "store_id": [s[3] for s in _SERIES],
            "state_id": [s[4] for s in _SERIES],
        }
    )

    return series.join(calendar, how="cross").with_columns(
        (pl.col("d") % 7).cast(pl.Int16).alias("sales"),
        pl.lit(2.5, dtype=pl.Float32).alias("sell_price"),
    )


def _synthetic_macro(prefix: str, provenance: str, columns: dict[str, float]):
    """Capa macro diaria alineada con la función real de anti look-ahead."""
    months = pd.date_range("2010-01-01", "2016-12-01", freq="MS")
    monthly = pd.DataFrame(
        {
            name: [base + i for i in range(len(months))]
            for name, base in columns.items()
        },
        index=months,
        dtype="float64",
    )
    return monthly_to_daily(
        monthly,
        start=str(_START),
        end=str(_END),
        prefix=prefix,
        provenance_col=provenance,
    )


@pytest.fixture()
def store_env(tmp_path, monkeypatch):
    """Monta m5_long, fred_daily y census_daily sintéticos en tmp_path."""
    source_dir = tmp_path / "m5_long"
    long_frame = _synthetic_m5_long().select(
        [
            "item_id",
            "dept_id",
            "cat_id",
            "store_id",
            "state_id",
            "d",
            "date",
            "sales",
            "wm_yr_wk",
            "sell_price",
            "wday",
            "month",
            "year",
            "event_name_1",
            "event_type_1",
            "event_name_2",
            "event_type_2",
            "snap_CA",
            "snap_TX",
            "snap_WI",
        ]
    )
    for store_id in long_frame["store_id"].unique().to_list():
        etl_m5.write_store_partitions(
            long_frame.filter(pl.col("store_id") == store_id), store_id, source_dir
        )

    fred_path = tmp_path / "fred_daily.parquet"
    census_path = tmp_path / "census_daily.parquet"
    _synthetic_macro(
        "fred_", "fred_source_month", {"UNRATE": 5.0, "CPIAUCSL": 200.0}
    ).to_parquet(fred_path)
    _synthetic_macro(
        "census_", "census_source_month", {"marts_4400A": 300000.0}
    ).to_parquet(census_path)

    monkeypatch.setattr(bfs, "FRED_DAILY_PATH", fred_path)
    monkeypatch.setattr(bfs, "CENSUS_DAILY_PATH", census_path)

    return {
        "source_dir": source_dir,
        "out_dir": tmp_path / "feature_store",
        "fred_path": fred_path,
        "census_path": census_path,
        "tmp_path": tmp_path,
    }


# ─── Capa macro ───────────────────────────────────────────────────────────────


class TestLoadMacroLayer:
    def test_combines_both_sources(self, store_env):
        macro, fred_cols, census_cols = bfs.load_macro_layer()
        assert fred_cols == ["fred_UNRATE", "fred_CPIAUCSL"]
        assert census_cols == ["census_marts_4400A"]
        assert macro.height == M5_SALES_LAST_D

    def test_unifies_provenance_into_one_column(self, store_env):
        """Ambas fuentes comparten rezago, así que basta una sola procedencia."""
        macro, _, _ = bfs.load_macro_layer()
        assert bfs.MACRO_PROVENANCE_COL in macro.columns
        assert "census_source_month" not in macro.columns

    def test_divergent_lags_are_rejected(self, store_env):
        """Si una capa se generó con otro rezago, el store mezclaría criterios.

        Es el escenario en que alguien reconstruye solo FRED con lag=2 y deja
        Census en lag=1: cada fuente sería individualmente correcta pero el
        artefacto combinado tendría dos garantías distintas.
        """
        shifted = monthly_to_daily(
            pd.DataFrame(
                {"marts_4400A": [1.0] * 84},
                index=pd.date_range("2010-01-01", periods=84, freq="MS"),
            ),
            start=str(_START),
            end=str(_END),
            lag_months=2,
            prefix="census_",
            provenance_col="census_source_month",
        )
        shifted.to_parquet(store_env["census_path"])

        with pytest.raises(bfs.MacroAlignmentMismatch, match="rezagos distintos"):
            bfs.load_macro_layer()

    def test_missing_layer_gives_actionable_error(self, store_env, monkeypatch):
        monkeypatch.setattr(
            bfs, "FRED_DAILY_PATH", store_env["tmp_path"] / "ausente.parquet"
        )
        with pytest.raises(FileNotFoundError, match="make etl-fred-daily"):
            bfs.load_macro_layer()


# ─── Resolución de SNAP ───────────────────────────────────────────────────────


class TestSnapResolution:
    def test_snap_matches_the_state_of_the_row(self, store_env):
        """El fixture usa snap_CA=1 y snap_TX=0: un cruce erróneo se ve."""
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        frame = bfs.load_feature_store(base_dir=store_env["out_dir"]).collect()

        ca = frame.filter(pl.col("state_id") == "CA")["snap"].unique().to_list()
        tx = frame.filter(pl.col("state_id") == "TX")["snap"].unique().to_list()
        assert ca == [1]
        assert tx == [0]

    def test_per_state_flags_are_dropped(self, store_env):
        """Conservarlas duplicaría información ya resuelta y confundiría a S2."""
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        columns = (
            bfs.load_feature_store(base_dir=store_env["out_dir"])
            .collect_schema()
            .names()
        )
        assert not any(c.startswith("snap_") for c in columns)
        assert "snap" in columns


# ─── Join macro ───────────────────────────────────────────────────────────────


class TestMacroJoin:
    def test_row_count_is_preserved(self, store_env):
        """El join macro no puede perder ni duplicar filas de ventas.

        Perder filas sesgaría el WRMSSE; duplicarlas inflaría el peso de las
        series afectadas en la ponderación por volumen.
        """
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        frame = bfs.load_feature_store(base_dir=store_env["out_dir"]).collect()
        assert frame.height == len(_SERIES) * M5_SALES_LAST_D

    def test_macro_values_have_no_nulls(self, store_env):
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        frame = bfs.load_feature_store(base_dir=store_env["out_dir"]).collect()
        for col in ("fred_UNRATE", "fred_CPIAUCSL", "census_marts_4400A"):
            assert frame[col].null_count() == 0

    def test_macro_value_corresponds_to_the_lagged_month(self, store_env):
        """Se verifica el valor, no solo que la columna exista."""
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        frame = bfs.load_feature_store(base_dir=store_env["out_dir"]).collect()
        row = frame.filter(pl.col("date") == date(2011, 3, 15)).row(0, named=True)
        # La serie sintética vale 5.0 en 2010-01 y crece 1 por mes: 2011-02
        # es el mes 13 (índice 13) → 18.0.
        assert row[bfs.MACRO_PROVENANCE_COL] == date(2011, 2, 1)
        assert row["fred_UNRATE"] == pytest.approx(18.0)

    def test_join_preserves_the_anti_look_ahead_guarantee(self, store_env):
        """La garantía se revalida DESPUÉS del join, no solo en la capa macro."""
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        frame = bfs.load_feature_store(base_dir=store_env["out_dir"]).collect()
        assert (frame[bfs.MACRO_PROVENANCE_COL] < frame["date"].dt.month_start()).all()


# ─── Contrato del artefacto ───────────────────────────────────────────────────


class TestContract:
    def test_output_satisfies_the_dynamic_schema(self, store_env):
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        frame = bfs.load_feature_store(base_dir=store_env["out_dir"]).collect()
        schema = feature_store_schema(
            fred_columns=["fred_UNRATE", "fred_CPIAUCSL"],
            census_columns=["census_marts_4400A"],
        )
        validate(frame, schema, "feature_store")

    def test_contract_rejects_derived_features(self, store_env):
        """S2 no debe poder escribir lags en la capa base (strict=True)."""
        schema = feature_store_schema(
            fred_columns=["fred_UNRATE", "fred_CPIAUCSL"],
            census_columns=["census_marts_4400A"],
        )
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        frame = bfs.load_feature_store(base_dir=store_env["out_dir"]).collect()
        contaminated = frame.with_columns(pl.col("sales").shift(7).alias("sales_lag_7"))
        with pytest.raises(SchemaValidationError):
            validate(contaminated, schema, "feature_store")


# ─── Verificación e idempotencia ──────────────────────────────────────────────


class TestVerifyIntegrity:
    def test_rejects_missing_directory(self, tmp_path):
        assert bfs.verify_integrity(tmp_path / "no-existe") is False

    def test_accepts_well_formed_store(self, store_env):
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        assert bfs.verify_integrity(store_env["out_dir"], expect_full=False) is True

    def test_detects_injected_look_ahead(self, store_env):
        """Se corrompe el artefacto a propósito: una verificación que solo se
        prueba sobre datos correctos no demuestra que sirva."""
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        target = next(store_env["out_dir"].glob("year=*/store_id=*/*.parquet"))
        corrupt = pl.read_parquet(target).with_columns(
            pl.col("date").dt.month_start().alias(bfs.MACRO_PROVENANCE_COL)
        )
        corrupt.write_parquet(target)

        assert bfs.verify_integrity(store_env["out_dir"], expect_full=False) is False

    def test_detects_null_macro_values(self, store_env):
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        target = next(store_env["out_dir"].glob("year=*/store_id=*/*.parquet"))
        corrupt = pl.read_parquet(target).with_columns(
            pl.lit(None, dtype=pl.Float32).alias("fred_UNRATE")
        )
        corrupt.write_parquet(target)

        assert bfs.verify_integrity(store_env["out_dir"], expect_full=False) is False

    def test_full_count_is_required_when_asked(self, store_env):
        """La fuente sintética no alcanza el conteo del M5 real."""
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        assert bfs.verify_integrity(store_env["out_dir"], expect_full=True) is False


class TestIdempotence:
    def test_second_run_does_not_rewrite(self, store_env):
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        marker = next(store_env["out_dir"].glob("year=*/store_id=*/*.parquet"))
        mtime = marker.stat().st_mtime_ns

        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=False,
            expect_full=False,
        )
        assert marker.stat().st_mtime_ns == mtime

    def test_missing_source_reports_failure(self, store_env, tmp_path):
        assert (
            bfs.build_feature_store(
                out_dir=store_env["out_dir"],
                source_dir=tmp_path / "sin-particiones",
                force=True,
                expect_full=False,
            )
            is False
        )


class TestLoadFeatureStore:
    def test_year_filter_selects_partitions(self, store_env):
        bfs.build_feature_store(
            out_dir=store_env["out_dir"],
            source_dir=store_env["source_dir"],
            force=True,
            expect_full=False,
        )
        subset = bfs.load_feature_store(
            years=[2013], base_dir=store_env["out_dir"]
        ).collect()
        assert subset["year"].unique().to_list() == [2013]

    def test_raises_when_nothing_matches(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="feature-store"):
            bfs.load_feature_store(years=[1999], base_dir=tmp_path)
