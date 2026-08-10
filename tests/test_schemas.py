"""
Tests de los contratos de datos definidos en src/data/schemas.py.

Estos tests no validan datos reales: validan que los CONTRATOS estén bien
formados y que rechacen efectivamente los datos corruptos que dicen rechazar.
Un contrato que acepta cualquier cosa es peor que no tener contrato, porque
da una falsa sensación de garantía al resto del pipeline.
"""

import pandas as pd
import polars as pl
import pytest

from src.config import FRED_COLUMN_PREFIX, FRED_CORE_INDICATORS, M5_SALES_LAST_D
from src.data.schemas import (
    CALENDAR_SCHEMA,
    FRED_DAILY_SCHEMA,
    M5_LONG_SCHEMA,
    SELL_PRICES_SCHEMA,
    SchemaValidationError,
    feature_store_schema,
    validate,
)

# ─── Fixtures locales ─────────────────────────────────────────────────────────


@pytest.fixture()
def valid_m5_long() -> pl.DataFrame:
    """Un frame mínimo que satisface M5_LONG_SCHEMA (3 filas, 2 SKUs)."""
    return pl.DataFrame(
        {
            "item_id": ["FOODS_3_001", "FOODS_3_001", "HOBBIES_1_001"],
            "dept_id": ["FOODS_3", "FOODS_3", "HOBBIES_1"],
            "cat_id": ["FOODS", "FOODS", "HOBBIES"],
            "store_id": ["CA_1", "CA_1", "TX_2"],
            "state_id": ["CA", "CA", "TX"],
            "d": pl.Series([1, 2, 1], dtype=pl.Int16),
            "date": pl.Series(["2011-01-29", "2011-01-30", "2011-01-29"]).str.to_date(),
            "sales": pl.Series([0, 12, 3], dtype=pl.Int16),
            "wm_yr_wk": pl.Series([11101, 11101, 11101], dtype=pl.Int32),
            "sell_price": pl.Series([2.5, 2.5, None], dtype=pl.Float32),
            "wday": pl.Series([1, 2, 1], dtype=pl.Int8),
            "month": pl.Series([1, 1, 1], dtype=pl.Int8),
            "year": pl.Series([2011, 2011, 2011], dtype=pl.Int16),
            "event_name_1": [None, None, None],
            "event_type_1": [None, None, None],
            "event_name_2": [None, None, None],
            "event_type_2": [None, None, None],
            "snap_CA": pl.Series([0, 1, 0], dtype=pl.Int8),
            "snap_TX": pl.Series([0, 0, 1], dtype=pl.Int8),
            "snap_WI": pl.Series([0, 0, 0], dtype=pl.Int8),
        }
    )


@pytest.fixture()
def valid_calendar() -> pl.DataFrame:
    """Dos días de calendario que satisfacen CALENDAR_SCHEMA."""
    return pl.DataFrame(
        {
            "date": pl.Series(["2011-01-29", "2011-01-30"]).str.to_date(),
            "wm_yr_wk": pl.Series([11101, 11101], dtype=pl.Int32),
            "wday": pl.Series([1, 2], dtype=pl.Int8),
            "month": pl.Series([1, 1], dtype=pl.Int8),
            "year": pl.Series([2011, 2011], dtype=pl.Int16),
            "d": pl.Series([1, 2], dtype=pl.Int16),
            "event_name_1": [None, "SuperBowl"],
            "event_type_1": [None, "Sporting"],
            "event_name_2": [None, None],
            "event_type_2": [None, None],
            "snap_CA": pl.Series([0, 1], dtype=pl.Int8),
            "snap_TX": pl.Series([0, 1], dtype=pl.Int8),
            "snap_WI": pl.Series([0, 1], dtype=pl.Int8),
        }
    )


# ─── El contrato acepta datos correctos ───────────────────────────────────────


class TestContractsAcceptValidData:
    def test_m5_long_accepts_valid_frame(self, valid_m5_long):
        validate(valid_m5_long, M5_LONG_SCHEMA, "m5_long")

    def test_calendar_accepts_valid_frame(self, valid_calendar):
        validate(valid_calendar, CALENDAR_SCHEMA, "calendar")

    def test_m5_long_allows_null_sell_price(self, valid_m5_long):
        """Un SKU aún no introducido en la tienda no tiene precio publicado.

        El join con sell_prices deja NULL en esos días; el contrato debe
        admitirlo o el ETL fallaría en ~19% de las filas del M5.
        """
        assert valid_m5_long["sell_price"].null_count() == 1
        validate(valid_m5_long, M5_LONG_SCHEMA, "m5_long")


# ─── El contrato rechaza datos corruptos ──────────────────────────────────────


class TestContractsRejectCorruptData:
    def test_m5_long_rejects_null_sales(self, valid_m5_long):
        """Un día sin ventas debe ser 0 explícito, nunca NULL.

        Si el wide→long dejara NULLs, el WRMSSE se calcularía sobre un
        denominador distinto y los resultados no serían comparables con la
        literatura del M5.
        """
        corrupt = valid_m5_long.with_columns(
            pl.when(pl.col("d") == 1)
            .then(None)
            .otherwise(pl.col("sales"))
            .cast(pl.Int16)
            .alias("sales")
        )
        with pytest.raises(SchemaValidationError, match="m5_long"):
            validate(corrupt, M5_LONG_SCHEMA, "m5_long")

    def test_m5_long_rejects_negative_sales(self, valid_m5_long):
        corrupt = valid_m5_long.with_columns(
            pl.Series("sales", [-1, 12, 3], dtype=pl.Int16)
        )
        with pytest.raises(SchemaValidationError):
            validate(corrupt, M5_LONG_SCHEMA, "m5_long")

    def test_m5_long_rejects_day_index_beyond_available_data(self, valid_m5_long):
        """d no puede exceder d_1941: más allá no existen ventas observadas.

        Protege contra el error de usar el rango de calendar.csv (1.969 días)
        como si fueran días con ventas disponibles.
        """
        corrupt = valid_m5_long.with_columns(
            pl.Series("d", [M5_SALES_LAST_D + 1, 2, 1], dtype=pl.Int16)
        )
        with pytest.raises(SchemaValidationError):
            validate(corrupt, M5_LONG_SCHEMA, "m5_long")

    def test_m5_long_rejects_unknown_category(self, valid_m5_long):
        corrupt = valid_m5_long.with_columns(
            pl.Series("cat_id", ["FOODS", "FOODS", "GROCERY"])
        )
        with pytest.raises(SchemaValidationError):
            validate(corrupt, M5_LONG_SCHEMA, "m5_long")

    def test_m5_long_rejects_extra_column(self, valid_m5_long):
        """strict=True: un feature derivado no pertenece a la capa silver.

        Evita que el feature engineering de S2 contamine el artefacto base.
        """
        corrupt = valid_m5_long.with_columns(
            pl.Series("sales_lag_7", [0, 0, 0], dtype=pl.Int16)
        )
        with pytest.raises(SchemaValidationError):
            validate(corrupt, M5_LONG_SCHEMA, "m5_long")

    def test_calendar_rejects_invalid_event_type(self, valid_calendar):
        corrupt = valid_calendar.with_columns(
            pl.Series("event_type_1", [None, "Promotional"])
        )
        with pytest.raises(SchemaValidationError):
            validate(corrupt, CALENDAR_SCHEMA, "calendar")

    def test_sell_prices_rejects_zero_price(self):
        corrupt = pl.DataFrame(
            {
                "store_id": ["CA_1"],
                "item_id": ["FOODS_3_001"],
                "wm_yr_wk": pl.Series([11101], dtype=pl.Int32),
                "sell_price": pl.Series([0.0], dtype=pl.Float32),
            }
        )
        with pytest.raises(SchemaValidationError):
            validate(corrupt, SELL_PRICES_SCHEMA, "sell_prices")


# ─── Contrato dinámico del feature store ──────────────────────────────────────


class TestFeatureStoreSchema:
    def test_replaces_snap_flags_with_resolved_column(self):
        """El store colapsa snap_CA/TX/WI en un único `snap` según state_id."""
        schema = feature_store_schema()
        assert "snap" in schema.columns
        assert not any(c.startswith("snap_") for c in schema.columns)

    def test_includes_prefixed_macro_columns(self):
        schema = feature_store_schema()
        for indicator in FRED_CORE_INDICATORS:
            assert f"{FRED_COLUMN_PREFIX}{indicator}" in schema.columns

    def test_carries_macro_provenance_column(self):
        """macro_source_month hace auditable la ausencia de look-ahead (R07)."""
        assert "macro_source_month" in feature_store_schema().columns

    def test_custom_column_lists_are_respected(self):
        schema = feature_store_schema(
            fred_columns=["fred_UNRATE"], census_columns=["census_marts_total"]
        )
        assert "fred_UNRATE" in schema.columns
        assert "census_marts_total" in schema.columns
        assert "fred_PCE" not in schema.columns


# ─── Utilidad validate() ──────────────────────────────────────────────────────


class TestValidateHelper:
    def test_sampling_reduces_validated_rows(self, valid_m5_long):
        """Con sample=1 el frame grande no se valida completo.

        Es el mecanismo que hace viable validar 59 M de filas sin que la
        validación cueste más que la transformación.
        """
        big = pl.concat([valid_m5_long] * 10)
        validate(big, M5_LONG_SCHEMA, "m5_long", sample=1)

    def test_accepts_lazyframe_with_sampling(self, valid_m5_long):
        validate(valid_m5_long.lazy(), M5_LONG_SCHEMA, "m5_long", sample=2)

    def test_error_message_names_the_artifact(self, valid_m5_long):
        corrupt = valid_m5_long.drop("sales")
        with pytest.raises(SchemaValidationError, match="artefacto 'm5_long'"):
            validate(corrupt, M5_LONG_SCHEMA, "m5_long")

    def test_fred_daily_requires_provenance_column(self):
        """Sin fred_source_month no se puede auditar el rezago de 1 mes."""
        frame = pd.DataFrame(
            {f"{FRED_COLUMN_PREFIX}UNRATE": [5.0, 5.0]},
            index=pd.DatetimeIndex(["2011-02-01", "2011-02-02"], name="date"),
        )
        with pytest.raises(SchemaValidationError):
            validate(frame, FRED_DAILY_SCHEMA, "fred_daily")
