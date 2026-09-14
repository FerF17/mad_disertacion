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

from src.config import (
    CENSUS_COLUMN_PREFIX,
    CENSUS_MARTS_CATEGORIES,
    FRED_COLUMN_PREFIX,
    FRED_CORE_INDICATORS,
    FRED_EXTENDED_INDICATORS,
    M5_SALES_LAST_D,
)
from src.data.schemas import (
    CALENDAR_SCHEMA,
    FRED_DAILY_SCHEMA,
    M5_LONG_SCHEMA,
    SELL_PRICES_SCHEMA,
    SchemaValidationError,
    feature_store_schema,
    features_final_schema,
    validate,
)
from src.features.registry import (
    CALENDAR_SPECS,
    FLAG_SPECS,
    SALES_SPECS,
    is_nullable,
    macro_derived_specs,
)

# ─── Fixtures del contrato de la capa gold `features_final` ──────────────────

_FRED_COLUMNS = [f"{FRED_COLUMN_PREFIX}{ind}" for ind in FRED_EXTENDED_INDICATORS]
_CENSUS_COLUMNS = [
    f"{CENSUS_COLUMN_PREFIX}marts_{code}" for code in CENSUS_MARTS_CATEGORIES
]
_MACRO_COLUMNS = _FRED_COLUMNS + _CENSUS_COLUMNS
_DERIVED_SPECS = (
    SALES_SPECS + CALENDAR_SPECS + FLAG_SPECS + macro_derived_specs(_MACRO_COLUMNS)
)


def _literal_for_dtype(dtype: pl.DataType | type[pl.DataType]):
    """Un valor plausible y válido para `dtype`, para poblar columnas derivadas.

    El contrato de `features_final` no impone `Check` de rango sobre las
    columnas derivadas (eso vive, para `sales`, en la causalidad verificada
    en `tests/test_temporal_features.py`); aquí solo interesa que el TIPO y
    la nulabilidad sean correctos, así que un literal fijo por dtype basta.
    """
    if dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64):
        return 1
    return 1.0


def _valid_features_final_frame(n_rows: int = 3) -> pl.DataFrame:
    """Un frame mínimo, bien tipado, que satisface `features_final_schema()`.

    Construye las 42 columnas base (idénticas a `feature_store_schema`) más
    las `len(_DERIVED_SPECS)` columnas derivadas del registro completo
    (sales + calendario + banderas + macro). Para cada columna derivada
    NULLABLE se deja NULL la primera fila, para ejercitar de verdad la
    nulabilidad declarada en vez de solo aceptar valores no nulos.
    """
    dates = ["2011-01-29", "2011-01-30", "2011-01-31"][:n_rows]
    wdays = [1, 2, 3][:n_rows]
    base: dict[str, object] = {
        "item_id": ["FOODS_3_001"] * n_rows,
        "dept_id": ["FOODS_3"] * n_rows,
        "cat_id": ["FOODS"] * n_rows,
        "store_id": ["CA_1"] * n_rows,
        "state_id": ["CA"] * n_rows,
        "d": pl.Series(list(range(1, n_rows + 1)), dtype=pl.Int16),
        "date": pl.Series(dates).str.to_date(),
        "sales": pl.Series([0] * n_rows, dtype=pl.Int16),
        "wm_yr_wk": pl.Series([11101] * n_rows, dtype=pl.Int32),
        "sell_price": pl.Series([2.5] * n_rows, dtype=pl.Float32),
        "wday": pl.Series(wdays, dtype=pl.Int8),
        "month": pl.Series([1] * n_rows, dtype=pl.Int8),
        "year": pl.Series([2011] * n_rows, dtype=pl.Int16),
        "event_name_1": [None] * n_rows,
        "event_type_1": [None] * n_rows,
        "event_name_2": [None] * n_rows,
        "event_type_2": [None] * n_rows,
        "snap": pl.Series([0] * n_rows, dtype=pl.Int8),
    }
    for col in _MACRO_COLUMNS:
        base[col] = pl.Series([1.0] * n_rows, dtype=pl.Float32)
    base["macro_source_month"] = pl.Series(["2011-01-01"] * n_rows).str.to_date()

    frame = pl.DataFrame(base)

    for spec in _DERIVED_SPECS:
        literal = _literal_for_dtype(spec.dtype)
        if is_nullable(spec) and n_rows > 1:
            values = [None] + [literal] * (n_rows - 1)
        else:
            values = [literal] * n_rows
        frame = frame.with_columns(pl.Series(spec.name, values, dtype=spec.dtype))

    return frame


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


# ─── Contrato de la capa gold `features_final` (Sprint S2, Fase 3) ────────────


class TestFeaturesFinalSchemaAcceptsValidData:
    def test_accepts_a_well_formed_frame_with_the_whole_registry(self):
        """El contrato acepta un frame con las 42 columnas base + el registro completo.

        Cubre sales (29), calendario (12), banderas (3) y macro derivada
        (2 x 23 = 46): 42 + 90 = 132 columnas, la cifra que ya anticipaba el
        comentario de `FEATURES_FINAL_DIR` en `src/config.py`.
        """
        frame = _valid_features_final_frame()
        schema = features_final_schema(
            fred_columns=_FRED_COLUMNS, census_columns=_CENSUS_COLUMNS
        )
        assert len(schema.columns) == 132
        validate(frame, schema, "features_final")


class TestFeaturesFinalSchemaRejectsCorruptData:
    def test_rejects_frame_missing_a_registered_sales_lag(self):
        """Sin `sales_lag_365` el contrato debe fallar: strict=True lo exige."""
        frame = _valid_features_final_frame().drop("sales_lag_365")
        schema = features_final_schema(
            fred_columns=_FRED_COLUMNS, census_columns=_CENSUS_COLUMNS
        )
        with pytest.raises(SchemaValidationError):
            validate(frame, schema, "features_final")

    def test_rejects_an_unregistered_derived_column(self):
        """strict=True: una columna derivada que no está en el registro no puede colarse.

        Es la garantía central de este contrato -- ver el docstring de
        `features_final_schema`: sin ella, `docs/feature_catalog.md`
        (generado desde el mismo registro) podría quedar describiendo un
        subconjunto de las columnas reales del artefacto sin que nada lo
        señale.
        """
        frame = _valid_features_final_frame().with_columns(
            pl.Series("sales_lag_999", [1, 1, 1], dtype=pl.Int16)
        )
        schema = features_final_schema(
            fred_columns=_FRED_COLUMNS, census_columns=_CENSUS_COLUMNS
        )
        with pytest.raises(SchemaValidationError):
            validate(frame, schema, "features_final")

    def test_rejects_a_value_that_overflows_the_declared_dtype(self):
        """Un valor que no cabe en el tipo declarado debe rechazarse.

        `coerce=True` (heredado de todos los contratos de este módulo) hace
        que un simple Float64 con valores representables en Float32 se
        recaste EN SILENCIO -- no es una corrupción detectable con ese
        truco. La forma real de observar el rechazo de un tipo erróneo es un
        valor que NO sobrevive al cast al tipo más angosto declarado: aquí,
        `day_of_month` (Int8, rango real 1-31) recibe 999 como Int64, que
        desborda Int8 (max 127) y por tanto no puede coercionarse.
        """
        frame = _valid_features_final_frame().with_columns(
            pl.Series("day_of_month", [999, 1, 1], dtype=pl.Int64)
        )
        schema = features_final_schema(
            fred_columns=_FRED_COLUMNS, census_columns=_CENSUS_COLUMNS
        )
        with pytest.raises(SchemaValidationError):
            validate(frame, schema, "features_final")


class TestFeaturesFinalSchemaColumnCount:
    def test_column_count_is_base_plus_derived_specs(self):
        """El nº de columnas del contrato es exactamente 42 + len(specs)."""
        custom_specs = SALES_SPECS + CALENDAR_SPECS  # subconjunto arbitrario
        schema = features_final_schema(
            fred_columns=_FRED_COLUMNS,
            census_columns=_CENSUS_COLUMNS,
            specs=custom_specs,
        )
        base_schema = feature_store_schema(
            fred_columns=_FRED_COLUMNS, census_columns=_CENSUS_COLUMNS
        )
        assert len(base_schema.columns) == 42
        assert len(schema.columns) == 42 + len(custom_specs)
