"""
Tests del registro completo de `FeatureSpec` (src/features/registry.py).

Se separa de `tests/test_temporal_features.py` a propósito: ese archivo
cubre la CAUSALIDAD de `SALES_SPECS` (offset, warmup, `.over(SERIES_KEYS)`,
`assert_horizon_safe`), un comportamiento que solo aplica a las features
derivadas de `sales`. Este archivo cubre la COMPOSICIÓN del registro como
catálogo -- unicidad de nombres, ausencia de colisión con la capa base y la
generación dinámica de `macro_derived_specs` -- que es un problema distinto
y que involucra a los cuatro grupos (sales, calendario, banderas, macro), no
solo a `sales`. Mantener el archivo 1:1 con el módulo bajo prueba
(`test_registry.py` <-> `registry.py`) es más fácil de ubicar que mezclarlo
con las causalidad de `sales`.
"""

from __future__ import annotations

import polars as pl
import pytest

from src.config import (
    CENSUS_COLUMN_PREFIX,
    CENSUS_MARTS_CATEGORIES,
    FRED_COLUMN_PREFIX,
    FRED_EXTENDED_INDICATORS,
)
from src.data.schemas import feature_store_schema
from src.features.registry import (
    CALENDAR_SPECS,
    FLAG_SPECS,
    NULLABLE_CALENDAR_NAMES,
    SALES_SPECS,
    full_catalog,
    is_nullable,
    macro_derived_specs,
)

_FRED_COLUMNS = [f"{FRED_COLUMN_PREFIX}{ind}" for ind in FRED_EXTENDED_INDICATORS]
_CENSUS_COLUMNS = [
    f"{CENSUS_COLUMN_PREFIX}marts_{code}" for code in CENSUS_MARTS_CATEGORIES
]
_MACRO_COLUMNS = _FRED_COLUMNS + _CENSUS_COLUMNS


# ─── Unicidad de nombres en todo el registro ──────────────────────────────────


class TestRegistryNamesAreUnique:
    def test_names_are_unique_across_sales_calendar_flags_and_macro(self):
        catalog = full_catalog(_MACRO_COLUMNS)
        names = [spec.name for spec in catalog]
        duplicates = {name for name in names if names.count(name) > 1}
        assert not duplicates, f"nombres duplicados en el registro: {duplicates}"
        assert len(names) == len(set(names))

    def test_full_catalog_has_the_expected_total(self):
        """29 sales + 12 calendario + 3 banderas + 2*23 macro = 90 derivadas."""
        catalog = full_catalog(_MACRO_COLUMNS)
        assert len(SALES_SPECS) == 29
        assert len(CALENDAR_SPECS) == 12
        assert len(FLAG_SPECS) == 3
        assert len(catalog) == 29 + 12 + 3 + 2 * len(_MACRO_COLUMNS)


# ─── Ninguna columna derivada colisiona con la capa base ─────────────────────


class TestNoCollisionWithBaseLayer:
    def test_no_derived_name_collides_with_a_feature_store_base_column(self):
        """Las 42 columnas base y las derivadas del registro son disjuntas.

        Una colisión sería catastrófica en silencio: `features_final_schema`
        sobrescribiría la columna base con la declaración de la derivada (o
        viceversa, según el orden del dict-comprehension), y el contrato
        dejaría de proteger la columna que de verdad se está escribiendo.
        """
        base_columns = set(
            feature_store_schema(
                fred_columns=_FRED_COLUMNS, census_columns=_CENSUS_COLUMNS
            ).columns
        )
        derived_names = {spec.name for spec in full_catalog(_MACRO_COLUMNS)}
        collisions = base_columns & derived_names
        assert not collisions, f"colisión entre capa base y derivadas: {collisions}"


# ─── Generación dinámica de macro_derived_specs ───────────────────────────────


class TestMacroDerivedSpecs:
    def test_generates_exactly_two_specs_per_macro_column(self):
        columns = ["fred_UNRATE", "fred_PCE", "census_marts_4451"]
        specs = macro_derived_specs(columns)
        assert len(specs) == 2 * len(columns)

    def test_generates_the_z_and_yoy_suffix_for_each_column(self):
        specs = macro_derived_specs(["fred_UNRATE"])
        names = {spec.name for spec in specs}
        assert names == {"fred_UNRATE_z", "fred_UNRATE_yoy"}

    def test_macro_derived_specs_are_float32_and_family_known(self):
        for spec in macro_derived_specs(["fred_UNRATE"]):
            assert spec.dtype == pl.Float32
            assert spec.family == "known"

    def test_empty_macro_columns_yields_empty_specs(self):
        assert macro_derived_specs([]) == []


# ─── Familias y nulabilidad declaradas ────────────────────────────────────────


class TestCalendarAndFlagFamilies:
    def test_all_calendar_specs_are_family_known(self):
        assert all(spec.family == "known" for spec in CALENDAR_SPECS)

    def test_all_flag_specs_are_family_mask(self):
        assert all(spec.family == "mask" for spec in FLAG_SPECS)

    def test_only_the_two_event_distance_columns_are_nullable_calendar_names(self):
        assert NULLABLE_CALENDAR_NAMES == {
            "days_to_next_event",
            "days_since_last_event",
        }

    @pytest.mark.parametrize("spec", CALENDAR_SPECS, ids=lambda s: s.name)
    def test_calendar_nullability_matches_the_documented_exception(self, spec):
        expected = spec.name in NULLABLE_CALENDAR_NAMES
        assert is_nullable(spec) == expected

    @pytest.mark.parametrize("spec", FLAG_SPECS, ids=lambda s: s.name)
    def test_flags_are_never_nullable(self, spec):
        assert is_nullable(spec) is False

    @pytest.mark.parametrize("spec", SALES_SPECS, ids=lambda s: s.name)
    def test_sales_specs_are_always_nullable(self, spec):
        assert is_nullable(spec) is True


# ─── Rationale obligatorio (protege contra regresiones de redacción) ─────────


class TestMandatoryRationaleLanguage:
    def _rationale_of(self, specs, name: str) -> str:
        (spec,) = [s for s in specs if s.name == name]
        return spec.rationale

    def test_days_to_next_event_documents_the_anti_look_ahead_argument(self):
        rationale = self._rationale_of(CALENDAR_SPECS, "days_to_next_event")
        assert "PARECE look-ahead" in rationale or "PARECEN look-ahead" in rationale
        assert "CONJUNTO DE INFORMACIÓN DISPONIBLE EN EL ORIGEN" in rationale

    def test_days_since_last_event_documents_the_anti_look_ahead_argument(self):
        rationale = self._rationale_of(CALENDAR_SPECS, "days_since_last_event")
        assert "look-ahead" in rationale

    def test_is_active_documents_the_future_information_caveat(self):
        rationale = self._rationale_of(FLAG_SPECS, "is_active")
        assert "el mínimo se toma sobre toda la serie" in rationale
        assert "NUNCA como input del modelo" in rationale
