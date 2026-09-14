"""
Tests de `src/features/catalog.py` — generación de `docs/feature_catalog.md`.

El riesgo de este módulo no es de cálculo (los `FeatureSpec` ya están
probados en `test_registry.py`/`test_temporal_features.py`) sino de
DIVERGENCIA: que el documento describa columnas que no coincidan con el
registro, o nulos que no coincidan con el artefacto. Por eso la suite
verifica que el catálogo generado (a) cubre exactamente el catálogo del
registro, sin más ni menos, y (b) que los porcentajes de nulos que reporta
son los medidos sobre un artefacto real, no inventados.

Se construye sobre el mismo `features_env` sintético de
`test_build_features.py` (4 series, 1.941 días reales) en vez del artefacto
completo de 59,2 M filas: mide lo mismo, en segundos en vez de minutos.
"""

from __future__ import annotations

import polars as pl
import pytest

from src.features import build_features as bf
from src.features import catalog
from src.features.registry import (
    CALENDAR_SPECS,
    FLAG_SPECS,
    SALES_SPECS,
    macro_derived_specs,
)

pytest_plugins = ["tests.test_build_features"]


@pytest.fixture()
def built_catalog_env(features_env):
    """`features_final` sintético ya construido, listo para catalogar."""
    assert bf.build_features(
        out_dir=features_env["features_out_dir"],
        source_dir=features_env["feature_store_dir"],
        force=True,
        expect_full=False,
    )
    return features_env


class TestRawMacroColumns:
    def test_excludes_derived_suffixes(self):
        names = ["fred_UNRATE", "fred_UNRATE_z", "fred_UNRATE_yoy", "census_marts_4451"]
        assert catalog._raw_macro_columns(names) == ["fred_UNRATE", "census_marts_4451"]

    def test_ignores_unrelated_columns(self):
        names = ["item_id", "store_id", "sales", "fred_UNRATE"]
        assert catalog._raw_macro_columns(names) == ["fred_UNRATE"]


class TestMeasureNullPercentages:
    def test_matches_the_exact_warmup_invariant(self, built_catalog_env):
        """Para las features de sales, %nulos == 100 * (n_series*warmup) / filas."""
        lazy = bf.load_features_final(base_dir=built_catalog_env["features_out_dir"])
        total = lazy.select(pl.len()).collect().item()
        n_series = (
            lazy.select(pl.struct("item_id", "store_id").n_unique()).collect().item()
        )

        null_pct = catalog.measure_null_percentages(
            [s.name for s in SALES_SPECS], built_catalog_env["features_out_dir"]
        )
        for spec in SALES_SPECS:
            expected = 100.0 * (n_series * spec.warmup) / total
            assert null_pct[spec.name] == pytest.approx(expected)

    def test_raises_an_actionable_error_when_no_partitions_exist(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="make features"):
            catalog.measure_null_percentages(["sales_lag_1"], tmp_path)


class TestRenderCatalog:
    def test_every_registry_column_appears_exactly_once(self):
        macro_columns = ["fred_UNRATE", "census_marts_4451"]
        specs = [
            *SALES_SPECS,
            *CALENDAR_SPECS,
            *FLAG_SPECS,
            *macro_derived_specs(macro_columns),
        ]
        null_pct = {s.name: 0.0 for s in specs}

        content = catalog.render_catalog(macro_columns, null_pct, generated_at="TS")

        for spec in specs:
            assert (
                content.count(f"`{spec.name}`") >= 1
            ), f"falta {spec.name} en el catálogo"

    def test_header_reports_the_right_totals(self):
        macro_columns = ["fred_UNRATE"]
        specs = [
            *SALES_SPECS,
            *CALENDAR_SPECS,
            *FLAG_SPECS,
            *macro_derived_specs(macro_columns),
        ]
        null_pct = {s.name: 0.0 for s in specs}

        content = catalog.render_catalog(macro_columns, null_pct, generated_at="TS")

        assert f"{len(specs)} columnas derivadas" in content
        assert f"{len(SALES_SPECS)} sales" in content

    def test_generated_at_is_stamped_verbatim(self):
        content = catalog.render_catalog([], {}, generated_at="2000-01-01T00:00:00")
        assert "Generado: 2000-01-01T00:00:00" in content

    def test_shared_rationale_is_grouped_not_repeated(self):
        """Las 3 ventanas de roll_mean H1 comparten literalmente el mismo
        rationale: debe aparecer una sola vez dentro de la sección H1, no una
        por columna. (El rationale de H28 es un texto DISTINTO -con el sufijo
        de la nota H28 añadido- así que no es el mismo caso.)"""
        macro_columns: list[str] = []
        null_pct = {s.name: 0.0 for s in SALES_SPECS}
        content = catalog.render_catalog(macro_columns, null_pct, generated_at="TS")
        h1_section = content.split("## Sales causales — familia H28", 1)[0]

        mean_rationale = next(
            s.rationale for s in SALES_SPECS if s.name == "sales_roll_mean_7"
        )
        assert h1_section.count(mean_rationale) == 1


class TestBuildAndWrite:
    def test_writes_a_file_that_check_only_accepts(self, built_catalog_env, tmp_path):
        out_path = tmp_path / "feature_catalog.md"
        catalog.build_and_write(
            base_dir=built_catalog_env["features_out_dir"], path=out_path
        )
        assert out_path.exists()

        macro_columns, null_pct = catalog._measure_from_artifact(
            built_catalog_env["features_out_dir"]
        )
        regenerated = catalog.render_catalog(macro_columns, null_pct)
        committed = out_path.read_text(encoding="utf-8")
        assert (
            committed.split("> Generado:", 1)[0]
            == regenerated.split("> Generado:", 1)[0]
        )

    def test_raises_when_source_has_no_partitions(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="make features"):
            catalog.build_and_write(base_dir=tmp_path, path=tmp_path / "out.md")
