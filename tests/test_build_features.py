"""
Tests de la capa gold `features_final` (Sprint S2, `src/features/build_features.py`).

Esta suite audita el módulo que orquesta el pipeline entero de S2 sobre el
feature store base: no vuelve a probar `causal_expr`, `calendar_exprs` ni
`flag_exprs` (eso ya vive en `test_temporal_features.py` y compañía), sino el
riesgo específico de ESTE módulo — leer la tienda completa antes de derivar,
re-particionar por año sin truncar historia, y verificar el Parquet ya
escrito con tres mecanismos independientes (V1/V2/V3) que no confían en el
código que lo produjo.

Reutiliza `store_env` de `test_build_feature_store.py` (mismo mecanismo que
`test_quality_report.py`): un M5 sintético con los 1.941 días reales y 4
series, sobre el que primero se construye el feature store base (S1) y luego
`features_final` (S2).
"""

from __future__ import annotations

import functools
from datetime import date

import polars as pl
import pytest

from src.config import SERIES_KEYS
from src.data import build_feature_store as bfs
from src.data.schemas import features_final_schema, validate
from src.features import build_features as bf
from src.features import scaling
from src.features.registry import SALES_SPECS

pytest_plugins = ["tests.test_build_feature_store"]


# ─── Entorno: feature_store construido + escalador macro aislado ─────────────


@pytest.fixture()
def features_env(store_env, tmp_path, monkeypatch):
    """`feature_store` ya construido, listo para que S2 lo derive.

    `scaling.load_scaler`/`save_scaler` reciben su ruta como valor por
    DEFECTO, ligado en tiempo de definición del módulo (`path: Path =
    MACRO_SCALER_PATH`): monkeypatchear `scaling.MACRO_SCALER_PATH` después
    de importado no cambiaría ese default ya congelado. Por eso se sustituyen
    directamente las referencias `load_scaler`/`save_scaler` que
    `build_features` importó por nombre, con un `functools.partial` que fija
    una ruta de escalador aislada en `tmp_path`. Sin esto, cualquier test que
    llame a `build_features()` escribiría sobre el artefacto real y
    commiteado `results/macro_scaler.json`.
    """
    bfs.build_feature_store(
        out_dir=store_env["out_dir"],
        source_dir=store_env["source_dir"],
        force=True,
        expect_full=False,
    )
    scaler_path = tmp_path / "macro_scaler.json"
    monkeypatch.setattr(
        bf, "load_scaler", functools.partial(scaling.load_scaler, path=scaler_path)
    )
    monkeypatch.setattr(
        bf, "save_scaler", functools.partial(scaling.save_scaler, path=scaler_path)
    )
    return {
        **store_env,
        "feature_store_dir": store_env["out_dir"],
        "features_out_dir": tmp_path / "features_final",
        "scaler_path": scaler_path,
    }


def _build(env: dict, **kwargs) -> bool:
    kwargs.setdefault("force", True)
    kwargs.setdefault("expect_full", False)
    return bf.build_features(
        out_dir=env["features_out_dir"], source_dir=env["feature_store_dir"], **kwargs
    )


# ─── Capa macro derivada (z-score + YoY) ──────────────────────────────────────


class TestBuildMacroDerived:
    def test_adds_z_and_yoy_for_every_macro_column(self, features_env):
        derived = bf.build_macro_derived(features_env["feature_store_dir"])
        for col in ("fred_UNRATE", "fred_CPIAUCSL", "census_marts_4400A"):
            assert f"{col}_z" in derived.columns
            assert f"{col}_yoy" in derived.columns

    def test_one_row_per_calendar_date(self, features_env):
        derived = bf.build_macro_derived(features_env["feature_store_dir"])
        base_dates = bfs.load_feature_store(
            base_dir=features_env["feature_store_dir"]
        ).select(pl.col("date").n_unique().alias("n"))
        assert derived.height == base_dates.collect().item()
        assert derived["date"].n_unique() == derived.height

    def test_fits_and_persists_a_scaler_when_none_exists(self, features_env):
        assert not features_env["scaler_path"].exists()
        bf.build_macro_derived(features_env["feature_store_dir"])
        assert features_env["scaler_path"].exists()

    def test_reuses_the_persisted_scaler_instead_of_refitting(self, features_env):
        """Un escalador ya persistido no debe recalcularse desde los datos.

        Se guarda a mano un escalador con la media de `fred_UNRATE`
        deliberadamente desplazada (+1000) y se comprueba que
        `build_macro_derived` produce z-scores consistentes con ESE valor
        alterado, no con la media real de los datos: si recalculara, el
        desplazamiento desaparecería del resultado.
        """
        lazy = bfs.load_feature_store(base_dir=features_env["feature_store_dir"])
        columns = scaling.macro_columns(lazy.collect_schema().names())
        macro_daily = scaling.build_daily_macro_frame(lazy, columns)
        stats = scaling.fit_macro_scaler(macro_daily, columns)
        stats["yoy_transform"] = {
            col: ("log" if scaling.is_log_safe(macro_daily, col) else "diff")
            for col in columns
        }
        true_mean = stats["columns"]["fred_UNRATE"]["mean"]
        std = stats["columns"]["fred_UNRATE"]["std"]
        stats["columns"]["fred_UNRATE"]["mean"] = true_mean + 1000.0
        scaling.save_scaler(stats, path=features_env["scaler_path"])

        derived = bf.build_macro_derived(features_env["feature_store_dir"]).sort("date")
        raw_first = macro_daily.sort("date")["fred_UNRATE"][0]
        actual_z = derived["fred_UNRATE_z"][0]

        assert actual_z == pytest.approx((raw_first - (true_mean + 1000.0)) / std)
        assert actual_z != pytest.approx((raw_first - true_mean) / std, abs=1.0)


# ─── Transformación por tienda ────────────────────────────────────────────────


class TestBuildStoreFeatures:
    def test_row_count_is_preserved_per_store(self, features_env):
        macro_derived = bf.build_macro_derived(features_env["feature_store_dir"])
        base = bfs.load_feature_store(
            stores=["CA_1"], base_dir=features_env["feature_store_dir"]
        ).collect()
        out = bf.build_store_features(
            "CA_1", macro_derived, features_env["feature_store_dir"]
        )
        assert out.height == base.height

    def test_raises_if_macro_derived_does_not_cover_every_date(self, features_env):
        """Si `macro_derived` no cubre alguna fecha, el INNER join la
        descartaría en silencio: el guard lo convierte en un fallo ruidoso."""
        macro_derived = bf.build_macro_derived(features_env["feature_store_dir"])
        missing_date = macro_derived["date"][0]
        partial = macro_derived.filter(pl.col("date") != missing_date)
        with pytest.raises(RuntimeError, match="alteró el número de filas"):
            bf.build_store_features("CA_1", partial, features_env["feature_store_dir"])


# ─── Pipeline completo ─────────────────────────────────────────────────────────


class TestBuildFeaturesPipeline:
    def test_returns_true_on_success(self, features_env):
        assert _build(features_env) is True

    def test_total_row_count_matches_the_base_feature_store(self, features_env):
        _build(features_env)
        final_rows = (
            bf.load_features_final(base_dir=features_env["features_out_dir"])
            .select(pl.len())
            .collect()
            .item()
        )
        base_rows = (
            bfs.load_feature_store(base_dir=features_env["feature_store_dir"])
            .select(pl.len())
            .collect()
            .item()
        )
        assert final_rows == base_rows

    def test_composition_matches_the_base_store(self, features_env):
        _build(features_env)
        final_keys = bf.load_features_final(
            base_dir=features_env["features_out_dir"]
        ).select(*SERIES_KEYS, "d")
        base_keys = bfs.load_feature_store(
            base_dir=features_env["feature_store_dir"]
        ).select(*SERIES_KEYS, "d")
        missing = (
            base_keys.join(final_keys, on=[*SERIES_KEYS, "d"], how="anti")
            .select(pl.len())
            .collect()
            .item()
        )
        extra = (
            final_keys.join(base_keys, on=[*SERIES_KEYS, "d"], how="anti")
            .select(pl.len())
            .collect()
            .item()
        )
        assert missing == 0 and extra == 0

    def test_output_conforms_to_features_final_schema(self, features_env):
        _build(features_env)
        frame = bf.load_features_final(
            base_dir=features_env["features_out_dir"]
        ).collect()
        schema = features_final_schema(
            fred_columns=["fred_UNRATE", "fred_CPIAUCSL"],
            census_columns=["census_marts_4400A"],
        )
        validate(frame, schema, "features_final")

    def test_missing_source_reports_failure(self, features_env, tmp_path):
        assert (
            bf.build_features(
                out_dir=features_env["features_out_dir"],
                source_dir=tmp_path / "sin-particiones",
                force=True,
                expect_full=False,
            )
            is False
        )

    def test_year_partitioning_does_not_truncate_the_365_day_lag(self, features_env):
        """El particionado por año no debe truncar un lag que cruza la
        frontera de año: `sales_lag_365` del 2013-01-01 debe ser exactamente
        el `sales` del 2012-01-02 leído del feature store base, no NULL."""
        _build(features_env)
        final_row = (
            bf.load_features_final(
                stores=["CA_1"], base_dir=features_env["features_out_dir"]
            )
            .filter(
                (pl.col("item_id") == "FOODS_3_001")
                & (pl.col("date") == date(2013, 1, 1))
            )
            .collect()
        )
        base_row = (
            bfs.load_feature_store(
                stores=["CA_1"], base_dir=features_env["feature_store_dir"]
            )
            .filter(
                (pl.col("item_id") == "FOODS_3_001")
                & (pl.col("date") == date(2012, 1, 2))
            )
            .collect()
        )
        assert final_row.height == 1
        assert base_row.height == 1
        assert final_row["sales_lag_365"][0] is not None
        assert final_row["sales_lag_365"][0] == base_row["sales"][0]

    def test_idempotent_second_run_does_not_rewrite(self, features_env):
        _build(features_env)
        marker = next(
            features_env["features_out_dir"].glob("year=*/store_id=*/*.parquet")
        )
        mtime = marker.stat().st_mtime_ns
        _build(features_env, force=False)
        assert marker.stat().st_mtime_ns == mtime

    def test_force_rebuilds_even_if_already_valid(self, features_env):
        _build(features_env)
        marker = next(
            features_env["features_out_dir"].glob("year=*/store_id=*/*.parquet")
        )
        mtime = marker.stat().st_mtime_ns
        _build(features_env, force=True)
        rebuilt = next(
            features_env["features_out_dir"].glob("year=*/store_id=*/*.parquet")
        )
        assert rebuilt.stat().st_mtime_ns != mtime


# ─── Verificación sobre el Parquet ya escrito (V1/V2/V3) ──────────────────────


class TestVerifyIntegrityMechanisms:
    def test_null_counts_match_the_declared_warmup(self, features_env):
        """(V1) invariante exacto: null_count == n_series * spec.warmup."""
        _build(features_env)
        lazy = bf.load_features_final(base_dir=features_env["features_out_dir"])
        n_series = lazy.select(pl.struct(SERIES_KEYS).n_unique()).collect().item()
        for spec in SALES_SPECS:
            n_nulls = lazy.select(pl.col(spec.name).is_null().sum()).collect().item()
            assert n_nulls == n_series * spec.warmup, (
                f"{spec.name}: se esperaban {n_series * spec.warmup} nulos, "
                f"hubo {n_nulls}"
            )

    def test_rejects_missing_output_directory(self, features_env):
        assert (
            bf.verify_integrity(
                features_env["features_out_dir"], features_env["feature_store_dir"]
            )
            is False
        )

    def test_accepts_a_well_formed_artifact(self, features_env):
        _build(features_env)
        assert (
            bf.verify_integrity(
                features_env["features_out_dir"],
                features_env["feature_store_dir"],
                expect_full=False,
            )
            is True
        )

    def test_full_count_is_required_when_asked(self, features_env):
        """La fuente sintética (4 series) no alcanza el conteo del M5 real."""
        _build(features_env)
        assert (
            bf.verify_integrity(
                features_env["features_out_dir"],
                features_env["feature_store_dir"],
                expect_full=True,
            )
            is False
        )

    def test_detects_injected_look_ahead_in_the_written_parquet(self, features_env):
        """(V3) Se sustituye `sales_lag_1` por la propia `sales` en una
        partición. Convención obligatoria: una verificación que solo pasa
        sobre datos correctos no demuestra que sirva para nada."""
        _build(features_env)
        target = next(
            features_env["features_out_dir"].glob("year=*/store_id=*/*.parquet")
        )
        corrupt = pl.read_parquet(target).with_columns(
            pl.col("sales").alias("sales_lag_1")
        )
        corrupt.write_parquet(target)

        assert (
            bf.verify_integrity(
                features_env["features_out_dir"],
                features_env["feature_store_dir"],
                expect_full=False,
            )
            is False
        )

    def test_numpy_recomputation_catches_a_corrupted_rolling_stat(self, features_env):
        """(V2) V1 (nulos) y V3 (solo lags puros, window=1) no verían esta
        corrupción: un `sales_roll_mean_7` desplazado en +1000 no cambia
        ningún nulo ni es un lag puro. Solo la recomputación independiente
        con numpy sobre una muestra (serie, feature, día) lo detecta.

        Se corrompen TODAS las particiones, no solo una: V2 muestrea
        (serie, feature, día) al azar con RANDOM_SEED sobre el store
        completo, así que limitar la corrupción a un único archivo dejaría
        el resultado a merced de si la muestra cae en ese año/tienda.
        """
        _build(features_env)
        for target in features_env["features_out_dir"].glob(
            "year=*/store_id=*/*.parquet"
        ):
            frame = pl.read_parquet(target)
            corrupt = frame.with_columns(
                pl.when(pl.col("sales_roll_mean_7").is_not_null())
                .then(pl.col("sales_roll_mean_7") + 1000.0)
                .otherwise(pl.col("sales_roll_mean_7"))
                .alias("sales_roll_mean_7")
            )
            corrupt.write_parquet(target)

        assert (
            bf.verify_integrity(
                features_env["features_out_dir"],
                features_env["feature_store_dir"],
                expect_full=False,
            )
            is False
        )

    def test_zscore_on_artifact_matches_the_persisted_scaler(self, features_env):
        _build(features_env)
        target = next(
            features_env["features_out_dir"].glob("year=*/store_id=*/*.parquet")
        )
        corrupt = pl.read_parquet(target).with_columns(
            (pl.col("fred_UNRATE_z") + 5.0).alias("fred_UNRATE_z")
        )
        corrupt.write_parquet(target)

        assert (
            bf.verify_integrity(
                features_env["features_out_dir"],
                features_env["feature_store_dir"],
                expect_full=False,
            )
            is False
        )

    def test_strict_schema_rejects_an_unregistered_derived_column(self, features_env):
        """La columna espuria se inyecta en TODAS las particiones -no solo
        una- porque un bug real que la produjera lo haría de forma uniforme
        (`build_store_features` corre igual para cada tienda); inyectarla en
        un solo archivo rompería el propio `scan_parquet` multi-archivo antes
        de llegar al contrato de pandera, y probaría otra cosa."""
        _build(features_env)
        for target in features_env["features_out_dir"].glob(
            "year=*/store_id=*/*.parquet"
        ):
            corrupt = pl.read_parquet(target).with_columns(
                pl.lit(1, dtype=pl.Int8).alias("sales_bogus_feature")
            )
            corrupt.write_parquet(target)

        assert (
            bf.verify_integrity(
                features_env["features_out_dir"],
                features_env["feature_store_dir"],
                expect_full=False,
            )
            is False
        )


# ─── Lectura y utilidades ──────────────────────────────────────────────────────


class TestLoadFeaturesFinal:
    def test_raises_an_actionable_error_when_no_partitions_match(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="make features"):
            bf.load_features_final(base_dir=tmp_path)

    def test_year_filter_selects_partitions(self, features_env):
        _build(features_env)
        subset = bf.load_features_final(
            years=[2013], base_dir=features_env["features_out_dir"]
        ).collect()
        assert subset["year"].unique().to_list() == [2013]

    def test_store_filter_selects_partitions(self, features_env):
        _build(features_env)
        subset = bf.load_features_final(
            stores=["CA_1"], base_dir=features_env["features_out_dir"]
        ).collect()
        assert subset["store_id"].unique().to_list() == ["CA_1"]


class TestPrintSummary:
    def test_runs_without_error_on_a_built_artifact(self, features_env, capsys):
        _build(features_env)
        bf.print_summary(features_env["features_out_dir"])
        out = capsys.readouterr().out
        assert "Columnas" in out
