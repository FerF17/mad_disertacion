"""
Tests del análisis de sensibilidad H-25 (`src/models/tft_repredict.py`).

Sin GPU ni modelos reales: `NeuralForecast.load` y `tft.predict_windows` se
sustituyen por dobles; el evaluador es el del M5 miniatura de
`tests/test_metrics.py`. Cada grupo descarta una forma concreta de equivocarse:

(a) se usa el `input_size` del modelo cargado (168), no el default (112);
(b) un modelo con otro `input_size` aborta;
(c) el test exige --allow-test y su centinela se niega a repetirse sin --force;
(d) idempotencia por archivo de pronóstico;
(e) formato de salida (parquet, CSV, JSON) y que nunca se toca lo oficial;
(f) el assert de longitud de historia cuenta las series dadas de alta tarde.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from src.evaluation.metrics import WrmsseEvaluator, compute_scales, compute_weights
from src.models import baseline_lgbm, tft, tft_data, tft_repredict
from tests.test_metrics import _mini_hierarchy_bottom, _mini_hierarchy_forecast

_SEEDS = (1, 2)


@pytest.fixture(scope="module")
def setup():
    bottom, train_end = _mini_hierarchy_bottom()
    iso = train_end.isoformat()
    evaluator = WrmsseEvaluator(
        compute_scales(bottom, train_end=iso), compute_weights(bottom, train_end=iso)
    )
    base = _mini_hierarchy_forecast(bottom, train_end).with_columns(
        pl.lit("A").alias("config"),
        pl.lit("mse").alias("objective"),
        pl.lit(1, dtype=pl.Int32).alias("origin_d"),
    )
    return evaluator, base


def _write(path: Path, base: pl.DataFrame, offset: float, config: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base.with_columns(
        (pl.col("forecast") + offset).alias("forecast"), pl.lit(config).alias("config")
    ).select(tft._OUTPUT_COLUMNS).write_parquet(path)


@pytest.fixture
def env(setup, tmp_path, monkeypatch):
    """Rutas bajo `tmp_path`, modelos y predictor simulados, artefactos oficiales."""
    evaluator, base = setup
    forecasts = tmp_path / "data" / "forecasts"
    monkeypatch.setattr(tft, "FORECASTS_DIR", forecasts)
    monkeypatch.setattr(tft, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(tft_repredict, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(tft_repredict, "_make_evaluator", lambda split: evaluator)
    monkeypatch.setattr(tft, "_windows_for", lambda split: ["ventana"])
    monkeypatch.setattr(baseline_lgbm, "verify_forecasts", lambda f, w: True)

    state = SimpleNamespace(input_size=168, calls=[], loads=[])

    def _load(config, seed, split):
        state.loads.append((config, seed, split))
        return SimpleNamespace(models=[SimpleNamespace(input_size=state.input_size)])

    def _predict(nf, config, windows, dev=False, input_size=None, split="val"):
        state.calls.append((config, input_size, split))
        offset = 0.5 + 0.1 * len(state.calls)
        return base.with_columns(
            (pl.col("forecast") + offset).alias("forecast"),
            pl.lit(config).alias("config"),
        ).select(tft._OUTPUT_COLUMNS)

    monkeypatch.setattr(tft_repredict, "load_model", _load)
    monkeypatch.setattr(tft, "predict_windows", _predict)

    for split in ("val", "test"):
        for c, off in (("A", 2.0), ("B", 1.0)):
            for s in _SEEDS:
                model_dir, path = tft.artifact_paths(c, s, split=split)
                _write(path, base, off + 0.1 * s, c)
                model_dir.mkdir(parents=True, exist_ok=True)
            _write(tft.ensemble_path(c, split=split), base, off + 0.15, c)
    return SimpleNamespace(state=state, tmp=tmp_path, base=base)


def _run(split="val", **kw):
    return tft_repredict.run(split, seeds=_SEEDS, n_boot=50, **kw)


class TestInputSize:
    def test_uses_loaded_model_input_size_not_default(self, env):
        _run()
        assert len(env.state.calls) == 4  # 2 configs x 2 semillas
        assert {c[1] for c in env.state.calls} == {168}
        assert 168 != tft.TFT_PARAMS["input_size"]

    def test_input_size_mismatch_aborts(self, env):
        env.state.input_size = 112
        with pytest.raises(tft_repredict.RepredictError, match="112"):
            _run()
        assert not tft_repredict.h25_seed_path("A", 1, "val").exists()

    def test_loaded_input_size_reads_first_model(self):
        nf = SimpleNamespace(models=[SimpleNamespace(input_size=168)])
        assert tft_repredict.loaded_input_size(nf) == 168
        with pytest.raises(tft_repredict.RepredictError):
            tft_repredict.loaded_input_size(SimpleNamespace(models=[]))


class TestSplitAndSentinel:
    def test_test_requires_allow_test(self, env):
        with pytest.raises(tft.TftError, match="allow_test"):
            _run("test")
        assert env.state.calls == []

    def test_cli_test_requires_allow_test(self, env):
        with pytest.raises(SystemExit) as exc:
            tft_repredict.main(["--split", "test"])
        assert exc.value.code == 2

    def test_test_sentinel_refuses_without_force(self, env):
        _run("test", allow_test=True)
        assert tft_repredict.sensitivity_csv_path("test").exists()
        n_calls = len(env.state.calls)
        with pytest.raises(tft_repredict.RepredictError, match="ya existe"):
            _run("test", allow_test=True)
        assert len(env.state.calls) == n_calls
        _run("test", allow_test=True, force=True)  # --force lo permite
        assert len(env.state.calls) == 2 * n_calls

    def test_test_never_touches_official_files(self, env):
        official = sorted((env.tmp / "data" / "forecasts").glob("*.parquet"))
        before = {p: p.read_bytes() for p in official}
        _run("test", allow_test=True)
        assert {p: p.read_bytes() for p in official} == before
        assert not (env.tmp / "results" / "test_results.csv").exists()


class TestIdempotence:
    def test_existing_forecast_is_not_recomputed(self, env):
        _run()
        assert len(env.state.calls) == 4
        _run()
        assert len(env.state.calls) == 4  # nada nuevo
        _run(force=True)
        assert len(env.state.calls) == 8

    def test_partial_run_only_computes_missing(self, env):
        _write(tft_repredict.h25_seed_path("A", 1, "val"), env.base, 0.5, "A")
        _run()
        assert len(env.state.calls) == 3


class TestOutputs:
    def test_parquet_schema_and_ensemble_mean(self, env):
        _run()
        seed_frames = [
            pl.read_parquet(tft_repredict.h25_seed_path("A", s, "val")) for s in _SEEDS
        ]
        ens = pl.read_parquet(tft_repredict.h25_ensemble_path("A", "val"))
        assert list(ens.columns) == list(tft._OUTPUT_COLUMNS)
        assert ens.schema == seed_frames[0].schema
        keys = ["origin_d", "item_id", "store_id", "date"]
        joined = (
            ens.sort(keys)
            .join(seed_frames[0].sort(keys), on=keys, suffix="_1")
            .join(seed_frames[1].sort(keys), on=keys, suffix="_2")
        )
        mean = (joined["forecast_1"] + joined["forecast_2"]) / 2
        assert (joined["forecast"] - mean).abs().max() < 1e-12

    def test_csv_columns_and_delta(self, env):
        out = _run()
        table = out["table"]
        csv = pl.read_csv(tft_repredict.sensitivity_csv_path("val"))
        assert csv.height == 2 * (len(_SEEDS) + 1)  # A y B x (semillas + ensamble)
        for col in ("wrmsse_repred", "wrmsse_oficial", "delta", "L1_delta", "L12_delta"):
            assert col in csv.columns
        assert set(csv["seed"].cast(pl.Utf8)) == {"1", "2", "ensemble"}
        diff = (table["wrmsse_repred"] - table["wrmsse_oficial"] - table["delta"]).abs()
        assert diff.max() < 1e-12

    def test_bootstrap_json(self, env):
        _run()
        payload = json.loads(
            tft_repredict.bootstrap_json_path("val").read_text("utf-8")
        )
        assert payload["n_boot"] == 50 and payload["seed"] == 42
        variants = [c["variant"] for c in payload["comparisons"]]
        assert variants == ["h25_repredicho_input_size_168", "oficial_input_size_112"]
        assert payload["comparisons"][0]["file_a"] == "tft_A_val.parquet"
        assert (tft_repredict.h25_dir() / "tft_B_val.parquet").exists()

    def test_h25_files_live_in_subdirectory(self, env):
        _run()
        assert tft_repredict.h25_dir().name == "h25"
        assert tft_repredict.h25_dir().parent == tft.FORECASTS_DIR


class TestHistoryGuard:
    @staticmethod
    def _history(days_long: int, days_short: int) -> pl.DataFrame:
        start = date(2015, 1, 1)
        rows = []
        for uid, n in (("a", days_long), ("b", days_short)):
            for i in range(n):
                rows.append((uid, start + timedelta(days=i)))
        return pl.DataFrame(rows, schema=["unique_id", "ds"], orient="row")

    def test_counts_late_series_and_passes(self, monkeypatch):
        df = self._history(10, 4)
        monkeypatch.setattr(
            tft_data, "window_inputs", lambda h, o, hz, size, fl: (df, df)
        )
        stats: dict = {}
        with tft_repredict._history_length_guard(10, stats):
            tft_data.window_inputs(None, date(2015, 1, 10), 28, 10, [])
        assert stats["short_per_window"] == [("2015-01-10", 1, 2)]

    def test_assert_fails_if_all_series_are_short(self, monkeypatch):
        df = self._history(5, 4)
        monkeypatch.setattr(
            tft_data, "window_inputs", lambda h, o, hz, size, fl: (df, df)
        )
        with pytest.raises(AssertionError):
            with tft_repredict._history_length_guard(10, {}):
                tft_data.window_inputs(None, date(2015, 1, 5), 28, 10, [])


class TestCheckOnly:
    def test_check_only_ok_and_missing_official(self, env):
        tft_repredict.check_only(["A", "B"], _SEEDS, "val")
        tft.artifact_paths("A", 1, split="val")[1].unlink()
        with pytest.raises(tft_repredict.RepredictError, match="oficial"):
            tft_repredict.check_only(["A"], _SEEDS, "val")
