"""
Tests del bootstrap pareado (`src/evaluation/bootstrap.py`, decisión D-25).

Todo sobre el M5 miniatura de `tests/test_metrics.py` (32 series hoja, 12
niveles), nunca sobre los pronósticos reales. Cada test descarta una forma
concreta de equivocarse:

(a) el refactor de `metrics.py` no cambia la métrica;
(b) A == B no produce evidencia (delta 0, p = 1);
(c) una mejora uniforme se detecta;
(d) la semilla fija el resultado;
(e) series distintas entre A y B abortan en vez de intersectarse;
(f) delta_obs es exactamente WRMSSE_B - WRMSSE_A;
(g) pronósticos de otro run se detectan contra `baseline_results.csv`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.evaluation.bootstrap import (
    BootstrapError,
    cohen_dz,
    compare,
    paired_bootstrap,
    paired_differences,
)
from src.evaluation.hierarchy import aggregate_to_levels
from src.evaluation.metrics import (
    WrmsseEvaluator,
    compute_scales,
    compute_weights,
    series_contributions_by_level,
    wrmsse_by_level,
)
from tests.test_metrics import _mini_hierarchy_bottom, _mini_hierarchy_forecast


@pytest.fixture(scope="module")
def setup():
    bottom, train_end = _mini_hierarchy_bottom()
    iso = train_end.isoformat()
    evaluator = WrmsseEvaluator(
        compute_scales(bottom, train_end=iso), compute_weights(bottom, train_end=iso)
    )
    base = _mini_hierarchy_forecast(bottom, train_end)
    return evaluator, base


def _with_forecast(base: pl.DataFrame, offset: float) -> pl.DataFrame:
    """Pronóstico = ventas + offset constante (error uniforme y conocido)."""
    return base.with_columns(
        (pl.col("sales").cast(pl.Float64) + offset).alias("forecast")
    )


def _partial(frame: pl.DataFrame) -> float:
    return float(np.sum(frame["weight"].to_numpy() * frame["rmsse"].to_numpy()))


class TestRefactor:
    def test_sum_of_contributions_equals_wrmsse_by_level(self, setup):
        evaluator, base = setup
        frame = _with_forecast(base, 1.5)
        true_levels = aggregate_to_levels(frame, value_col="sales")
        pred = {
            lv: f.rename({"forecast": "sales"})
            for lv, f in aggregate_to_levels(frame, value_col="forecast").items()
        }
        contrib = series_contributions_by_level(
            true_levels, pred, evaluator.scales, evaluator.weights
        )
        by_level = wrmsse_by_level(
            true_levels, pred, evaluator.scales, evaluator.weights
        )
        for level, f in contrib.items():
            assert set(f.columns) == {"series_id", "weight", "rmsse"}
            assert _partial(f) == pytest.approx(by_level[level], abs=1e-12)

    def test_evaluate_series_matches_evaluate(self, setup):
        evaluator, base = setup
        frame = _with_forecast(base, 1.0)
        by_level = evaluator.evaluate(frame)["wrmsse_by_level"]
        for level, f in evaluator.evaluate_series(frame).items():
            assert _partial(f) == pytest.approx(by_level[level], abs=1e-12)


class TestPairedBootstrap:
    def test_identical_models_give_zero_delta_and_p_one(self, setup):
        evaluator, base = setup
        c = evaluator.evaluate_series(_with_forecast(base, 1.0))
        res = paired_bootstrap(paired_differences(c, c), n_boot=200, seed=1)
        assert res["delta_obs"] == 0.0
        assert res["p_value_one_sided"] == pytest.approx(1.0)
        assert res["ci_low"] == 0.0 and res["ci_high"] == 0.0

    def test_uniformly_better_model_is_detected(self, setup):
        evaluator, base = setup
        a = evaluator.evaluate_series(_with_forecast(base, 2.0))
        b = evaluator.evaluate_series(_with_forecast(base, 1.0))
        diffs = paired_differences(a, b)
        assert all((d <= 0).all() for d in diffs.values())
        res = paired_bootstrap(diffs, n_boot=500, seed=3)
        assert res["delta_obs"] < 0
        assert res["ci_high"] < 0
        assert res["p_value_one_sided"] == pytest.approx(1 / 501)
        assert cohen_dz(a, b) < 0

    def test_same_seed_same_result_and_different_seed_differs(self, setup):
        evaluator, base = setup
        # Error irregular para que el remuestreo tenga varianza real.
        noise = np.random.default_rng(0).normal(0, 2, base.height)
        noisy = base.with_columns(
            (pl.col("sales").cast(pl.Float64) + pl.Series(noise)).alias("forecast")
        )
        a = evaluator.evaluate_series(noisy)
        b = evaluator.evaluate_series(_with_forecast(base, 1.0))
        d = paired_differences(a, b)
        r1 = paired_bootstrap(d, n_boot=250, seed=11)
        r2 = paired_bootstrap(d, n_boot=250, seed=11)
        r3 = paired_bootstrap(d, n_boot=250, seed=12)
        assert r1 == r2
        assert (r1["ci_low"], r1["ci_high"]) != (r3["ci_low"], r3["ci_high"])

    def test_non_multiple_of_chunk_n_boot(self, setup):
        evaluator, base = setup
        a = evaluator.evaluate_series(_with_forecast(base, 2.0))
        b = evaluator.evaluate_series(_with_forecast(base, 1.0))
        res = paired_bootstrap(paired_differences(a, b), n_boot=250, seed=5)
        assert res["n_boot"] == 250  # bloques de 100 + 100 + 50

    def test_different_series_raise(self, setup):
        evaluator, base = setup
        a = evaluator.evaluate_series(_with_forecast(base, 2.0))
        b = evaluator.evaluate_series(_with_forecast(base, 1.0))
        b[12] = b[12].head(b[12].height - 1)
        with pytest.raises(BootstrapError):
            paired_differences(a, b)

    def test_different_weights_raise(self, setup):
        evaluator, base = setup
        a = evaluator.evaluate_series(_with_forecast(base, 2.0))
        b = evaluator.evaluate_series(_with_forecast(base, 1.0))
        b[12] = b[12].with_columns(pl.col("weight") * 2)
        with pytest.raises(BootstrapError):
            paired_differences(a, b)


def _write_forecast(path: Path, frame: pl.DataFrame, config: str, objective: str):
    frame.with_columns(
        pl.lit(config).alias("config"), pl.lit(objective).alias("objective")
    ).write_parquet(path)


def _baseline_csv(path: Path, rows: list[tuple[str, str, float]]) -> None:
    pd.DataFrame(
        [
            {"model": "lightgbm", "config": c, "objective": o, "wrmsse": w}
            for c, o, w in rows
        ]
    ).to_csv(path, index=False)


class TestCompare:
    def _files(self, base: pl.DataFrame, tmp_path: Path) -> tuple[Path, Path]:
        pa, pb = tmp_path / "a.parquet", tmp_path / "b.parquet"
        _write_forecast(pa, _with_forecast(base, 2.0), "A", "tweedie")
        _write_forecast(pb, _with_forecast(base, 1.0), "B", "tweedie")
        return pa, pb

    def test_delta_obs_equals_wrmsse_difference(self, setup, tmp_path):
        evaluator, base = setup
        pa, pb = self._files(base, tmp_path)
        res = compare(pa, pb, evaluator, n_boot=100, seed=2, baseline_path=None)
        assert res["delta_obs"] == pytest.approx(
            res["wrmsse_b"] - res["wrmsse_a"], abs=1e-12
        )
        assert res["delta_rel_pct"] == pytest.approx(
            100 * res["delta_obs"] / res["wrmsse_a"]
        )
        assert sum(res["delta_by_level"].values()) / 12 == pytest.approx(
            res["delta_obs"], abs=1e-12
        )
        assert res["significant"] is True

    def test_cache_avoids_recomputation(self, setup, tmp_path):
        evaluator, base = setup
        pa, pb = self._files(base, tmp_path)
        cache: dict = {}
        compare(pa, pb, evaluator, n_boot=50, baseline_path=None, cache=cache)
        assert len(cache) == 2

    def test_baseline_mismatch_is_detected(self, setup, tmp_path):
        evaluator, base = setup
        pa, pb = self._files(base, tmp_path)
        csv = tmp_path / "baseline_results.csv"
        wr_a = evaluator.evaluate(_with_forecast(base, 2.0))["wrmsse"]
        wr_b = evaluator.evaluate(_with_forecast(base, 1.0))["wrmsse"]

        _baseline_csv(csv, [("A", "tweedie", wr_a), ("B", "tweedie", wr_b)])
        compare(pa, pb, evaluator, n_boot=50, baseline_path=csv)  # coincide

        _baseline_csv(csv, [("A", "tweedie", wr_a), ("B", "tweedie", wr_b + 1e-6)])
        with pytest.raises(BootstrapError, match="otro run"):
            compare(pa, pb, evaluator, n_boot=50, baseline_path=csv)

    def test_allowed_mismatch_is_recorded_not_raised(self, setup, tmp_path):
        evaluator, base = setup
        pa, pb = self._files(base, tmp_path)
        csv = tmp_path / "baseline_results.csv"
        wr_a = evaluator.evaluate(_with_forecast(base, 2.0))["wrmsse"]
        wr_b = evaluator.evaluate(_with_forecast(base, 1.0))["wrmsse"]
        _baseline_csv(csv, [("A", "tweedie", wr_a), ("B", "tweedie", wr_b + 1e-6)])

        res = compare(
            pa,
            pb,
            evaluator,
            n_boot=50,
            baseline_path=csv,
            allow_mismatch=frozenset({"B/tweedie"}),
        )
        assert res["csv_wrmsse_mismatch"] == {"b": pytest.approx(wr_b + 1e-6)}
        # Permitir B no relaja la verificación de A.
        _baseline_csv(csv, [("A", "tweedie", wr_a + 1e-6), ("B", "tweedie", wr_b)])
        with pytest.raises(BootstrapError, match="otro run"):
            compare(
                pa,
                pb,
                evaluator,
                n_boot=50,
                baseline_path=csv,
                allow_mismatch=frozenset({"B/tweedie"}),
            )


class TestCli:
    """CLI: modo `--pairs` (retrocompatible) y modo `--files` (genérico)."""

    @pytest.fixture
    def cli(self, setup, tmp_path, monkeypatch):
        from src.evaluation import bootstrap as bs

        evaluator, base = setup
        monkeypatch.setattr(
            bs.WrmsseEvaluator, "from_artifact", lambda scope="validation": evaluator
        )
        for name, off, c in [
            ("lgbm_A_tweedie_val", 2.0, "A"),
            ("lgbm_B_tweedie_val", 1.0, "B"),
        ]:
            _write_forecast(
                tmp_path / f"{name}.parquet", _with_forecast(base, off), c, "tweedie"
            )
        wr = {
            c: evaluator.evaluate(_with_forecast(base, off))["wrmsse"]
            for c, off in (("A", 2.0), ("B", 1.0))
        }
        csv = tmp_path / "baseline_results.csv"
        _baseline_csv(csv, [("A", "tweedie", wr["A"]), ("B", "tweedie", wr["B"])])
        monkeypatch.setattr(bs, "BASELINE_RESULTS_PATH", csv)
        return bs, tmp_path

    def _run(self, bs, tmp_path, *extra):
        out = tmp_path / "out.json"
        argv = ["--forecasts-dir", str(tmp_path), "--n-boot", "50"]
        bs.main([*argv, "--out", str(out), *extra])
        return json.loads(out.read_text("utf-8"))

    def test_pairs_mode_unchanged_and_checks_baseline(self, cli):
        bs, tmp_path = cli
        payload = self._run(bs, tmp_path, "--pairs", "A_tweedie:B_tweedie")
        comp = payload["comparisons"][0]
        assert (comp["a"], comp["b"]) == ("A/tweedie", "B/tweedie")
        assert comp["file_a"] == "lgbm_A_tweedie_val.parquet"
        assert comp["label_a"] == "lgbm_A_tweedie_val"
        assert payload["scope"] == "validation"
        # Un CSV que no coincide sigue abortando en modo --pairs...
        csv = tmp_path / "baseline_results.csv"
        _baseline_csv(csv, [("A", "tweedie", 9.0), ("B", "tweedie", 9.0)])
        with pytest.raises(SystemExit):
            self._run(bs, tmp_path, "--pairs", "A_tweedie:B_tweedie")
        # ...salvo con --no-baseline-check.
        self._run(bs, tmp_path, "--pairs", "A_tweedie:B_tweedie", "--no-baseline-check")

    def test_files_mode_skips_baseline_check(self, cli):
        bs, tmp_path = cli
        _baseline_csv(tmp_path / "baseline_results.csv", [("A", "tweedie", 9.0)])
        absolute_b = str(tmp_path / "lgbm_B_tweedie_val.parquet")
        payload = self._run(
            bs,
            tmp_path,
            "--files",
            f"lgbm_A_tweedie_val.parquet:{absolute_b}",
            "--scope",
            "test",
        )
        comp = payload["comparisons"][0]
        assert comp["label_b"] == "lgbm_B_tweedie_val"
        assert comp["delta_obs"] < 0
        assert payload["scope"] == "test"

    def test_pairs_and_files_are_mutually_exclusive(self, cli):
        bs, tmp_path = cli
        with pytest.raises(SystemExit):
            self._run(bs, tmp_path, "--pairs", "A:B", "--files", "a:b")

    def test_files_missing_file_exits_nonzero(self, cli):
        bs, tmp_path = cli
        with pytest.raises(SystemExit) as exc:
            self._run(bs, tmp_path, "--files", "x.parquet:y.parquet")
        assert exc.value.code != 0

    def test_windows_absolute_paths_are_not_split_at_drive(self):
        import re

        text = "C:\\a\\l.parquet:D:\\b\\r.parquet"
        assert re.split(r"(?<!\b[A-Za-z]):", text) == [
            "C:\\a\\l.parquet",
            "D:\\b\\r.parquet",
        ]
