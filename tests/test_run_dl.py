"""
Tests del orquestador DL (`src/models/run_dl.py`): [GATE] de S4 y test-report.

Pronósticos sintéticos sobre el M5 miniatura de `tests/test_metrics.py` (nunca
los reales). El evaluador y las rutas (forecasts/results) se redirigen con
`monkeypatch`. Cada grupo descarta una forma concreta de equivocarse:

(a) el veredicto CUMPLE/NO CUMPLE sigue WRMSSE(B) < WRMSSE(A) del ensamble;
(b) un NO CUMPLE NO es un error: exit code 0 y el gate queda registrado (D-24);
(c) faltan archivos -> exit != 0;
(d) el centinela de test (D-21) se niega a re-evaluar sin --force;
(e) `--dev` no pisa los outputs del full (H-18).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from src.evaluation.metrics import WrmsseEvaluator, compute_scales, compute_weights
from src.models import run_dl, tft
from tests.test_metrics import _mini_hierarchy_bottom, _mini_hierarchy_forecast

_SEEDS = (1, 2, 3)


@pytest.fixture(scope="module")
def setup():
    bottom, train_end = _mini_hierarchy_bottom()
    iso = train_end.isoformat()
    evaluator = WrmsseEvaluator(
        compute_scales(bottom, train_end=iso), compute_weights(bottom, train_end=iso)
    )
    return evaluator, _mini_hierarchy_forecast(bottom, train_end)


def _write(path: Path, base: pl.DataFrame, offset: float, config: str, obj: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    base.with_columns(
        (pl.col("sales").cast(pl.Float64) + offset).alias("forecast"),
        pl.lit(config).alias("config"),
        pl.lit(obj).alias("objective"),
    ).write_parquet(path)


@pytest.fixture
def env(setup, tmp_path, monkeypatch):
    """Redirige forecasts/results a `tmp_path` y fija el evaluador sintético."""
    evaluator, base = setup
    monkeypatch.setattr(tft, "FORECASTS_DIR", tmp_path / "data" / "forecasts")
    results = tmp_path / "results"
    for name, fname in [
        ("DL_RESULTS_PATH", "dl_results.csv"),
        ("TFT_GATE_VAL_PATH", "tft_gate_val.json"),
        ("BOOTSTRAP_TFT_VAL_PATH", "bootstrap_tft_val.json"),
        ("BOOTSTRAP_TFT_TEST_PATH", "bootstrap_tft_test.json"),
        ("TEST_RESULTS_PATH", "test_results.csv"),
    ]:
        monkeypatch.setattr(run_dl, name, results / fname)
    monkeypatch.setattr(run_dl, "_make_evaluator", lambda scope: evaluator)
    return base, tmp_path / "data" / "forecasts", results


def _val_forecasts(base, directory, off_a=2.0, off_b=1.0):
    for c, off in (("A", off_a), ("B", off_b)):
        for s in _SEEDS:
            path = directory / f"tft_{c}_s{s}_val.parquet"
            _write(path, base, off + 0.01 * s, c, "mse")
        _write(directory / f"tft_{c}_val.parquet", base, off + 0.02, c, "mse")


def _test_forecasts(base, directory, with_baselines=True):
    for c, off in (("A", 2.0), ("B", 1.0)):
        for s in _SEEDS:
            path = directory / f"tft_{c}_s{s}_test.parquet"
            _write(path, base, off + 0.01 * s, c, "mse")
        _write(directory / f"tft_{c}_test.parquet", base, off + 0.02, c, "mse")
    if with_baselines:
        for c in "AB":
            for obj in ("tweedie", "regression"):
                _write(directory / f"lgbm_{c}_{obj}_test.parquet", base, 3.0, c, obj)
        _write(directory / "snaive_test.parquet", base, 4.0, "-", "snaive")


class TestGate:
    def test_cumple_when_b_better(self, env):
        base, fdir, results = env
        _val_forecasts(base, fdir, off_a=2.0, off_b=1.0)
        run_dl.main(["gate", "--n-boot", "50"])

        gate = json.loads((results / "tft_gate_val.json").read_text("utf-8"))
        assert gate["cumple"] is True
        assert gate["delta"] == pytest.approx(gate["wrmsse_B"] - gate["wrmsse_A"])
        assert gate["delta"] < 0
        assert gate["delta_pct"] == pytest.approx(
            100 * gate["delta"] / gate["wrmsse_A"]
        )
        assert set(gate["wrmsse_by_seed"]) == {"A", "B"}
        assert set(gate["wrmsse_by_seed"]["A"]) == {"1", "2", "3"}
        assert gate["wrmsse_seed_std"]["A"] > 0

        table = pd.read_csv(results / "dl_results.csv")
        assert len(table) == 8  # 3 semillas + ensamble, por config
        assert set(table["split"]) == {"val"} and set(table["model"]) == {"tft"}
        level_cols = [c for c in table.columns if c.startswith("wrmsse_L")]
        assert level_cols == [f"wrmsse_L{i}" for i in range(1, 13)]
        ens = table[table["seed"] == "ensemble"].set_index("config")
        assert ens.loc["B", "wrmsse"] == pytest.approx(gate["wrmsse_B"])
        row = ens.loc["A"]
        assert sum(row[c] for c in level_cols) / 12 == pytest.approx(
            row["wrmsse"], abs=1e-12
        )

        boot = json.loads((results / "bootstrap_tft_val.json").read_text("utf-8"))
        assert boot["scope"] == "validation" and boot["n_boot"] == 50
        assert boot["comparisons"][0]["significant"] is True

    def test_no_cumple_exits_zero_and_is_recorded(self, env, capsys):
        base, fdir, results = env
        _val_forecasts(base, fdir, off_a=1.0, off_b=2.0)  # B peor
        run_dl.main(["gate", "--n-boot", "50"])  # no debe lanzar SystemExit

        gate = json.loads((results / "tft_gate_val.json").read_text("utf-8"))
        assert gate["cumple"] is False and gate["delta"] > 0
        assert "NO CUMPLE" in capsys.readouterr().out

    def test_equal_ensembles_do_not_pass(self, env):
        base, fdir, results = env
        _val_forecasts(base, fdir, off_a=1.5, off_b=1.5)
        run_dl.main(["gate", "--n-boot", "20"])
        gate = json.loads((results / "tft_gate_val.json").read_text("utf-8"))
        assert gate["cumple"] is False  # desigualdad estricta

    def test_missing_files_exit_nonzero(self, env):
        base, fdir, _ = env
        _val_forecasts(base, fdir)
        (fdir / "tft_B_s2_val.parquet").unlink()
        with pytest.raises(SystemExit) as exc:
            run_dl.main(["gate", "--n-boot", "20"])
        assert exc.value.code != 0

    def test_dev_uses_dev_dir_and_suffix(self, env, tmp_path):
        base, _, results = env
        dev_dir = tmp_path / "data" / "forecasts_dev"
        _val_forecasts(base, dev_dir)
        run_dl.main(["gate", "--dev", "--n-boot", "20"])
        assert (results / "tft_gate_val_dev.json").exists()
        assert (results / "dl_results_dev.csv").exists()
        assert (results / "bootstrap_tft_val_dev.json").exists()
        assert not (results / "tft_gate_val.json").exists()


class TestTestReport:
    def test_full_report(self, env):
        base, fdir, results = env
        _test_forecasts(base, fdir)
        run_dl.main(["test-report", "--n-boot", "50"])

        table = pd.read_csv(results / "test_results.csv", keep_default_na=False)
        assert set(table["split"]) == {"test"}
        assert set(table["model"]) == {"tft", "lightgbm", "snaive"}
        assert len(table) == 8 + 4 + 1
        assert list(table.columns[:6]) == [
            "model",
            "config",
            "objective",
            "seed",
            "split",
            "wrmsse",
        ]
        boot = json.loads((results / "bootstrap_tft_test.json").read_text("utf-8"))
        assert boot["scope"] == "test"
        assert boot["comparisons"][0]["label_a"] == "tft_A_test"

    def test_sentinel_refuses_second_run_unless_forced(self, env):
        base, fdir, results = env
        _test_forecasts(base, fdir)
        run_dl.main(["test-report", "--n-boot", "20"])
        first = (results / "test_results.csv").read_text("utf-8")
        with pytest.raises(SystemExit) as exc:
            run_dl.main(["test-report", "--n-boot", "20"])
        assert exc.value.code != 0
        assert (results / "test_results.csv").read_text("utf-8") == first
        run_dl.main(["test-report", "--force", "--n-boot", "20"])  # no lanza

    def test_missing_baselines_only_warn(self, env):
        base, fdir, results = env
        _test_forecasts(base, fdir, with_baselines=False)
        run_dl.main(["test-report", "--n-boot", "20"])
        table = pd.read_csv(results / "test_results.csv", keep_default_na=False)
        assert set(table["model"]) == {"tft"}

    def test_missing_tft_ensemble_fails_without_consuming_sentinel(self, env):
        base, fdir, results = env
        _test_forecasts(base, fdir)
        (fdir / "tft_B_test.parquet").unlink()
        with pytest.raises(SystemExit) as exc:
            run_dl.main(["test-report", "--n-boot", "20"])
        assert exc.value.code != 0
        assert not (results / "test_results.csv").exists()

    def test_dev_suffix(self, env, tmp_path):
        base, _, results = env
        _test_forecasts(base, tmp_path / "data" / "forecasts_dev")
        run_dl.main(["test-report", "--dev", "--n-boot", "20"])
        assert (results / "test_results_dev.csv").exists()
        assert not (results / "test_results.csv").exists()
