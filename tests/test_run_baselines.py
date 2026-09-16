"""
Tests del orquestador de la comparativa baseline (`src/models/run_baselines.py`),
Sprint S3 — Fase 5.

Estos tests NO entrenan nada real: mockean por completo `run_experiment`
(LightGBM, `baseline_lgbm.py`) y `fit_predict`/`build_panel`
(estadísticos, `baseline_stats.py`) — el entrenamiento real de esos modelos
ya lo cubren `tests/test_baseline_lgbm.py` y `tests/test_baseline_stats.py`.
Se cubre, en este orden:

1. `RUN_MATRIX`: exactamente 12 runs, sin duplicados, las combinaciones
   modelo×config×objetivo esperadas (`TestRunMatrix`).
2. `evaluate_gate`: `True` cuando B mejora sobre A, `False` en caso
   contrario (incluida la igualdad), y que NUNCA devuelva un booleano por
   ausencia de datos — lanza si falta la fila de A/B o si el WRMSSE no es
   un número válido (`TestEvaluateGate`).
3. `verify_results`: detecta, una corrupción por test, nº de filas
   incorrecto, un WRMSSE nulo, uno infinito y uno negativo; y que un CSV
   genuinamente válido pase (`TestVerifyResultsDetectsCorruption`).
4. Robustez: un run de LightGBM que lanza una excepción no impide que los
   demás completen y se registren con WRMSSE válido
   (`TestModelFailureDoesNotCrashTheRest`).
5. El camino por defecto de `run_all` nunca usa `test_windows()` ni pide
   `scope="test"` al evaluador (`TestDefaultPathNeverTouchesTheTestSet`).
6. Idempotencia: con un CSV de resultados ya íntegro y sin `--force`,
   ningún modelo se invoca (`TestIdempotency`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.config import (
    LGBM_OBJECTIVE_PRIMARY,
    LGBM_OBJECTIVE_ROBUSTNESS,
    M5_N_HIERARCHICAL_LEVELS,
)
from src.models import dataset as dataset_module
from src.models import run_baselines
from src.models.baseline_stats import MODEL_CATALOG

# ─── Fixtures y dobles de prueba compartidos ──────────────────────────────────


class _FakeEvaluator:
    """Doble de `WrmsseEvaluator`: registra el `scope` pedido, sin tocar disco."""

    calls: list[str] = []

    def __init__(self) -> None:
        self.scales = {
            level: pl.DataFrame(
                {"series_id": [], "scale": []},
                schema={"series_id": pl.Utf8, "scale": pl.Float64},
            )
            for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1)
        }

    @classmethod
    def from_artifact(
        cls, scope: str = "validation", path: Any = None
    ) -> "_FakeEvaluator":
        cls.calls.append(scope)
        return cls()


def _fake_run_experiment_factory(
    fail_combos: set[tuple[str, str]], forecasts_path: Path
):
    """Doble de `baseline_lgbm.run_experiment`: falla solo para `fail_combos`."""

    def _fake(config: str, objective: str, dev: bool = False) -> dict:
        if (config, objective) in fail_combos:
            raise RuntimeError(
                f"fallo simulado para config={config} objective={objective}"
            )
        return {
            "config": config,
            "objective": objective,
            "wrmsse": 0.5,
            "wrmsse_by_level": {
                level: 0.5 for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1)
            },
            "n_rows_train": 1_000,
            "train_seconds": 2.5,
            "peak_ram_mb": 123.0,
            "model_path": str(forecasts_path.parent / "model.txt"),
            "forecasts_path": str(forecasts_path),
        }

    return _fake


def _write_fake_forecasts(path: Path) -> None:
    """Parquet mínimo con `sales`/`forecast` — lo único que lee `_run_lgbm_model`
    tras mockear `_bottom_level_rmsse_mean`."""
    pl.DataFrame({"sales": [1.0, 2.0, 3.0], "forecast": [1.5, 1.5, 3.5]}).write_parquet(
        path
    )


def _valid_results_df() -> pd.DataFrame:
    """Tabla de resultados sintética, íntegra: 12 filas (una por `RUN_MATRIX`),
    todas con WRMSSE finito y positivo."""
    rows = []
    for i, spec in enumerate(run_baselines.RUN_MATRIX, start=1):
        row: dict[str, Any] = {
            "model": spec.model,
            "config": spec.config if spec.config is not None else "n/a",
            "objective": spec.objective if spec.objective is not None else "n/a",
            "wrmsse": 0.5 + 0.01 * i,
        }
        row.update(
            {
                f"wrmsse_l{level}": 0.5
                for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1)
            }
        )
        row.update(
            {
                "rmsse_mean": 0.5,
                "mae": 1.0,
                "n_features": 10,
                "train_seconds": 1.0,
                "n_train_rows": 100,
                "error": None,
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _synthetic_gate_results(wrmsse_a: float, wrmsse_b: float) -> pd.DataFrame:
    """Resultados sintéticos mínimos para ejercitar `evaluate_gate` en aislamiento."""
    rows = []
    for config, wrmsse in (("A", wrmsse_a), ("B", wrmsse_b)):
        row: dict[str, Any] = {
            "model": "lightgbm",
            "config": config,
            "objective": LGBM_OBJECTIVE_PRIMARY,
            "wrmsse": wrmsse,
        }
        row.update(
            {
                f"wrmsse_l{level}": wrmsse
                for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1)
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def _reset_fake_evaluator_calls() -> None:
    _FakeEvaluator.calls = []


# ─── 1. RUN_MATRIX: única fuente de verdad de los 12 runs ─────────────────────


class TestRunMatrix:
    def test_has_exactly_twelve_runs(self):
        assert len(run_baselines.RUN_MATRIX) == 12

    def test_no_duplicate_model_config_objective_combinations(self):
        combos = [(r.model, r.config, r.objective) for r in run_baselines.RUN_MATRIX]
        assert len(combos) == len(set(combos)), "RUN_MATRIX tiene runs duplicados"

    def test_the_seven_statistical_models_match_the_catalog_and_have_no_config(self):
        stats_runs = [r for r in run_baselines.RUN_MATRIX if r.config is None]
        assert {r.model for r in stats_runs} == set(MODEL_CATALOG)
        assert len(stats_runs) == 7
        assert all(r.objective is None for r in stats_runs)

    def test_the_five_lgbm_runs_are_exactly_the_designed_matrix(self):
        lgbm_combos = {
            (r.config, r.objective)
            for r in run_baselines.RUN_MATRIX
            if r.model == "lightgbm"
        }
        expected = {
            ("A", LGBM_OBJECTIVE_PRIMARY),
            ("B", LGBM_OBJECTIVE_PRIMARY),
            ("C", LGBM_OBJECTIVE_PRIMARY),
            ("A", LGBM_OBJECTIVE_ROBUSTNESS),
            ("B", LGBM_OBJECTIVE_ROBUSTNESS),
        }
        assert lgbm_combos == expected


# ─── 2. evaluate_gate: la función más importante del módulo ───────────────────


class TestEvaluateGate:
    def test_returns_true_when_config_b_improves_on_config_a(self):
        df = _synthetic_gate_results(wrmsse_a=1.0, wrmsse_b=0.8)
        assert run_baselines.evaluate_gate(df) is True

    def test_returns_false_when_config_b_does_not_improve_on_config_a(self):
        df = _synthetic_gate_results(wrmsse_a=1.0, wrmsse_b=1.2)
        assert run_baselines.evaluate_gate(df) is False

    def test_returns_false_on_an_exact_tie(self):
        """Un empate NO es una mejora: el [GATE] exige estrictamente B < A."""
        df = _synthetic_gate_results(wrmsse_a=1.0, wrmsse_b=1.0)
        assert run_baselines.evaluate_gate(df) is False

    def test_raises_when_row_a_is_missing_never_returns_a_boolean(self):
        df = _synthetic_gate_results(wrmsse_a=1.0, wrmsse_b=0.8)
        df = df[df["config"] != "A"]
        with pytest.raises(run_baselines.RunBaselinesError):
            run_baselines.evaluate_gate(df)

    def test_raises_when_row_b_is_missing_never_returns_a_boolean(self):
        df = _synthetic_gate_results(wrmsse_a=1.0, wrmsse_b=0.8)
        df = df[df["config"] != "B"]
        with pytest.raises(run_baselines.RunBaselinesError):
            run_baselines.evaluate_gate(df)

    def test_raises_when_wrmsse_is_null_instead_of_treating_it_as_a_pass(self):
        df = _synthetic_gate_results(wrmsse_a=1.0, wrmsse_b=float("nan"))
        with pytest.raises(run_baselines.RunBaselinesError):
            run_baselines.evaluate_gate(df)

    def test_raises_when_wrmsse_is_infinite(self):
        df = _synthetic_gate_results(wrmsse_a=1.0, wrmsse_b=float("inf"))
        with pytest.raises(run_baselines.RunBaselinesError):
            run_baselines.evaluate_gate(df)


# ─── 3. verify_results: una corrupción inyectada por test ────────────────────


class TestVerifyResultsDetectsCorruption:
    def test_a_genuinely_valid_csv_passes(self, tmp_path):
        path = tmp_path / "baseline_results.csv"
        _valid_results_df().to_csv(path, index=False)
        assert run_baselines.verify_results(path) is True

    def test_detects_wrong_row_count(self, tmp_path):
        path = tmp_path / "baseline_results.csv"
        _valid_results_df().iloc[:-1].to_csv(path, index=False)  # 11 filas, no 12
        assert run_baselines.verify_results(path) is False

    def test_detects_a_null_wrmsse(self, tmp_path):
        path = tmp_path / "baseline_results.csv"
        df = _valid_results_df()
        df.loc[0, "wrmsse"] = None
        df.to_csv(path, index=False)
        assert run_baselines.verify_results(path) is False

    def test_detects_an_infinite_wrmsse(self, tmp_path):
        path = tmp_path / "baseline_results.csv"
        df = _valid_results_df()
        df.loc[0, "wrmsse"] = float("inf")
        df.to_csv(path, index=False)
        assert run_baselines.verify_results(path) is False

    def test_detects_a_negative_wrmsse(self, tmp_path):
        path = tmp_path / "baseline_results.csv"
        df = _valid_results_df()
        df.loc[0, "wrmsse"] = -0.1
        df.to_csv(path, index=False)
        assert run_baselines.verify_results(path) is False

    def test_missing_file_is_reported_not_raised(self, tmp_path):
        assert run_baselines.verify_results(tmp_path / "does_not_exist.csv") is False


# ─── 4. Robustez: un modelo que falla no tumba el resto del run ──────────────


class TestModelFailureDoesNotCrashTheRest:
    def test_one_failing_lgbm_run_does_not_prevent_the_other_four(
        self, tmp_path, monkeypatch
    ):
        forecasts_path = tmp_path / "forecasts.parquet"
        _write_fake_forecasts(forecasts_path)
        failing = {("A", LGBM_OBJECTIVE_PRIMARY)}

        monkeypatch.setattr(
            run_baselines,
            "run_experiment",
            _fake_run_experiment_factory(failing, forecasts_path),
        )
        monkeypatch.setattr(run_baselines, "WrmsseEvaluator", _FakeEvaluator)
        monkeypatch.setattr(
            run_baselines, "_bottom_level_rmsse_mean", lambda *a, **k: 0.3
        )
        monkeypatch.setattr(
            dataset_module, "resolve_feature_columns", lambda config: ["f1", "f2"]
        )
        monkeypatch.setattr(
            run_baselines, "BASELINE_RESULTS_PATH", tmp_path / "results.csv"
        )

        df = run_baselines.run_all(dev=False, models=["lightgbm"], configs=None)

        assert len(df) == 5  # los 5 runs de LightGBM, ninguno se pierde

        failed_row = df[
            (df["config"] == "A") & (df["objective"] == LGBM_OBJECTIVE_PRIMARY)
        ].iloc[0]
        assert pd.isna(failed_row["wrmsse"])
        assert (
            failed_row["error"] is not None and "fallo simulado" in failed_row["error"]
        )

        other_rows = df[
            ~((df["config"] == "A") & (df["objective"] == LGBM_OBJECTIVE_PRIMARY))
        ]
        assert len(other_rows) == 4
        assert other_rows["wrmsse"].notna().all()
        assert np.isfinite(other_rows["wrmsse"].to_numpy()).all()

    def test_a_second_failing_run_is_also_isolated(self, tmp_path, monkeypatch):
        """Dos fallos simultáneos (A/tweedie y B/regression) dejan los otros 3 intactos."""
        forecasts_path = tmp_path / "forecasts.parquet"
        _write_fake_forecasts(forecasts_path)
        failing = {("A", LGBM_OBJECTIVE_PRIMARY), ("B", LGBM_OBJECTIVE_ROBUSTNESS)}

        monkeypatch.setattr(
            run_baselines,
            "run_experiment",
            _fake_run_experiment_factory(failing, forecasts_path),
        )
        monkeypatch.setattr(run_baselines, "WrmsseEvaluator", _FakeEvaluator)
        monkeypatch.setattr(
            run_baselines, "_bottom_level_rmsse_mean", lambda *a, **k: 0.3
        )
        monkeypatch.setattr(
            dataset_module, "resolve_feature_columns", lambda config: ["f1"]
        )
        monkeypatch.setattr(
            run_baselines, "BASELINE_RESULTS_PATH", tmp_path / "results.csv"
        )

        df = run_baselines.run_all(dev=False, models=["lightgbm"], configs=None)

        assert len(df) == 5
        assert df["wrmsse"].isna().sum() == 2
        assert df["wrmsse"].notna().sum() == 3


# ─── 5. El camino por defecto nunca toca el test set ──────────────────────────


class TestDefaultPathNeverTouchesTheTestSet:
    def test_run_all_never_calls_test_windows_and_always_requests_validation_scope(
        self, tmp_path, monkeypatch
    ):
        forecasts_path = tmp_path / "forecasts.parquet"
        _write_fake_forecasts(forecasts_path)

        def _fake_test_windows():
            raise AssertionError(
                "test_windows() no debería invocarse jamás desde run_baselines (S3 "
                "no toca el test set)."
            )

        monkeypatch.setattr(run_baselines.splits, "test_windows", _fake_test_windows)
        monkeypatch.setattr(
            run_baselines,
            "run_experiment",
            _fake_run_experiment_factory(set(), forecasts_path),
        )
        monkeypatch.setattr(run_baselines, "WrmsseEvaluator", _FakeEvaluator)
        monkeypatch.setattr(
            run_baselines, "_bottom_level_rmsse_mean", lambda *a, **k: 0.3
        )
        monkeypatch.setattr(
            dataset_module, "resolve_feature_columns", lambda config: ["f1"]
        )
        monkeypatch.setattr(
            run_baselines, "BASELINE_RESULTS_PATH", tmp_path / "results.csv"
        )

        df = run_baselines.run_all(dev=False, models=["lightgbm"], configs=["A"])

        # config="A" cubre 2 runs (tweedie + regression, ver RUN_MATRIX).
        assert len(df) == 2
        # `WrmsseEvaluator.from_artifact` se llamó, y SIEMPRE con scope="validation".
        assert _FakeEvaluator.calls == ["validation"]


# ─── 6. Idempotencia: CSV íntegro + sin --force = no se reejecuta nada ────────


class TestIdempotency:
    def test_existing_valid_csv_without_force_skips_every_model(
        self, tmp_path, monkeypatch
    ):
        results_path = tmp_path / "results.csv"
        _valid_results_df().to_csv(results_path, index=False)
        monkeypatch.setattr(run_baselines, "BASELINE_RESULTS_PATH", results_path)

        def _spy_run_experiment(config, objective, dev=False):
            raise AssertionError(
                "run_experiment no debería invocarse: el CSV ya es íntegro"
            )

        def _spy_fit_predict(*args, **kwargs):
            raise AssertionError(
                "fit_predict no debería invocarse: el CSV ya es íntegro"
            )

        monkeypatch.setattr(run_baselines, "run_experiment", _spy_run_experiment)
        monkeypatch.setattr(run_baselines, "fit_predict", _spy_fit_predict)

        df = run_baselines.run_all(dev=False, force=False)

        assert len(df) == len(run_baselines.RUN_MATRIX)

    def test_force_true_bypasses_the_skip_and_recomputes(self, tmp_path, monkeypatch):
        results_path = tmp_path / "results.csv"
        _valid_results_df().to_csv(results_path, index=False)
        monkeypatch.setattr(run_baselines, "BASELINE_RESULTS_PATH", results_path)

        forecasts_path = tmp_path / "forecasts.parquet"
        _write_fake_forecasts(forecasts_path)
        called: dict[str, int] = {"n": 0}

        def _counting_run_experiment(config, objective, dev=False):
            called["n"] += 1
            return _fake_run_experiment_factory(set(), forecasts_path)(
                config, objective, dev
            )

        monkeypatch.setattr(run_baselines, "run_experiment", _counting_run_experiment)
        monkeypatch.setattr(run_baselines, "WrmsseEvaluator", _FakeEvaluator)
        monkeypatch.setattr(
            run_baselines, "_bottom_level_rmsse_mean", lambda *a, **k: 0.3
        )
        monkeypatch.setattr(
            dataset_module, "resolve_feature_columns", lambda config: ["f1"]
        )

        df = run_baselines.run_all(
            dev=False, models=["lightgbm"], configs=["A"], force=True
        )

        # config="A" cubre 2 runs (tweedie + regression, ver RUN_MATRIX).
        assert called["n"] == 2
        assert len(df) == 2


# ─── Filtro --models/--configs: validación de entradas ────────────────────────


class TestFilterRunMatrix:
    def test_unknown_model_name_raises(self):
        with pytest.raises(run_baselines.RunBaselinesError):
            run_baselines._filter_run_matrix(models=["NotAModel"], configs=None)

    def test_unknown_config_raises(self):
        with pytest.raises(run_baselines.RunBaselinesError):
            run_baselines._filter_run_matrix(models=None, configs=["Z"])

    def test_configs_filter_never_excludes_statistical_models(self):
        selected = run_baselines._filter_run_matrix(models=None, configs=["A"])
        stats_selected = [spec for spec in selected if spec.config is None]
        assert len(stats_selected) == 7
