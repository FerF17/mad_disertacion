"""
Tests del TFT (`src/models/tft.py`, `src/models/tft_data.py`), Sprint S4 — Fases 1-2.

Todo es SINTÉTICO y minúsculo (4 series, ~150 días, `hidden_size=8`,
`max_steps=3`, CPU) y vive bajo `tmp_path`: la suite no depende de
`features_final/` ni toca ningún artefacto real (modelos, pronósticos,
`./mlruns`, `results/wrmsse_weights.parquet`). Se parchea el MÓDULO
(`dataset.load_modeling_frame`, `tft.TFT_PARAMS`, `tft.MODELS_DIR`, ...) y no un
valor por defecto ligado en tiempo de definición — la lección de
`tests/test_baseline_lgbm.py`.

Se cubren: (a) ninguna exógena futura derivada de `sales` y A ⊂ B con 40
columnas de diferencia; (b) el `df` de cada predicción no contiene `ds > T`;
(c) el pronóstico cumple `verify_forecasts`, el esquema exacto y `>= 0`;
(d) dev y full no comparten rutas; (e) `ensemble_seeds` es la media de las
semillas; (f) invariancia de hiperparámetros entre A y B; (g) el holdout de
early stopping cae dentro de train, no en 2015; (h) split `test` (D-21): nombres
de artefactos, guardia `--allow-test`, límite de `train_end` por split y que el
split `val` no cambie.
"""

from __future__ import annotations

import contextlib
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from src.config import (
    M5_FORECAST_HORIZON,
    M5_TEST_START,
    M5_TRAIN_END,
    M5_VAL_END,
    M5_VAL_START,
    TFT_PARAMS,
    TFT_VAL_SIZE,
)
from src.models import baseline_lgbm, dataset, splits, tft, tft_data
from src.models.splits import ForecastWindow

_TINY_PARAMS: dict = {
    **TFT_PARAMS,
    "input_size": 28,
    "hidden_size": 8,
    "n_head": 2,
    "max_steps": 3,
    "batch_size": 4,
    "windows_batch_size": 16,
    "val_check_steps": 2,
    "early_stop_patience_steps": 2,
}


@pytest.fixture(autouse=True)
def _no_real_tuned_file(monkeypatch, tmp_path_factory):
    """Un `results/tuning/tft_best_params.json` real no debe alterar estos tests."""
    absent = tmp_path_factory.mktemp("tuned") / "ausente.json"
    monkeypatch.setattr(tft, "TFT_TUNED_PARAMS_PATH", absent)


_SERIES = [
    ("I1", "S1", "CA", "FOODS", "FOODS_1"),
    ("I1", "S2", "TX", "FOODS", "FOODS_1"),
    ("I2", "S1", "CA", "HOBBIES", "HOBBIES_1"),
    ("I2", "S2", "TX", "HOBBIES", "HOBBIES_1"),
]


def _make_window(origin_date: date) -> ForecastWindow:
    return ForecastWindow(
        origin_d=splits.d_from_date(origin_date),
        origin_date=origin_date,
        target_start=origin_date + timedelta(days=1),
        target_end=origin_date + timedelta(days=M5_FORECAST_HORIZON),
    )


def _windows() -> list[ForecastWindow]:
    return [_make_window(date(2015, 1, 1)), _make_window(date(2015, 1, 29))]


def _synthetic_frame(first: date, last: date, config: str = "A") -> pl.DataFrame:
    """Frame con el esquema de `load_modeling_frame` (identidad + sales + futr)."""
    rng = np.random.RandomState(0)
    futr_list, _ = tft_data.tft_exog_columns(config)
    n_days = (last - first).days + 1
    parts = []
    for item_id, store_id, state_id, cat_id, dept_id in _SERIES:
        dates = [first + timedelta(days=i) for i in range(n_days)]
        data = {
            "item_id": [item_id] * n_days,
            "store_id": [store_id] * n_days,
            "state_id": [state_id] * n_days,
            "cat_id": [cat_id] * n_days,
            "dept_id": [dept_id] * n_days,
            "date": dates,
            "sales": rng.poisson(2.0, size=n_days).astype("int16"),
        }
        for col in futr_list:
            data[col] = rng.normal(size=n_days).astype("float32")
        parts.append(pl.DataFrame(data))
    return pl.concat(parts)


def _patch_environment(monkeypatch, tmp_path: Path, train_last: date | None = None):
    """Frames sintéticos, params minúsculos y rutas/MLflow/WRMSSE bajo `tmp_path`."""
    train = _synthetic_frame(date(2014, 8, 1), train_last or date(2014, 12, 31))
    val = _synthetic_frame(date(2015, 1, 1), date(2015, 12, 31))
    test = _synthetic_frame(date(2016, 1, 1), date(2016, 3, 31))
    # Reajuste del split test: train + 2015 contiguos hasta M5_VAL_END.
    refit = _synthetic_frame(date(2015, 8, 1), date(2015, 12, 31))

    def _fake_load(split, config, dev=False):
        return {"train": train, "val": val, "test": test}[split].lazy()

    monkeypatch.setattr(dataset, "load_modeling_frame", _fake_load)
    monkeypatch.setattr(
        baseline_lgbm, "load_refit_frame", lambda config, dev=False: refit.lazy()
    )
    monkeypatch.setattr(tft, "TFT_PARAMS", dict(_TINY_PARAMS))
    monkeypatch.setattr(tft, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(tft, "FORECASTS_DIR", tmp_path / "forecasts")
    monkeypatch.setattr(splits, "validation_windows", _windows)
    monkeypatch.setattr(
        tft.WrmsseEvaluator,
        "from_artifact",
        classmethod(lambda cls, scope="validation": _StubEvaluator()),
    )
    monkeypatch.setattr(tft.tracking, "start_baseline_run", _fake_run)
    monkeypatch.setattr(tft.tracking, "log_design", lambda **kw: None)
    monkeypatch.setattr(tft.tracking, "log_wrmsse", lambda *a, **kw: None)
    monkeypatch.setattr(
        tft,
        "mlflow",
        SimpleNamespace(
            log_params=lambda *a, **k: None,
            log_metrics=lambda *a, **k: None,
            log_metric=lambda *a, **k: None,
        ),
    )


class _StubEvaluator:
    """Doble de `WrmsseEvaluator`: WRMSSE = media del forecast (distingue semillas)."""

    def evaluate(self, forecasts, value_col="sales", forecast_col="forecast"):
        value = float(forecasts["forecast"].mean())
        return {"wrmsse": value, "wrmsse_by_level": {lv: value for lv in range(1, 13)}}


@contextlib.contextmanager
def _fake_run(name, tags=None, tracking_uri=None, experiment=None):
    yield None


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Un `run_experiment` real (config A, seed 1) sobre datos sintéticos."""
    tmp_path = tmp_path_factory.mktemp("tft")
    recorded: list[tuple[pl.DataFrame, pl.DataFrame, date]] = []
    original = tft_data.window_inputs

    def _recording(history, origin_date, horizon, input_size, futr_list):
        df, futr_df = original(history, origin_date, horizon, input_size, futr_list)
        recorded.append((df, futr_df, origin_date))
        return df, futr_df

    with pytest.MonkeyPatch.context() as mp:
        _patch_environment(mp, tmp_path)
        mp.setattr(tft_data, "window_inputs", _recording)
        result = tft.run_experiment("A", seed=1, dev=False)
    return SimpleNamespace(
        result=result,
        recorded=recorded,
        forecasts=pl.read_parquet(result["forecasts_path"]),
        tmp_path=tmp_path,
    )


# ─── (a) Exógenas ───────────────────────────────────────────────────────────────


class TestExogColumns:
    def test_no_future_column_is_derived_from_sales(self):
        for config in ("A", "B"):
            futr, _ = tft_data.tft_exog_columns(config)
            assert not [c for c in futr if c.startswith("sales_")]

    def test_a_is_subset_of_b_with_exactly_40_extra_columns(self):
        futr_a, _ = tft_data.tft_exog_columns("A")
        futr_b, _ = tft_data.tft_exog_columns("B")
        assert set(futr_a) < set(futr_b)
        extra = set(futr_b) - set(futr_a)
        assert len(extra) == 40
        assert all(c.startswith("fred_") for c in extra)

    def test_a_contains_calendar_price_and_snap_but_no_categoricals(self):
        futr, stat_sources = tft_data.tft_exog_columns("A")
        assert {"sell_price", "sell_price_available", "snap", "is_event"} <= set(futr)
        assert not set(futr) & set(dataset.CATEGORICAL_COLUMNS)
        assert "item_id" not in stat_sources

    def test_guard_raises_if_a_future_column_starts_with_sales(self, monkeypatch):
        real = dataset.resolve_feature_specs
        monkeypatch.setattr(
            dataset,
            "resolve_feature_specs",
            lambda config: [*real(config), SimpleNamespace(name="sales_foo")],
        )
        with pytest.raises(tft_data.TftDataError, match="sales_"):
            tft_data.tft_exog_columns("A")

    def test_invalid_config_raises(self):
        with pytest.raises(tft_data.TftDataError):
            tft_data.tft_exog_columns("C")

    def test_static_df_is_one_hot_with_one_row_per_series(self):
        frame = _synthetic_frame(date(2015, 1, 1), date(2015, 1, 3))
        static_df, stat_list = tft_data.build_static_df(frame)
        assert static_df.height == len(_SERIES)
        assert "dept_id_FOODS_1" in stat_list and "item_id" not in " ".join(stat_list)
        assert static_df.select(stat_list).row(0)[0] in (0.0, 1.0)


# ─── (b) Sin fuga del horizonte ────────────────────────────────────────────────


class TestNoFutureLeak:
    def test_history_never_contains_ds_after_the_origin(self, run):
        assert len(run.recorded) == 2
        for df, futr_df, origin in run.recorded:
            assert df["ds"].max() <= origin
            assert futr_df["ds"].min() > origin
            assert futr_df["ds"].max() == origin + timedelta(days=M5_FORECAST_HORIZON)
            assert "y" not in futr_df.columns

    def test_assert_no_future_in_history_raises(self):
        df = pl.DataFrame({"ds": [date(2015, 1, 1), date(2015, 1, 2)]})
        with pytest.raises(tft_data.TftDataError):
            tft_data.assert_no_future_in_history(df, date(2015, 1, 1))

    def test_contiguity_guard_detects_gaps(self):
        panel = pl.DataFrame(
            {
                "unique_id": ["a"] * 3,
                "ds": [date(2015, 1, 1), date(2015, 1, 2), date(2015, 1, 4)],
            }
        )
        with pytest.raises(tft_data.TftDataError):
            tft_data.assert_contiguous_panel(panel)


# ─── (c) Esquema del pronóstico ─────────────────────────────────────────────────


class TestForecastSchema:
    def test_passes_verify_forecasts(self, run):
        assert baseline_lgbm.verify_forecasts(run.forecasts, _windows())

    def test_schema_matches_lightgbm_exactly(self, run):
        assert run.forecasts.schema == pl.Schema(
            {
                "config": pl.String,
                "objective": pl.String,
                "origin_d": pl.Int32,
                "item_id": pl.String,
                "store_id": pl.String,
                "state_id": pl.String,
                "cat_id": pl.String,
                "dept_id": pl.String,
                "date": pl.Date,
                "sales": pl.Int16,
                "forecast": pl.Float64,
            }
        )
        assert run.forecasts["objective"].unique().to_list() == ["mse"]
        assert run.forecasts["config"].unique().to_list() == ["A"]

    def test_forecasts_are_non_negative_finite_and_complete(self, run):
        f = run.forecasts
        assert f["forecast"].min() >= 0.0
        assert f["forecast"].is_finite().all()
        assert f["sales"].null_count() == 0
        assert f.height == len(_SERIES) * 2 * M5_FORECAST_HORIZON


# ─── (d) Rutas ──────────────────────────────────────────────────────────────────


class TestPaths:
    def test_dev_and_full_do_not_share_paths(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tft, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(tft, "FORECASTS_DIR", tmp_path / "forecasts")
        model_dev, fc_dev = tft.artifact_paths("A", 1, dev=True)
        model_full, fc_full = tft.artifact_paths("A", 1, dev=False)
        assert model_dev != model_full and fc_dev != fc_full
        assert model_dev.name.endswith("_dev")
        assert fc_dev.parent.name == "forecasts_dev"
        assert tft.ensemble_path("A", dev=True) != tft.ensemble_path("A", dev=False)

    def test_run_experiment_writes_only_under_tmp_path(self, run):
        assert str(run.tmp_path) in run.result["model_path"]
        assert Path(run.result["model_path"]).exists()
        assert Path(run.result["forecasts_path"]).exists()
        assert run.result["n_series"] == len(_SERIES)

    def test_fit_reports_steps_and_validation_timing(self, run):
        # Regresión: `NeuralForecast.fit` entrena un deepcopy; el timer leído
        # debe ser el del modelo ajustado (no el original, que queda en 0).
        assert run.result["steps"] == _TINY_PARAMS["max_steps"]
        assert run.result["n_validations"] >= 1
        assert run.result["val_seconds"] > 0
        assert run.result["best_val_step"] is not None
        # Sin sanity check: ninguna validación en el paso 0.
        assert run.result["best_val_step"] > 0

    def test_training_summary_drops_sanity_check_entry(self):
        out = tft._training_summary(
            [(0, 1.0), (199, 0.5)], [(0, 0.1), (200, 0.6)], 10.0, 2.0
        )
        assert out["best_val_step"] == 200
        assert out["best_val_loss"] == pytest.approx(0.6)
        assert out["valid_trajectory"] == [(200, 0.6)]


# ─── (e) Ensamble de semillas ──────────────────────────────────────────────────


class TestEnsemble:
    def test_ensemble_is_the_mean_of_the_seeds(self, run, monkeypatch, tmp_path):
        monkeypatch.setattr(tft, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(tft, "FORECASTS_DIR", tmp_path / "forecasts")
        monkeypatch.setattr(
            tft.WrmsseEvaluator,
            "from_artifact",
            classmethod(lambda cls, scope="validation": _StubEvaluator()),
        )
        monkeypatch.setattr(tft.tracking, "start_baseline_run", _fake_run)
        monkeypatch.setattr(tft.tracking, "log_wrmsse", lambda *a, **kw: None)
        monkeypatch.setattr(
            tft,
            "mlflow",
            SimpleNamespace(
                log_params=lambda *a, **k: None, log_metrics=lambda *a, **k: None
            ),
        )
        base = run.forecasts
        offsets = {1: 0.0, 2: 1.0, 3: 5.0}
        for seed, offset in offsets.items():
            _, path = tft.artifact_paths("A", seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            base.with_columns(pl.col("forecast") + offset).write_parquet(path)

        out = tft.ensemble_seeds("A", seeds=[1, 2, 3])

        ens = pl.read_parquet(out["forecasts_path"])
        assert ens.schema == base.schema
        keys = ["origin_d", "item_id", "store_id", "date"]
        joined = ens.sort(keys).join(base.sort(keys), on=keys, suffix="_base")
        expected = joined["forecast_base"] + sum(offsets.values()) / 3
        assert np.allclose(joined["forecast"].to_numpy(), expected.to_numpy())
        assert set(out["wrmsse_by_seed"]) == {1, 2, 3}
        assert out["wrmsse_seed_std"] > 0

    def test_missing_seed_raises(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tft, "FORECASTS_DIR", tmp_path / "forecasts")
        with pytest.raises(tft.TftError, match="Falta"):
            tft.ensemble_seeds("A", seeds=[1])


# ─── (f) Hiperparámetros invariantes ───────────────────────────────────────────


class TestHyperparameterInvariance:
    def test_params_are_identical_for_a_and_b(self):
        tft.assert_hyperparameters_are_config_invariant(
            {"A": tft._model_params(), "B": tft._model_params()}
        )

    def test_raises_on_a_difference_and_names_the_key(self):
        other = {**tft._model_params(), "hidden_size": 999}
        with pytest.raises(tft.TftError, match="hidden_size"):
            tft.assert_hyperparameters_are_config_invariant(
                {"A": tft._model_params(), "B": other}
            )

    def test_model_params_does_not_mutate_config(self):
        before = dict(TFT_PARAMS)
        tft._model_params(max_steps=7)["learning_rate"] = 99
        assert TFT_PARAMS == before

    def test_tft_params_match_the_approved_design(self):
        assert TFT_PARAMS["input_size"] == 4 * M5_FORECAST_HORIZON
        assert TFT_PARAMS["early_stop_patience_steps"] > 0
        assert TFT_PARAMS["start_padding_enabled"] is True

    def test_inference_batch_sizes_are_in_params_and_config_invariant(self):
        assert TFT_PARAMS["valid_batch_size"] == 512
        assert TFT_PARAMS["inference_windows_batch_size"] == 4_096
        a, b = tft._model_params(), tft._model_params()
        assert a["valid_batch_size"] == b["valid_batch_size"] == 512
        assert a["inference_windows_batch_size"] == 4_096
        tft.assert_hyperparameters_are_config_invariant({"A": a, "B": b})


class TestTrainingSummary:
    def test_derives_steps_timings_and_best_validation(self):
        out = tft._training_summary(
            train_traj=[(0, 0.9), (149, 0.5), (299, 0.4)],
            valid_traj=[(100, 0.8), (200, 0.6), (300, 0.7)],
            train_seconds=400.0,
            val_seconds=100.0,
        )
        assert out["steps"] == 300
        assert out["n_validations"] == 3
        assert out["train_loop_seconds"] == pytest.approx(300.0)
        assert out["sec_per_step"] == pytest.approx(1.0)
        assert (out["best_val_step"], out["best_val_loss"]) == (200, 0.6)
        assert out["valid_trajectory"] == [(100, 0.8), (200, 0.6), (300, 0.7)]

    def test_empty_trajectories_fall_back_and_never_raise(self):
        out = tft._training_summary([], [], 10.0, None, fallback_steps=None)
        assert out["steps"] is None
        assert out["n_validations"] == 0
        assert out["sec_per_step"] is None
        assert out["train_loop_seconds"] is None
        assert out["best_val_step"] is None and out["best_val_loss"] is None
        assert out["valid_trajectory"] == []

    def test_none_inputs_and_fallback_steps(self):
        out = tft._training_summary(None, None, 10.0, 2.0, fallback_steps=40)
        assert out["steps"] == 40
        assert out["sec_per_step"] == pytest.approx(8.0 / 40)

    def test_zero_steps_gives_no_sec_per_step(self):
        out = tft._training_summary([], [], 10.0, 2.0, fallback_steps=0)
        assert out["sec_per_step"] is None


# ─── (g) Holdout de early stopping dentro de train ─────────────────────────────


class TestEarlyStoppingHoldout:
    def test_holdout_is_inside_train_not_in_2015(self):
        start, end = tft.early_stopping_holdout_dates()
        assert (end - start).days + 1 == TFT_VAL_SIZE
        assert end <= date.fromisoformat(M5_TRAIN_END)
        assert end < date.fromisoformat(M5_VAL_START)

    def test_val_size_is_at_least_one_horizon(self):
        assert TFT_VAL_SIZE >= M5_FORECAST_HORIZON

    def test_fit_rejects_a_train_panel_that_reaches_2015(self, monkeypatch, tmp_path):
        _patch_environment(monkeypatch, tmp_path, train_last=date(2015, 1, 10))
        with pytest.raises(tft.TftError, match="M5_TRAIN_END"):
            tft.fit("A", seed=1)


# ─── (h) Split test: evaluación única (D-21) ────────────────────────────────────


def _test_windows() -> list[ForecastWindow]:
    return [_make_window(date(2016, 1, 2)), _make_window(date(2016, 1, 30))]


@pytest.fixture(scope="module")
def run_test_split(tmp_path_factory):
    """Un `run_experiment(split="test")` real (config A, seed 1) sobre datos sintéticos."""
    tmp_path = tmp_path_factory.mktemp("tft_test")
    recorded: list[tuple[pl.DataFrame, pl.DataFrame, date]] = []
    scopes: list[str] = []
    original = tft_data.window_inputs

    def _recording(history, origin_date, horizon, input_size, futr_list):
        df, futr_df = original(history, origin_date, horizon, input_size, futr_list)
        recorded.append((df, futr_df, origin_date))
        return df, futr_df

    def _from_artifact(cls, scope="validation"):
        scopes.append(scope)
        return _StubEvaluator()

    with pytest.MonkeyPatch.context() as mp:
        _patch_environment(mp, tmp_path)
        mp.setattr(tft_data, "window_inputs", _recording)
        mp.setattr(splits, "test_windows", _test_windows)
        mp.setattr(tft.WrmsseEvaluator, "from_artifact", classmethod(_from_artifact))
        result = tft.run_experiment("A", seed=1, split="test", allow_test=True)
        tft.ensemble_seeds("A", [1], split="test", allow_test=True)
    return SimpleNamespace(
        result=result,
        recorded=recorded,
        scopes=scopes,
        forecasts=pl.read_parquet(result["forecasts_path"]),
        tmp_path=tmp_path,
    )


class TestTestSplit:
    def test_artifact_names_by_split(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tft, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(tft, "FORECASTS_DIR", tmp_path / "forecasts")
        m, f = tft.artifact_paths("B", 2, split="test")
        assert m == tmp_path / "models" / "tft_B_s2_test"
        assert f == tmp_path / "forecasts" / "tft_B_s2_test.parquet"
        md, fd = tft.artifact_paths("B", 2, dev=True, split="test")
        assert md.name == "tft_B_s2_test_dev"
        assert fd == tmp_path / "forecasts_dev" / "tft_B_s2_test.parquet"
        assert tft.ensemble_path("B", split="test") == (
            tmp_path / "forecasts" / "tft_B_test.parquet"
        )
        assert tft.ensemble_path("B", dev=True, split="test").parent.name == (
            "forecasts_dev"
        )

    def test_val_names_are_unchanged(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tft, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(tft, "FORECASTS_DIR", tmp_path / "forecasts")
        assert tft.artifact_paths("A", 1) == (
            tmp_path / "models" / "tft_A_s1",
            tmp_path / "forecasts" / "tft_A_s1_val.parquet",
        )
        assert tft.artifact_paths("A", 1, dev=True)[0].name == "tft_A_s1_dev"
        assert tft.ensemble_path("A") == tmp_path / "forecasts" / "tft_A_val.parquet"

    def test_invalid_split_raises(self):
        with pytest.raises(tft.TftError, match="split"):
            tft.artifact_paths("A", 1, split="train")

    def test_test_requires_allow_test(self, monkeypatch, tmp_path):
        _patch_environment(monkeypatch, tmp_path)
        with pytest.raises(tft.TftError, match="allow_test"):
            tft.run_experiment("A", seed=1, split="test")
        with pytest.raises(tft.TftError, match="allow_test"):
            tft.ensemble_seeds("A", [1], split="test")

    def test_cli_test_split_requires_allow_test(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["tft", "--split", "test"])
        with pytest.raises(SystemExit) as exc:
            tft.main()
        assert exc.value.code == 2

    def test_cli_check_only_accepts_test_split_with_allow_test(
        self, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(tft, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(tft, "FORECASTS_DIR", tmp_path / "forecasts")
        monkeypatch.setattr(
            "sys.argv", ["tft", "--split", "test", "--allow-test", "--check-only"]
        )
        with pytest.raises(SystemExit) as exc:
            tft.main()
        assert exc.value.code == 1  # no existe el artefacto, pero pasó la guardia

    def test_train_end_limit_depends_on_split(self):
        assert tft.train_end_limit("val") == date.fromisoformat(M5_TRAIN_END)
        assert tft.train_end_limit("test") == date.fromisoformat(M5_VAL_END)
        tft.assert_train_end_allowed(date(2014, 12, 31), "val")
        tft.assert_train_end_allowed(date(2015, 12, 31), "test")
        with pytest.raises(tft.TftError, match="M5_TRAIN_END"):
            tft.assert_train_end_allowed(date(2015, 1, 1), "val")
        # M5_VAL_END es el día anterior a M5_TEST_START: pasarse del límite del
        # split test equivale a meter datos de test en train.
        with pytest.raises(tft.TftError, match="M5_TEST_START"):
            tft.assert_train_end_allowed(date.fromisoformat(M5_TEST_START), "test")
        with pytest.raises(tft.TftError, match="M5_TEST_START"):
            tft.assert_train_end_allowed(date.fromisoformat(M5_TEST_START), "val")

    def test_test_panel_ends_at_val_end_and_holdout_is_inside_2015(
        self, monkeypatch, tmp_path
    ):
        _patch_environment(monkeypatch, tmp_path)
        prepared = tft.prepare_train_panel("A", split="test")
        assert prepared.train_end == date.fromisoformat(M5_VAL_END)
        start, end = tft.early_stopping_holdout_dates(prepared.train_end)
        assert (end - start).days + 1 == TFT_VAL_SIZE
        assert start > date(2015, 1, 1) and end == prepared.train_end

    def test_test_panel_rejects_data_after_val_end(self, monkeypatch, tmp_path):
        _patch_environment(monkeypatch, tmp_path)
        leaky = _synthetic_frame(date(2015, 8, 1), date(2016, 1, 5))
        monkeypatch.setattr(
            baseline_lgbm, "load_refit_frame", lambda config, dev=False: leaky.lazy()
        )
        with pytest.raises(tft.TftError, match="M5_TEST_START"):
            tft.prepare_train_panel("A", split="test")

    def test_val_panel_still_rejects_2015(self, monkeypatch, tmp_path):
        _patch_environment(monkeypatch, tmp_path, train_last=date(2015, 1, 10))
        with pytest.raises(tft.TftError, match="M5_TRAIN_END"):
            tft.prepare_train_panel("A", split="val")

    def test_test_run_writes_test_artifacts_and_evaluates_test_scope(
        self, run_test_split
    ):
        res = run_test_split
        assert res.result["split"] == "test"
        assert Path(res.result["model_path"]).name == "tft_A_s1_test"
        assert Path(res.result["forecasts_path"]).name == "tft_A_s1_test.parquet"
        assert (res.tmp_path / "forecasts" / "tft_A_test.parquet").exists()
        assert res.scopes == ["test", "test"]
        assert set(res.forecasts["origin_d"].unique()) == {
            w.origin_d for w in _test_windows()
        }

    def test_test_history_has_real_y_up_to_origin_and_no_future(self, run_test_split):
        assert len(run_test_split.recorded) == 2
        for df, futr_df, origin_date in run_test_split.recorded:
            assert df["ds"].max() == origin_date  # y real hasta el origen (2016)
            assert futr_df["ds"].min() == origin_date + timedelta(days=1)
            assert futr_df["ds"].n_unique() == M5_FORECAST_HORIZON
            assert "y" not in futr_df.columns


# ─── (h) H-25/D-31: input_size del modelo entrenado ────────────────────────────


class _StopAfterPredict(Exception):
    """Corta `run_experiment` justo tras llamar a `predict_windows`."""


class TestPredictInputSize:
    def test_run_experiment_forwards_trained_model_input_size(self, monkeypatch):
        # Regresión H-25: antes `run_experiment` no pasaba `input_size` y
        # `predict_windows` usaba el defecto de `TFT_PARAMS` (112) con un modelo
        # entrenado a 168. Sin GPU ni entrenamiento real.
        nf = SimpleNamespace(models=[SimpleNamespace(input_size=168)])
        seen: dict = {}

        def _spy(nf_, config, windows, **kwargs):
            seen.update(kwargs)
            raise _StopAfterPredict

        monkeypatch.setattr(tft, "TFT_PARAMS", {**tft.TFT_PARAMS, "input_size": 112})
        monkeypatch.setattr(tft, "fit", lambda *a, **k: (nf, {"peak_ram_mb": 0.0}))
        monkeypatch.setattr(tft, "predict_windows", _spy)
        with pytest.raises(_StopAfterPredict):
            tft.run_experiment("A", seed=1)
        assert seen["input_size"] == 168

    def test_model_input_size_rejects_missing_value(self):
        nf = SimpleNamespace(models=[SimpleNamespace()])
        with pytest.raises(tft.TftError):
            tft._model_input_size(nf)
