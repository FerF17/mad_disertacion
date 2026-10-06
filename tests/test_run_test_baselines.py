"""
Tests de los baselines en test 2016 (`src/models/run_test_baselines.py`), Fase 5 (D-21).

Todo es SINTÉTICO y minúsculo (2 series, pocas rondas, `num_threads=1`) y vive
bajo `tmp_path`: la suite no depende de `features_final/` ni de los boosters
reales, y nunca toca `results/baseline_results.csv`. Se parchea el MÓDULO
(`dataset.load_modeling_frame`, `rtb.MODELS_DIR`, ...), no valores por defecto
ligados en tiempo de definición.

Se cubren: (a) la guardia `allow_test` en todos los puntos de entrada y en la
CLI; (b) el reajuste de LightGBM NO usa early stopping y entrena exactamente el
`num_boost_round` del run de validación (leído del booster guardado); (c) nombres
de archivo; (d) SeasonalNaive usa historia real hasta cada origen y comparte
esquema con LightGBM; (e) idempotencia; (f) el CSV de test no pisa el de
validación y fusiona filas por modelo.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.config import (
    BASELINE_RESULTS_PATH,
    LGBM_OBJECTIVE_PRIMARY,
    LGBM_OBJECTIVE_ROBUSTNESS,
    RANDOM_SEED,
)
from src.models import baseline_lgbm as blgbm
from src.models import baseline_stats, dataset, splits
from src.models import run_test_baselines as rtb

_SMALL_PARAMS: dict = {
    "learning_rate": 0.3,
    "num_leaves": 7,
    "min_data_in_leaf": 3,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "bagging_freq": 1,
    "lambda_l2": 0.0,
    "max_bin": 63,
    "verbosity": -1,
    "seed": RANDOM_SEED,
    "num_threads": 1,
}

_IDENTITY = [
    ("ITEM_A", "S1", "CA", "FOODS", "FOODS_1"),
    ("ITEM_B", "S1", "CA", "HOBBIES", "HOBBIES_1"),
]


class _StubEvaluator:
    """Doble de `WrmsseEvaluator`: WRMSSE fijo, sin leer ningún artefacto."""

    def evaluate(self, forecasts, value_col="sales", forecast_col="forecast"):
        return {"wrmsse": 0.5, "wrmsse_by_level": {lv: 0.5 for lv in range(1, 13)}}


@pytest.fixture()
def small_params(monkeypatch):
    monkeypatch.setattr(blgbm, "LGBM_PARAMS", dict(_SMALL_PARAMS))


@pytest.fixture()
def tmp_dirs(monkeypatch, tmp_path):
    """Redirige modelos, pronósticos y resultados a `tmp_path`."""
    for module in (rtb, blgbm):
        monkeypatch.setattr(module, "MODELS_DIR", tmp_path / "models")
        monkeypatch.setattr(module, "FORECASTS_DIR", tmp_path / "forecasts")
    monkeypatch.setattr(rtb, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(rtb, "N_JOBS", 1)
    return tmp_path


def _one_test_window():
    return splits.test_windows()[0]


def _learnable_panel(window, n_train_days: int = 60):
    """Misma construcción que `test_baseline_lgbm._synthetic_learnable_panel`.

    `sales = 3 * sales_lag_28 + ruido`; devuelve `(refit_lazy, test_lazy, cols)`
    con el refit terminando en `window.origin_date` y el test cubriendo el
    horizonte de la ventana.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    total = n_train_days + 28
    start = window.target_end - timedelta(days=total - 1)
    frames = []
    for item_id, store_id, state_id, cat_id, dept_id in _IDENTITY:
        lag = rng.uniform(0.0, 10.0, size=total)
        frames.append(
            pl.DataFrame(
                {
                    "item_id": [item_id] * total,
                    "store_id": [store_id] * total,
                    "state_id": [state_id] * total,
                    "cat_id": [cat_id] * total,
                    "dept_id": [dept_id] * total,
                    "date": [start + timedelta(days=i) for i in range(total)],
                    "sales": np.clip(
                        3.0 * lag + rng.normal(scale=0.3, size=total), 0, None
                    ),
                    "sales_lag_28": lag,
                }
            )
        )
    panel = pl.concat(frames)
    refit = panel.filter(pl.col("date") <= window.origin_date)
    test = panel.filter(
        (pl.col("date") >= window.target_start) & (pl.col("date") <= window.target_end)
    )
    return refit.lazy(), test.lazy(), ["item_id", "store_id", "sales_lag_28"]


def _patch_lgbm_environment(monkeypatch, window, n_rounds: int = 7):
    refit, test, cols = _learnable_panel(window)
    monkeypatch.setattr(blgbm, "load_refit_frame", lambda config, dev=False: refit)
    monkeypatch.setattr(
        dataset,
        "load_modeling_frame",
        lambda split, config, dev=False: test,
    )
    monkeypatch.setattr(dataset, "resolve_feature_columns", lambda config: cols)
    monkeypatch.setattr(splits, "test_windows", lambda: [window])
    monkeypatch.setattr(rtb, "val_boost_rounds", lambda c, o, dev=False: n_rounds)


# ─── (a) Guardia allow_test ─────────────────────────────────────────────────────


class TestAllowTestGuard:
    def test_every_entry_point_requires_allow_test(self, tmp_dirs):
        with pytest.raises(rtb.RunTestBaselinesError, match="allow_test"):
            rtb.run_all()
        with pytest.raises(rtb.RunTestBaselinesError, match="allow_test"):
            rtb.run_lgbm("A", LGBM_OBJECTIVE_PRIMARY)
        with pytest.raises(rtb.RunTestBaselinesError, match="allow_test"):
            rtb.run_snaive()
        with pytest.raises(rtb.RunTestBaselinesError, match="allow_test"):
            rtb.train_refit("A", LGBM_OBJECTIVE_PRIMARY, 5)

    def test_cli_without_allow_test_exits_with_error(self, monkeypatch):
        monkeypatch.setattr("sys.argv", ["run_test_baselines"])
        with pytest.raises(SystemExit) as exc:
            rtb.main()
        assert exc.value.code == 2

    def test_unknown_model_raises(self, tmp_dirs, monkeypatch):
        monkeypatch.setattr(
            rtb.WrmsseEvaluator,
            "from_artifact",
            classmethod(lambda cls, scope="validation": _StubEvaluator()),
        )
        with pytest.raises(rtb.RunTestBaselinesError, match="desconocido"):
            rtb.run_all(models=["prophet"], allow_test=True)


# ─── (b) LightGBM: sin early stopping, num_boost_round del run de validación ───


class TestFixedBoostRounds:
    def test_val_boost_rounds_reads_the_saved_validation_booster(
        self, small_params, monkeypatch, tmp_path
    ):
        import lightgbm as lgb

        rng = np.random.RandomState(0)
        X = pd.DataFrame({"f": rng.normal(size=60)})
        booster = lgb.train(
            blgbm._params_for(LGBM_OBJECTIVE_ROBUSTNESS),
            lgb.Dataset(X, label=X["f"].to_numpy() * 2.0),
            num_boost_round=9,
        )
        model_path = tmp_path / "lgbm_A_regression.txt"
        booster.save_model(str(model_path))
        monkeypatch.setattr(
            blgbm, "artifact_paths", lambda c, o, dev=False: (model_path, None)
        )
        assert rtb.val_boost_rounds("A", LGBM_OBJECTIVE_ROBUSTNESS) == 9

    def test_missing_validation_booster_raises(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            blgbm,
            "artifact_paths",
            lambda c, o, dev=False: (tmp_path / "no_existe.txt", None),
        )
        with pytest.raises(rtb.RunTestBaselinesError, match="validación"):
            rtb.val_boost_rounds("A", LGBM_OBJECTIVE_PRIMARY)

    def test_fit_has_no_validation_set_and_no_early_stopping(
        self, small_params, monkeypatch
    ):
        captured: dict = {}
        original = rtb.lgb.train

        def _spy(params, train_set, num_boost_round=100, **kwargs):
            captured.update(num_boost_round=num_boost_round, **kwargs)
            return original(
                params, train_set, num_boost_round=num_boost_round, **kwargs
            )

        monkeypatch.setattr(rtb.lgb, "train", _spy)
        rng = np.random.RandomState(0)
        X = pd.DataFrame({"f": rng.normal(size=60)})
        booster = rtb._fit_fixed_booster(
            X, X["f"].to_numpy() * 2.0, [], LGBM_OBJECTIVE_ROBUSTNESS, 6
        )
        assert captured["num_boost_round"] == 6
        assert "valid_sets" not in captured
        names = [
            type(cb).__name__ + getattr(cb, "__name__", "")
            for cb in captured["callbacks"]
        ]
        assert not any("early" in n.lower() for n in names)
        # Sin early stopping entrena TODAS las rondas pedidas.
        assert booster.num_trees() == 6

    def test_run_lgbm_trains_exactly_the_validation_rounds_and_names_files(
        self, small_params, tmp_dirs, monkeypatch
    ):
        window = _one_test_window()
        _patch_lgbm_environment(monkeypatch, window, n_rounds=7)
        result = rtb.run_lgbm("A", LGBM_OBJECTIVE_ROBUSTNESS, allow_test=True)
        model_path, forecasts_path = rtb.lgbm_test_paths("A", LGBM_OBJECTIVE_ROBUSTNESS)
        assert (
            forecasts_path == tmp_dirs / "forecasts" / "lgbm_A_regression_test.parquet"
        )
        assert model_path == tmp_dirs / "models" / "lgbm_A_regression_test.txt"
        assert (
            Path(result["forecasts_path"]) == forecasts_path and not result["skipped"]
        )
        assert blgbm.load_booster(model_path).num_trees() == 7
        forecasts = pl.read_parquet(forecasts_path)
        assert set(forecasts["origin_d"].unique()) == {window.origin_d}
        assert forecasts["date"].min() == window.target_start
        assert forecasts["date"].max() == window.target_end
        assert (forecasts["forecast"] >= 0).all()

    def test_refit_frame_is_the_training_data_not_test(
        self, small_params, tmp_dirs, monkeypatch
    ):
        """El train del reajuste termina en el origen: ni una fecha del horizonte."""
        window = _one_test_window()
        _patch_lgbm_environment(monkeypatch, window)
        booster = rtb.train_refit("A", LGBM_OBJECTIVE_ROBUSTNESS, 3, allow_test=True)
        assert (
            date.fromisoformat(booster._baseline_meta["train_end"])
            <= window.origin_date
        )
        assert booster._baseline_meta["num_boost_round"] == 3

    def test_dev_names_are_separate(self, tmp_dirs):
        model, fc = rtb.lgbm_test_paths("B", LGBM_OBJECTIVE_PRIMARY, dev=True)
        assert model.name == "lgbm_B_tweedie_test_dev.txt"
        assert fc == tmp_dirs / "forecasts_dev" / "lgbm_B_tweedie_test.parquet"
        assert rtb.snaive_test_path(dev=True).parent.name == "forecasts_dev"
        assert rtb.results_test_path(dev=True).name == "baseline_results_test_dev.csv"


# ─── (d) SeasonalNaive ──────────────────────────────────────────────────────────


def _weekly_features_lazy() -> pl.LazyFrame:
    """2 series con `sales` periódica de 7 días, hasta el fin de la cobertura efectiva."""
    first, last = date(2015, 9, 1), date(2016, 5, 22)
    n = (last - first).days + 1
    frames = []
    for item_id, store_id, state_id, cat_id, dept_id in _IDENTITY:
        dates = [first + timedelta(days=i) for i in range(n)]
        frames.append(
            pl.DataFrame(
                {
                    "item_id": [item_id] * n,
                    "store_id": [store_id] * n,
                    "state_id": [state_id] * n,
                    "cat_id": [cat_id] * n,
                    "dept_id": [dept_id] * n,
                    "date": dates,
                    "sales": [int(d.weekday()) + 1 for d in dates],
                }
            )
        )
    return pl.concat(frames).lazy()


class TestSeasonalNaive:
    def test_schema_matches_lgbm_and_uses_real_history_up_to_each_origin(
        self, tmp_dirs, monkeypatch
    ):
        monkeypatch.setattr(
            rtb, "load_features_final", lambda **kw: _weekly_features_lazy()
        )
        result = rtb.run_snaive(allow_test=True)
        path = rtb.snaive_test_path()
        assert path == tmp_dirs / "forecasts" / "snaive_test.parquet"
        assert Path(result["forecasts_path"]) == path
        out = pl.read_parquet(path)
        assert list(out.columns) == list(rtb._OUTPUT_COLUMNS)
        assert out["config"].unique().to_list() == ["n/a"]
        assert out["objective"].unique().to_list() == ["seasonal_naive"]
        assert set(out["origin_d"].unique()) == {
            w.origin_d for w in splits.test_windows()
        }
        # Serie exactamente semanal + historia real hasta el origen => pronóstico
        # idéntico al observado. Si la historia se detuviera antes del origen (o
        # usara datos posteriores) el desfase de fase lo delataría.
        assert (out["forecast"] - out["sales"].cast(pl.Float64)).abs().max() == 0.0
        assert blgbm.verify_forecasts(out, splits.test_windows())

    def test_is_idempotent_unless_forced(self, tmp_dirs, monkeypatch):
        monkeypatch.setattr(
            rtb, "load_features_final", lambda **kw: _weekly_features_lazy()
        )
        rtb.run_snaive(allow_test=True)
        calls: list[int] = []
        original = baseline_stats.fit_predict
        monkeypatch.setattr(
            baseline_stats,
            "fit_predict",
            lambda *a, **k: calls.append(1) or original(*a, **k),
        )
        again = rtb.run_snaive(allow_test=True)
        assert again["skipped"] and not calls
        rtb.run_snaive(force=True, allow_test=True)
        assert calls


# ─── (f) Resultados ─────────────────────────────────────────────────────────────


class TestResults:
    def test_run_all_writes_the_test_csv_and_never_the_validation_one(
        self, small_params, tmp_dirs, monkeypatch
    ):
        window = _one_test_window()
        _patch_lgbm_environment(monkeypatch, window)
        monkeypatch.setattr(
            rtb.WrmsseEvaluator,
            "from_artifact",
            classmethod(lambda cls, scope="validation": _StubEvaluator()),
        )
        df = rtb.run_all(models=["lgbm"], allow_test=True)
        assert len(df) == 4  # A/B x {tweedie, regression}
        assert df["error"].isna().all()
        assert set(df["scope"]) == {"test"}
        assert (df["num_boost_round"] == 7).all()
        path = rtb.results_test_path()
        assert path.name == "baseline_results_test.csv"
        assert path != BASELINE_RESULTS_PATH
        rtb.write_results(df, path)
        assert path.exists()
        assert not (tmp_dirs / "results" / "baseline_results.csv").exists()

    def test_write_results_merges_by_model_key(self, tmp_path):
        path = tmp_path / "baseline_results_test.csv"
        first = pd.DataFrame(
            [
                {
                    "model": "lightgbm",
                    "config": "A",
                    "objective": "tweedie",
                    "wrmsse": 1.0,
                },
                {
                    "model": "SeasonalNaive",
                    "config": "n/a",
                    "objective": "seasonal_naive",
                    "wrmsse": 2.0,
                },
            ]
        )
        rtb.write_results(first, path)
        second = pd.DataFrame(
            [
                {
                    "model": "lightgbm",
                    "config": "A",
                    "objective": "tweedie",
                    "wrmsse": 0.7,
                }
            ]
        )
        out = rtb.write_results(second, path)
        assert len(out) == 2
        assert out.set_index("model").loc["lightgbm", "wrmsse"] == pytest.approx(0.7)
        assert out.set_index("model").loc["SeasonalNaive", "wrmsse"] == pytest.approx(
            2.0
        )

    def test_a_failing_model_becomes_an_error_row_not_an_exception(
        self, tmp_dirs, monkeypatch
    ):
        monkeypatch.setattr(
            rtb.WrmsseEvaluator,
            "from_artifact",
            classmethod(lambda cls, scope="validation": _StubEvaluator()),
        )
        # Sin booster de validación: val_boost_rounds falla en cada run de LightGBM.
        monkeypatch.setattr(
            blgbm,
            "artifact_paths",
            lambda c, o, dev=False: (tmp_dirs / "nada.txt", None),
        )
        df = rtb.run_all(models=["lgbm"], allow_test=True)
        assert df["error"].notna().all()
        assert df["wrmsse"].isna().all()
