"""
Tests del HPO del TFT (`src/models/tune_tft.py`), Sprint S4 — Fase 4.

Sin GPU y sin datos reales: el espacio de búsqueda y el callback de poda se
prueban con dobles (`FixedTrial`, trainer falso); el estudio de extremo a
extremo reutiliza el entorno sintético de `tests/test_tft.py` (4 series, CPU,
`max_steps=3`) y un journal bajo `tmp_path`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import optuna
import polars as pl
import pytest

from src.config import TFT_PARAMS, TFT_TUNED_KEYS
from src.models import tft, tune_tft
from tests.test_tft import _patch_environment


@pytest.fixture(autouse=True)
def _no_real_tuned_file(monkeypatch, tmp_path):
    """Ningún `results/tuning/tft_best_params.json` real afecta a los tests."""
    monkeypatch.setattr(tft, "TFT_TUNED_PARAMS_PATH", tmp_path / "ausente.json")
    monkeypatch.setattr(tft, "_tuned_params_logged", False)


_FIXED = {
    "hidden_size": 64,
    "learning_rate": 1e-3,
    "dropout": 0.1,
    "input_size": 112,
    "windows_batch_size": 2048,
}


class _FakeTrial:
    """Doble mínimo de `optuna.Trial` para el callback de poda."""

    def __init__(self, prune: bool = False) -> None:
        self.prune = prune
        self.reports: list[tuple[float, int]] = []

    def report(self, value, step):
        self.reports.append((value, step))

    def should_prune(self):
        return self.prune


def _fake_trainer(**kw):
    base = dict(
        sanity_checking=False,
        global_step=200,
        callback_metrics={"ptl/val_loss": 1.5},
        should_stop=False,
    )
    return SimpleNamespace(**{**base, **kw})


# ─── Espacio de búsqueda ────────────────────────────────────────────────────────


class TestSearchSpace:
    def test_fixed_trial_returns_exactly_the_five_tuned_keys(self):
        params = tune_tft.suggest_params(optuna.trial.FixedTrial(_FIXED))
        assert set(params) == set(TFT_TUNED_KEYS)
        assert params == _FIXED

    def test_fixed_trial_rejects_values_outside_the_space(self):
        with pytest.raises(ValueError):
            tune_tft.suggest_params(
                optuna.trial.FixedTrial({**_FIXED, "hidden_size": 48})
            )

    def test_sampled_params_are_always_inside_the_space(self):
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
        seen: list[dict] = []

        def objective(trial):
            seen.append(tune_tft.suggest_params(trial))
            return 0.0

        study.optimize(objective, n_trials=40)
        for p in seen:
            assert p["hidden_size"] in (32, 64, 128)
            assert 1e-4 <= p["learning_rate"] <= 3e-3
            assert 0.0 <= p["dropout"] <= 0.3
            assert p["input_size"] in (56, 112, 168)
            assert p["windows_batch_size"] in (1024, 2048, 4096)
            assert TFT_PARAMS["n_head"] == 4 and p["hidden_size"] % 4 == 0


# ─── Callback de poda ───────────────────────────────────────────────────────────


class TestPruningCallback:
    def test_reports_val_loss_with_global_step(self):
        trial = _FakeTrial()
        cb = tune_tft.make_pruning_callback(trial)
        trainer = _fake_trainer()
        cb.on_validation_end(trainer, SimpleNamespace())
        assert trial.reports == [(1.5, 200)]
        assert cb.pruned is False and trainer.should_stop is False

    def test_sets_flag_and_stops_trainer_when_pruned(self):
        cb = tune_tft.make_pruning_callback(_FakeTrial(prune=True))
        trainer = _fake_trainer()
        cb.on_validation_end(trainer, SimpleNamespace())  # no lanza
        assert cb.pruned is True and trainer.should_stop is True

    def test_skips_sanity_check(self):
        trial = _FakeTrial(prune=True)
        cb = tune_tft.make_pruning_callback(trial)
        trainer = _fake_trainer(sanity_checking=True)
        cb.on_validation_end(trainer, SimpleNamespace())
        assert trial.reports == [] and trainer.should_stop is False

    def test_falls_back_to_valid_trajectories(self):
        trial = _FakeTrial()
        cb = tune_tft.make_pruning_callback(trial)
        trainer = _fake_trainer(callback_metrics={}, global_step=400)
        module = SimpleNamespace(valid_trajectories=[(200, 2.0), (400, 1.0)])
        cb.on_validation_end(trainer, module)
        assert trial.reports == [(1.0, 400)]

    def test_no_value_available_is_a_noop(self):
        trial = _FakeTrial()
        cb = tune_tft.make_pruning_callback(trial)
        cb.on_validation_end(_fake_trainer(callback_metrics={}), SimpleNamespace())
        assert trial.reports == []

    def test_deepcopy_returns_the_same_object(self):
        # `NeuralForecast.fit` copia los callbacks: el Trial no debe copiarse.
        cb = tune_tft.make_pruning_callback(_FakeTrial())
        assert copy.deepcopy(cb) is cb


# ─── Parámetros tuneados → `_model_params` ──────────────────────────────────────


class TestTunedParamsMerge:
    def test_absent_file_leaves_tft_params_unchanged(self):
        assert tft._model_params() == dict(TFT_PARAMS)
        assert tft.load_tuned_params() == {}

    def test_file_overrides_only_the_tuned_keys(self, monkeypatch, tmp_path):
        path = tmp_path / "tft_best_params.json"
        path.write_text(
            json.dumps({"params": {**_FIXED, "hidden_size": 128, "max_steps": 5}}),
            encoding="utf-8",
        )
        monkeypatch.setattr(tft, "TFT_TUNED_PARAMS_PATH", path)
        params = tft._model_params()
        assert params["hidden_size"] == 128
        assert params["max_steps"] == TFT_PARAMS["max_steps"]  # no tuneada: ignorada
        untouched = {k: v for k, v in TFT_PARAMS.items() if k not in TFT_TUNED_KEYS}
        assert {k: params[k] for k in untouched} == untouched

    def test_overrides_and_max_steps_win_over_the_file(self, monkeypatch, tmp_path):
        path = tmp_path / "p.json"
        path.write_text(json.dumps({"params": _FIXED}), encoding="utf-8")
        monkeypatch.setattr(tft, "TFT_TUNED_PARAMS_PATH", path)
        params = tft._model_params(max_steps=7, overrides={"hidden_size": 32})
        assert params["hidden_size"] == 32
        assert params["max_steps"] == 7
        assert params["learning_rate"] == _FIXED["learning_rate"]

    def test_tuned_params_keep_a_and_b_identical(self, monkeypatch, tmp_path):
        path = tmp_path / "p.json"
        path.write_text(json.dumps({"params": _FIXED}), encoding="utf-8")
        monkeypatch.setattr(tft, "TFT_TUNED_PARAMS_PATH", path)
        tft.assert_hyperparameters_are_config_invariant(
            {"A": tft._model_params(), "B": tft._model_params()}
        )

    def test_overrides_never_mutate_tft_params(self):
        before = dict(TFT_PARAMS)
        tft._model_params(overrides={"hidden_size": 999})
        assert TFT_PARAMS == before


# ─── Resumen (JSON, CSV, figuras) ───────────────────────────────────────────────


def _in_memory_study(n_trials: int = 6) -> optuna.Study:
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))

    def objective(trial):
        p = tune_tft.suggest_params(trial)
        trial.report(p["learning_rate"], step=200)
        return p["dropout"] + p["learning_rate"]

    study.optimize(objective, n_trials=n_trials)
    return study


class TestSummarize:
    def test_best_params_roundtrip_and_merge(self, monkeypatch, tmp_path):
        study = _in_memory_study()
        path = tmp_path / "out" / "tft_best_params.json"
        payload = tune_tft.write_best_params(study, path, dev=True, max_steps=1500)
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved == payload
        assert set(saved["params"]) == set(TFT_TUNED_KEYS)
        assert saved["params"] == study.best_trial.params
        assert saved["best_value"] == pytest.approx(study.best_value)
        assert saved["n_complete"] == 6 and saved["n_pruned"] == 0
        assert saved["tft_tune_max_steps"] == 1500
        assert saved["dev_subset"] == "FOODS_3"
        assert tft.load_tuned_params(path) == saved["params"]
        monkeypatch.setattr(tft, "TFT_TUNED_PARAMS_PATH", path)
        merged = tft._model_params()
        assert {k: merged[k] for k in TFT_TUNED_KEYS} == saved["params"]

    def test_study_without_complete_trials_raises(self, tmp_path):
        study = optuna.create_study()
        with pytest.raises(tune_tft.TuneError):
            tune_tft.write_best_params(study, tmp_path / "x.json")

    def test_trials_frame_has_all_trials_and_columns(self):
        frame = tune_tft.trials_frame(_in_memory_study(5))
        assert frame.height == 5
        assert set(frame["state"]) == {"COMPLETE"}
        assert {f"param_{k}" for k in TFT_TUNED_KEYS} <= set(frame.columns)
        assert frame["last_step"].to_list() == [200] * 5

    def test_plot_failures_never_raise(self, tmp_path):
        # Estudio vacío: ambas figuras fallan, pero `plot_study` no lanza.
        written = tune_tft.plot_study(
            optuna.create_study(), tmp_path / "h.png", tmp_path / "i.png"
        )
        assert isinstance(written, list)


# ─── Estudio mínimo de extremo a extremo ────────────────────────────────────────


@pytest.fixture
def _tiny_model_sizes(monkeypatch):
    """Muestrea el espacio real, pero entrena con tamaños mínimos (CPU en segundos)."""
    real = tune_tft.suggest_params

    def _tiny(trial):
        real(trial)  # registra los valores reales en el trial
        return {"hidden_size": 8, "input_size": 28, "windows_batch_size": 16}

    monkeypatch.setattr(tune_tft, "suggest_params", _tiny)


class TestTinyStudy:
    def test_worker_runs_two_trials_and_summarize_writes_files(
        self, monkeypatch, tmp_path, _tiny_model_sizes
    ):
        _patch_environment(monkeypatch, tmp_path)
        journal = tmp_path / "tuning" / "tiny.journal"
        study = tune_tft.run_worker(
            0,
            n_trials_total=2,
            dev=False,
            max_steps=3,
            journal_path=journal,
            study_name="tiny",
        )
        assert tune_tft.n_finished_trials(study) == 2
        assert journal.exists()

        # Reanudar con el tope ya cumplido no lanza trials nuevos.
        again = tune_tft.run_worker(
            1, n_trials_total=2, dev=False, max_steps=3,
            journal_path=journal, study_name="tiny",
        )
        assert tune_tft.n_finished_trials(again) == 2

        out = tmp_path / "out"
        result = tune_tft.summarize(
            study,
            best_params_path=out / "tft_best_params.json",
            trials_path=out / "tft_trials.csv",
            history_path=out / "h.png",
            importance_path=out / "i.png",
            dev=False,
            max_steps=3,
        )
        saved = json.loads((out / "tft_best_params.json").read_text(encoding="utf-8"))
        assert set(saved["params"]) == set(TFT_TUNED_KEYS)
        assert result["n_complete"] == 2
        csv = pl.read_csv(out / "tft_trials.csv")
        assert csv.height == 2 and csv["value"].null_count() == 0
        assert Path(out / "h.png").exists()  # la historia sí se dibuja con 2 trials

    def test_objective_raises_trial_pruned_when_the_callback_flags_it(
        self, monkeypatch, tmp_path, _tiny_model_sizes
    ):
        _patch_environment(monkeypatch, tmp_path)
        prepared = tft.prepare_train_panel("A", dev=False)
        study = optuna.create_study(
            pruner=optuna.pruners.ThresholdPruner(upper=-1.0)  # poda todo
        )
        study.optimize(
            tune_tft.make_objective(prepared, max_steps=3), n_trials=1, catch=()
        )
        assert study.trials[0].state == optuna.trial.TrialState.PRUNED
