"""
HPO del TFT con Optuna (Sprint S4, Fase 4).

Qué se optimiza y cómo
-----------------------
Solo la Config. A sobre el subset de desarrollo FOODS_3 (`dev=True`); los
ganadores se congelan para A y B (D-26): el único factor que varía entre brazos
sigue siendo `futr_exog`. El objetivo es MINIMIZAR el mejor (mínimo) `val_loss`
del holdout de early stopping del fit (`min(valid_trajectories)`): los últimos
56 días de train (nov-dic 2014, H-15). Las 13 ventanas de validación de 2015 NO
se usan aquí, así que el WRMSSE de reporte sigue sin sesgo de selección.

Comparabilidad del `val_loss` entre trials
-------------------------------------------
`neuralforecast` calcula el `val_loss` en la escala ORIGINAL de las ventas:
`validation_step` guarda `original_outsample_y` antes de normalizar y
`_compute_valid_loss` desnormaliza la predicción (`_inv_normalization`) antes de
llamar a la pérdida (`common/_base_model.py`). Por eso un MSE de un trial con
`input_size`/`hidden_size` distintos es comparable con el de otro: todos miden
el mismo error sobre las mismas ventanas del holdout y el mismo scaler.

Espacio de búsqueda (exacto)
-----------------------------
`hidden_size` ∈ {32, 64, 128}, `learning_rate` log-uniforme [1e-4, 3e-3],
`dropout` uniforme [0, 0,3], `input_size` ∈ {56, 112, 168}. `n_head` se queda
en 4 (divide a los tres `hidden_size`); el resto sale de `TFT_PARAMS`.
`windows_batch_size` queda fijo en 1.024: con 4.096 (o 2.048) junto a
`hidden_size=128` e `input_size=168`, la Config. B (55 `futr_exog`) no cabe en
la H200 (OOM medido a 121 GB), y los ganadores de A se congelan para B (D-27). Cada trial usa
`TFT_TUNE_MAX_STEPS` pasos (1.500 → hasta 7 validaciones; la paciencia sigue
activa).

Ejecución en paralelo
----------------------
32 trials en total, 4 workers (uno por GPU, `CUDA_VISIBLE_DEVICES` fuera del
proceso). Todos comparten un `JournalStorage` de archivo (no SQLite: 4
escritores simultáneos, D-27); `load_if_exists=True` permite reanudar. TPE con
semilla `RANDOM_SEED + worker_id` y `constant_liar=True` (los trials en curso
de otros workers cuentan como "malos" para no proponer lo mismo), poda con
`MedianPruner` (5 trials de arranque, calentamiento de 400 pasos globales).
El tope de 32 lo aplica `MaxTrialsCallback` sobre el estudio compartido, así que
no depende de la velocidad de cada worker (puede excederse en unos pocos trials
si varios terminan a la vez: los trials en curso aún no cuentan).

Uso desde CLI:
    python -m src.models.tune_tft --worker --worker-id 0
    python -m src.models.tune_tft --summarize
    # smoke local en CPU
    python -m src.models.tune_tft --worker --worker-id 0 --n-trials-total 2 \\
        --max-steps 20 --journal-path /tmp/smoke.journal --study-name smoke
    python -m src.models.tune_tft --summarize --journal-path /tmp/smoke.journal \\
        --study-name smoke --output-dir /tmp/smoke_out

Los trials no se registran en MLflow: el journal de Optuna y
`results/tuning/tft_trials.csv` ya son el registro completo.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable

import optuna
import polars as pl

from src.config import (
    DEV_SUBSET_DEPT,
    RANDOM_SEED,
    TFT_SEEDS,
    TFT_TUNE_MAX_STEPS,
    TFT_TUNE_N_TRIALS,
    TFT_TUNE_PRUNER_STARTUP_TRIALS,
    TFT_TUNE_PRUNER_WARMUP_STEPS,
    TFT_TUNED_KEYS,
    TFT_TUNED_PARAMS_PATH,
    TFT_TUNING_HISTORY_FIG,
    TFT_TUNING_IMPORTANCE_FIG,
    TFT_TUNING_JOURNAL_PATH,
    TFT_TUNING_STUDY_NAME,
    TFT_TUNING_TRIALS_PATH,
)
from src.models import tft

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
# Optuna imprime cada trial con su propio handler; basta con nuestros INFO.
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ─── Constantes ───────────────────────────────────────────────────────────────
_CONFIG = "A"  # solo la Config. A se tunea (D-26)
_FINISHED_STATES = (
    optuna.trial.TrialState.COMPLETE,
    optuna.trial.TrialState.PRUNED,
    optuna.trial.TrialState.FAIL,
)


class TuneError(RuntimeError):
    """Error del tuning: trial sin `val_loss` válido o estudio sin trials completos."""


# ─── Espacio de búsqueda ──────────────────────────────────────────────────────


def suggest_params(trial: optuna.trial.BaseTrial) -> dict:
    """Muestrea los 4 hiperparámetros tuneados (`TFT_TUNED_KEYS`) de un trial."""
    return {
        "hidden_size": trial.suggest_categorical("hidden_size", [32, 64, 128]),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
        "dropout": trial.suggest_float("dropout", 0.0, 0.3),
        "input_size": trial.suggest_categorical("input_size", [56, 112, 168]),
    }


# ─── Poda ─────────────────────────────────────────────────────────────────────


def make_pruning_callback(trial: optuna.trial.Trial):
    """Callback de Lightning que reporta el `val_loss` a Optuna y detiene el fit si se poda.

    El import de `pytorch_lightning` es perezoso (ver `tft._make_validation_timer`).
    No lanza `TrialPruned` dentro de Lightning (dejaría el trainer a medias):
    marca `pruned=True` y pone `trainer.should_stop`; la función objetivo
    lanza `TrialPruned` cuando `fit` ya terminó.
    """
    import pytorch_lightning as pl_lightning

    class _OptunaPruning(pl_lightning.Callback):
        def __init__(self, trial_: optuna.trial.Trial) -> None:
            super().__init__()
            self.trial = trial_
            self.pruned = False
            self.last_value: float | None = None

        def __deepcopy__(self, memo):
            # `NeuralForecast.fit` hace `deepcopy` del modelo y de sus callbacks.
            # Este callback guarda el `Trial` de Optuna (con su storage: file
            # handles, locks): copiarlo rompería el journal o dejaría el flag
            # `pruned` en una copia que la función objetivo nunca lee.
            return self

        def on_validation_end(self, trainer, pl_module) -> None:
            # El sanity check de Lightning no es una validación real.
            if getattr(trainer, "sanity_checking", False):
                return
            metrics = getattr(trainer, "callback_metrics", None) or {}
            value = metrics.get("ptl/val_loss")
            if value is None:
                traj = getattr(pl_module, "valid_trajectories", None)
                value = traj[-1][1] if traj else None
            if value is None:
                return
            value = float(value)
            self.last_value = value
            self.trial.report(value, step=int(trainer.global_step))
            if self.trial.should_prune():
                self.pruned = True
                trainer.should_stop = True

    return _OptunaPruning(trial)


# ─── Función objetivo ─────────────────────────────────────────────────────────


def _free_gpu_memory() -> None:
    """`gc` + `torch.cuda.empty_cache()` entre trials (nunca lanza)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 — la higiene de memoria no debe romper el tuning
        pass


def make_objective(
    prepared: tft.TrainPanel,
    max_steps: int = TFT_TUNE_MAX_STEPS,
    seed: int = TFT_SEEDS[0],
    config: str = _CONFIG,
) -> Callable[[optuna.trial.Trial], float]:
    """Función objetivo: mejor `val_loss` del holdout de early stopping de un fit.

    El panel (`prepared`) se construye una vez por worker y se reutiliza. Todos
    los trials usan la misma semilla del modelo: lo que varía es la
    configuración muestreada.

    Raises (dentro del objetivo):
        optuna.TrialPruned: si el pruner decidió detener el trial.
        TuneError: si el fit no produjo ningún `val_loss` finito.
    """

    def objective(trial: optuna.trial.Trial) -> float:
        params = suggest_params(trial)
        pruning = make_pruning_callback(trial)
        nf = None
        try:
            nf, meta = tft.fit_on_panel(
                prepared,
                config,
                seed,
                max_steps=max_steps,
                overrides=params,
                extra_callbacks=[pruning],
            )
            if pruning.pruned:
                raise optuna.TrialPruned()
            # Mínimo sobre `valid_trajectories` (`_training_summary`).
            value = meta["best_val_loss"]
            if value is None or not math.isfinite(value):
                raise TuneError(f"El fit no produjo un val_loss finito: {value!r}.")
            trial.set_user_attr("best_val_step", meta["best_val_step"])
            trial.set_user_attr("train_seconds", meta["train_seconds"])
            return float(value)
        finally:
            nf = None  # noqa: F841 — suelta el modelo antes de vaciar la caché CUDA
            _free_gpu_memory()

    return objective


# ─── Estudio ──────────────────────────────────────────────────────────────────


def open_storage(journal_path: Path) -> optuna.storages.JournalStorage:
    """`JournalStorage` de archivo (seguro con varios procesos escribiendo)."""
    journal_path = Path(journal_path)
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    journal = optuna.storages.journal
    # Linux (servidor, posible NFS): lock por symlink, seguro en NFS. Windows
    # (desarrollo local): `os.symlink` exige privilegios; se usa el lock por
    # apertura exclusiva.
    lock_cls = (
        journal.JournalFileOpenLock
        if sys.platform == "win32"
        else journal.JournalFileSymlinkLock
    )
    return optuna.storages.JournalStorage(
        journal.JournalFileBackend(str(journal_path), lock_obj=lock_cls(str(journal_path)))
    )


def create_study(
    storage,
    study_name: str,
    seed: int | None = None,
    warmup_steps: int = TFT_TUNE_PRUNER_WARMUP_STEPS,
    startup_trials: int = TFT_TUNE_PRUNER_STARTUP_TRIALS,
) -> optuna.Study:
    """Crea (o reanuda) el estudio: TPE con semilla del worker + `MedianPruner`."""
    kwargs = dict(
        study_name=study_name,
        storage=storage,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed, constant_liar=True),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=startup_trials, n_warmup_steps=warmup_steps
        ),
        load_if_exists=True,
    )
    try:
        return optuna.create_study(**kwargs)
    except optuna.exceptions.DuplicatedStudyError:
        # Carrera entre workers que arrancan a la vez: otro lo creó primero.
        return optuna.create_study(**kwargs)


def n_finished_trials(study: optuna.Study) -> int:
    """Trials terminados (COMPLETE + PRUNED + FAIL) del estudio compartido."""
    return len(study.get_trials(deepcopy=False, states=_FINISHED_STATES))


def run_worker(
    worker_id: int,
    n_trials_total: int = TFT_TUNE_N_TRIALS,
    dev: bool = True,
    max_steps: int = TFT_TUNE_MAX_STEPS,
    journal_path: Path | None = None,
    study_name: str | None = None,
) -> optuna.Study:
    """Un worker: panel una vez + trials hasta que el estudio alcance `n_trials_total`.

    La GPU la elige `CUDA_VISIBLE_DEVICES`, fijado fuera del proceso.
    FAIL cuenta para el tope (un bug sistemático agota el presupuesto rápido en
    vez de reintentar sin fin); los fallos se registran y no abortan el worker.
    """
    journal_path = journal_path or TFT_TUNING_JOURNAL_PATH
    study_name = study_name or TFT_TUNING_STUDY_NAME
    logger.info(
        "=== tune_tft worker %d | CUDA_VISIBLE_DEVICES=%s | dev=%s | max_steps=%d "
        "| study=%s ===",
        worker_id,
        os.environ.get("CUDA_VISIBLE_DEVICES", "<sin definir>"),
        dev,
        max_steps,
        study_name,
    )
    study = create_study(
        open_storage(journal_path), study_name, seed=RANDOM_SEED + worker_id
    )
    if n_finished_trials(study) >= n_trials_total:
        logger.info(
            "  El estudio ya tiene %d trial(s) terminados (>= %d): nada que hacer.",
            n_finished_trials(study),
            n_trials_total,
        )
        return study

    prepared = tft.prepare_train_panel(_CONFIG, dev=dev, label=f"/w{worker_id}")
    objective = make_objective(prepared, max_steps=max_steps)
    study.optimize(
        objective,
        callbacks=[
            optuna.study.MaxTrialsCallback(n_trials_total, states=_FINISHED_STATES)
        ],
        catch=(Exception,),
    )
    logger.info("  ✓ worker %d terminado.", worker_id)
    return study


# ─── Resumen ──────────────────────────────────────────────────────────────────


def trials_frame(study: optuna.Study) -> pl.DataFrame:
    """Todos los trials: número, estado, valor, params, duración y último paso."""
    rows = []
    for t in study.get_trials(deepcopy=False):
        row = {
            "number": t.number,
            "state": t.state.name,
            "value": t.value,
            **{f"param_{k}": t.params.get(k) for k in TFT_TUNED_KEYS},
            "duration_seconds": t.duration.total_seconds() if t.duration else None,
            "last_step": max(t.intermediate_values) if t.intermediate_values else None,
        }
        rows.append(row)
    schema = {
        "number": pl.Int64,
        "state": pl.String,
        "value": pl.Float64,
        "param_hidden_size": pl.Int64,
        "param_learning_rate": pl.Float64,
        "param_dropout": pl.Float64,
        "param_input_size": pl.Int64,
        "duration_seconds": pl.Float64,
        "last_step": pl.Int64,
    }
    return pl.DataFrame(rows, schema=schema)


def write_best_params(
    study: optuna.Study,
    path: Path,
    dev: bool = True,
    max_steps: int = TFT_TUNE_MAX_STEPS,
) -> dict:
    """Escribe el JSON con los 4 hiperparámetros ganadores + metadatos.

    Forma: `{"params": {5 claves}, "best_value", "best_trial_number",
    "n_complete", "n_pruned", "study_name", "date", "tft_tune_max_steps",
    "dev_subset", "config"}`. `tft.load_tuned_params` lee solo `params`.

    Raises:
        TuneError: si el estudio no tiene ningún trial completo.
    """
    states = [t.state for t in study.get_trials(deepcopy=False)]
    n_complete = states.count(optuna.trial.TrialState.COMPLETE)
    if n_complete == 0:
        raise TuneError(f"El estudio {study.study_name!r} no tiene trials completos.")
    best = study.best_trial
    payload = {
        "params": {k: best.params[k] for k in TFT_TUNED_KEYS},
        "best_value": float(best.value),
        "best_trial_number": best.number,
        "n_complete": n_complete,
        "n_pruned": states.count(optuna.trial.TrialState.PRUNED),
        "study_name": study.study_name,
        "date": datetime.now().isoformat(timespec="seconds"),
        "tft_tune_max_steps": max_steps,
        "dev_subset": DEV_SUBSET_DEPT if dev else None,
        "config": _CONFIG,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _save_figure(ax, path: Path) -> None:
    fig = ax.figure if hasattr(ax, "figure") else ax.flatten()[0].figure
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def plot_study(
    study: optuna.Study, history_path: Path, importance_path: Path
) -> list[Path]:
    """Historia de optimización e importancia de hiperparámetros (mejor esfuerzo).

    Cada figura se intenta por separado; un fallo (p. ej. menos de 2 trials
    completos para la importancia) se registra y nunca lanza.
    """
    written: list[Path] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        from optuna.visualization import matplotlib as optuna_plt
    except Exception as exc:  # noqa: BLE001
        logger.warning("  No se pudieron generar las figuras: %s", exc)
        return written
    for name, fn, path in (
        ("historia", optuna_plt.plot_optimization_history, history_path),
        ("importancia", optuna_plt.plot_param_importances, importance_path),
    ):
        try:
            _save_figure(fn(study), Path(path))
            written.append(Path(path))
        except Exception as exc:  # noqa: BLE001
            logger.warning("  Figura de %s omitida: %s", name, exc)
    return written


def summarize(
    study: optuna.Study,
    best_params_path: Path | None = None,
    trials_path: Path | None = None,
    history_path: Path | None = None,
    importance_path: Path | None = None,
    dev: bool = True,
    max_steps: int = TFT_TUNE_MAX_STEPS,
) -> dict:
    """Escribe `tft_trials.csv`, `tft_best_params.json` y las figuras del estudio.

    Las rutas por defecto salen de `src.config` y se resuelven al llamar.
    """
    best_params_path = Path(best_params_path or TFT_TUNED_PARAMS_PATH)
    trials_path = Path(trials_path or TFT_TUNING_TRIALS_PATH)
    history_path = Path(history_path or TFT_TUNING_HISTORY_FIG)
    importance_path = Path(importance_path or TFT_TUNING_IMPORTANCE_FIG)

    frame = trials_frame(study)
    trials_path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_csv(trials_path)
    payload = write_best_params(study, best_params_path, dev=dev, max_steps=max_steps)
    figures = plot_study(study, history_path, importance_path)
    logger.info(
        "  ✓ Mejor trial #%d: val_loss=%.6f | %s | completos=%d podados=%d",
        payload["best_trial_number"],
        payload["best_value"],
        payload["params"],
        payload["n_complete"],
        payload["n_pruned"],
    )
    logger.info("  Escrito: %s, %s", best_params_path, trials_path)
    return {**payload, "figures": [str(p) for p in figures]}


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> None:
    """Corre un worker de Optuna o resume el estudio."""
    parser = argparse.ArgumentParser(description="HPO del TFT con Optuna (Fase 4).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", action="store_true", help="corre un worker")
    mode.add_argument(
        "--summarize", action="store_true", help="escribe JSON, CSV y figuras"
    )
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--n-trials-total", type=int, default=TFT_TUNE_N_TRIALS)
    parser.add_argument(
        "--dev",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="usa el feature store de desarrollo (FOODS_3); por defecto sí",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=TFT_TUNE_MAX_STEPS,
        help="pasos por trial (smoke: valores pequeños)",
    )
    parser.add_argument("--journal-path", type=Path, default=TFT_TUNING_JOURNAL_PATH)
    parser.add_argument("--study-name", default=TFT_TUNING_STUDY_NAME)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="--summarize: escribe aquí en vez de results/ y figures/ (smoke)",
    )
    args = parser.parse_args(argv)

    try:
        if args.worker:
            run_worker(
                args.worker_id,
                n_trials_total=args.n_trials_total,
                dev=args.dev,
                max_steps=args.max_steps,
                journal_path=args.journal_path,
                study_name=args.study_name,
            )
        else:
            study = optuna.load_study(
                study_name=args.study_name, storage=open_storage(args.journal_path)
            )
            out = args.output_dir
            summarize(
                study,
                best_params_path=out / "tft_best_params.json" if out else None,
                trials_path=out / "tft_trials.csv" if out else None,
                history_path=out / "tft_tuning_history.png" if out else None,
                importance_path=out / "tft_tuning_param_importances.png"
                if out
                else None,
                dev=args.dev,
                max_steps=args.max_steps,
            )
    except (TuneError, tft.TftError, KeyError) as exc:
        logger.error(str(exc))
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
