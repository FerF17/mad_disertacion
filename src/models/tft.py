"""
Temporal Fusion Transformer (TFT) directo a h=28, Config. A vs. B (Sprint S4, Fases 1-2).

Réplica del protocolo de LightGBM (`src/models/baseline_lgbm.py`)
------------------------------------------------------------------
Para que `WrmsseEvaluator.evaluate` y `src/evaluation/bootstrap.py` se
reutilicen SIN cambios, el TFT emite exactamente el mismo esquema de
pronóstico que LightGBM: un único modelo entrenado sobre train
(`MODEL_TRAIN_START_EFFECTIVE..M5_TRAIN_END`) que se aplica a las 13 ventanas
de validación de 2015 (`splits.validation_windows()`), cada una con su origen
`T` y horizonte `T+1..T+28`. `baseline_lgbm.verify_forecasts` valida el
resultado. Los datos (`src/models/tft_data.py`) ya aplican el rezago macro de
H-09 (D-15), el filtro `is_active` solo en train (D-17) y excluyen las
`sales_lag_*`/`sales_roll_*`: el TFT aprende de la historia cruda de `y`.

Early stopping con holdout separado (H-15)
-------------------------------------------
LightGBM paraba sobre las mismas ventanas sobre las que reporta el WRMSSE
(H-15). Aquí `NeuralForecast.fit(val_size=TFT_VAL_SIZE)` reserva los últimos 56
días de train (nov-dic 2014) como holdout de early stopping; esas fechas caen
DENTRO de train, nunca en 2015, así que el WRMSSE de validación deja de estar
sesgado por la selección del número de pasos. `early_stop_patience_steps > 0`
hace que `neuralforecast` exija ese holdout (`val_size > 0`).

Predicción por origen sin fuga
-------------------------------
`predict_windows` llama a `NeuralForecast.predict` una vez por ventana con
`df` = historia hasta `T` INCLUSIVE (train filtrado por `is_active` + 2015 sin
filtrar, igual que LightGBM) y `futr_df` = exógenas de `T+1..T+28`. Un assert
(`tft_data.assert_no_future_in_history`) garantiza que ningún `y` posterior a
`T` entra en `df`. `start_padding_enabled=True` permite a las series con
historia menor que `input_size` (altas de 2015) ser pronosticadas.
`run_experiment` pasa el `input_size` REAL del modelo entrenado (tuneado, 168),
no el defecto de `TFT_PARAMS` (112): con el defecto, `neuralforecast` rellenaba
con ceros los 56 días de entrada que faltaban (H-25, corregido en D-31; los
resultados H-22/H-23 se generaron con el defecto).

Pérdida MSE, no MAE
--------------------
El WRMSSE es un error cuadrático; MAE converge a la mediana, que en series
intermitentes (mayoría de ceros) es ~0 y colapsaría el pronóstico. Se usa
`MSE`. La instancia se crea aquí (no en `config.py`) porque es un objeto, no
una constante. Las predicciones se recortan a `>= 0` (ventas son conteos) igual
que en LightGBM.

Hiperparámetros fijos, idénticos en A y B (D-19)
-------------------------------------------------
`_model_params()` no recibe `config`: es la salvaguarda estructural de que el
único factor que varía entre brazos son las covariables (`futr_exog`).
`assert_hyperparameters_are_config_invariant` hace el criterio ejecutable.
`TFT_PARAMS` (`src/config.py`) se complementa con los 4 hiperparámetros que
tunea Optuna en la Fase 4 (`src/models/tune_tft.py`): si existe
`results/tuning/tft_best_params.json`, `_model_params` los aplica por igual a A
y B (ver `load_tuned_params`).

Semillas (D-26)
----------------
Cada run entrena con una `random_seed`; `ensemble_seeds` promedia el
`forecast` de las semillas en el pronóstico principal de la configuración
(`tft_{config}_val.parquet`) y devuelve además el WRMSSE por semilla para
reportar la dispersión. La GPU se usa automáticamente si existe
(`accelerator="auto"`), pero siempre con `devices=1`: neuralforecast usa por
defecto `devices=-1` (todas las GPU => DDP), y el TFT tiene parámetros sin
gradiente en el loss, lo que hace fallar DDP. El determinismo bit a bit no está
garantizado en GPU.

Evaluación única en test 2016 (D-21, Fase 5)
---------------------------------------------
`split="test"` (CLI `--split test`, exige `--allow-test`) reajusta el TFT con el
MISMO protocolo desplazado un año: train = `MODEL_TRAIN_START_EFFECTIVE..
M5_VAL_END` (2015-12-31, filtro `is_active` sobre todo el rango, D-17;
`baseline_lgbm.load_refit_frame`), holdout de early stopping = últimos
`TFT_VAL_SIZE` días de 2015, hiperparámetros idénticos a los del split `val`
(nada se vuelve a tunear con test). Predice las 5 `splits.test_windows()` con
la historia real (sin filtrar) hasta cada origen y evalúa con
`WrmsseEvaluator.from_artifact(scope="test")`. Los artefactos llevan sufijo
`_test` y nunca pisan los de validación. El split `val` queda exactamente igual.

Uso desde CLI:
    python -m src.models.tft --config A --seed 1 --dev --max-steps 50
    python -m src.models.tft --config B --seed 2
    python -m src.models.tft --config A --ensemble --seeds 1,2,3
    python -m src.models.tft --config A --seed 1 --dev --check-only
    python -m src.models.tft --config A --seed 1 --split test --allow-test
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

import mlflow
import polars as pl
import psutil

from src.config import (
    FORECASTS_DIR,
    M5_FORECAST_HORIZON,
    M5_TEST_START,
    M5_TRAIN_END,
    M5_VAL_END,
    MLFLOW_EXPERIMENT_DL,
    MODELS_DIR,
    TFT_PARAMS,
    TFT_SEEDS,
    TFT_TUNED_KEYS,
    TFT_TUNED_PARAMS_PATH,
    TFT_VAL_SIZE,
)
from src.evaluation import tracking
from src.evaluation.metrics import WrmsseEvaluator
from src.models import baseline_lgbm, dataset, splits, tft_data
from src.models.splits import ForecastWindow

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
_OBJECTIVE = "mse"
_MODEL_ALIAS = "TFT"
# Frecuencia como offset de polars ("1d"): los paneles son polars, no pandas ("D").
_FREQ = "1d"
_VALID_SPLITS: tuple[str, ...] = ("val", "test")
_KEY_COLUMNS: tuple[str, ...] = ("origin_d", "item_id", "store_id", "date")
_OUTPUT_COLUMNS: tuple[str, ...] = (
    "config",
    "objective",
    "origin_d",
    "item_id",
    "store_id",
    "state_id",
    "cat_id",
    "dept_id",
    "date",
    "sales",
    "forecast",
)


class TftError(RuntimeError):
    """Error del TFT: configuración inválida, panel fuera de train, forecasts inválidos."""


# ─── Split: validación (HPO/gate) vs. test (evaluación única, D-21) ──────────


def _check_split(split: str) -> str:
    """Devuelve `split` si es `"val"`/`"test"`; `TftError` en otro caso."""
    if split not in _VALID_SPLITS:
        raise TftError(f"split={split!r} inválido; debe ser uno de {_VALID_SPLITS}.")
    return split


def train_end_limit(split: str = "val") -> date:
    """Último día que puede tener el train de un split.

    `val` → `M5_TRAIN_END` (2014-12-31); `test` → `M5_VAL_END` (2015-12-31). En
    ningún caso se admite `>= M5_TEST_START`.
    """
    _check_split(split)
    return date.fromisoformat(M5_VAL_END if split == "test" else M5_TRAIN_END)


def assert_train_end_allowed(train_end: date, split: str = "val") -> None:
    """Falla si el panel de train de `split` llega más allá de su límite.

    Raises:
        TftError: si `train_end > train_end_limit(split)` (el holdout de early
            stopping dejaría de estar dentro de train, H-15) o si
            `train_end >= M5_TEST_START` (datos de test en train).
    """
    limit = train_end_limit(split)
    if train_end >= date.fromisoformat(M5_TEST_START):
        raise TftError(
            f"El panel de train llega a {train_end} >= M5_TEST_START={M5_TEST_START}: "
            "datos de test en train."
        )
    if train_end > limit:
        raise TftError(
            f"El panel de train (split={split}) llega a {train_end} > "
            f"{'M5_VAL_END' if split == 'test' else 'M5_TRAIN_END'}={limit}: "
            "el holdout de early stopping caería fuera de train (H-15)."
        )


def _assert_test_access(split: str, allow_test: bool, caller: str) -> None:
    """Bloquea `split="test"` sin `allow_test=True` y avisa ruidosamente si se permite.

    Igual que `baseline_lgbm._assert_test_access_is_explicit` (D-21): el test se
    toca una sola vez, a propósito.

    Raises:
        TftError: si `split="test"` y `allow_test=False`.
    """
    _check_split(split)
    if split != "test":
        return
    if not allow_test:
        raise TftError(
            f"{caller}: se solicitó split='test' sin allow_test=True. D-21: el "
            "test set se evalúa una sola vez; pasar allow_test=True (CLI "
            "--allow-test) explícitamente."
        )
    logger.warning(
        "  ⚠⚠⚠ %s: evaluando sobre el TEST SET (split='test', allow_test=True). "
        "Evaluación ÚNICA de D-21: no repetir ni ajustar nada con estos resultados.",
        caller,
    )


def _windows_for(split: str) -> list[ForecastWindow]:
    """`validation_windows()` (13) o `test_windows()` (5) según `split`."""
    if _check_split(split) == "test":
        return splits.test_windows()
    return splits.validation_windows()


def _scope_for(split: str) -> str:
    """Scope de `WrmsseEvaluator.from_artifact` de un split."""
    return "test" if _check_split(split) == "test" else "validation"


# ─── Hiperparámetros: función pura, nunca de `config` ─────────────────────────


# Los valores tuneados se anuncian una sola vez por proceso (INFO).
_tuned_params_logged = False


def load_tuned_params(path: Path | None = None) -> dict:
    """Lee los hiperparámetros tuneados de Optuna (Fase 4), o `{}` si no existen.

    El JSON tiene la forma `{"params": {...}, ...metadatos}` (lo escribe
    `tune_tft.write_best_params`). Solo se devuelven las claves de
    `TFT_TUNED_KEYS`: nada más puede colarse desde el archivo. La ruta se
    resuelve en tiempo de llamada para que los tests puedan redirigirla.
    """
    path = Path(path) if path is not None else Path(TFT_TUNED_PARAMS_PATH)
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload.get("params", {})
    return {k: raw[k] for k in TFT_TUNED_KEYS if k in raw}


def _model_params(
    max_steps: int | None = None, overrides: Mapping | None = None
) -> dict:
    """Hiperparámetros del TFT, IDÉNTICOS en A y B (ver docstring del módulo).

    Deliberadamente no recibe `config`. `TFT_PARAMS` se copia (nunca se
    muta). Precedencia (de menor a mayor): `TFT_PARAMS` < valores tuneados de
    `results/tuning/tft_best_params.json` (solo `TFT_TUNED_KEYS`, si el archivo
    existe) < `overrides` < `max_steps`. `max_steps` solo existe para acortar
    smokes/tests; `val_check_steps`/paciencia se mantienen (`neuralforecast`
    recorta `val_check_steps` a `max_steps`). `overrides` lo usa el tuning
    (`tune_tft.py`) para probar candidatos; nunca depende de la configuración.

    Returns:
        Diccionario con los hiperparámetros de `TFT_PARAMS` (sin la pérdida).
    """
    global _tuned_params_logged
    params = dict(TFT_PARAMS)
    tuned = load_tuned_params()
    if tuned:
        params.update(tuned)
        if not _tuned_params_logged:
            logger.info("  Hiperparámetros tuneados aplicados (Optuna): %s", tuned)
            _tuned_params_logged = True
    if overrides:
        params.update(overrides)
    if max_steps is not None:
        params["max_steps"] = int(max_steps)
    return params


def assert_hyperparameters_are_config_invariant(
    params_by_config: Mapping[str, dict]
) -> None:
    """Verifica que los hiperparámetros del TFT son IDÉNTICOS entre configuraciones.

    Equivalente al de `baseline_lgbm`: `_model_params` ya lo garantiza por
    construcción, pero un orquestador que itere sobre A y B puede comprobarlo
    explícitamente sobre los params efectivamente usados en cada run (D-19).

    Raises:
        TftError: si algún par difiere; el mensaje lista las claves
            discrepantes.
    """
    configs = list(params_by_config)
    if len(configs) < 2:
        return
    reference = params_by_config[configs[0]]
    for config in configs[1:]:
        other = params_by_config[config]
        if other != reference:
            diff_keys = sorted(
                k for k in {*reference, *other} if reference.get(k) != other.get(k)
            )
            raise TftError(
                f"Los hiperparámetros de config={config!r} difieren de "
                f"config={configs[0]!r} en: {diff_keys}. Deben ser IDÉNTICOS "
                "entre A y B (D-19): solo las covariables pueden variar."
            )


def early_stopping_holdout_dates(
    train_end: date | None = None, val_size: int = TFT_VAL_SIZE
) -> tuple[date, date]:
    """Primer y último día del holdout de early stopping (H-15).

    Son los últimos `val_size` días de train: caen siempre dentro de train
    (`<= M5_TRAIN_END` en el split `val`, nunca en 2015; `<= M5_VAL_END` en el
    split `test`, nunca en 2016).

    Args:
        train_end: último día de train; por defecto `M5_TRAIN_END`.
        val_size: nº de días del holdout; por defecto `TFT_VAL_SIZE`.

    Returns:
        `(primer_dia, ultimo_dia)` del holdout.
    """
    end = train_end or date.fromisoformat(M5_TRAIN_END)
    return end - timedelta(days=val_size - 1), end


# ─── Memoria y tiempo ───────────────────────────────────────────────────────────


def _peak_ram_mb() -> float:
    """Pico de RAM (MB) del proceso, mejor esfuerzo, sin lanzar nunca.

    Windows: `peak_wset` de `psutil`. Linux/macOS: `ru_maxrss` del módulo
    `resource` (pico real; `psutil` solo da el RSS actual y subestimaría el
    pico en el servidor). Cae al RSS actual si nada de lo anterior existe.
    """
    try:
        mem = psutil.Process().memory_info()
        peak = getattr(mem, "peak_wset", None)
        if peak is not None:
            return float(peak) / (1024**2)
        try:
            import resource

            maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Linux reporta KB; macOS bytes.
            divisor = 1024**2 if sys.platform == "darwin" else 1024
            return float(maxrss) / divisor
        except ImportError:
            return float(mem.rss) / (1024**2)
    except Exception:  # noqa: BLE001 — la instrumentación nunca debe romper el flujo
        return float("nan")


def _cuda_peak_mb(reset: bool = False) -> float | None:
    """`torch.cuda.max_memory_allocated` en MB, o `None` si no hay CUDA."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        if reset:
            torch.cuda.reset_peak_memory_stats()
            return 0.0
        return float(torch.cuda.max_memory_allocated()) / (1024**2)
    except Exception:  # noqa: BLE001
        return None


# ─── Construcción del modelo ───────────────────────────────────────────────────


def _make_validation_timer():
    """Crea un callback de Lightning que mide el tiempo total en validación.

    El import de `pytorch_lightning` es perezoso (ver `_build_neuralforecast`).
    El callback expone `n_validations` y `val_seconds`; todo está envuelto en
    `try/except` para que la instrumentación nunca rompa el entrenamiento.
    """
    import pytorch_lightning as pl_lightning

    class _ValidationTimer(pl_lightning.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.n_validations = 0
            self.val_seconds = 0.0
            self._t_start: float | None = None

        @staticmethod
        def _sync() -> None:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass

        def on_validation_start(self, trainer, pl_module) -> None:  # noqa: ARG002
            try:
                # El sanity check de Lightning (2 batches) no es una validación
                # real del early stopping: no se cuenta.
                if getattr(trainer, "sanity_checking", False):
                    self._t_start = None
                    return
                self._sync()
                self._t_start = time.perf_counter()
            except Exception:  # noqa: BLE001
                self._t_start = None

        def on_validation_end(self, trainer, pl_module) -> None:  # noqa: ARG002
            try:
                if self._t_start is not None:
                    self._sync()
                    self.val_seconds += time.perf_counter() - self._t_start
                    self.n_validations += 1
                    self._t_start = None
            except Exception:  # noqa: BLE001
                pass

    return _ValidationTimer()


def _build_neuralforecast(
    config: str,
    seed: int,
    stat_list: Sequence[str],
    max_steps: int | None = None,
    overrides: Mapping | None = None,
    extra_callbacks: Sequence | None = None,
):
    """Instancia `NeuralForecast([TFT])` con los params fijos y las exógenas de `config`.

    Los imports de `neuralforecast` viven aquí dentro: la librería arrastra
    torch/lightning y solo hace falta al construir el modelo (no al usar los
    helpers de este módulo en tests de esquema).

    Args:
        overrides: hiperparámetros que sustituyen a `TFT_PARAMS` (ver
            `_model_params`).
        extra_callbacks: callbacks de Lightning adicionales (p. ej. el de poda
            de Optuna). `NeuralForecast.fit` los copia con `deepcopy`.

    Returns:
        `(nf, timer)`: el `NeuralForecast` y el callback que mide el tiempo de
        validación (`n_validations`, `val_seconds`).
    """
    import torch
    from neuralforecast import NeuralForecast
    from neuralforecast.losses.pytorch import MSE
    from neuralforecast.models import TFT

    # TF32 en Tensor Cores: se aplica por igual a todas las configs y semillas;
    # el cambio numérico es mínimo.
    torch.set_float32_matmul_precision("high")

    timer = _make_validation_timer()
    futr_list, _ = tft_data.tft_exog_columns(config)
    params = _model_params(max_steps, overrides)
    model = TFT(
        h=M5_FORECAST_HORIZON,
        futr_exog_list=futr_list,
        stat_exog_list=list(stat_list),
        loss=MSE(),
        random_seed=seed,
        alias=_MODEL_ALIAS,
        # Salida limpia: sin barras de progreso ni logger de Lightning.
        enable_progress_bar=False,
        # Una sola GPU: el default de neuralforecast (devices=-1) lanza DDP en
        # todas las GPU del servidor y falla por parámetros sin uso en el TFT.
        accelerator="auto",
        devices=1,
        enable_model_summary=False,
        logger=False,
        # Sin sanity check de Lightning: sus 2 batches de validación entran en
        # `valid_trajectories` como (paso 0, val_loss parcial) y contaminarían
        # el mejor val_loss (y el objetivo de Optuna) con un valor no comparable.
        num_sanity_val_steps=0,
        # neuralforecast añade su EarlyStopping a esta misma lista.
        callbacks=[timer, *(extra_callbacks or [])],
        **params,
    )
    return NeuralForecast(models=[model], freq=_FREQ), timer


def _last_step(trajectory: Sequence) -> int | None:
    """Último `global_step` de una trayectoria `[(paso, valor), ...]`, o `None`."""
    try:
        return int(trajectory[-1][0]) if len(trajectory) else None
    except Exception:  # noqa: BLE001
        return None


def _training_summary(
    train_traj: Sequence | None,
    valid_traj: Sequence | None,
    train_seconds: float,
    val_seconds: float | None,
    n_validations: int | None = None,
    fallback_steps: int | None = None,
) -> dict:
    """Deriva pasos, tiempos por paso y mejor validación de las trayectorias.

    Función pura (sin torch) y de mejor esfuerzo: nunca lanza si faltan datos.

    Args:
        train_traj: `[(global_step, loss), ...]` (`train_trajectories`).
        valid_traj: `[(global_step, val_loss), ...]` (`valid_trajectories`).
        train_seconds: tiempo total del `fit`.
        val_seconds: tiempo acumulado en validación (`None` si no se midió).
        n_validations: validaciones contadas por el callback; si es `None` se
            usa `len(valid_traj)`.
        fallback_steps: `trainer.global_step` si `train_traj` está vacía.

    Returns:
        Diccionario con `steps`, `n_validations`, `val_seconds`,
        `train_loop_seconds`, `sec_per_step`, `best_val_step`, `best_val_loss`
        y `valid_trajectory`.
    """
    train_traj = list(train_traj or [])
    # Defensa: una entrada en el paso 0 solo puede venir de un sanity check
    # (val_loss sobre 2 batches, no comparable); nunca es una validación real.
    valid_traj = [(int(s), float(v)) for s, v in (valid_traj or []) if int(s) > 0]
    # `train_trajectories` registra el `global_step` ANTES de incrementarlo
    # (base 0): el nº de pasos es el último + 1.
    last = _last_step(train_traj)
    steps = last + 1 if last is not None else None
    if steps is None:
        steps = fallback_steps
    if n_validations is None:
        n_validations = len(valid_traj)
    train_loop_seconds = (
        train_seconds - val_seconds if val_seconds is not None else None
    )
    sec_per_step = (
        train_loop_seconds / steps
        if train_loop_seconds is not None and steps and steps > 0
        else None
    )
    best_val_step, best_val_loss = None, None
    if valid_traj:
        best_val_step, best_val_loss = min(valid_traj, key=lambda sv: sv[1])
    return {
        "steps": steps,
        "n_validations": n_validations,
        "val_seconds": val_seconds,
        "train_loop_seconds": train_loop_seconds,
        "sec_per_step": sec_per_step,
        "best_val_step": best_val_step,
        "best_val_loss": best_val_loss,
        "valid_trajectory": valid_traj,
    }


# ─── Entrenamiento ──────────────────────────────────────────────────────────────


class TrainPanel(NamedTuple):
    """Panel de train ya preparado (reutilizable entre fits, p. ej. en el tuning)."""

    panel: pl.DataFrame
    static_df: pl.DataFrame
    stat_list: list[str]
    train_start: date
    train_end: date
    n_rows: int
    n_series: int
    n_short: int
    panel_seconds: float


def prepare_train_panel(
    config: str, dev: bool = False, label: str = "", split: str = "val"
) -> TrainPanel:
    """Construye el panel de train, el `static_df` y el vocabulario de `stat_exog`.

    Es la parte costosa y determinista de `fit` (no depende de la semilla ni de
    los hiperparámetros), separada para que el tuning la construya UNA vez por
    worker y la reutilice en todos los trials.

    Args:
        split: `"val"` (train hasta `M5_TRAIN_END`) o `"test"` (reajuste hasta
            `M5_VAL_END` con `baseline_lgbm.load_refit_frame`; D-21).

    Raises:
        TftError: si el panel de train contiene fechas posteriores al límite
            del split (`train_end_limit`): el holdout de early stopping dejaría
            de estar dentro de train (H-15).
    """
    _check_split(split)
    tag = f"[{config}{label}]"
    t0 = time.perf_counter()
    logger.info(
        "  %s Construyendo panel de train (split=%s, dev=%s)...", tag, split, dev
    )
    if split == "test":
        futr_list, _ = tft_data.tft_exog_columns(config)
        frame = baseline_lgbm.load_refit_frame(config, dev=dev).collect()
        panel = tft_data.frame_to_panel(frame, futr_list)
        del frame
    else:
        panel = tft_data.build_panel("train", config, dev=dev)
    train_start, train_end = panel["ds"].min(), panel["ds"].max()
    assert_train_end_allowed(train_end, split)
    tft_data.assert_contiguous_panel(panel)

    # Vocabulario de `stat_exog` común a fit/predict: el frame del split de
    # evaluación SIN filtrar (D-17) contiene TODAS las series, incluidas las
    # altas tardías (val 2015 en `val`; test 2016 en `test`).
    identity = (
        dataset.load_modeling_frame(split, config, dev=dev)
        .select(*tft_data.IDENTITY_COLUMNS)
        .unique()
        .collect()
    )
    static_full, stat_list = tft_data.build_static_df(identity)

    # `NeuralForecast.fit` exige que TODA serie conserve al menos 1 instante de
    # entrenamiento tras reservar `val_size` y, para que ese instante sea una
    # ventana utilizable, `h` días de objetivo: las series dadas de alta en los
    # últimos `TFT_VAL_SIZE + h` días de train no pueden entrar al fit. Se
    # excluyen SOLO del entrenamiento (siguen pronosticándose en `predict`: el
    # modelo es global y usa `start_padding_enabled`).
    min_days = TFT_VAL_SIZE + M5_FORECAST_HORIZON
    lengths = panel.group_by("unique_id").agg(pl.len().alias("n"))
    short_ids = lengths.filter(pl.col("n") < min_days).select("unique_id")
    n_short = short_ids.height
    if n_short:
        logger.info(
            "  %s %d serie(s) con < %d día(s) de train quedan fuera del fit "
            "(altas de los últimos %d días de train).",
            tag,
            n_short,
            min_days,
            min_days,
        )
        panel = panel.join(short_ids, on="unique_id", how="anti")
    static_df = static_full.join(
        panel.select("unique_id").unique(), on="unique_id", how="semi"
    )
    return TrainPanel(
        panel=panel,
        static_df=static_df,
        stat_list=stat_list,
        train_start=train_start,
        train_end=train_end,
        n_rows=panel.height,
        n_series=static_df.height,
        n_short=n_short,
        panel_seconds=time.perf_counter() - t0,
    )


def fit_on_panel(
    prepared: TrainPanel,
    config: str,
    seed: int,
    max_steps: int | None = None,
    overrides: Mapping | None = None,
    extra_callbacks: Sequence | None = None,
) -> tuple[object, dict]:
    """`NeuralForecast.fit` sobre un panel ya preparado (ver `fit` para `meta`).

    No modifica ni libera `prepared`: el llamador decide cuándo soltarlo.
    """
    futr_list, _ = tft_data.tft_exog_columns(config)
    nf, timer = _build_neuralforecast(
        config,
        seed,
        prepared.stat_list,
        max_steps,
        overrides=overrides,
        extra_callbacks=extra_callbacks,
    )
    holdout = early_stopping_holdout_dates(prepared.train_end)
    logger.info(
        "  [%s/s%d] Entrenando TFT: %s fila(s), %d serie(s), %d futr_exog, "
        "%d stat_exog | holdout early stopping %s..%s...",
        config,
        seed,
        f"{prepared.n_rows:,}",
        prepared.n_series,
        len(futr_list),
        len(prepared.stat_list),
        holdout[0],
        holdout[1],
    )
    _cuda_peak_mb(reset=True)
    t1 = time.perf_counter()
    nf.fit(df=prepared.panel, static_df=prepared.static_df, val_size=TFT_VAL_SIZE)
    train_seconds = time.perf_counter() - t1
    gc.collect()

    model0 = nf.models[0]
    trainer = getattr(model0, "trainer", None)
    # `NeuralForecast.fit` entrena un `deepcopy` del modelo: el callback que
    # acumuló los tiempos es la copia que quedó en el modelo ajustado.
    fitted_cbs = (getattr(model0, "trainer_kwargs", None) or {}).get("callbacks") or []
    timer = next((cb for cb in fitted_cbs if type(cb) is type(timer)), timer)
    summary = _training_summary(
        getattr(model0, "train_trajectories", None),
        getattr(model0, "valid_trajectories", None),
        train_seconds,
        getattr(timer, "val_seconds", None),
        n_validations=getattr(timer, "n_validations", None),
        fallback_steps=getattr(trainer, "global_step", None),
    )
    meta = {
        "config": config,
        "seed": seed,
        "n_rows_train": prepared.n_rows,
        "n_series": prepared.n_series,
        "n_series_excluded_short": prepared.n_short,
        "train_start": str(prepared.train_start),
        "train_end": str(prepared.train_end),
        "panel_seconds": prepared.panel_seconds,
        "train_seconds": train_seconds,
        "peak_ram_mb": _peak_ram_mb(),
        "gpu_peak_mb": _cuda_peak_mb(),
        "stat_list": prepared.stat_list,
        **summary,
    }

    def _fmt(value, spec: str) -> str:
        return "n/d" if value is None else format(value, spec)

    logger.info(
        "  ✓ [%s/s%d] fit completo: %.1fs (panel %.1fs) | pasos=%s | "
        "validaciones=%s | val total=%ss | %s s/paso (train loop) | "
        "mejor val_loss=%s@paso %s | pico RAM≈%.0f MB | pico GPU≈%s MB",
        config,
        seed,
        train_seconds,
        prepared.panel_seconds,
        meta["steps"],
        meta["n_validations"],
        _fmt(meta["val_seconds"], ".1f"),
        _fmt(meta["sec_per_step"], ".3f"),
        _fmt(meta["best_val_loss"], ".4f"),
        meta["best_val_step"],
        meta["peak_ram_mb"],
        _fmt(meta["gpu_peak_mb"], ".0f"),
    )
    return nf, meta


def fit(
    config: str,
    seed: int,
    dev: bool = False,
    max_steps: int | None = None,
    overrides: Mapping | None = None,
    extra_callbacks: Sequence | None = None,
    split: str = "val",
) -> tuple[object, dict]:
    """Un solo `NeuralForecast.fit` sobre el panel de train, con holdout propio (H-15).

    Args:
        config: `"A"` o `"B"`.
        seed: `random_seed` del modelo.
        dev: si es `True`, usa el feature store de desarrollo (FOODS_3).
        max_steps: cota de pasos; por defecto `TFT_PARAMS["max_steps"]`.
        overrides: hiperparámetros que sustituyen a `TFT_PARAMS` (tuning).
        extra_callbacks: callbacks de Lightning adicionales (tuning).
        split: `"val"` (default) o `"test"` (reajuste hasta `M5_VAL_END`; el
            llamador es responsable de la guardia `--allow-test`).

    Returns:
        `(nf, meta)`: el `NeuralForecast` ajustado y un diccionario con
        `n_rows_train`, `n_series` (series del fit), `n_series_excluded_short`,
        `train_start`, `train_end`, `panel_seconds`, `train_seconds`, `peak_ram_mb`, `gpu_peak_mb`,
        `steps` y `stat_list`.

    Raises:
        TftError: si el panel de train contiene fechas posteriores al límite
            del split (el holdout de early stopping dejaría de estar dentro
            de train).
    """
    prepared = prepare_train_panel(config, dev=dev, label=f"/s{seed}", split=split)
    nf, meta = fit_on_panel(
        prepared,
        config,
        seed,
        max_steps=max_steps,
        overrides=overrides,
        extra_callbacks=extra_callbacks,
    )
    del prepared
    gc.collect()
    return nf, meta


# ─── Predicción ─────────────────────────────────────────────────────────────────


def _model_input_size(nf: object) -> int:
    """`input_size` efectivo del modelo ajustado (`nf.models[0].input_size`).

    Es la fuente más robusta: es el valor con el que el modelo entrenó y con el
    que `neuralforecast` recorta la entrada al predecir, sin depender de que
    `TFT_PARAMS` o el JSON tuneado no hayan cambiado desde el `fit` (H-25/D-31).

    Raises:
        TftError: si el modelo no expone un `input_size` entero positivo.
    """
    size = getattr(nf.models[0], "input_size", None)
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise TftError(f"El modelo ajustado no expone un input_size válido: {size!r}.")
    return size


def predict_windows(
    nf: object,
    config: str,
    windows: Sequence[ForecastWindow],
    dev: bool = False,
    input_size: int | None = None,
    split: str = "val",
) -> pl.DataFrame:
    """Pronóstico bottom-level del TFT para cada ventana, con el esquema de LightGBM.

    Para cada ventana: `predict(df=historia hasta T inclusive, futr_df=
    exógenas T+1..T+28, static_df)`. La historia es train (filtrado por
    `is_active`) + validación 2015 (sin filtrar), recortada a las últimas
    `input_size` fechas (ver `tft_data.window_inputs`). Las predicciones se
    recortan a `>= 0`. Con `split="test"` la historia es 2015 + 2016 (sin
    filtrar) más la cola de train solo si la ventana de entrada la alcanza,
    siempre recortada al origen de cada ventana: ningún `y` posterior al origen
    entra al `df` (`assert_no_future_in_history`) y las exógenas del horizonte
    salen del frame de test.

    Args:
        nf: `NeuralForecast` ajustado (de `fit` o cargado con
            `NeuralForecast.load`).
        config: `"A"` o `"B"`.
        windows: ventanas a predecir (típicamente `splits.validation_windows()`).
        dev: si es `True`, usa el feature store de desarrollo.
        input_size: longitud de historia por predicción. Por defecto el
            `input_size` de `TFT_PARAMS` (112), que NO coincide con el del
            modelo si éste se entrenó con un valor tuneado (168): los
            llamadores con un modelo entrenado o cargado DEBEN pasar el
            `input_size` del modelo (`nf.models[0].input_size`); de lo
            contrario `neuralforecast` rellena con ceros la historia que falta
            (H-25/D-31).
        split: `"val"` (default; `windows` de validación) o `"test"`.

    Returns:
        `DataFrame` con `config`, `objective="mse"`, `origin_d` (Int32),
        `item_id`, `store_id`, `state_id`, `cat_id`, `dept_id`, `date`,
        `sales` (Int16) y `forecast` (Float64, `>= 0`).

    Raises:
        TftError: si `windows` está vacío o `nf` no devuelve la columna del TFT.
    """
    if not windows:
        raise TftError("Se recibió una lista vacía de ventanas.")
    input_size = int(input_size or TFT_PARAMS["input_size"])
    futr_list, _ = tft_data.tft_exog_columns(config)

    _check_split(split)
    # Splits SIN filtrar (D-17): fuente de la historia reciente, de las
    # exógenas del horizonte y del `sales` observado del reporte. En test la
    # historia necesita además 2015 (val), contiguo a 2016.
    history_splits = ("val",) if split == "val" else ("val", "test")
    panels: list[pl.DataFrame] = []
    identity = None
    for sp in history_splits:
        sp_frame = dataset.load_modeling_frame(sp, config, dev=dev).collect()
        panels.append(tft_data.frame_to_panel(sp_frame, futr_list))
        if sp == split:
            # El frame del split evaluado contiene todas las series.
            identity = sp_frame.select(
                pl.concat_str(
                    [pl.col("item_id"), pl.lit("__"), pl.col("store_id")]
                ).alias("unique_id"),
                pl.col("date").alias("ds"),
                *[pl.col(c) for c in tft_data.IDENTITY_COLUMNS],
                pl.col("sales").cast(pl.Int16),
            )
        del sp_frame

    # Cola de train: solo lo necesario para la primera ventana (en test suele
    # no hacer falta: la entrada de la primera ventana ya cae dentro de 2015).
    first_origin = min(w.origin_date for w in windows)
    cutoff = first_origin - timedelta(days=input_size - 1)
    if cutoff <= train_end_limit("val"):
        train_frame = (
            dataset.load_modeling_frame("train", config, dev=dev)
            .filter(pl.col("date") >= cutoff)
            .collect()
        )
        panels.insert(0, tft_data.frame_to_panel(train_frame, futr_list))
        del train_frame
    history = pl.concat(panels).sort(["unique_id", "ds"])
    tft_data.assert_contiguous_panel(history)
    del panels
    gc.collect()

    # `identity` (split evaluado) contiene todas las series: su jerarquía
    # define el `static_df`.
    static_full, _ = tft_data.build_static_df(
        identity.select(*tft_data.IDENTITY_COLUMNS).unique(
            subset=["item_id", "store_id"]
        )
    )

    results: list[pl.DataFrame] = []
    for window in windows:
        df, futr_df = tft_data.window_inputs(
            history, window.origin_date, window.horizon, input_size, futr_list
        )
        statics = static_full.join(
            df.select("unique_id").unique(), on="unique_id", how="semi"
        )
        preds = nf.predict(df=df, static_df=statics, futr_df=futr_df)
        if _MODEL_ALIAS not in preds.columns:
            raise TftError(
                f"`predict` no devolvió la columna {_MODEL_ALIAS!r}: {preds.columns}."
            )
        out = (
            pl.DataFrame(preds)
            .select(
                "unique_id",
                pl.col("ds"),
                pl.col(_MODEL_ALIAS)
                .cast(pl.Float64)
                .fill_nan(0.0)
                .clip(lower_bound=0.0)
                .alias("forecast"),
            )
            .join(identity, on=["unique_id", "ds"], how="left")
            .with_columns(
                pl.lit(config).alias("config"),
                pl.lit(_OBJECTIVE).alias("objective"),
                pl.lit(window.origin_d, dtype=pl.Int32).alias("origin_d"),
                pl.col("ds").alias("date"),
            )
            .select(_OUTPUT_COLUMNS)
        )
        results.append(out)
        logger.info(
            "  [%s] origen d=%d: %s fila(s)", config, window.origin_d, f"{out.height:,}"
        )
        del df, futr_df, preds

    del history
    gc.collect()
    return pl.concat(results)


# ─── Rutas ─────────────────────────────────────────────────────────────────────


def artifact_paths(
    config: str, seed: int, dev: bool = False, split: str = "val"
) -> tuple[Path, Path]:
    """Directorio del modelo y parquet de pronósticos de un `(config, seed)`.

    Dev y full NO comparten nombre (H-18): dev → `models/tft_{config}_s{seed}_dev`
    y `forecasts_dev/`; full → `models/tft_{config}_s{seed}` y `forecasts/`.
    Se resuelven en tiempo de llamada desde `MODELS_DIR`/`FORECASTS_DIR` para
    que los tests puedan redirigirlos con `monkeypatch`. Con
    `split="test"` (D-21): `models/tft_{config}_s{seed}_test[_dev]` y
    `forecasts/tft_{config}_s{seed}_test.parquet`.

    Returns:
        `(model_dir, forecasts_path)`.
    """
    _check_split(split)
    suffix = "_dev" if dev else ""
    model_split = "_test" if split == "test" else ""
    forecasts_dir = FORECASTS_DIR.parent / "forecasts_dev" if dev else FORECASTS_DIR
    return (
        MODELS_DIR / f"tft_{config}_s{seed}{model_split}{suffix}",
        forecasts_dir / f"tft_{config}_s{seed}_{split}.parquet",
    )


def ensemble_path(config: str, dev: bool = False, split: str = "val") -> Path:
    """Parquet del pronóstico principal de la config. (media de semillas, D-26)."""
    _check_split(split)
    forecasts_dir = FORECASTS_DIR.parent / "forecasts_dev" if dev else FORECASTS_DIR
    return forecasts_dir / f"tft_{config}_{split}.parquet"


# ─── Experimento completo ──────────────────────────────────────────────────────


def run_experiment(
    config: str,
    seed: int,
    dev: bool = False,
    max_steps: int | None = None,
    split: str = "val",
    allow_test: bool = False,
) -> dict:
    """Fit + predicción de las ventanas + WRMSSE + guardado + MLflow de un `(config, seed)`.

    Por defecto sobre `splits.validation_windows()` (13). `split="test"` reajusta
    hasta `M5_VAL_END`, predice `splits.test_windows()` (5) y evalúa con
    `scope="test"`; exige `allow_test=True` (D-21).

    Returns:
        Diccionario con `config`, `seed`, `wrmsse`, `wrmsse_by_level`,
        `n_rows_train`, `n_series`, `panel_seconds`, `train_seconds`,
        `predict_seconds`, `peak_ram_mb`, `gpu_peak_mb`, `model_path` y
        `forecasts_path`.

    Raises:
        TftError: si `verify_forecasts` falla sobre el pronóstico generado, o si
            `split="test"` sin `allow_test=True`.
    """
    _assert_test_access(split, allow_test, "run_experiment")
    windows = _windows_for(split)
    logger.info(
        "=== run_experiment TFT: config=%s | seed=%d | split=%s | dev=%s ===",
        config,
        seed,
        split,
        dev,
    )
    nf, meta = fit(config, seed, dev=dev, max_steps=max_steps, split=split)

    t0 = time.perf_counter()
    # H-25/D-31: la historia por ventana debe tener el `input_size` con que se
    # entrenó el modelo (tuneado, 168), no el defecto de `TFT_PARAMS` (112).
    forecasts = predict_windows(
        nf,
        config,
        windows,
        dev=dev,
        input_size=_model_input_size(nf),
        split=split,
    )
    predict_seconds = time.perf_counter() - t0
    if not baseline_lgbm.verify_forecasts(forecasts, windows):
        raise TftError(
            "Los forecasts generados no pasaron `verify_forecasts`; ver los "
            "ERROR anteriores."
        )
    peak_ram_mb = max(meta["peak_ram_mb"], _peak_ram_mb())

    evaluator = WrmsseEvaluator.from_artifact(scope=_scope_for(split))
    metrics = baseline_lgbm.evaluate(forecasts, evaluator)

    model_dir, forecasts_path = artifact_paths(config, seed, dev=dev, split=split)
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    # `save_dataset=False`: el dataset de train (decenas de millones de filas)
    # se reconstruye desde `features_final`; guardarlo solo duplicaría disco.
    nf.save(path=str(model_dir), save_dataset=False, overwrite=True)
    forecasts_path.parent.mkdir(parents=True, exist_ok=True)
    forecasts.write_parquet(forecasts_path, compression="snappy")

    futr_list, _ = tft_data.tft_exog_columns(config)
    with tracking.start_baseline_run(
        name=f"tft_{config}_s{seed}" + ("_test" if split == "test" else ""),
        experiment=MLFLOW_EXPERIMENT_DL,
    ):
        tracking.log_design(
            config=config,
            model="tft",
            objective=_OBJECTIVE,
            feature_columns=[*futr_list, *meta["stat_list"]],
            train_start=meta["train_start"],
            train_end=meta["train_end"],
            n_rows=meta["n_rows_train"],
        )
        mlflow.log_params(
            {
                "tft_seed": seed,
                "tft_val_size": TFT_VAL_SIZE,
                "tft_n_series": meta["n_series"],
                "tft_n_series_excluded_short": meta["n_series_excluded_short"],
                "tft_dev": dev,
                "tft_split": split,
                **{f"tft_{k}": v for k, v in _model_params(max_steps).items()},
            }
        )
        tracking.log_wrmsse(metrics["wrmsse_by_level"], metrics["wrmsse"])
        system_metrics = {
            "train_seconds": meta["train_seconds"],
            "panel_seconds": meta["panel_seconds"],
            "predict_seconds": predict_seconds,
            "peak_ram_mb": peak_ram_mb,
        }
        if meta["gpu_peak_mb"] is not None:
            system_metrics["gpu_peak_mb"] = meta["gpu_peak_mb"]
        for key in (
            "steps",
            "n_validations",
            "val_seconds",
            "train_loop_seconds",
            "sec_per_step",
            "best_val_step",
            "best_val_loss",
        ):
            if meta.get(key) is not None:
                system_metrics[key] = float(meta[key])
        mlflow.log_metrics(system_metrics)
        # Curva de validación: un punto por chequeo, con el global_step como paso.
        for step, val_loss in meta.get("valid_trajectory") or []:
            mlflow.log_metric("val_loss", val_loss, step=step)

    sec_per_step = meta.get("sec_per_step")
    val_seconds = meta.get("val_seconds")
    logger.info(
        "  ✓ run_experiment TFT completo: config=%s | seed=%d | WRMSSE=%.6f | "
        "train=%.1fs | val total=%ss | %s s/paso | predict=%.1fs | pico RAM≈%.0f MB",
        config,
        seed,
        metrics["wrmsse"],
        meta["train_seconds"],
        "n/d" if val_seconds is None else f"{val_seconds:.1f}",
        "n/d" if sec_per_step is None else f"{sec_per_step:.3f}",
        predict_seconds,
        peak_ram_mb,
    )
    return {
        "config": config,
        "seed": seed,
        "wrmsse": metrics["wrmsse"],
        "wrmsse_by_level": metrics["wrmsse_by_level"],
        "n_rows_train": meta["n_rows_train"],
        "n_series": meta["n_series"],
        "panel_seconds": meta["panel_seconds"],
        "train_seconds": meta["train_seconds"],
        "predict_seconds": predict_seconds,
        "peak_ram_mb": peak_ram_mb,
        "gpu_peak_mb": meta["gpu_peak_mb"],
        "steps": meta["steps"],
        "n_validations": meta["n_validations"],
        "val_seconds": meta["val_seconds"],
        "sec_per_step": meta["sec_per_step"],
        "best_val_step": meta["best_val_step"],
        "split": split,
        "model_path": str(model_dir),
        "forecasts_path": str(forecasts_path),
    }


# ─── Ensamble de semillas ──────────────────────────────────────────────────────


def ensemble_seeds(
    config: str,
    seeds: Sequence[int] = TFT_SEEDS,
    dev: bool = False,
    split: str = "val",
    allow_test: bool = False,
) -> dict:
    """Media del `forecast` de las semillas = pronóstico principal de la config. (D-26).

    Lee `tft_{config}_s{seed}_{split}.parquet` de cada semilla, promedia el
    `forecast` por `(origin_d, item_id, store_id, date)`, guarda el resultado
    como `tft_{config}_{split}.parquet` (mismo esquema) y evalúa su WRMSSE
    (`scope` según `split`). Evalúa también cada semilla por separado para
    reportar la dispersión. `split="test"` exige `allow_test=True` (D-21).

    Returns:
        `{"config", "seeds", "wrmsse", "wrmsse_by_level", "wrmsse_by_seed",
        "wrmsse_seed_std", "forecasts_path"}`.

    Raises:
        TftError: si falta algún parquet de semilla, si las semillas no
            cubren exactamente las mismas filas, o si `split="test"` sin
            `allow_test=True`.
    """
    _assert_test_access(split, allow_test, "ensemble_seeds")
    seeds = list(seeds)
    if not seeds:
        raise TftError("`seeds` está vacío.")
    frames = []
    for seed in seeds:
        _, path = artifact_paths(config, seed, dev=dev, split=split)
        if not path.exists():
            raise TftError(f"Falta el pronóstico de la semilla {seed}: {path}.")
        frames.append(pl.read_parquet(path))

    key_and_meta = [c for c in _OUTPUT_COLUMNS if c != "forecast"]
    stacked = pl.concat(frames)
    ensemble = stacked.group_by(
        [c for c in key_and_meta if c not in ("config", "objective")]
    ).agg(
        pl.col("forecast").mean().alias("forecast"),
        pl.len().alias("_n"),
    )
    if ensemble["_n"].min() != len(seeds) or ensemble["_n"].max() != len(seeds):
        raise TftError(
            "Las semillas no cubren las mismas filas (origin_d, item_id, "
            "store_id, date); no se puede promediar."
        )
    ensemble = (
        ensemble.drop("_n")
        .with_columns(
            pl.lit(config).alias("config"), pl.lit(_OBJECTIVE).alias("objective")
        )
        .select(_OUTPUT_COLUMNS)
        .sort(["origin_d", "item_id", "store_id", "date"])
    )

    evaluator = WrmsseEvaluator.from_artifact(scope=_scope_for(split))
    metrics = baseline_lgbm.evaluate(ensemble, evaluator)
    by_seed = {
        seed: baseline_lgbm.evaluate(frame, evaluator)["wrmsse"]
        for seed, frame in zip(seeds, frames)
    }
    values = list(by_seed.values())
    mean = sum(values) / len(values)
    std = (
        (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5
        if len(values) > 1
        else 0.0
    )

    out_path = ensemble_path(config, dev=dev, split=split)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ensemble.write_parquet(out_path, compression="snappy")

    with tracking.start_baseline_run(
        name=f"tft_{config}_ensemble" + ("_test" if split == "test" else ""),
        experiment=MLFLOW_EXPERIMENT_DL,
    ):
        mlflow.log_params(
            {
                "config": config,
                "split": split,
                "model": "tft_ensemble",
                "seeds": ",".join(map(str, seeds)),
            }
        )
        tracking.log_wrmsse(metrics["wrmsse_by_level"], metrics["wrmsse"])
        mlflow.log_metrics(
            {f"wrmsse_seed_{s}": v for s, v in by_seed.items()}
            | {"wrmsse_seed_std": std}
        )
    logger.info(
        "  ✓ Ensamble TFT %s (semillas %s): WRMSSE=%.6f | por semilla=%s | std=%.6f",
        config,
        seeds,
        metrics["wrmsse"],
        {s: round(v, 6) for s, v in by_seed.items()},
        std,
    )
    return {
        "config": config,
        "seeds": seeds,
        "wrmsse": metrics["wrmsse"],
        "wrmsse_by_level": metrics["wrmsse_by_level"],
        "wrmsse_by_seed": by_seed,
        "wrmsse_seed_std": std,
        "split": split,
        "forecasts_path": str(out_path),
    }


# ─── Resumen legible ────────────────────────────────────────────────────────────


def print_summary(result: dict) -> None:
    """Imprime el WRMSSE global y por nivel de un resultado de `run_experiment`."""
    print(f"\n  TFT config={result['config']} | seed={result['seed']}")
    print(f"    WRMSSE global: {result['wrmsse']:.6f}")
    for level in sorted(result["wrmsse_by_level"]):
        print(f"    L{level:2d}: {result['wrmsse_by_level'][level]:.6f}")
    gpu = result["gpu_peak_mb"]
    print(
        f"    filas train={result['n_rows_train']:,} | series={result['n_series']:,} | "
        f"panel={result['panel_seconds']:.1f}s | fit={result['train_seconds']:.1f}s | "
        f"predict={result['predict_seconds']:.1f}s | pico RAM≈{result['peak_ram_mb']:.0f} MB"
        + (f" | pico GPU≈{gpu:.0f} MB" if gpu is not None else "")
    )


# ─── CLI ────────────────────────────────────────────────────────────────────────


def main() -> None:
    """Entrena (o verifica) el TFT de una configuración A/B, o ensambla semillas."""
    parser = argparse.ArgumentParser(
        description="TFT directo a h=28, Config. A vs. B (Sprint S4)."
    )
    parser.add_argument("--config", choices=("A", "B"), default="A")
    parser.add_argument("--seed", type=int, default=TFT_SEEDS[0])
    parser.add_argument(
        "--dev",
        action="store_true",
        help="usa el feature store de desarrollo (FOODS_3)",
    )
    parser.add_argument(
        "--max-steps", type=int, default=None, help="acorta el entrenamiento (smoke)"
    )
    parser.add_argument(
        "--force", action="store_true", help="reentrena/reensambla aunque ya exista"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="solo verifica que el artefacto existe y es cargable",
    )
    parser.add_argument(
        "--ensemble", action="store_true", help="promedia las semillas de --seeds"
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in TFT_SEEDS),
        help="semillas separadas por coma para --ensemble",
    )
    parser.add_argument(
        "--fit-only",
        action="store_true",
        help="benchmark: solo el fit (sin predict ni artefactos); reporta s/paso y pico GPU",
    )
    parser.add_argument(
        "--params",
        default=None,
        help='JSON de hiperparámetros que sustituyen a TFT_PARAMS (solo con --fit-only), '
        'p. ej. \'{"hidden_size": 128}\'',
    )
    parser.add_argument(
        "--split",
        choices=_VALID_SPLITS,
        default="val",
        help="val (default): HPO/gate sobre 2015; test: reajuste hasta 2015-12-31 y "
        "evaluación ÚNICA sobre 2016 (D-21, exige --allow-test)",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="autoriza explícitamente tocar el test set (obligatorio con --split test)",
    )
    args = parser.parse_args()

    if args.split == "test" and not args.allow_test:
        parser.error(
            "--split test exige --allow-test (D-21: el test set se evalúa una sola vez)."
        )
    if args.split == "test" and args.fit_only:
        parser.error("--fit-only no se admite con --split test (benchmark de coste).")
    if args.split == "test":
        logger.warning(
            "  ⚠⚠⚠ --split test --allow-test: evaluación ÚNICA sobre el TEST SET "
            "(D-21). No repetir ni ajustar nada con estos resultados."
        )
    if args.params and not args.fit_only:
        parser.error("--params solo se admite con --fit-only (no altera runs oficiales).")
    if args.fit_only:
        # Mide coste/memoria de una combinación de hiperparámetros (p. ej. la
        # esquina más cara del espacio de Optuna sobre la Config. B) sin
        # escribir modelos ni pronósticos que `make tft` daría por hechos.
        overrides = json.loads(args.params) if args.params else None
        _, meta = fit(
            args.config,
            args.seed,
            dev=args.dev,
            max_steps=args.max_steps,
            overrides=overrides,
        )
        print(
            f"\n  TFT fit-only config={args.config} | params={overrides or {}} | "
            f"pasos={meta['steps']} | s/paso={meta['sec_per_step']} | "
            f"val total={meta['val_seconds']} s | pico GPU≈{meta['gpu_peak_mb']} MB | "
            f"pico RAM≈{meta['peak_ram_mb']:.0f} MB"
        )
        sys.exit(0)

    model_dir, forecasts_path = artifact_paths(
        args.config, args.seed, dev=args.dev, split=args.split
    )
    target = (
        ensemble_path(args.config, dev=args.dev, split=args.split)
        if args.ensemble
        else model_dir
    )

    if args.check_only:
        if not target.exists():
            logger.error("No existe el artefacto %s.", target)
            sys.exit(1)
        if not args.ensemble:
            try:
                from neuralforecast import NeuralForecast

                NeuralForecast.load(path=str(model_dir))
            except Exception as exc:  # noqa: BLE001
                logger.error("El modelo %s no es cargable: %s", model_dir, exc)
                sys.exit(1)
        logger.info("  ✓ Artefacto íntegro: %s", target)
        sys.exit(0)

    if target.exists() and not args.force:
        logger.info("%s ya existe. Usar --force para regenerar.", target)
        sys.exit(0)

    try:
        if args.ensemble:
            seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
            result = ensemble_seeds(
                args.config,
                seeds,
                dev=args.dev,
                split=args.split,
                allow_test=args.allow_test,
            )
            print(
                f"\n  TFT {args.config} ensamble {seeds}: WRMSSE={result['wrmsse']:.6f}"
            )
            print(
                f"    por semilla: {result['wrmsse_by_seed']} | std={result['wrmsse_seed_std']:.6f}"
            )
        else:
            result = run_experiment(
                args.config,
                args.seed,
                dev=args.dev,
                max_steps=args.max_steps,
                split=args.split,
                allow_test=args.allow_test,
            )
            print_summary(result)
    except (TftError, tft_data.TftDataError, dataset.DatasetError) as exc:
        logger.error(str(exc))
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/⚠ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
