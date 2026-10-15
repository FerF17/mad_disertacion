"""
Análisis de sensibilidad H-25: re-predicción del TFT con el `input_size` REAL (168).

Motivo (H-25 / D-30 punto 8)
----------------------------
El run full construyó el modelo con `input_size=168` (hiperparámetros tuneados,
`results/tuning/tft_best_params.json`), pero `tft.run_experiment` llama a
`predict_windows(nf, config, windows, dev=dev, split=split)` SIN `input_size`,
que cae al default `TFT_PARAMS["input_size"]=112`: `neuralforecast` rellena con
ceros los 56 días que faltan. Este módulo repite SOLO la predicción, sin
reentrenar: carga cada `NeuralForecast` guardado (`nf.save`), lee su
`input_size` real, lo verifica (168) y llama a `tft.predict_windows(...,
input_size=<ese valor>)` con las mismas ventanas que el run oficial.

Declarado como análisis de sensibilidad: NO sustituye a los pronósticos
oficiales. Todo se escribe aparte:
  - `data/processed/forecasts/h25/tft_{c}_s{s}_{split}.parquet` (mismo esquema)
  - `data/processed/forecasts/h25/tft_{c}_{split}.parquet` (ensamble = media de semillas)
  - `results/h25_sensitivity_{split}.csv` (WRMSSE repredicho vs. oficial, Δ)
  - `results/h25_bootstrap_{split}.json` (bootstrap pareado A vs. B)
Nunca se tocan `results/test_results.csv` ni los pronósticos oficiales.

Test (D-21)
-----------
Exige `--allow-test`; su centinela propio es `results/h25_sensitivity_test.csv`
(se escribe al FINAL; si existe, se niega salvo `--force`).

Idempotencia: un parquet de pronóstico ya existente en `h25/` no se recalcula
(salvo `--force`); el ensamble y las métricas se recomponen siempre.

Uso:
    python -m src.models.tft_repredict --split val
    python -m src.models.tft_repredict --split test --allow-test
    python -m src.models.tft_repredict --split val --check-only
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Sequence

import pandas as pd
import polars as pl

from src.config import BOOTSTRAP_B, RANDOM_SEED, RESULTS_DIR, TFT_SEEDS
from src.evaluation import bootstrap
from src.evaluation.metrics import WrmsseEvaluator
from src.models import baseline_lgbm, tft, tft_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

EXPECTED_INPUT_SIZE = 168  # input_size tuneado (H-25)
OFFICIAL_DEFAULT_INPUT_SIZE = 112  # default de TFT_PARAMS que usó el run oficial
_CONFIGS: tuple[str, ...] = ("A", "B")


class RepredictError(RuntimeError):
    """Error del análisis H-25: sentinela, artefactos faltantes o input_size inesperado."""


# ─── Rutas ─────────────────────────────────────────────────────────────────────


def h25_dir() -> Path:
    """`forecasts/h25/` (resuelto en tiempo de llamada desde `tft.FORECASTS_DIR`)."""
    return tft.ensemble_path("A", split="val").parent / "h25"


def h25_seed_path(config: str, seed: int, split: str) -> Path:
    """Parquet de pronósticos H-25 de un `(config, seed)`."""
    return h25_dir() / f"tft_{config}_s{seed}_{split}.parquet"


def h25_ensemble_path(config: str, split: str) -> Path:
    """Parquet del ensamble H-25 (media de semillas) de una config."""
    return h25_dir() / f"tft_{config}_{split}.parquet"


def sensitivity_csv_path(split: str) -> Path:
    """CSV de sensibilidad (centinela propio en test)."""
    return Path(RESULTS_DIR) / f"h25_sensitivity_{split}.csv"


def bootstrap_json_path(split: str) -> Path:
    """JSON del bootstrap pareado A vs. B."""
    return Path(RESULTS_DIR) / f"h25_bootstrap_{split}.json"


def _make_evaluator(split: str) -> WrmsseEvaluator:
    return WrmsseEvaluator.from_artifact(scope=tft._scope_for(split))


# ─── Piezas puras / reutilizables ──────────────────────────────────────────────


def loaded_input_size(nf: object) -> int:
    """`input_size` real del primer (único) modelo de un `NeuralForecast` cargado."""
    models = getattr(nf, "models", None)
    if not models:
        raise RepredictError("El NeuralForecast cargado no tiene modelos.")
    return int(models[0].input_size)


def mean_ensemble(frames: Sequence[pl.DataFrame], config: str) -> pl.DataFrame:
    """Media del `forecast` de las semillas; misma lógica que `tft.ensemble_seeds`.

    (`ensemble_seeds` está acoplada a las rutas oficiales, a MLflow y a la
    evaluación, por eso aquí se replica solo la agregación, sin tocar `tft.py`.)
    """
    key_and_meta = [c for c in tft._OUTPUT_COLUMNS if c != "forecast"]
    stacked = pl.concat(list(frames))
    ens = stacked.group_by(
        [c for c in key_and_meta if c not in ("config", "objective")]
    ).agg(pl.col("forecast").mean().alias("forecast"), pl.len().alias("_n"))
    if ens["_n"].min() != len(frames) or ens["_n"].max() != len(frames):
        raise RepredictError(
            "Las semillas no cubren las mismas filas (origin_d, item_id, "
            "store_id, date); no se puede promediar."
        )
    return (
        ens.drop("_n")
        .with_columns(
            pl.lit(config).alias("config"), pl.lit(tft._OBJECTIVE).alias("objective")
        )
        .select(tft._OUTPUT_COLUMNS)
        .sort(["origin_d", "item_id", "store_id", "date"])
    )


@contextmanager
def _history_length_guard(input_size: int, stats: dict):
    """Envuelve `tft_data.window_inputs` para comprobar la longitud de la historia.

    Assert: en cada ventana al menos una serie trae `>= input_size` días (el df
    no queda recortado por debajo de lo pedido). Las series dadas de alta tarde
    (con menos de `input_size` días) se cuentan en `stats["short_per_window"]`.
    """
    original = tft_data.window_inputs

    def _wrapped(history, origin_date, horizon, size, futr_list):
        df, futr_df = original(history, origin_date, horizon, size, futr_list)
        lengths = df.group_by("unique_id").len()["len"]
        assert lengths.max() >= input_size, (
            f"origen {origin_date}: ninguna serie trae >= input_size={input_size} "
            f"días (máx={lengths.max()})."
        )
        stats.setdefault("short_per_window", []).append(
            (str(origin_date), int((lengths < input_size).sum()), int(lengths.len()))
        )
        return df, futr_df

    # `predict_windows` resuelve `tft_data.window_inputs` en tiempo de llamada:
    # se sustituye el atributo del módulo y se restaura siempre.
    tft_data.window_inputs = _wrapped
    try:
        yield
    finally:
        tft_data.window_inputs = original


# ─── Predicción ────────────────────────────────────────────────────────────────


def load_model(config: str, seed: int, split: str):
    """Carga el `NeuralForecast` oficial guardado de `(config, seed, split)`."""
    from neuralforecast import NeuralForecast

    model_dir, _ = tft.artifact_paths(config, seed, split=split)
    if not model_dir.exists():
        raise RepredictError(f"Falta el modelo guardado: {model_dir}")
    return NeuralForecast.load(path=str(model_dir))


def repredict_one(
    config: str,
    seed: int,
    split: str,
    expected_input_size: int = EXPECTED_INPUT_SIZE,
    force: bool = False,
) -> Path:
    """Re-predice un `(config, seed)` con el `input_size` del modelo; idempotente."""
    out_path = h25_seed_path(config, seed, split)
    if out_path.exists() and not force:
        logger.info("  %s ya existe: se omite la predicción (--force para rehacer).", out_path)
        return out_path
    windows = tft._windows_for(split)
    nf = load_model(config, seed, split)
    size = loaded_input_size(nf)
    logger.info(
        "  [%s s%d] input_size REAL del modelo cargado=%d (default usado por el "
        "predict oficial=%d; esperado=%d)",
        config,
        seed,
        size,
        OFFICIAL_DEFAULT_INPUT_SIZE,
        expected_input_size,
    )
    if size != expected_input_size:
        raise RepredictError(
            f"input_size del modelo {config} s{seed} = {size} != esperado "
            f"{expected_input_size}."
        )
    stats: dict = {}
    t0 = time.perf_counter()
    with _history_length_guard(size, stats):
        forecasts = tft.predict_windows(nf, config, windows, split=split, input_size=size)
    seconds = time.perf_counter() - t0
    if not baseline_lgbm.verify_forecasts(forecasts, windows):
        raise RepredictError(
            f"Los forecasts H-25 de {config} s{seed} no pasaron `verify_forecasts`."
        )
    short = stats.get("short_per_window", [])
    if short:
        logger.info(
            "  [%s s%d] series con historia < %d días (altas tardías) por ventana: "
            "mín=%d, máx=%d de %d series",
            config,
            seed,
            size,
            min(s for _, s, _ in short),
            max(s for _, s, _ in short),
            short[0][2],
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    forecasts.write_parquet(out_path, compression="snappy")
    logger.info("  ✓ [%s s%d] predicción H-25 en %.1fs -> %s", config, seed, seconds, out_path)
    del nf, forecasts
    gc.collect()
    return out_path


# ─── Evaluación ────────────────────────────────────────────────────────────────


def _official_path(config: str, seed: int | str, split: str) -> Path:
    if seed == "ensemble":
        return tft.ensemble_path(config, split=split)
    return tft.artifact_paths(config, int(seed), split=split)[1]


def _h25_path(config: str, seed: int | str, split: str) -> Path:
    if seed == "ensemble":
        return h25_ensemble_path(config, split)
    return h25_seed_path(config, int(seed), split)


def _eval(path: Path, evaluator, cache: dict) -> tuple[float, dict[int, float]]:
    contrib, _, wr = bootstrap.load_contributions(path, evaluator, cache)
    return wr, bootstrap.wrmsse_by_level_from_contributions(contrib)


def build_sensitivity_table(
    configs: Sequence[str], seeds: Sequence[int], split: str, evaluator, cache: dict
) -> pd.DataFrame:
    """Una fila por modelo (semillas + ensamble): WRMSSE repredicho, oficial y Δ."""
    rows = []
    for c in configs:
        for seed in [*seeds, "ensemble"]:
            repred = _eval(_h25_path(c, seed, split), evaluator, cache)
            official = _eval(_official_path(c, seed, split), evaluator, cache)
            row = {
                "model": "tft",
                "config": c,
                "seed": seed,
                "split": split,
                "input_size_repred": EXPECTED_INPUT_SIZE,
                "input_size_oficial": OFFICIAL_DEFAULT_INPUT_SIZE,
                "wrmsse_repred": repred[0],
                "wrmsse_oficial": official[0],
                "delta": repred[0] - official[0],
            }
            for lv in sorted(repred[1]):
                row[f"L{lv}_repred"] = repred[1][lv]
                row[f"L{lv}_oficial"] = official[1][lv]
                row[f"L{lv}_delta"] = repred[1][lv] - official[1][lv]
            rows.append(row)
    return pd.DataFrame(rows)


def paired_bootstrap_ab(
    split: str, evaluator, cache: dict, n_boot: int, seed: int
) -> dict:
    """Bootstrap pareado A vs. B de los ensambles repredichos (y de los oficiales)."""
    repred = bootstrap.compare(
        h25_ensemble_path("A", split),
        h25_ensemble_path("B", split),
        evaluator,
        n_boot=n_boot,
        seed=seed,
        baseline_path=None,
        cache=cache,
    )
    repred["variant"] = "h25_repredicho_input_size_168"
    official = bootstrap.compare(
        tft.ensemble_path("A", split=split),
        tft.ensemble_path("B", split=split),
        evaluator,
        n_boot=n_boot,
        seed=seed,
        baseline_path=None,
        cache=cache,
    )
    official["variant"] = "oficial_input_size_112"
    return bootstrap.build_payload(
        [repred, official], tft._scope_for(split), n_boot, seed
    )


# ─── Orquestación ──────────────────────────────────────────────────────────────


def check_only(configs: Sequence[str], seeds: Sequence[int], split: str) -> None:
    """Verifica modelos cargables, su `input_size` y los pronósticos oficiales."""
    for c in configs:
        for s in seeds:
            official = _official_path(c, s, split)
            if not official.exists():
                raise RepredictError(f"Falta el pronóstico oficial: {official}")
            size = loaded_input_size(load_model(c, s, split))
            logger.info("  [%s s%d] modelo cargable, input_size=%d", c, s, size)
            if size != EXPECTED_INPUT_SIZE:
                raise RepredictError(
                    f"input_size {size} != {EXPECTED_INPUT_SIZE} en {c} s{s}."
                )
        if not _official_path(c, "ensemble", split).exists():
            raise RepredictError(f"Falta el ensamble oficial de {c} ({split}).")
    logger.info("  ✓ Artefactos íntegros para H-25 (split=%s).", split)


def run(
    split: str,
    configs: Sequence[str] = _CONFIGS,
    seeds: Sequence[int] = TFT_SEEDS,
    force: bool = False,
    allow_test: bool = False,
    n_boot: int = BOOTSTRAP_B,
    seed: int = RANDOM_SEED,
) -> dict:
    """Pipeline H-25 de un split. Devuelve `{"table", "bootstrap", "csv", "json"}`."""
    tft._assert_test_access(split, allow_test, "tft_repredict")
    csv_path, json_path = sensitivity_csv_path(split), bootstrap_json_path(split)
    if split == "test" and csv_path.exists() and not force:
        raise RepredictError(
            f"{csv_path} ya existe: el análisis H-25 sobre test (D-21) ya se hizo. "
            "Para repetirlo deliberadamente usar --force."
        )
    configs, seeds = list(configs), list(seeds)
    for c in configs:
        for s in seeds:
            repredict_one(c, s, split, force=force)
    for c in configs:
        frames = [pl.read_parquet(h25_seed_path(c, s, split)) for s in seeds]
        ens = mean_ensemble(frames, c)
        out = h25_ensemble_path(c, split)
        out.parent.mkdir(parents=True, exist_ok=True)
        ens.write_parquet(out, compression="snappy")
        logger.info("  ✓ Ensamble H-25 %s (semillas %s) -> %s", c, seeds, out)
        del frames, ens
    gc.collect()

    evaluator = _make_evaluator(split)
    cache: dict = {}
    table = build_sensitivity_table(configs, seeds, split, evaluator, cache)
    payload = None
    if set(configs) == {"A", "B"}:
        payload = paired_bootstrap_ab(split, evaluator, cache, n_boot, seed)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")
    # El CSV (centinela en test) se escribe al final.
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False)
    logger.info("  ✓ Resultados H-25 en %s y %s", csv_path, json_path)
    print(
        table[["config", "seed", "wrmsse_repred", "wrmsse_oficial", "delta"]].to_string(
            index=False
        )
    )
    return {"table": table, "bootstrap": payload, "csv": csv_path, "json": json_path}


def main(argv: list[str] | None = None) -> None:
    """CLI del análisis H-25."""
    parser = argparse.ArgumentParser(
        description="H-25: re-predicción del TFT con input_size=168 (sensibilidad)."
    )
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="autoriza tocar el test set (obligatorio con --split test)",
    )
    parser.add_argument("--configs", default="A,B")
    parser.add_argument("--seeds", default=",".join(str(s) for s in TFT_SEEDS))
    parser.add_argument(
        "--force",
        action="store_true",
        help="rehace las predicciones y permite sobrescribir el centinela de test",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="solo verifica modelos cargables, input_size y pronósticos oficiales",
    )
    args = parser.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        parser.error("--split test exige --allow-test (D-21).")
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    for c in configs:
        if c not in _CONFIGS:
            parser.error(f"config inválida: {c!r}")
    try:
        if args.check_only:
            check_only(configs, seeds, args.split)
        else:
            run(args.split, configs, seeds, force=args.force, allow_test=args.allow_test)
    except (RepredictError, tft.TftError, bootstrap.BootstrapError) as exc:
        logger.error(str(exc))
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
