"""
Orquestador del TFT: [GATE] de S4 en validación y evaluación única en test (Fase 5).

Subcomandos
-----------
`gate` (validación, 13 ventanas de 2015, `scope="validation"`)
    Evalúa las 3 semillas y el ensamble de cada configuración (A y B) con el
    WRMSSE oficial, escribe `results/dl_results.csv` y
    `results/tft_gate_val.json` y corre el bootstrap pareado (D-25) del
    ensamble A contra el ensamble B (`results/bootstrap_tft_val.json`).
    Criterio: CUMPLE si WRMSSE(ensamble B) < WRMSSE(ensamble A). Como en D-24,
    el gate se REGISTRA pero no decide: un NO CUMPLE termina con exit code 0 y
    la decisión de continuar es humana. Solo faltan archivos o hay errores
    => exit code != 0.

`test-report` (test 2016, `scope="test"`)
    Evaluación ÚNICA sobre test (D-21): TFT (ensambles y semillas), LightGBM
    (A/B x tweedie/regression) y SeasonalNaive. Escribe
    `results/test_results.csv` y el bootstrap H1 TFT_A vs. TFT_B
    (`results/bootstrap_tft_test.json`). `results/test_results.csv` es el
    centinela de D-21: si ya existe, el comando se niega salvo con `--force`.
    Los ensambles TFT son obligatorios; si falta un baseline se avisa y se
    continúa con lo que haya.

`--dev` usa `forecasts_dev/` y añade el sufijo `_dev` a los archivos de
`results/` para no pisar los del M5 completo (H-18).

Uso:
    python -m src.models.run_dl gate [--dev] [--n-boot 1000]
    python -m src.models.run_dl test-report [--dev] [--force]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.config import (
    BOOTSTRAP_B,
    BOOTSTRAP_TFT_TEST_PATH,
    BOOTSTRAP_TFT_VAL_PATH,
    DL_RESULTS_PATH,
    M5_N_HIERARCHICAL_LEVELS,
    RANDOM_SEED,
    TEST_RESULTS_PATH,
    TFT_GATE_VAL_PATH,
    TFT_SEEDS,
)
from src.evaluation import bootstrap
from src.evaluation.metrics import WrmsseEvaluator
from src.features.scaling import git_commit_hash
from src.models import tft

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
_CONFIGS: tuple[str, ...] = ("A", "B")
_LGBM_OBJECTIVES: tuple[str, ...] = ("tweedie", "regression")
_LEVEL_COLUMNS: list[str] = [
    f"wrmsse_L{lv}" for lv in range(1, M5_N_HIERARCHICAL_LEVELS + 1)
]
_GATE_CRITERION = "WRMSSE(ensamble TFT B) < WRMSSE(ensamble TFT A) en validación"
_DL_COLUMNS = ["model", "config", "seed", "split", "wrmsse", *_LEVEL_COLUMNS]
_TEST_COLUMNS = [
    "model",
    "config",
    "objective",
    "seed",
    "split",
    "wrmsse",
    *_LEVEL_COLUMNS,
]


class RunDlError(RuntimeError):
    """Falta un archivo obligatorio o se viola el centinela de D-21."""


# ─── Rutas ─────────────────────────────────────────────────────────────────────


def _out_path(path: Path, dev: bool) -> Path:
    """`results/x.csv` -> `results/x_dev.csv` en dev (H-18)."""
    path = Path(path)
    return path.with_name(f"{path.stem}_dev{path.suffix}") if dev else path


def _forecasts_dir(dev: bool) -> Path:
    """Directorio de pronósticos (full o `forecasts_dev/`), el mismo que usa `tft`."""
    return tft.ensemble_path(_CONFIGS[0], dev=dev).parent


def _make_evaluator(scope: str) -> WrmsseEvaluator:
    return WrmsseEvaluator.from_artifact(scope=scope)


def _require(path: Path) -> Path:
    if not Path(path).exists():
        raise RunDlError(f"Falta el archivo de pronósticos: {path}")
    return Path(path)


# ─── Evaluación ────────────────────────────────────────────────────────────────


def _evaluate_file(
    path: Path, evaluator: WrmsseEvaluator, cache: dict
) -> tuple[float, dict[int, float]]:
    """WRMSSE total y por nivel de un parquet (con caché compartida con el bootstrap)."""
    contrib, _, wr = bootstrap.load_contributions(path, evaluator, cache)
    return wr, bootstrap.wrmsse_by_level_from_contributions(contrib)


def _row(
    path: Path, evaluator: WrmsseEvaluator, cache: dict, **identity: object
) -> dict:
    wr, by_level = _evaluate_file(path, evaluator, cache)
    row: dict = {**identity, "wrmsse": wr}
    for lv, value in by_level.items():
        row[f"wrmsse_L{lv}"] = value
    return row


def _std(values: Sequence[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


# ─── Subcomando: gate ──────────────────────────────────────────────────────────


def run_gate(
    dev: bool = False, n_boot: int = BOOTSTRAP_B, seed: int = RANDOM_SEED
) -> dict:
    """[GATE CRÍTICO] de S4 sobre validación. Devuelve el diccionario de `tft_gate_val.json`.

    Raises:
        RunDlError: si falta algún parquet de semilla o de ensamble.
        bootstrap.BootstrapError: si A y B no son comparables.
    """
    seed_paths = {
        (c, s): _require(tft.artifact_paths(c, s, dev=dev)[1])
        for c in _CONFIGS
        for s in TFT_SEEDS
    }
    ens_paths = {c: _require(tft.ensemble_path(c, dev=dev)) for c in _CONFIGS}

    evaluator = _make_evaluator("validation")
    cache: dict = {}
    rows: list[dict] = []
    by_seed: dict[str, dict[str, float]] = {}
    for c in _CONFIGS:
        by_seed[c] = {}
        for s in TFT_SEEDS:
            row = _row(
                seed_paths[(c, s)],
                evaluator,
                cache,
                model="tft",
                config=c,
                seed=s,
                split="val",
            )
            rows.append(row)
            by_seed[c][str(s)] = row["wrmsse"]
        rows.append(
            _row(
                ens_paths[c],
                evaluator,
                cache,
                model="tft",
                config=c,
                seed="ensemble",
                split="val",
            )
        )

    ensemble = {r["config"]: r["wrmsse"] for r in rows if r["seed"] == "ensemble"}
    wr_a, wr_b = ensemble["A"], ensemble["B"]
    delta = wr_b - wr_a
    cumple = bool(wr_b < wr_a)

    comparison = bootstrap.compare(
        ens_paths["A"],
        ens_paths["B"],
        evaluator,
        n_boot=n_boot,
        seed=seed,
        baseline_path=None,
        cache=cache,
    )
    payload = bootstrap.build_payload([comparison], "validation", n_boot, seed)

    out_csv = _out_path(DL_RESULTS_PATH, dev)
    out_gate = _out_path(TFT_GATE_VAL_PATH, dev)
    out_boot = _out_path(BOOTSTRAP_TFT_VAL_PATH, dev)
    for p in (out_csv, out_gate, out_boot):
        p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=_DL_COLUMNS).to_csv(out_csv, index=False)
    out_boot.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")

    gate = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit_hash(),
        "dev": dev,
        "wrmsse_A": wr_a,
        "wrmsse_B": wr_b,
        "delta": delta,
        "delta_pct": 100.0 * delta / wr_a,
        "cumple": cumple,
        "criterio": _GATE_CRITERION,
        "wrmsse_by_seed": by_seed,
        "wrmsse_seed_std": {c: _std(list(v.values())) for c, v in by_seed.items()},
        "bootstrap": {
            k: comparison[k]
            for k in ("ci_low", "ci_high", "p_value_one_sided", "significant", "n_boot")
        },
    }
    out_gate.write_text(json.dumps(gate, indent=2, ensure_ascii=False), "utf-8")

    bootstrap._print_table([comparison], use_labels=True)
    verdict = "CUMPLE" if cumple else "NO CUMPLE"
    print(
        f"\n[GATE S4] {verdict}: WRMSSE ensamble A={wr_a:.5f}, B={wr_b:.5f}, "
        f"delta(B-A)={delta:+.5f} ({gate['delta_pct']:+.2f}%), "
        f"p(1c)={comparison['p_value_one_sided']:.4f}"
    )
    logger.info("Resultados en %s, %s y %s", out_csv, out_gate, out_boot)
    return gate


# ─── Subcomando: test-report ───────────────────────────────────────────────────


def run_test_report(
    dev: bool = False,
    force: bool = False,
    n_boot: int = BOOTSTRAP_B,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Evaluación única en test 2016 (D-21). Devuelve la tabla de `test_results.csv`.

    Raises:
        RunDlError: si `test_results.csv` ya existe sin `--force` (centinela) o
            si falta un ensamble TFT.
    """
    out_csv = _out_path(TEST_RESULTS_PATH, dev)
    if out_csv.exists() and not force:
        raise RunDlError(
            f"{out_csv} ya existe: el test 2016 se evalúa UNA sola vez (D-21). "
            "Usa --force solo si es una repetición deliberada."
        )

    directory = _forecasts_dir(dev)
    ens_paths = {c: _require(directory / f"tft_{c}_test.parquet") for c in _CONFIGS}

    evaluator = _make_evaluator("test")
    cache: dict = {}
    rows: list[dict] = []

    def add(path: Path, **identity: object) -> None:
        rows.append(_row(path, evaluator, cache, split="test", **identity))

    for c in _CONFIGS:
        add(ens_paths[c], model="tft", config=c, objective="mse", seed="ensemble")
        for s in TFT_SEEDS:
            path = directory / f"tft_{c}_s{s}_test.parquet"
            if path.exists():
                add(path, model="tft", config=c, objective="mse", seed=s)
            else:
                logger.warning("Falta la semilla TFT de test (se omite): %s", path)
    for c in _CONFIGS:
        for obj in _LGBM_OBJECTIVES:
            path = directory / f"lgbm_{c}_{obj}_test.parquet"
            if path.exists():
                add(path, model="lightgbm", config=c, objective=obj, seed="")
            else:
                logger.warning(
                    "Falta el baseline LightGBM de test (se omite): %s", path
                )
    snaive = directory / "snaive_test.parquet"
    if snaive.exists():
        add(snaive, model="snaive", config="", objective="", seed="")
    else:
        logger.warning("Falta el baseline SeasonalNaive de test (se omite): %s", snaive)

    comparison = bootstrap.compare(
        ens_paths["A"],
        ens_paths["B"],
        evaluator,
        n_boot=n_boot,
        seed=seed,
        baseline_path=None,
        cache=cache,
    )
    payload = bootstrap.build_payload([comparison], "test", n_boot, seed)
    out_boot = _out_path(BOOTSTRAP_TFT_TEST_PATH, dev)
    out_boot.parent.mkdir(parents=True, exist_ok=True)
    out_boot.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")
    # El centinela se escribe al final: si algo falla antes, el test no queda
    # "consumido" sin resultados.
    table = pd.DataFrame(rows, columns=_TEST_COLUMNS)
    table.to_csv(out_csv, index=False)

    bootstrap._print_table([comparison], use_labels=True)
    print(
        f"\n[TEST 2016] TFT A={comparison['wrmsse_a']:.5f} vs B="
        f"{comparison['wrmsse_b']:.5f}; delta(B-A)={comparison['delta_obs']:+.5f}; "
        f"p(1c)={comparison['p_value_one_sided']:.4f} -> "
        f"{'H1 respaldada' if comparison['significant'] else 'H1 NO respaldada'}"
    )
    logger.info("Resultados en %s y %s", out_csv, out_boot)
    return table


# ─── CLI ───────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Orquestador del TFT: gate de validación y reporte en test."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gate = sub.add_parser("gate", help="[GATE] de S4 sobre validación")
    gate.add_argument("--dev", action="store_true")
    gate.add_argument("--n-boot", type=int, default=BOOTSTRAP_B)
    gate.add_argument("--seed", type=int, default=RANDOM_SEED)

    report = sub.add_parser("test-report", help="evaluación única en test 2016 (D-21)")
    report.add_argument("--dev", action="store_true")
    report.add_argument("--force", action="store_true")
    report.add_argument("--n-boot", type=int, default=BOOTSTRAP_B)
    report.add_argument("--seed", type=int, default=RANDOM_SEED)

    args = parser.parse_args(argv)
    try:
        if args.command == "gate":
            run_gate(dev=args.dev, n_boot=args.n_boot, seed=args.seed)
        else:
            run_test_report(
                dev=args.dev, force=args.force, n_boot=args.n_boot, seed=args.seed
            )
    except (RunDlError, bootstrap.BootstrapError, FileNotFoundError) as exc:
        logger.error(str(exc))
        sys.exit(1)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La tabla del bootstrap usa ✓/✗/─, que cp1252 no cubre.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
