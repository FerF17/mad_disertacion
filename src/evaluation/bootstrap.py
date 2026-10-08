"""
Bootstrap pareado sobre el WRMSSE (Sprint S3, decisión D-25).

El [GATE] de significancia necesita responder: "¿la configuración B (o C) de
LightGBM tiene un WRMSSE menor que la A, o la diferencia cabe en el ruido?".
Un test sobre los 13 orígenes de validación sería frágil (n = 13, ventanas
muy correlacionadas) y reponderar a mano el WRMSSE oficial inventaría una
métrica distinta. Este módulo remuestrea SERIES, no ventanas, y parte de
EXACTAMENTE la misma métrica que `results/baseline_results.csv`: el WRMSSE
oficial del proyecto apila las 13 ventanas (364 días) en un único RMSSE por
serie (`WrmsseEvaluator.evaluate`).

Esa métrica es una suma de contribuciones por serie, y por eso admite un
bootstrap exacto sobre sus propios componentes:

    WRMSSE = (1/12) · Σ_{l=1..12} Σ_{i∈l} w_i · RMSSE_i
    d_i    = w_i·RMSSE_B,i − w_i·RMSSE_A,i          (diferencia pareada)
    Δ      = WRMSSE_B − WRMSSE_A = (1/12) · Σ_l Σ_{i∈l} d_i

Réplica b: dentro de cada nivel se sortean con reemplazo n_l índices entre
las n_l series (remuestreo ESTRATIFICADO por nivel: cada nivel conserva su
tamaño y su peso 1/12, tal como en la métrica), y Δ*_b = (1/12)·Σ_l Σ d_l[idx].
El pareado es implícito: trabajar sobre d_i significa que los mismos índices
se aplican a A y a B, de modo que la correlación entre ambos modelos (que son
casi el mismo modelo con y sin macro) se cancela en la diferencia en vez de
inflar la varianza.

Hipótesis: H0: Δ = 0 contra H1: Δ < 0 (el tratamiento B/C mejora a A). El
p-valor es unilateral con corrección de +1 (Davison & Hinkley, 1997; evita
p = 0 exacto): p = (1 + #{Δ*_b ≥ 0}) / (n_boot + 1). Se reporta además el IC
percentil de Δ y un tamaño de efecto d_z de Cohen sobre el nivel 12 con RMSSE
SIN ponderar (los pesos concentran la señal en pocas series y distorsionan un
d_z interpretable).

Advertencia sobre la inferencia: remuestrear series trata las series como
independientes entre sí; en M5 hay dependencia jerárquica (los niveles
agregados son sumas de las hojas) y cross-sectional, por lo que el IC es, si
acaso, optimista. Es una limitación asumida y documentada en D-25.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from src.config import (
    BASELINE_RESULTS_PATH,
    FORECASTS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
)
from src.evaluation.metrics import WrmsseEvaluator
from src.features.scaling import git_commit_hash

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
DEFAULT_PAIRS = "A_tweedie:B_tweedie,A_tweedie:C_tweedie,A_regression:B_regression"
DEFAULT_OUT_PATH: Path = RESULTS_DIR / "bootstrap_lgbm_val.json"
DEFAULT_FORECASTS_DIR = FORECASTS_DIR

# Réplicas por bloque: 100 × 30.490 × 8 B ≈ 24 MB para el nivel más grande,
# en vez de los ~240 MB de una matriz 1000 × 30.490 de una sola vez.
_CHUNK = 100
_ALPHA = 0.05
_CONSISTENCY_TOL = 1e-9
_METHOD = (
    "Bootstrap pareado estratificado por nivel sobre las contribuciones "
    "w_i*RMSSE_i del WRMSSE (ventanas apiladas del scope); p unilateral H1: delta<0."
)

_FORECAST_COLUMNS = [
    "config",
    "objective",
    "item_id",
    "store_id",
    "state_id",
    "cat_id",
    "dept_id",
    "date",
    "sales",
    "forecast",
]


class BootstrapError(RuntimeError):
    """Entradas inconsistentes para el bootstrap pareado (A y B no comparables)."""


# ─── Diferencias pareadas ───────────────────────────────────────────────────────


def paired_differences(
    contrib_a: dict[int, pl.DataFrame], contrib_b: dict[int, pl.DataFrame]
) -> dict[int, np.ndarray]:
    """Diferencia pareada d_i = w_i·RMSSE_B,i − w_i·RMSSE_A,i por nivel.

    A y B deben salir del MISMO evaluador (mismos pesos y escalas): si los
    conjuntos de series o los pesos difieren en algún nivel, la diferencia no
    mediría solo el efecto del modelo y se aborta en vez de intersectar en
    silencio.

    Raises:
        BootstrapError: niveles distintos, series distintas o pesos distintos.
    """
    if set(contrib_a) != set(contrib_b):
        raise BootstrapError(
            f"Niveles distintos entre A ({sorted(contrib_a)}) y "
            f"B ({sorted(contrib_b)})."
        )
    result: dict[int, np.ndarray] = {}
    for level in sorted(contrib_a):
        a, b = contrib_a[level], contrib_b[level]
        if a.height != b.height or set(a["series_id"]) != set(b["series_id"]):
            raise BootstrapError(
                f"Nivel {level}: los conjuntos de series de A y B difieren "
                f"({a.height} vs {b.height} series)."
            )
        joined = a.join(b, on="series_id", how="inner", suffix="_b")
        if joined.height != a.height:
            raise BootstrapError(f"Nivel {level}: series duplicadas o sin pareja.")
        w_a = joined["weight"].to_numpy()
        w_b = joined["weight_b"].to_numpy()
        if not np.allclose(w_a, w_b, rtol=0.0, atol=1e-15):
            raise BootstrapError(
                f"Nivel {level}: los pesos de A y B difieren; ¿se usaron "
                "evaluadores distintos?"
            )
        result[level] = (
            w_b * joined["rmsse_b"].to_numpy() - w_a * joined["rmsse"].to_numpy()
        )
    return result


# ─── Bootstrap ──────────────────────────────────────────────────────────────────


def paired_bootstrap(
    diffs_by_level: dict[int, np.ndarray],
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
    ci: float = 0.95,
) -> dict:
    """Bootstrap pareado y estratificado de Δ = WRMSSE_B − WRMSSE_A.

    Args:
        diffs_by_level: salida de `paired_differences`.
        n_boot: número de réplicas.
        seed: semilla de `np.random.default_rng` (mismo seed -> mismo resultado).
        ci: nivel del intervalo percentil bilateral.

    Returns:
        `delta_obs`, `ci_low`, `ci_high`, `p_value_one_sided` (H1: Δ < 0, con
        corrección +1), `n_boot`, `seed`.
    """
    levels = sorted(diffs_by_level)
    n_levels = len(levels)
    delta_obs = float(sum(diffs_by_level[lv].sum() for lv in levels) / n_levels)

    rng = np.random.default_rng(seed)
    boot = np.zeros(n_boot, dtype=np.float64)
    for start in range(0, n_boot, _CHUNK):
        size = min(_CHUNK, n_boot - start)
        acc = np.zeros(size, dtype=np.float64)
        for lv in levels:
            d = diffs_by_level[lv]
            n = d.shape[0]
            if n == 0:
                continue
            # Estratificado: n sorteos con reemplazo dentro del propio nivel.
            idx = rng.integers(0, n, size=(size, n), dtype=np.int32)
            acc += d[idx].sum(axis=1)
        boot[start : start + size] = acc / n_levels

    lo, hi = np.percentile(boot, [100 * (1 - ci) / 2, 100 * (1 + ci) / 2])
    p_value = (1 + int(np.sum(boot >= 0.0))) / (n_boot + 1)
    return {
        "delta_obs": delta_obs,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value_one_sided": float(p_value),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def cohen_dz(
    contrib_a: dict[int, pl.DataFrame], contrib_b: dict[int, pl.DataFrame]
) -> float:
    """d_z de Cohen sobre el nivel 12 con RMSSE sin ponderar.

    mean(RMSSE_B − RMSSE_A) / std(·, ddof=1), excluyendo las series con peso 0
    (sin escala válida: su RMSSE no es una medida real). Negativo = B mejor.
    """
    joined = contrib_a[12].join(contrib_b[12], on="series_id", suffix="_b")
    joined = joined.filter(pl.col("weight") > 0)
    diff = joined["rmsse_b"].to_numpy() - joined["rmsse"].to_numpy()
    if diff.size < 2:
        return float("nan")
    sd = float(np.std(diff, ddof=1))
    return float(np.mean(diff) / sd) if sd > 0 else float("nan")


# ─── Carga y verificación de consistencia ───────────────────────────────────────


def _wrmsse_from_contributions(contrib: dict[int, pl.DataFrame]) -> float:
    """WRMSSE global (media de los niveles) a partir de las contribuciones."""
    return float(
        np.mean(
            [
                float(np.sum(f["weight"].to_numpy() * f["rmsse"].to_numpy()))
                for f in contrib.values()
            ]
        )
    )


def wrmsse_by_level_from_contributions(
    contrib: dict[int, pl.DataFrame],
) -> dict[int, float]:
    """WRMSSE por nivel (Σ_i w_i·RMSSE_i) a partir de las contribuciones por serie."""
    return {
        int(level): float(np.sum(f["weight"].to_numpy() * f["rmsse"].to_numpy()))
        for level, f in sorted(contrib.items())
    }


def load_contributions(
    path: Path, evaluator: WrmsseEvaluator, cache: dict | None = None
) -> tuple[dict[int, pl.DataFrame], dict, float]:
    """Versión pública de `_load_contributions` (la usan `run_dl` y otros orquestadores)."""
    return _load_contributions(path, evaluator, cache)


def _load_contributions(
    path: Path, evaluator: WrmsseEvaluator, cache: dict | None
) -> tuple[dict[int, pl.DataFrame], dict, float]:
    """Contribuciones por serie de un parquet de pronósticos (con caché)."""
    key = str(Path(path).resolve())
    if cache is not None and key in cache:
        return cache[key]
    frame = pl.read_parquet(path, columns=_FORECAST_COLUMNS)
    meta = {
        "config": str(frame["config"][0]),
        "objective": str(frame["objective"][0]),
        "file": Path(path).name,
        "label": Path(path).stem,
    }
    t0 = time.time()
    contrib = evaluator.evaluate_series(frame)
    del frame
    wr = _wrmsse_from_contributions(contrib)
    logger.info("  %s: WRMSSE=%.10f (%.1f s)", meta["file"], wr, time.time() - t0)
    out = (contrib, meta, wr)
    if cache is not None:
        cache[key] = out
    return out


def _check_against_baseline(
    meta: dict,
    wrmsse_value: float,
    baseline_path: Path | None,
    allow_mismatch: frozenset[str] = frozenset(),
) -> float | None:
    """Compara el WRMSSE recalculado con `baseline_results.csv`.

    Si no coincide (tol. 1e-9) los pronósticos son de otro run (p. ej. los de
    dev) y cualquier conclusión del bootstrap sería sobre un modelo distinto
    al reportado. Sin CSV, la verificación se omite.

    `allow_mismatch` ("B/tweedie", ...) degrada el error a WARNING para runs
    conocidos: `make shap-analysis` reentrena LightGBM B/tweedie con `--force`
    y sobrescribe su parquet de pronósticos con un run no idéntico al del CSV
    (LightGBM multihilo no es determinista entre ejecuciones — H-19). El
    bootstrap sigue siendo válido sobre ESE modelo B; el valor esperado se
    devuelve para dejarlo registrado en el JSON, no se esconde.

    Returns:
        El WRMSSE del CSV si hubo discrepancia permitida; `None` si coincide
        o si la verificación se omitió.
    """
    if baseline_path is None or not Path(baseline_path).exists():
        return None
    table = pd.read_csv(baseline_path)
    rows = table[
        (table["model"] == "lightgbm")
        & (table["config"] == meta["config"])
        & (table["objective"] == meta["objective"])
    ]
    if rows.empty:
        raise BootstrapError(
            f"{baseline_path} no tiene fila lightgbm/{meta['config']}/"
            f"{meta['objective']} para verificar {meta['file']}."
        )
    expected = float(rows.iloc[0]["wrmsse"])
    if abs(expected - wrmsse_value) <= _CONSISTENCY_TOL:
        return None
    key = f"{meta['config']}/{meta['objective']}"
    if key in allow_mismatch:
        logger.warning(
            "  %s: WRMSSE recalculado %.12f != %.12f del CSV — discrepancia "
            "permitida explícitamente (--allow-mismatch %s).",
            meta["file"],
            wrmsse_value,
            expected,
            key,
        )
        return expected
    raise BootstrapError(
        f"{meta['file']}: WRMSSE recalculado {wrmsse_value:.12f} != "
        f"{expected:.12f} de {baseline_path}. ¿Pronósticos de otro run "
        "(dev vs full)?"
    )


def compare(
    path_a: Path,
    path_b: Path,
    evaluator: WrmsseEvaluator,
    n_boot: int = 1000,
    seed: int = RANDOM_SEED,
    baseline_path: Path | None = BASELINE_RESULTS_PATH,
    cache: dict | None = None,
    allow_mismatch: frozenset[str] = frozenset(),
) -> dict:
    """Compara dos archivos de pronósticos con el bootstrap pareado.

    Args:
        path_a, path_b: parquet de control (A) y tratamiento (B).
        evaluator: `WrmsseEvaluator` del scope correspondiente.
        n_boot, seed: ver `paired_bootstrap`.
        baseline_path: CSV contra el que se verifica el WRMSSE recalculado
            (`None` o inexistente desactiva la verificación).
        cache: dict opcional para no recalcular un archivo repetido entre pares.
        allow_mismatch: runs ("B/tweedie") cuya discrepancia con el CSV se
            tolera y se registra (ver `_check_against_baseline`).

    Raises:
        BootstrapError: ver `paired_differences` y la verificación contra CSV.
    """
    contrib_a, meta_a, wr_a = _load_contributions(path_a, evaluator, cache)
    contrib_b, meta_b, wr_b = _load_contributions(path_b, evaluator, cache)
    csv_a = _check_against_baseline(meta_a, wr_a, baseline_path, allow_mismatch)
    csv_b = _check_against_baseline(meta_b, wr_b, baseline_path, allow_mismatch)

    diffs = paired_differences(contrib_a, contrib_b)
    boot = paired_bootstrap(diffs, n_boot=n_boot, seed=seed)
    return {
        "a": f"{meta_a['config']}/{meta_a['objective']}",
        "b": f"{meta_b['config']}/{meta_b['objective']}",
        "file_a": meta_a["file"],
        "file_b": meta_b["file"],
        "label_a": meta_a["label"],
        "label_b": meta_b["label"],
        "wrmsse_a": wr_a,
        "wrmsse_b": wr_b,
        "delta_obs": boot["delta_obs"],
        "delta_rel_pct": 100.0 * boot["delta_obs"] / wr_a,
        "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "p_value_one_sided": boot["p_value_one_sided"],
        "cohen_dz": cohen_dz(contrib_a, contrib_b),
        "delta_by_level": {str(lv): float(d.sum()) for lv, d in diffs.items()},
        "significant": bool(boot["p_value_one_sided"] < _ALPHA),
        "n_boot": boot["n_boot"],
        "seed": boot["seed"],
        "csv_wrmsse_mismatch": {
            k: v for k, v in (("a", csv_a), ("b", csv_b)) if v is not None
        },
    }


# ─── CLI ────────────────────────────────────────────────────────────────────────


def _print_table(comparisons: list[dict], use_labels: bool = False) -> None:
    """Tabla resumen; con `use_labels` rotula por nombre de archivo (modo --files)."""
    width = max(
        [18]
        + [len(c["label_a"]) + 2 for c in comparisons if use_labels]
        + [len(c["label_b"]) + 2 for c in comparisons if use_labels]
    )
    header = (
        f"{'A':<{width}}{'B':<{width}}{'WRMSSE_A':>10}{'WRMSSE_B':>10}{'delta':>10}"
        f"{'%':>8}{'IC95%':>22}{'p(1c)':>8}{'dz':>8}  sig"
    )
    print(header)
    print("─" * len(header))
    for c in comparisons:
        ic = f"[{c['ci_low']:+.5f},{c['ci_high']:+.5f}]"
        print(
            f"{c['label_a' if use_labels else 'a']:<{width}}"
            f"{c['label_b' if use_labels else 'b']:<{width}}{c['wrmsse_a']:>10.5f}{c['wrmsse_b']:>10.5f}"
            f"{c['delta_obs']:>+10.5f}{c['delta_rel_pct']:>+8.2f}{ic:>22}"
            f"{c['p_value_one_sided']:>8.4f}{c['cohen_dz']:>+8.3f}  "
            f"{'✓' if c['significant'] else '✗'}"
        )


def build_payload(comparisons: list[dict], scope: str, n_boot: int, seed: int) -> dict:
    """Payload JSON común (bootstrap.py y orquestadores como `run_dl`)."""
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit_hash(),
        "scope": scope,
        "n_boot": n_boot,
        "seed": seed,
        "method": _METHOD,
        "comparisons": comparisons,
    }


def _resolve_file(name: str, forecasts_dir: Path) -> Path:
    """Ruta absoluta tal cual; relativa se resuelve contra `forecasts_dir`."""
    path = Path(name.strip())
    return path if path.is_absolute() else forecasts_dir / path


def main(argv: list[str] | None = None) -> None:
    """Corre el bootstrap pareado sobre los pares de pronósticos pedidos."""
    parser = argparse.ArgumentParser(
        description="Bootstrap pareado del WRMSSE entre configs LightGBM (D-25)."
    )
    parser.add_argument("--forecasts-dir", type=Path, default=DEFAULT_FORECASTS_DIR)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--pairs",
        default=None,
        help="pares 'A_tweedie:B_tweedie,...' (archivo = lgbm_{par}_val.parquet); "
        f"por defecto '{DEFAULT_PAIRS}'",
    )
    group.add_argument(
        "--files",
        default=None,
        help="pares de parquet 'izq.parquet:der.parquet,...' (relativos a "
        "--forecasts-dir o absolutos); desactiva la verificación contra "
        "baseline_results.csv",
    )
    parser.add_argument(
        "--no-baseline-check",
        action="store_true",
        help="no verifica el WRMSSE recalculado contra baseline_results.csv",
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--scope", default="validation")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument(
        "--allow-mismatch",
        default="",
        help="runs 'B/tweedie,...' cuya discrepancia con baseline_results.csv "
        "se tolera y se registra en el JSON (H-19)",
    )
    args = parser.parse_args(argv)

    evaluator = WrmsseEvaluator.from_artifact(scope=args.scope)
    cache: dict = {}
    allow = frozenset(k.strip() for k in args.allow_mismatch.split(",") if k.strip())
    comparisons = []
    if args.files:
        # Un ":" precedido de una letra suelta es la unidad de disco de Windows
        # (C:\...), no el separador del par.
        pairs = [
            tuple(re.split(r"(?<!\b[A-Za-z]):", p))
            for p in args.files.split(",")
            if p.strip()
        ]
        if any(len(p) != 2 for p in pairs):
            parser.error("--files espera 'izq.parquet:der.parquet,...'")
        file_pairs = [
            (
                _resolve_file(left, args.forecasts_dir),
                _resolve_file(right, args.forecasts_dir),
            )
            for left, right in pairs
        ]
        baseline_path = None
    else:
        file_pairs = []
        for pair in (args.pairs or DEFAULT_PAIRS).split(","):
            left, right = pair.strip().split(":")
            file_pairs.append(
                (
                    args.forecasts_dir / f"lgbm_{left}_val.parquet",
                    args.forecasts_dir / f"lgbm_{right}_val.parquet",
                )
            )
        baseline_path = None if args.no_baseline_check else BASELINE_RESULTS_PATH
    try:
        for path_a, path_b in file_pairs:
            comparisons.append(
                compare(
                    path_a,
                    path_b,
                    evaluator,
                    n_boot=args.n_boot,
                    seed=args.seed,
                    baseline_path=baseline_path,
                    cache=cache,
                    allow_mismatch=allow,
                )
            )
    except (BootstrapError, FileNotFoundError) as exc:
        logger.error(str(exc))
        sys.exit(1)

    payload = build_payload(comparisons, args.scope, args.n_boot, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")
    _print_table(comparisons, use_labels=bool(args.files))
    logger.info("Resultado guardado en %s", args.out)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/─ que este módulo escribe en la tabla resumen.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
