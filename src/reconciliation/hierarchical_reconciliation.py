"""
Reconciliación jerárquica de los pronósticos del M5 (Sprint S5, decisión D-30).

Todos los WRMSSE de S3/S4 son bottom-up por construcción (`WrmsseEvaluator`
agrega la hoja a los 12 niveles). Este módulo combina la hoja (L12) de cada
modelo oficial con pronósticos base propios de L1–L11 (AutoETS, ver
`src/reconciliation/base_ets.py`) y evalúa las estrategias preregistradas en
D-30, ventana a ventana y día a día del horizonte.

Estrategias (D-30, punto 3)
---------------------------
`base`
    Incoherente. Cada nivel se evalúa con su propio pronóstico base (L1–L11
    de ETS, L12 del modelo). Es una referencia, no una estrategia.
`bu`
    Bottom-up (`BottomUpSparse`). Reproduce EXACTAMENTE el WRMSSE oficial de
    cada modelo: es la verificación de integridad (assert 1e-9 contra
    `evaluate()` del archivo oficial; aviso si difiere más de 1e-6 del CSV de
    resultados). No se escribe su parquet: es idéntico al oficial.
`td`
    Top-down con `TopDownSparse("forecast_proportions")`. La jerarquía del M5
    es agrupada y no estricta, así que se aplica al árbol estricto
    L1 → L2 → L3 → L8 → L9 → L12 (total, estado, tienda, tienda × categoría,
    tienda × departamento, ítem × tienda). Los niveles L4–L7, L10 y L11 se
    obtienen sumando la hoja reconciliada.
`td_avg`
    `TopDownSparse("average_proportions")` con los 365 días previos a T como
    in-sample. Solo depende de la base ETS de L1 y de las ventas, así que es
    IDÉNTICO para todos los modelos y se calcula una vez por ventana.
`mint_ols`, `mint_wls`
    `MinTraceSparse` (`ols` y `wls_struct`) sobre la estructura agrupada
    completa de 12 niveles (42.840 nodos en el M5).

`wls_var` y `mint_shrink` quedan excluidos (D-30): TFT y LightGBM no producen
residuos in-sample de los 42.840 nodos y `mint_shrink` exige una covarianza
densa de ~14,7 GB.

Tras reconciliar (td, td_avg, mint_*) la hoja se recorta a 0; los niveles
superiores se recalculan por suma, así que el resultado sigue siendo
coherente. `bu` y `base` no se recortan (BU debe reproducir el oficial).

Test 2016 (D-21/D-30)
---------------------
`--split test` exige `--allow-test`. El centinela es
`results/reconciliation_test.csv`: si existe, el comando se niega salvo
`--force`, y se escribe AL FINAL (si algo falla antes, el test no queda
"consumido"). Se evalúan todas las combinaciones modelo x estrategia. Nunca se
toca `results/test_results.csv`.

`--dev`: humo sobre FOODS_3 con los pronósticos dev de LightGBM; el evaluador
se construye con `compute_scales`/`compute_weights` sobre el panel dev (no
reportable). Salidas en `forecasts_dev/` y con sufijo `_dev` (H-18).

Uso:
    python -m src.reconciliation.hierarchical_reconciliation --split val
    python -m src.reconciliation.hierarchical_reconciliation --split test --allow-test
    python -m src.reconciliation.hierarchical_reconciliation --split val --check-only
    python -m src.reconciliation.hierarchical_reconciliation --split val --dev --max-windows 2
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import polars as pl
from scipy import sparse

from src.config import (
    BASELINE_RESULTS_PATH,
    BOOTSTRAP_ALPHA,
    BOOTSTRAP_B,
    BOOTSTRAP_RECONCILIATION_TEST_PATH,
    BOOTSTRAP_RECONCILIATION_VAL_PATH,
    DL_RESULTS_PATH,
    M5_FORECAST_HORIZON,
    M5_LONG_DEV_DIR,
    M5_LONG_DIR,
    M5_N_HIERARCHICAL_LEVELS,
    M5_TRAIN_END,
    M5_VAL_END,
    RANDOM_SEED,
    RECONCILED_DIR,
    RECONCILIATION_HEATMAP_TEST_FIG,
    RECONCILIATION_HEATMAP_VAL_FIG,
    RECONCILIATION_MODELS,
    RECONCILIATION_STRATEGIES,
    RECONCILIATION_TD_AVG_DAYS,
    RECONCILIATION_TEST_PATH,
    RECONCILIATION_VAL_PATH,
    TEST_RESULTS_PATH,
)
from src.data.etl_m5 import load_m5_long
from src.evaluation import bootstrap
from src.evaluation.hierarchy import (
    _IDENTITY_COLUMNS,
    LEVEL_KEYS,
    M5_N_HIERARCHY_SERIES,
    aggregate_to_levels,
    series_id,
)
from src.evaluation.metrics import (
    WrmsseEvaluator,
    compute_scales,
    compute_weights,
    series_contributions_by_level,
)
from src.features.scaling import git_commit_hash
from src.reconciliation import base_ets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
# Árbol estricto de D-30: total -> estado -> tienda -> tienda x cat -> tienda x
# dept -> ítem x tienda (numeración oficial de niveles).
STRICT_LEVELS: tuple[int, ...] = (1, 2, 3, 8, 9, 12)
# Estrategias que reconcilian (y cuyo parquet se escribe); `base`/`bu` no.
COHERENT_STRATEGIES: tuple[str, ...] = ("td", "td_avg", "mint_ols", "mint_wls")
_MINT_METHODS: dict[str, str] = {"mint_ols": "ols", "mint_wls": "wls_struct"}
# Pasos de refinamiento iterativo del solver de MinTraceSparse (ver `reconcile_mint`).
_MINT_REFINE_STEPS: int = 2
_LEVEL_COLUMNS: list[str] = [
    f"wrmsse_L{lv}" for lv in range(1, M5_N_HIERARCHICAL_LEVELS + 1)
]
_RESULT_COLUMNS: list[str] = [
    "model",
    "strategy",
    "wrmsse",
    *_LEVEL_COLUMNS,
    "segundos",
]
_FORECAST_COLUMNS: list[str] = [
    "config",
    "objective",
    "origin_d",
    *_IDENTITY_COLUMNS,
    "date",
    "sales",
    "forecast",
]
_BU_TOL: float = 1e-9  # assert de integridad (D-30)
_CSV_WARN_TOL: float = 1e-6  # aviso frente al CSV de resultados
_FAMILIES: dict[str, tuple[str, str]] = {
    "tft": ("tft_A", "tft_B"),
    "lgbm": ("lgbm_A_tweedie", "lgbm_B_tweedie"),
}


class ReconciliationError(RuntimeError):
    """Centinela de test violado, artefacto ausente o estructura inconsistente."""


# ─── Rutas y guardas ───────────────────────────────────────────────────────────


def _dev_suffix(path: Path, dev: bool) -> Path:
    """`results/x.csv` -> `results/x_dev.csv` en dev (H-18)."""
    path = Path(path)
    return path.with_name(f"{path.stem}_dev{path.suffix}") if dev else path


def _paths(split: str, dev: bool) -> dict[str, Path]:
    """Rutas de salida del split (con sufijo `_dev` y `forecasts_dev/` en dev)."""
    is_test = split == "test"
    return {
        "csv": _dev_suffix(
            RECONCILIATION_TEST_PATH if is_test else RECONCILIATION_VAL_PATH, dev
        ),
        "json": _dev_suffix(
            (
                BOOTSTRAP_RECONCILIATION_TEST_PATH
                if is_test
                else BOOTSTRAP_RECONCILIATION_VAL_PATH
            ),
            dev,
        ),
        "fig": _dev_suffix(
            (
                RECONCILIATION_HEATMAP_TEST_FIG
                if is_test
                else RECONCILIATION_HEATMAP_VAL_FIG
            ),
            dev,
        ),
        "forecasts": base_ets.forecasts_dir(dev),
        "reconciled": base_ets.forecasts_dir(dev) / RECONCILED_DIR.name,
    }


def official_path(model: str, split: str, dev: bool) -> Path:
    """Parquet oficial `{model}_{split}.parquet` del directorio de pronósticos."""
    return base_ets.forecasts_dir(dev) / f"{model}_{split}.parquet"


def reconciled_path(model: str, strategy: str, split: str, dev: bool) -> Path:
    """Parquet reconciliado `reconciled/{model}_{strategy}_{split}.parquet`."""
    return _paths(split, dev)["reconciled"] / f"{model}_{strategy}_{split}.parquet"


def check_test_guard(
    split: str, allow_test: bool, force: bool, sentinel: Path = RECONCILIATION_TEST_PATH
) -> None:
    """Centinela de D-21/D-30: el test 2016 se reconcilia UNA sola vez.

    Raises:
        ReconciliationError: split de test sin `--allow-test`, o centinela
            existente sin `--force`.
    """
    if split != "test":
        return
    if not allow_test:
        raise ReconciliationError(
            "El split 'test' (2016) exige --allow-test explícito (D-21/D-30)."
        )
    if Path(sentinel).exists() and not force:
        raise ReconciliationError(
            f"{sentinel} ya existe: el test 2016 se reconcilia UNA sola vez "
            "(D-21/D-30). Usa --force solo si es una repetición deliberada."
        )


# ─── Estructura jerárquica ─────────────────────────────────────────────────────


@dataclass
class HierarchyStructure:
    """Matriz S dispersa de los 12 niveles y su árbol estricto.

    Attributes:
        leaf: identidad de las series hoja, ordenada por `(item_id, store_id)`
            (es el orden de las columnas de `S` y del bloque L12).
        node_ids: `series_id` de los nodos en orden de filas de `S`
            (niveles 1..12 consecutivos).
        node_level: nivel (1..12) de cada fila de `S`.
        S: matriz de suma `(n_nodos, n_hojas)` en CSR.
        tags: `{"L{n}": índices de fila}` por nivel.
        idx_strict, S_strict, tags_strict: restricción al árbol estricto
            `STRICT_LEVELS` (filas de `S`, su sub-matriz y sus tags).
    """

    leaf: pl.DataFrame
    node_ids: list[str]
    node_level: np.ndarray
    S: sparse.csr_matrix
    tags: dict[str, np.ndarray]
    idx_strict: np.ndarray
    S_strict: sparse.csr_matrix
    tags_strict: dict[str, np.ndarray]

    @property
    def n_leaf(self) -> int:
        return int(self.S.shape[1])

    @property
    def n_nodes(self) -> int:
        return int(self.S.shape[0])

    @property
    def n_agg(self) -> int:
        return self.n_nodes - self.n_leaf


def build_structure(leaf_identity: pl.DataFrame) -> HierarchyStructure:
    """Construye `S`, los tags y el árbol estricto desde la identidad de la hoja.

    Reutiliza `LEVEL_KEYS` y `series_id` de `hierarchy` (no redeclara la
    jerarquía): el id de cada nodo es el mismo que usa el evaluador.

    Args:
        leaf_identity: frame con `item_id`, `store_id`, `state_id`, `cat_id`,
            `dept_id` (con repeticiones permitidas).

    Raises:
        ReconciliationError: si la identidad no es única por `(item, store)` o
            el bloque de la hoja no es la identidad.
    """
    missing = set(_IDENTITY_COLUMNS) - set(leaf_identity.columns)
    if missing:
        raise ReconciliationError(f"Faltan columnas de identidad: {sorted(missing)}.")
    leaf = (
        leaf_identity.select(list(_IDENTITY_COLUMNS))
        .unique()
        .sort(["item_id", "store_id"])
        .with_row_index("_pos")
    )
    n_leaf = leaf.height
    if leaf.select(pl.struct(["item_id", "store_id"]).n_unique()).item() != n_leaf:
        raise ReconciliationError("(item_id, store_id) no es único en la hoja.")

    rows: list[np.ndarray] = []
    node_ids: list[str] = []
    levels: list[np.ndarray] = []
    tags: dict[str, np.ndarray] = {}
    offset = 0
    for level in range(1, M5_N_HIERARCHICAL_LEVELS + 1):
        keys = list(LEVEL_KEYS[level - 1])
        if keys:
            nodes = leaf.select(keys).unique().sort(keys).with_row_index("_node")
            mapped = leaf.join(nodes, on=keys, how="left").sort("_pos")
            node_of_leaf = mapped["_node"].to_numpy().astype(np.int64)
            ids = [series_id(level, tuple(r)) for r in nodes.select(keys).iter_rows()]
        else:
            node_of_leaf = np.zeros(n_leaf, dtype=np.int64)
            ids = [series_id(level, ())]
        if level == M5_N_HIERARCHICAL_LEVELS and not np.array_equal(
            node_of_leaf, np.arange(n_leaf)
        ):
            raise ReconciliationError("El bloque L12 de S no es la identidad.")
        rows.append(offset + node_of_leaf)
        node_ids.extend(ids)
        levels.append(np.full(len(ids), level, dtype=np.int8))
        tags[f"L{level}"] = np.arange(offset, offset + len(ids))
        offset += len(ids)

    S = sparse.coo_matrix(
        (
            np.ones(n_leaf * len(rows)),
            (np.concatenate(rows), np.tile(np.arange(n_leaf), len(rows))),
        ),
        shape=(offset, n_leaf),
    ).tocsr()
    idx_strict = np.concatenate([tags[f"L{lv}"] for lv in STRICT_LEVELS])
    tags_strict: dict[str, np.ndarray] = {}
    pos = 0
    for lv in STRICT_LEVELS:
        size = len(tags[f"L{lv}"])
        tags_strict[f"L{lv}"] = np.arange(pos, pos + size)
        pos += size
    return HierarchyStructure(
        leaf=leaf.drop("_pos"),
        node_ids=node_ids,
        node_level=np.concatenate(levels),
        S=S,
        tags=tags,
        idx_strict=idx_strict,
        S_strict=S[idx_strict].tocsr(),
        tags_strict=tags_strict,
    )


# ─── Carga de pronósticos como tensores ───────────────────────────────────────


@dataclass
class LeafForecast:
    """Pronóstico hoja de un modelo, ordenado y como tensor `(hoja, ventana, h)`."""

    frame: pl.DataFrame  # ordenado por (item, store, origin_d, date)
    F: np.ndarray
    origins: np.ndarray  # (n_ventanas,)
    dates: np.ndarray  # (n_ventanas, h)


def load_leaf_forecast(path: Path, max_windows: int | None = None) -> LeafForecast:
    """Lee un parquet de pronósticos oficial y lo ordena como tensor.

    Raises:
        ReconciliationError: si faltan columnas o la malla (hoja x ventana x
            día) no es regular.
    """
    frame = pl.read_parquet(path, columns=_FORECAST_COLUMNS)
    origins = np.array(sorted(frame["origin_d"].unique().to_list()))
    if max_windows is not None:
        origins = origins[:max_windows]
        frame = frame.filter(pl.col("origin_d").is_in(origins.tolist()))
    frame = frame.sort(["item_id", "store_id", "origin_d", "date"])
    n_leaf = frame.select(pl.struct(["item_id", "store_id"]).n_unique()).item()
    n_win = len(origins)
    if frame.height % (n_leaf * n_win) != 0:
        raise ReconciliationError(f"{path}: la malla hoja x ventana no es regular.")
    h = frame.height // (n_leaf * n_win)
    if h != M5_FORECAST_HORIZON:
        raise ReconciliationError(
            f"{path}: horizonte {h} != {M5_FORECAST_HORIZON} por ventana."
        )
    dates = frame["date"].to_numpy().reshape(n_leaf, n_win, h)
    if not (dates == dates[:1]).all():
        raise ReconciliationError(f"{path}: las fechas difieren entre series.")
    return LeafForecast(
        frame=frame,
        F=frame["forecast"].to_numpy().astype(np.float64).reshape(n_leaf, n_win, h),
        origins=origins,
        dates=dates[0],
    )


def ets_to_arrays(
    ets: pl.DataFrame, structure: HierarchyStructure, leaf: LeafForecast
) -> tuple[np.ndarray, dict[int, pl.DataFrame]]:
    """Alinea la base ETS (L1–L11) con los nodos de `S` y las ventanas del modelo.

    Returns:
        `(A, levels)`: `A` con forma `(n_agg, n_ventanas, h)` en el orden de
        filas de `S`, y `levels` como `{nivel: DataFrame[series_id, date,
        sales]}` (pronóstico renombrado a `sales`) para evaluar la estrategia
        `base`.

    Raises:
        ReconciliationError: series faltantes, fechas que no coinciden con las
            de la hoja o malla irregular.
    """
    n_win, h = len(leaf.origins), leaf.dates.shape[1]
    ets = ets.filter(pl.col("origin_d").is_in(leaf.origins.tolist()))
    index = pl.DataFrame(
        {
            "series_id": structure.node_ids[: structure.n_agg],
            "node": np.arange(structure.n_agg),
        }
    )
    joined = ets.join(index, on="series_id", how="inner")
    if joined.height != ets.height:
        raise ReconciliationError("La base ETS contiene series fuera de la jerarquía.")
    if joined.height != structure.n_agg * n_win * h:
        raise ReconciliationError(
            f"Base ETS incompleta: {joined.height} filas, se esperaban "
            f"{structure.n_agg * n_win * h} ({structure.n_agg} series x "
            f"{n_win} ventanas x {h} días)."
        )
    joined = joined.sort(["node", "origin_d", "date"])
    dates = joined["date"].to_numpy().reshape(structure.n_agg, n_win, h)
    if not (dates == leaf.dates[None, :, :]).all():
        raise ReconciliationError(
            "Las fechas de la base ETS no coinciden con las del pronóstico hoja."
        )
    A = (
        joined["forecast"]
        .to_numpy()
        .astype(np.float64)
        .reshape(structure.n_agg, n_win, h)
    )
    levels = {
        lv: joined.filter(pl.col("level") == lv).select(
            ["series_id", "date", pl.col("forecast").alias("sales")]
        )
        for lv in base_ets.ETS_LEVELS
    }
    return A, levels


def load_leaf_sales(
    structure: HierarchyStructure, start: date, end: date, dev: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Ventas hoja `(n_hojas, n_días)` en `[start, end]`, en el orden de `S`.

    Returns:
        `(Y, days)` con `days` como `datetime64[D]` ordenado.
    """
    base_dir = M5_LONG_DEV_DIR if dev else M5_LONG_DIR
    years = list(range(start.year, end.year + 1))
    frame = (
        load_m5_long(years=years, base_dir=base_dir)
        .select(["item_id", "store_id", "date", "sales"])
        .filter((pl.col("date") >= start) & (pl.col("date") <= end))
        .collect()
        .sort(["item_id", "store_id", "date"])
    )
    n_leaf = structure.n_leaf
    if frame.height % n_leaf != 0:
        raise ReconciliationError("Las ventas hoja no forman un panel regular.")
    n_days = frame.height // n_leaf
    ident = frame.select(["item_id", "store_id"])[::n_days]
    if not ident.equals(structure.leaf.select(["item_id", "store_id"])):
        raise ReconciliationError("Las ventas hoja no coinciden con la identidad de S.")
    days = frame["date"].to_numpy().reshape(n_leaf, n_days)[0]
    return frame["sales"].to_numpy().astype(np.float64).reshape(n_leaf, n_days), days


# ─── Reconciliación ───────────────────────────────────────────────────────────


def _leaf_rows(y_tilde: np.ndarray, structure: HierarchyStructure) -> np.ndarray:
    """Bloque hoja (últimas `n_leaf` filas) de un pronóstico reconciliado."""
    return np.asarray(y_tilde)[-structure.n_leaf :]


def reconcile_bu(structure: HierarchyStructure, y_hat: np.ndarray) -> np.ndarray:
    """Bottom-up (`BottomUpSparse`): devuelve la hoja SIN recortar (= la entrada)."""
    from hierarchicalforecast.methods import BottomUpSparse

    res = BottomUpSparse().fit_predict(S=structure.S, y_hat=y_hat, tags=structure.tags)
    return _leaf_rows(res["mean"], structure)


def reconcile_td(structure: HierarchyStructure, y_hat: np.ndarray) -> np.ndarray:
    """Top-down `forecast_proportions` sobre el árbol estricto; hoja recortada a 0."""
    from hierarchicalforecast.methods import TopDownSparse

    res = TopDownSparse(method="forecast_proportions").fit_predict(
        S=structure.S_strict,
        y_hat=y_hat[structure.idx_strict],
        tags=structure.tags_strict,
    )
    return np.clip(_leaf_rows(res["mean"], structure), 0.0, None)


def reconcile_td_avg(
    structure: HierarchyStructure, y_hat: np.ndarray, y_leaf_insample: np.ndarray
) -> np.ndarray:
    """Top-down `average_proportions` con la historia hoja dada; hoja recortada a 0.

    Args:
        y_hat: base de los nodos `(n_nodos, h)` (solo se usa la fila L1).
        y_leaf_insample: ventas hoja `(n_hojas, n_días)` de los 365 días
            previos a T (inclusive).
    """
    from hierarchicalforecast.methods import TopDownSparse

    y_insample = structure.S_strict @ y_leaf_insample
    res = TopDownSparse(method="average_proportions").fit_predict(
        S=structure.S_strict,
        y_hat=y_hat[structure.idx_strict],
        tags=structure.tags_strict,
        y_insample=y_insample,
    )
    return np.clip(_leaf_rows(res["mean"], structure), 0.0, None)


def make_mint(structure: HierarchyStructure, method: str, y_hat: np.ndarray):
    """Ajusta un `MinTraceSparse` (`ols`/`wls_struct`) sobre la estructura completa.

    Con esos dos métodos `P` depende solo de `S`, así que se ajusta una vez y se
    reutiliza en todas las ventanas (`reconcile_mint`).
    """
    from hierarchicalforecast.methods import MinTraceSparse

    model = MinTraceSparse(method=method)
    model.fit(S=structure.S, y_hat=y_hat, tags=structure.tags)
    return model


def reconcile_mint(
    structure: HierarchyStructure,
    model,
    y_hat: np.ndarray,
    refine_steps: int = _MINT_REFINE_STEPS,
) -> np.ndarray:
    """Aplica un `MinTraceSparse` ya ajustado; hoja recortada a 0.

    `MinTraceSparse` resuelve `(S'W⁻¹S) x = S'W⁻¹ y` con `bicgstab` y la
    tolerancia por defecto de scipy (1e-5 relativa a la norma del lado
    derecho, dominada por los niveles agregados). Sobre hojas de magnitud ~1
    eso deja errores visibles (~1e-3 relativos). Por eso se aplican
    `refine_steps` pasos de refinamiento iterativo con el MISMO operador
    (`x += P (y - S x)`): cada paso resuelve la ecuación para el residuo, que
    es mucho más pequeño, y el error cae varios órdenes de magnitud sin
    cambiar de método ni de estimador.
    """
    x = np.asarray(model.P @ y_hat, dtype=np.float64)
    for _ in range(refine_steps):
        x = x + np.asarray(model.P @ (y_hat - structure.S @ x))
    return np.clip(x, 0.0, None)


# ─── Evaluación ───────────────────────────────────────────────────────────────


def _wrmsse_by_level(contrib: dict[int, pl.DataFrame]) -> dict[int, float]:
    return bootstrap.wrmsse_by_level_from_contributions(contrib)


def _wrmsse(contrib: dict[int, pl.DataFrame]) -> float:
    return float(np.mean(list(_wrmsse_by_level(contrib).values())))


def with_forecast(frame: pl.DataFrame, values: np.ndarray) -> pl.DataFrame:
    """Frame hoja con `forecast` sustituido por `values` `(hoja, ventana, h)`."""
    return frame.with_columns(pl.Series("forecast", values.reshape(-1)))


def base_contributions(
    evaluator: WrmsseEvaluator,
    frame: pl.DataFrame,
    ets_levels: dict[int, pl.DataFrame],
) -> dict[int, pl.DataFrame]:
    """Contribuciones de la estrategia `base`: L1–L11 de ETS y L12 del modelo."""
    true_levels = aggregate_to_levels(frame, value_col="sales")
    leaf_pred = aggregate_to_levels(frame, value_col="forecast")[
        M5_N_HIERARCHICAL_LEVELS
    ].rename({"forecast": "sales"})
    pred_levels = {**ets_levels, M5_N_HIERARCHICAL_LEVELS: leaf_pred}
    return series_contributions_by_level(
        true_levels, pred_levels, evaluator.scales, evaluator.weights
    )


def check_bu_integrity(
    model: str,
    wr_bu: float,
    wr_official: float,
    expected_csv: float | None = None,
) -> None:
    """BU debe reproducir el WRMSSE oficial (1e-9); aviso si difiere del CSV (1e-6).

    Raises:
        ReconciliationError: si `|BU - oficial| > 1e-9`.
    """
    if abs(wr_bu - wr_official) > _BU_TOL:
        raise ReconciliationError(
            f"{model}: BU={wr_bu:.12f} != WRMSSE oficial={wr_official:.12f} "
            f"(tol {_BU_TOL:g}). La reconstrucción de la hoja o de S es incorrecta."
        )
    if expected_csv is not None and abs(wr_official - expected_csv) > _CSV_WARN_TOL:
        logger.warning(
            "  %s: WRMSSE recalculado %.10f difiere del CSV de resultados "
            "%.10f (> %g).",
            model,
            wr_official,
            expected_csv,
            _CSV_WARN_TOL,
        )


def csv_wrmsse(model: str, split: str) -> float | None:
    """WRMSSE oficial del CSV de resultados para `model` (o `None` si no está)."""
    try:
        if model.startswith("lgbm_"):
            _, cfg, obj = model.split("_")
            path = (
                BASELINE_RESULTS_PATH
                if split == "val"
                else BASELINE_RESULTS_PATH.with_name("baseline_results_test.csv")
            )
            table = pd.read_csv(path)
            rows = table[
                (table["model"] == "lightgbm")
                & (table["config"] == cfg)
                & (table["objective"] == obj)
            ]
        else:
            _, cfg = model.split("_")
            path = DL_RESULTS_PATH if split == "val" else TEST_RESULTS_PATH
            table = pd.read_csv(path)
            rows = table[
                (table["model"] == "tft")
                & (table["config"] == cfg)
                & (table["seed"].astype(str) == "ensemble")
            ]
        return float(rows.iloc[0]["wrmsse"]) if len(rows) else None
    except (FileNotFoundError, KeyError, ValueError):
        return None


def make_evaluator(split: str, dev: bool) -> WrmsseEvaluator:
    """Evaluador oficial (`from_artifact`) o, en dev, uno calculado sobre FOODS_3."""
    scope = "validation" if split == "val" else "test"
    if not dev:
        return WrmsseEvaluator.from_artifact(scope=scope)
    train_end = M5_TRAIN_END if split == "val" else M5_VAL_END
    bottom = (
        load_m5_long(base_dir=M5_LONG_DEV_DIR)
        .select([*_IDENTITY_COLUMNS, "date", "sales", "sell_price"])
        .filter(pl.col("date") <= date.fromisoformat(train_end))
        .collect()
    )
    return WrmsseEvaluator(
        compute_scales(bottom, train_end=train_end),
        compute_weights(bottom, train_end=train_end),
    )


# ─── Bootstrap y figura ───────────────────────────────────────────────────────


def compare_contributions(
    label_a: str,
    label_b: str,
    contrib_a: dict[int, pl.DataFrame],
    contrib_b: dict[int, pl.DataFrame],
    n_boot: int,
    seed: int,
    **extra: str,
) -> dict:
    """Bootstrap pareado (D-25) entre dos contribuciones por serie, A = control.

    Mismo contenido que `bootstrap.compare`, pero sin pasar por archivos:
    delta = WRMSSE_B - WRMSSE_A (negativo = B mejor).
    """
    wr_a, wr_b = _wrmsse(contrib_a), _wrmsse(contrib_b)
    diffs = bootstrap.paired_differences(contrib_a, contrib_b)
    boot = bootstrap.paired_bootstrap(diffs, n_boot=n_boot, seed=seed)
    # Caso degenerado: las dos entradas son idénticas serie a serie (p. ej. `td_avg`,
    # que no depende del modelo). El bootstrap solo vería ruido de punto flotante.
    degenerate = all(np.allclose(d, 0.0, atol=1e-12) for d in diffs.values())
    if degenerate:
        boot = {**boot, "delta_obs": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        boot["p_value_one_sided"] = 1.0
    return {
        **extra,
        "a": label_a,
        "b": label_b,
        "label_a": label_a,
        "label_b": label_b,
        "wrmsse_a": wr_a,
        "wrmsse_b": wr_b,
        "delta_obs": boot["delta_obs"],
        "delta_rel_pct": 100.0 * boot["delta_obs"] / wr_a,
        "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "p_value_one_sided": boot["p_value_one_sided"],
        "cohen_dz": bootstrap.cohen_dz(contrib_a, contrib_b),
        "delta_by_level": {str(lv): float(d.sum()) for lv, d in diffs.items()},
        "degenerate": bool(degenerate),
        "significant": bool(boot["p_value_one_sided"] < BOOTSTRAP_ALPHA),
        "n_boot": boot["n_boot"],
        "seed": boot["seed"],
    }


def build_comparisons(
    contribs: dict[tuple[str, str], dict[int, pl.DataFrame]],
    models: Sequence[str],
    n_boot: int,
    seed: int,
) -> list[dict]:
    """Comparaciones de D-30: cada estrategia frente a BU y A frente a B por familia."""
    comparisons: list[dict] = []
    for model in models:
        control = contribs[(model, "bu")]
        for strategy in RECONCILIATION_STRATEGIES:
            if strategy == "bu":
                continue
            comparisons.append(
                compare_contributions(
                    f"{model}/bu",
                    f"{model}/{strategy}",
                    control,
                    contribs[(model, strategy)],
                    n_boot,
                    seed,
                    kind="strategy_vs_bu",
                    model=model,
                    strategy=strategy,
                )
            )
    for family, (model_a, model_b) in _FAMILIES.items():
        if model_a not in models or model_b not in models:
            continue
        for strategy in RECONCILIATION_STRATEGIES:
            comparisons.append(
                compare_contributions(
                    f"{model_a}/{strategy}",
                    f"{model_b}/{strategy}",
                    contribs[(model_a, strategy)],
                    contribs[(model_b, strategy)],
                    n_boot,
                    seed,
                    kind="a_vs_b",
                    family=family,
                    strategy=strategy,
                )
            )
    return comparisons


def plot_heatmap(table: pd.DataFrame, path: Path, title: str) -> Path:
    """Heatmap modelo x estrategia del WRMSSE (300 DPI); marca el mínimo por modelo."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pivot = table.pivot(index="model", columns="strategy", values="wrmsse")
    pivot = pivot.reindex(
        index=[m for m in RECONCILIATION_MODELS if m in pivot.index],
        columns=[s for s in RECONCILIATION_STRATEGIES if s in pivot.columns],
    )
    fig, ax = plt.subplots(figsize=(1.6 * pivot.shape[1] + 2, 0.9 * pivot.shape[0] + 2))
    image = ax.imshow(pivot.values, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(pivot.shape[1]), labels=list(pivot.columns))
    ax.set_yticks(range(pivot.shape[0]), labels=list(pivot.index))
    best = pivot.values.argmin(axis=1)
    mid = np.nanmean(pivot.values)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            weight = "bold" if j == best[i] else "normal"
            color = "white" if pivot.values[i, j] > mid else "black"
            ax.text(
                j,
                i,
                f"{pivot.values[i, j]:.4f}",
                ha="center",
                va="center",
                color=color,
                fontweight=weight,
                fontsize=9,
            )
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="WRMSSE")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


# ─── Orquestación ─────────────────────────────────────────────────────────────


def _select_models(models: Sequence[str] | None, split: str, dev: bool) -> list[str]:
    """Modelos a reconciliar; en dev se omiten (con aviso) los que no existen."""
    chosen = list(models) if models else list(RECONCILIATION_MODELS)
    unknown = [m for m in chosen if m not in RECONCILIATION_MODELS]
    if unknown:
        raise ReconciliationError(f"Modelos desconocidos: {unknown}.")
    present = [m for m in chosen if official_path(m, split, dev).exists()]
    for m in set(chosen) - set(present):
        if not dev:
            raise ReconciliationError(
                f"Falta el pronóstico oficial: {official_path(m, split, dev)}"
            )
        logger.warning("  Dev: no hay pronóstico de %s (se omite).", m)
    if not present:
        raise ReconciliationError("No hay ningún pronóstico oficial que reconciliar.")
    return present


def _resolve_ets(split: str, dev: bool, smoke_ok: bool) -> Path:
    path = base_ets.ets_levels_path(split, dev=dev)
    if path.exists():
        return path
    if smoke_ok:
        smoke = base_ets.ets_levels_path(split, dev=dev, smoke=True)
        if smoke.exists():
            logger.warning("  Se usa la base de humo %s.", smoke)
            return smoke
    raise ReconciliationError(
        f"Falta la base ETS {path}: ejecutar antes `make reconcile-ets"
        f"{'-test' if split == 'test' else ''}`."
    )


def run(
    split: str,
    dev: bool = False,
    force: bool = False,
    allow_test: bool = False,
    models: Sequence[str] | None = None,
    n_boot: int = BOOTSTRAP_B,
    seed: int = RANDOM_SEED,
    max_windows: int | None = None,
) -> pd.DataFrame:
    """Reconcilia los modelos oficiales y evalúa las 6 estrategias de D-30.

    Returns:
        La tabla de `results/reconciliation_{split}.csv`.

    Raises:
        ReconciliationError: centinela/`--allow-test`, artefactos ausentes, BU
            que no reproduce el oficial o estructura inconsistente.
    """
    paths = _paths(split, dev)
    check_test_guard(split, allow_test, force, sentinel=paths["csv"])
    if max_windows is not None and not dev:
        raise ReconciliationError("--max-windows es solo para humo en --dev.")
    if split == "val" and paths["csv"].exists() and not force:
        logger.info("  %s ya existe. Usar --force para recalcular.", paths["csv"])
        return pd.read_csv(paths["csv"])

    chosen = _select_models(models, split, dev)
    ets = pl.read_parquet(_resolve_ets(split, dev, smoke_ok=max_windows is not None))
    evaluator = make_evaluator(split, dev)
    t_all = time.time()

    structure: HierarchyStructure | None = None
    ets_arrays: tuple[np.ndarray, dict[int, pl.DataFrame]] | None = None
    td_avg_leaf: np.ndarray | None = None
    mints: dict[str, object] = {}
    rows: list[dict] = []
    contribs: dict[tuple[str, str], dict[int, pl.DataFrame]] = {}
    out_dir = paths["reconciled"]
    out_dir.mkdir(parents=True, exist_ok=True)

    for model in chosen:
        t_model = time.time()
        leaf = load_leaf_forecast(official_path(model, split, dev), max_windows)
        n_leaf, n_win, h = leaf.F.shape
        if structure is None:
            structure = build_structure(leaf.frame)
            if not dev and structure.n_nodes != M5_N_HIERARCHY_SERIES:
                raise ReconciliationError(
                    f"S tiene {structure.n_nodes} nodos, se esperaban "
                    f"{M5_N_HIERARCHY_SERIES}."
                )
            logger.info(
                "  S: %d nodos x %d hojas (nnz=%d); árbol estricto %d nodos.",
                structure.n_nodes,
                structure.n_leaf,
                structure.S.nnz,
                len(structure.idx_strict),
            )
        elif not leaf.frame.select(["item_id", "store_id"])[:: n_win * h].equals(
            structure.leaf.select(["item_id", "store_id"])
        ):
            raise ReconciliationError(
                f"{model}: la hoja no coincide con la del primer modelo."
            )
        A, ets_levels = ets_arrays or ets_to_arrays(ets, structure, leaf)
        if ets_arrays is None:
            ets_arrays = (A, ets_levels)
            first_origin = leaf.dates[0, 0] - np.timedelta64(1, "D")
            last_origin = leaf.dates[-1, 0] - np.timedelta64(1, "D")
            span = np.timedelta64(RECONCILIATION_TD_AVG_DAYS - 1, "D")
            y_all, days = load_leaf_sales(
                structure,
                (first_origin - span).astype("datetime64[D]").astype(date),
                last_origin.astype("datetime64[D]").astype(date),
                dev,
            )
            t0 = time.time()
            td_avg_leaf = np.empty((n_leaf, n_win, h))
            for w in range(n_win):
                origin = leaf.dates[w, 0] - np.timedelta64(1, "D")
                sel = (days >= origin - span) & (days <= origin)
                if sel.sum() != RECONCILIATION_TD_AVG_DAYS or days[sel].max() > origin:
                    raise ReconciliationError(
                        f"Historia de td_avg incompleta para el origen {origin}."
                    )
                y_hat = np.vstack([A[:, w, :], leaf.F[:, w, :]])
                td_avg_leaf[:, w, :] = reconcile_td_avg(structure, y_hat, y_all[:, sel])
            del y_all
            logger.info(
                "  td_avg (común a todos los modelos): %.1f s.", time.time() - t0
            )

        wr_official = evaluator.evaluate(leaf.frame)["wrmsse"]

        for strategy in RECONCILIATION_STRATEGIES:
            t0 = time.time()
            tensor: np.ndarray | None = None
            if strategy == "base":
                contrib = base_contributions(evaluator, leaf.frame, ets_levels)
            else:
                if strategy == "td_avg":
                    tensor = td_avg_leaf
                else:
                    tensor = np.empty_like(leaf.F)
                    for w in range(n_win):
                        y_hat = np.vstack([A[:, w, :], leaf.F[:, w, :]])
                        if strategy == "bu":
                            tensor[:, w, :] = reconcile_bu(structure, y_hat)
                        elif strategy == "td":
                            tensor[:, w, :] = reconcile_td(structure, y_hat)
                        else:
                            if strategy not in mints:
                                mints[strategy] = make_mint(
                                    structure, _MINT_METHODS[strategy], y_hat
                                )
                            tensor[:, w, :] = reconcile_mint(
                                structure, mints[strategy], y_hat
                            )
                frame = with_forecast(leaf.frame, tensor)
                contrib = evaluator.evaluate_series(frame)
                if strategy in COHERENT_STRATEGIES:
                    frame.write_parquet(
                        reconciled_path(model, strategy, split, dev),
                        compression="snappy",
                    )
                del frame
            contribs[(model, strategy)] = contrib
            wr = _wrmsse(contrib)
            if strategy == "bu":
                check_bu_integrity(
                    model,
                    wr,
                    wr_official,
                    None if (dev or max_windows) else csv_wrmsse(model, split),
                )
            seconds = time.time() - t0
            row: dict = {"model": model, "strategy": strategy, "wrmsse": wr}
            for lv, value in _wrmsse_by_level(contrib).items():
                row[f"wrmsse_L{lv}"] = value
            row["segundos"] = seconds
            rows.append(row)
            logger.info(
                "  %-15s %-9s WRMSSE=%.6f (%.1f s)", model, strategy, wr, seconds
            )
        logger.info("  %s completo en %.1f s.", model, time.time() - t_model)

    table = pd.DataFrame(rows, columns=_RESULT_COLUMNS)
    comparisons = build_comparisons(contribs, chosen, n_boot, seed)
    payload = bootstrap.build_payload(
        comparisons, "validation" if split == "val" else "test", n_boot, seed
    )
    payload.update({"dev": dev, "split": split, "models": chosen})
    paths["json"].parent.mkdir(parents=True, exist_ok=True)
    paths["json"].write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")
    plot_heatmap(
        table,
        paths["fig"],
        f"WRMSSE por modelo y estrategia ({split}{', dev' if dev else ''})",
    )
    # El centinela (CSV) se escribe al final: si algo falla antes, el test no
    # queda "consumido" sin resultados.
    paths["csv"].parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(paths["csv"], index=False)
    bootstrap._print_table(comparisons, use_labels=True)
    logger.info(
        "  ✓ Resultados en %s, %s y %s (%.1f s, commit %s).",
        paths["csv"],
        paths["json"],
        paths["fig"],
        time.time() - t_all,
        git_commit_hash(),
    )
    return table


# ─── Verificación ─────────────────────────────────────────────────────────────


def check_artifacts(
    split: str, dev: bool = False, models: Sequence[str] | None = None
) -> bool:
    """Verifica que los artefactos del split existen y son consistentes.

    No lanza: registra `✓/✗` y devuelve `False` si algo falta (para decidir el
    código de salida sin `try/except`).
    """
    paths = _paths(split, dev)
    ok = True

    def mark(cond: bool, message: str) -> None:
        nonlocal ok
        ok = ok and cond
        logger.log(
            logging.INFO if cond else logging.ERROR,
            "  %s %s",
            "✓" if cond else "✗",
            message,
        )

    chosen = list(models) if models else list(RECONCILIATION_MODELS)
    for model in chosen:
        mark(official_path(model, split, dev).exists(), f"oficial {model}")
    ets_path = base_ets.ets_levels_path(split, dev=dev)
    if ets_path.exists():
        ets = pl.read_parquet(ets_path, columns=["series_id", "origin_d"])
        n_series = ets["series_id"].n_unique()
        expected = None if dev else M5_N_HIERARCHY_SERIES - 30_490
        mark(
            expected is None or n_series == expected,
            f"base ETS {ets_path.name}: {n_series} series, "
            f"{ets['origin_d'].n_unique()} orígenes",
        )
    else:
        mark(False, f"base ETS {ets_path}")
    for model in chosen:
        for strategy in COHERENT_STRATEGIES:
            path = reconciled_path(model, strategy, split, dev)
            mark(path.exists(), f"reconciliado {path.name}")
    if paths["csv"].exists():
        table = pd.read_csv(paths["csv"])
        n_expected = len(chosen) * len(RECONCILIATION_STRATEGIES)
        mark(len(table) >= n_expected, f"{paths['csv'].name}: {len(table)} filas")
    else:
        mark(False, f"{paths['csv']}")
    mark(paths["json"].exists(), paths["json"].name)
    mark(paths["fig"].exists(), paths["fig"].name)
    return ok


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Reconciliación jerárquica (D-30): Base, BU, TD, TD_avg, MinT."
    )
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument(
        "--allow-test", action="store_true", help="exigido para --split test (D-21)"
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dev", action="store_true", help="humo sobre FOODS_3")
    parser.add_argument(
        "--models", nargs="+", default=None, choices=list(RECONCILIATION_MODELS)
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--n-boot", type=int, default=BOOTSTRAP_B)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="humo (solo --dev): nº de ventanas",
    )
    args = parser.parse_args(argv)
    try:
        if args.check_only:
            check_test_guard(args.split, args.allow_test, True)
            sys.exit(0 if check_artifacts(args.split, args.dev, args.models) else 1)
        run(
            split=args.split,
            dev=args.dev,
            force=args.force,
            allow_test=args.allow_test,
            models=args.models,
            n_boot=args.n_boot,
            seed=args.seed,
            max_windows=args.max_windows,
        )
    except (
        ReconciliationError,
        base_ets.EtsError,
        bootstrap.BootstrapError,
        FileNotFoundError,
    ) as exc:
        logger.error(str(exc))
        sys.exit(1)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La tabla del bootstrap usa ✓/✗/─, que cp1252 no cubre.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
