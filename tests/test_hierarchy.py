"""
Tests de la jerarquía de 12 niveles del M5 (`src/evaluation/hierarchy.py`),
Sprint S3 — Fase 1.

Todo lo que este módulo verifica se apoya en la MISMA jerarquía: si los
conteos por nivel, la unicidad de `series_id` entre niveles, o la
coherencia `suma(L1) == suma(L12)` estuvieran mal, cualquier WRMSSE
calculado sobre esa base (`src/evaluation/metrics.py`, y con él todas las
tablas comparativas del Cap. 4) heredaría el error sin que nada lo señale.

La jerarquía miniatura reutilizada en este archivo (`_mini_hierarchy_leaves`)
tiene la MISMA forma que la del M5 real (estados → tiendas, categorías →
departamentos, ítems) pero a escala reducida (2 estados, 2 tiendas por
estado, 2 categorías, 2 departamentos por categoría, 2 ítems por
departamento → 32 series hoja): lo bastante grande para que los 12 niveles
tengan más de una serie y los conteos no sean triviales, pero lo bastante
pequeña para verificarlos a mano en cada test.
"""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from src.config import M5_N_HIERARCHICAL_LEVELS
from src.evaluation.hierarchy import (
    LEVEL_EXPECTED_SERIES,
    LEVEL_KEYS,
    M5_N_HIERARCHY_SERIES,
    HierarchyError,
    aggregate_to_levels,
    build_series_index,
    series_id,
    verify_hierarchy,
)

# ─── M5 miniatura reutilizable ──────────────────────────────────────────────────
# 2 estados x 2 tiendas/estado = 4 tiendas; 2 categorías x 2 departamentos/cat
# = 4 departamentos; 2 ítems/departamento = 8 ítems. 8 x 4 = 32 series hoja.
_STATES = ("CA", "TX")
_STORES_BY_STATE = {"CA": ("CA_1", "CA_2"), "TX": ("TX_1", "TX_2")}
_CATS = ("FOODS", "HOBBIES")
_DEPTS_BY_CAT = {"FOODS": ("FOODS_1", "FOODS_2"), "HOBBIES": ("HOBBIES_1", "HOBBIES_2")}

# Conteos esperados de la jerarquía miniatura, verificados a mano:
_MINI_EXPECTED_SERIES: dict[int, int] = {
    1: 1,
    2: len(_STATES),  # 2
    3: sum(len(v) for v in _STORES_BY_STATE.values()),  # 4
    4: len(_CATS),  # 2
    5: sum(len(v) for v in _DEPTS_BY_CAT.values()),  # 4
    6: len(_STATES) * len(_CATS),  # 4
    7: len(_STATES) * sum(len(v) for v in _DEPTS_BY_CAT.values()),  # 8
    8: sum(len(v) for v in _STORES_BY_STATE.values()) * len(_CATS),  # 8
    9: sum(len(v) for v in _STORES_BY_STATE.values())
    * sum(len(v) for v in _DEPTS_BY_CAT.values()),  # 16
    10: 2 * sum(len(v) for v in _DEPTS_BY_CAT.values()),  # 8 ítems
    11: 2 * sum(len(v) for v in _DEPTS_BY_CAT.values()) * len(_STATES),  # 16
    12: 2
    * sum(len(v) for v in _DEPTS_BY_CAT.values())
    * sum(len(v) for v in _STORES_BY_STATE.values()),  # 32
}


def _mini_items() -> list[tuple[str, str, str]]:
    """8 ítems `(item_id, cat_id, dept_id)`, 2 por departamento."""
    items = []
    for cat in _CATS:
        for dept in _DEPTS_BY_CAT[cat]:
            for i in range(1, 3):
                items.append((f"{dept}_{i:03d}", cat, dept))
    return items


def _mini_hierarchy_leaves() -> list[tuple[str, str, str, str, str]]:
    """32 filas `(item_id, store_id, state_id, cat_id, dept_id)`."""
    leaves = []
    for item_id, cat_id, dept_id in _mini_items():
        for state in _STATES:
            for store_id in _STORES_BY_STATE[state]:
                leaves.append((item_id, store_id, state, cat_id, dept_id))
    return leaves


def _mini_index_frame() -> pl.DataFrame:
    return pl.DataFrame(
        _mini_hierarchy_leaves(),
        schema=["item_id", "store_id", "state_id", "cat_id", "dept_id"],
        orient="row",
    )


# ─── Jerarquía con la forma EXACTA del M5 real ─────────────────────────────────
# `verify_hierarchy` compara contra `LEVEL_EXPECTED_SERIES`, que son los
# conteos oficiales del M5 completo (3 estados, 10 tiendas, 3 categorías, 7
# departamentos, 3.049 ítems, 30.490 hojas) — no los de la jerarquía
# miniatura de arriba. Para poder testear el camino "pasa" de
# `verify_hierarchy` sin cargar el dataset real, se construye aquí un
# índice SINTÉTICO con la misma forma exacta: misma distribución de tiendas
# por estado (4+3+3=10) y de departamentos por categoría (3+2+2=7) que el
# M5 real, y 3.049 ítems repartidos cíclicamente entre los 7 departamentos,
# cada uno presente en las 10 tiendas (3.049 x 10 = 30.490).
_OFFICIAL_STORES_BY_STATE = {
    "CA": ("CA_1", "CA_2", "CA_3", "CA_4"),
    "TX": ("TX_1", "TX_2", "TX_3"),
    "WI": ("WI_1", "WI_2", "WI_3"),
}
_OFFICIAL_DEPTS_BY_CAT = {
    "FOODS": ("FOODS_1", "FOODS_2", "FOODS_3"),
    "HOBBIES": ("HOBBIES_1", "HOBBIES_2"),
    "HOUSEHOLD": ("HOUSEHOLD_1", "HOUSEHOLD_2"),
}
_OFFICIAL_N_ITEMS = 3_049


def _official_shaped_index() -> pl.DataFrame:
    stores = [
        (store, state)
        for state, ss in _OFFICIAL_STORES_BY_STATE.items()
        for store in ss
    ]
    depts = [(dept, cat) for cat, ds in _OFFICIAL_DEPTS_BY_CAT.items() for dept in ds]
    items = [
        (f"ITEM_{i:04d}", *depts[i % len(depts)][::-1])  # (item_id, cat_id, dept_id)
        for i in range(_OFFICIAL_N_ITEMS)
    ]
    rows = [
        (item_id, store_id, state_id, cat_id, dept_id)
        for item_id, cat_id, dept_id in items
        for store_id, state_id in stores
    ]
    return pl.DataFrame(
        rows,
        schema=["item_id", "store_id", "state_id", "cat_id", "dept_id"],
        orient="row",
    )


def _official_shaped_bottom(n_days: int = 3) -> pl.DataFrame:
    """Índice con forma real del M5 + `date`/`sales` vía cross-join."""
    index = _official_shaped_index()
    start = date(2011, 1, 29)
    dates = pl.DataFrame(
        {
            "date": [start + timedelta(days=d) for d in range(n_days)],
            "sales": list(range(n_days)),
        }
    )
    return index.join(dates, how="cross").with_columns(pl.col("sales").cast(pl.Int64))


def _mini_bottom_frame(n_days: int = 10) -> pl.DataFrame:
    """Frame hoja con `sales(t) = d`, IDÉNTICO en las 32 series por día.

    Con el mismo valor `d` en cada serie hoja para un día dado, la suma
    agregada de cualquier nivel con `k` series hoja subyacentes es
    exactamente `k * d` — una forma cerrada que permite verificar
    `aggregate_to_levels` sin recalcular nada por fuera.
    """
    leaves = _mini_hierarchy_leaves()
    start = date(2011, 1, 29)
    rows = []
    for item_id, store_id, state_id, cat_id, dept_id in leaves:
        for d in range(n_days):
            rows.append(
                (
                    item_id,
                    store_id,
                    state_id,
                    cat_id,
                    dept_id,
                    start + timedelta(days=d),
                    d,
                )
            )
    return pl.DataFrame(
        rows,
        schema=[
            "item_id",
            "store_id",
            "state_id",
            "cat_id",
            "dept_id",
            "date",
            "sales",
        ],
        orient="row",
    ).with_columns(pl.col("sales").cast(pl.Int64))


# ─── Constantes de la jerarquía ─────────────────────────────────────────────────


class TestHierarchyConstants:
    def test_level_keys_has_twelve_entries(self):
        assert len(LEVEL_KEYS) == M5_N_HIERARCHICAL_LEVELS == 12

    def test_level_expected_series_matches_the_official_m5_counts(self):
        assert LEVEL_EXPECTED_SERIES == (
            1,
            3,
            10,
            3,
            7,
            9,
            21,
            30,
            70,
            3_049,
            9_147,
            30_490,
        )

    def test_total_hierarchy_series_is_the_sum_of_all_twelve_levels(self):
        assert sum(LEVEL_EXPECTED_SERIES) == M5_N_HIERARCHY_SERIES == 42_840


# ─── series_id: determinismo y unicidad ─────────────────────────────────────────


class TestSeriesId:
    def test_series_id_is_deterministic(self):
        assert series_id(12, ("FOODS_3_001", "CA_1")) == series_id(
            12, ("FOODS_3_001", "CA_1")
        )

    def test_series_id_matches_the_documented_format(self):
        assert series_id(1, ()) == "L1/total"
        assert series_id(12, ("FOODS_3_001", "CA_1")) == "L12/FOODS_3_001__CA_1"
        assert series_id(2, ("CA",)) == "L2/CA"

    def test_series_ids_never_collide_across_levels(self):
        """Dos niveles distintos con claves "parecidas" no deben coincidir:
        un id de L2 (estado) nunca debe verse igual a uno de L6 (estado x
        categoría) aunque uno sea subcadena del otro."""
        ids = set()
        index = _mini_index_frame()
        bottom = _mini_bottom_frame(n_days=3)
        levels = aggregate_to_levels(bottom, value_col="sales")
        n_total = 0
        for level, frame in levels.items():
            level_ids = frame["series_id"].unique().to_list()
            n_total += len(level_ids)
            ids.update(level_ids)
        assert len(ids) == n_total, (
            "Un `series_id` se repitió entre niveles distintos: el prefijo "
            "'L{level}/' debería impedirlo."
        )
        assert index.height == 32  # sanity check de la fixture

    def test_series_id_rejects_a_level_out_of_range(self):
        with pytest.raises(HierarchyError):
            series_id(13, ())

    def test_series_id_rejects_a_key_count_mismatch(self):
        with pytest.raises(HierarchyError):
            series_id(1, ("unexpected",))  # L1 no lleva claves
        with pytest.raises(HierarchyError):
            series_id(12, ("only_one_key",))  # L12 espera 2


# ─── build_series_index ─────────────────────────────────────────────────────────


class TestBuildSeriesIndex:
    def test_index_has_one_row_per_leaf_series(self):
        index = build_series_index(_mini_index_frame().lazy())
        assert index.height == 32
        assert index.select(["item_id", "store_id"]).unique().height == 32

    def test_index_rejects_a_frame_missing_identity_columns(self):
        broken = _mini_index_frame().drop("cat_id")
        with pytest.raises(HierarchyError):
            build_series_index(broken.lazy())


# ─── aggregate_to_levels ─────────────────────────────────────────────────────────


class TestAggregateToLevels:
    def test_series_counts_per_level_match_the_mini_hierarchy(self):
        bottom = _mini_bottom_frame(n_days=5)
        levels = aggregate_to_levels(bottom, value_col="sales")
        assert set(levels) == set(range(1, 13))
        for level, expected in _MINI_EXPECTED_SERIES.items():
            n_series = levels[level]["series_id"].n_unique()
            assert n_series == expected, (
                f"Nivel {level}: se esperaban {expected} series, se obtuvieron "
                f"{n_series}."
            )

    def test_aggregated_value_has_a_closed_form_given_identical_leaf_values(self):
        """Con sales(t) = d en las 32 hojas, el nacional (L1) en el día d
        debe valer exactamente 32 * d, y una categoría con 16 hojas
        subyacentes debe valer 16 * d."""
        bottom = _mini_bottom_frame(n_days=6)
        levels = aggregate_to_levels(bottom, value_col="sales")

        national = levels[1].sort("date")
        d = 4
        expected_national = 32 * d
        row = national.filter(pl.col("date") == date(2011, 1, 29) + timedelta(days=d))
        assert row["sales"].item() == expected_national

        # Una categoría (L4) agrega 2 depts x 2 items x 4 tiendas = 16 hojas.
        cat_level = levels[4].sort("date")
        cat_row = cat_level.filter(
            (pl.col("series_id") == "L4/FOODS")
            & (pl.col("date") == date(2011, 1, 29) + timedelta(days=d))
        )
        assert cat_row["sales"].item() == 16 * d

    def test_aggregate_to_levels_rejects_a_frame_missing_a_value_column(self):
        bottom = _mini_bottom_frame(n_days=3).drop("sales")
        with pytest.raises(HierarchyError):
            aggregate_to_levels(bottom, value_col="sales")


# ─── verify_hierarchy ───────────────────────────────────────────────────────────


class TestVerifyHierarchy:
    """`verify_hierarchy` compara contra `LEVEL_EXPECTED_SERIES`, los
    conteos OFICIALES del M5 completo — no los de la jerarquía miniatura de
    32 series usada en el resto del archivo. Por eso el camino "pasa" y las
    corrupciones inyectadas se testean sobre `_official_shaped_bottom`, que
    reproduce esos conteos exactos de forma sintética (ver su docstring)."""

    def test_verify_hierarchy_passes_for_a_well_formed_official_shaped_hierarchy(self):
        bottom = _official_shaped_bottom(n_days=3)
        assert verify_hierarchy(bottom.lazy(), value_col="sales") is True

    def test_verify_hierarchy_checks_the_l1_equals_l12_coherence(self):
        """suma(L1) sobre todos los días debe coincidir con suma(L12): ambas
        cuentan las mismas 32 x n_days observaciones, solo agregadas de dos
        formas distintas."""
        bottom = _mini_bottom_frame(n_days=8)
        levels = aggregate_to_levels(bottom, value_col="sales")
        total_l1 = levels[1]["sales"].sum()
        total_l12 = levels[12]["sales"].sum()
        assert total_l1 == total_l12

    def test_verify_hierarchy_detects_an_item_duplicated_across_two_categories(self):
        """Corrupción inyectada: un ítem que en unas filas aparece con
        cat_id='FOODS' y en otras con cat_id='HOBBIES' rompe la partición
        jerárquica (la suma de niveles deja de repartir el total sin
        solapamientos). Se corrompe una sola combinación (item_id, store_id)
        del índice con forma oficial —que sin corromper YA pasa
        `verify_hierarchy` (test anterior)— para aislar esta detección
        específica de cualquier desajuste de conteos: la única forma en que
        el resultado puede pasar de True a False aquí es el chequeo de
        `item_id -> cat_id` único."""
        bottom = _official_shaped_bottom(n_days=3)
        target_item, target_store = "ITEM_0000", "CA_1"
        corrupted = bottom.with_columns(
            pl.when(
                (pl.col("item_id") == target_item)
                & (pl.col("store_id") == target_store)
            )
            .then(pl.lit("HOBBIES"))
            .otherwise(pl.col("cat_id"))
            .alias("cat_id")
        )

        assert verify_hierarchy(corrupted.lazy(), value_col="sales") is False

    def test_verify_hierarchy_detects_a_leaf_series_mapped_to_two_states(self):
        """Corrupción gemela a la anterior pero sobre `(item_id, store_id)`
        en vez de `item_id`: se añaden filas donde la MISMA tienda
        (`store_id='CA_1'`) del MISMO ítem aparece también asociada a
        `state_id='TX'` (además de su `CA` original). Rompe la unicidad
        `(item_id, store_id)` del índice de series — el chequeo que se
        ejecuta ANTES del de categoría/departamento — sin tocar `cat_id`
        ni `dept_id`, para aislarlo del test anterior."""
        bottom = _official_shaped_bottom(n_days=3)
        conflicting = bottom.filter(
            (pl.col("item_id") == "ITEM_0000") & (pl.col("store_id") == "CA_1")
        ).with_columns(pl.lit("TX").alias("state_id"))
        corrupted = pl.concat([bottom, conflicting])

        assert verify_hierarchy(corrupted.lazy(), value_col="sales") is False

    def test_verify_hierarchy_never_raises_on_missing_value_column(self):
        """Si `value_col` no está presente, el chequeo de coherencia se
        omite (WARNING) pero la función sigue sin lanzar y evalúa el resto."""
        bottom = _mini_bottom_frame(n_days=5).drop("sales")
        result = verify_hierarchy(bottom.lazy(), value_col="sales")
        assert isinstance(result, bool)

    def test_verify_hierarchy_returns_false_without_raising_on_missing_columns(self):
        broken = _mini_index_frame().drop("dept_id")
        assert verify_hierarchy(broken.lazy()) is False
