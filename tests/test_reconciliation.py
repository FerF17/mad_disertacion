"""
Tests de la reconciliación jerárquica (Sprint S5, D-30):
`src/reconciliation/base_ets.py` y `hierarchical_reconciliation.py`.

Todo sobre un M5 miniatura sintético (4 ítems x 3 tiendas = 12 hojas, 12
niveles), nunca sobre `data/` real. Cada test descarta una forma concreta de
equivocarse:

(a) `S` tiene la forma esperada y es coherente con `aggregate_to_levels`;
(b) BU es la identidad sobre la hoja (y reproduce el WRMSSE oficial);
(c) MinT con una base ya coherente devuelve la misma base;
(d) TD conserva el total, reparte por proporciones y no produce negativos;
(e) el recorte a 0 de la hoja mantiene la coherencia;
(f) AutoETS no ve datos posteriores al origen (anti look-ahead);
(g) el centinela de test (D-21/D-30) se niega sin `--allow-test` y si existe;
(h) el flujo completo `run` (dev, 2 ventanas) escribe los artefactos y es
    idempotente.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.evaluation import hierarchy
from src.reconciliation import base_ets
from src.reconciliation import hierarchical_reconciliation as hr

H = 28
D_START = date(2014, 1, 2)
T1 = date(2015, 1, 1)  # primer origen (364 días tras D_START)
T2 = T1 + timedelta(days=H)
_ITEMS = {
    "FOODS_1_001": ("FOODS", "FOODS_1"),
    "FOODS_2_001": ("FOODS", "FOODS_2"),
    "HOBBIES_1_001": ("HOBBIES", "HOBBIES_1"),
    "HOBBIES_1_002": ("HOBBIES", "HOBBIES_1"),
}
_STORES = {"CA_1": "CA", "CA_2": "CA", "TX_1": "TX"}


def _leaf_identity() -> pl.DataFrame:
    rows = [
        {
            "item_id": item,
            "store_id": store,
            "state_id": state,
            "cat_id": cat,
            "dept_id": dept,
        }
        for item, (cat, dept) in _ITEMS.items()
        for store, state in _STORES.items()
    ]
    return pl.DataFrame(rows)


@pytest.fixture(scope="module")
def struct() -> hr.HierarchyStructure:
    return hr.build_structure(_leaf_identity())


# ─── (a) Matriz S ─────────────────────────────────────────────────────────────


def test_s_shape_and_levels(struct):
    # 1 + 2 + 3 + 2 + 3 + 4 + 6 + 6 + 9 + 4 + 8 + 12
    assert struct.n_leaf == 12
    assert struct.n_nodes == 60
    assert struct.S.shape == (60, 12)
    assert len(struct.node_ids) == 60 and len(set(struct.node_ids)) == 60
    counts = [int((struct.node_level == lv).sum()) for lv in range(1, 13)]
    assert counts == [1, 2, 3, 2, 3, 4, 6, 6, 9, 4, 8, 12]
    # El bloque hoja es la identidad y cada hoja aparece una vez por nivel.
    bottom = struct.S[-12:].toarray()
    assert np.array_equal(bottom, np.eye(12))
    assert np.all(struct.S.sum(axis=0).A1 == 12)
    assert struct.S_strict.shape[0] == 1 + 2 + 3 + 6 + 9 + 12
    assert struct.tags["L1"].tolist() == [0]


def test_s_is_coherent_with_aggregate_to_levels(struct):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 9, size=(12, 5)).astype(float)
    leaf = struct.leaf
    days = [D_START + timedelta(days=i) for i in range(5)]
    frame = pl.concat(
        [leaf.with_columns(pl.lit(d).alias("date")) for d in days]
    ).with_columns(pl.Series("sales", np.concatenate([y[:, i] for i in range(5)])))
    levels = hierarchy.aggregate_to_levels(frame)
    agg = struct.S @ y
    index = {sid: k for k, sid in enumerate(struct.node_ids)}
    for lv, df in levels.items():
        for sid, d, v in df.iter_rows():
            assert agg[index[sid], days.index(d)] == pytest.approx(v)


def test_build_structure_rejects_missing_columns_and_duplicates():
    with pytest.raises(hr.ReconciliationError, match="Faltan columnas"):
        hr.build_structure(pl.DataFrame({"item_id": ["a"]}))
    dup = _leaf_identity().with_columns(pl.lit("CA").alias("state_id"))
    with pytest.raises(hr.ReconciliationError, match="no es único"):
        hr.build_structure(
            pl.concat([dup, dup.head(1).with_columns(pl.lit("X").alias("cat_id"))])
        )


# ─── (b) BU ───────────────────────────────────────────────────────────────────


def _coherent_base(struct, seed=1, noise=0.0):
    rng = np.random.default_rng(seed)
    leaf = rng.uniform(1.0, 9.0, size=(struct.n_leaf, H))
    y_hat = struct.S @ leaf
    if noise:
        y_hat = y_hat + rng.normal(0, noise, size=y_hat.shape)
    return leaf, y_hat


def test_bu_is_identity_on_leaf(struct):
    leaf, y_hat = _coherent_base(struct, noise=0.5)
    # Con base incoherente BU solo mira la hoja.
    y_hat[-struct.n_leaf :] = leaf
    out = hr.reconcile_bu(struct, y_hat)
    assert np.array_equal(out, leaf)


# ─── (c) MinT ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["ols", "wls_struct"])
def test_mint_keeps_coherent_base(struct, method):
    leaf, y_hat = _coherent_base(struct)
    model = hr.make_mint(struct, method, y_hat)
    out = hr.reconcile_mint(struct, model, y_hat)
    assert out.shape == leaf.shape
    np.testing.assert_allclose(out, leaf, rtol=1e-4, atol=1e-4)


def test_mint_output_is_coherent_with_incoherent_base(struct):
    _, y_hat = _coherent_base(struct, noise=1.0)
    model = hr.make_mint(struct, "wls_struct", y_hat)
    out = hr.reconcile_mint(struct, model, y_hat)
    assert np.all(out >= 0.0)
    full = struct.S @ out  # coherente por construcción
    np.testing.assert_allclose(full[-struct.n_leaf :], out)
    np.testing.assert_allclose(full[0], out.sum(axis=0))


# ─── (d) TD ───────────────────────────────────────────────────────────────────


def test_td_conserves_total_and_splits_by_proportions(struct):
    _, y_hat = _coherent_base(struct, noise=1.0)
    y_hat = np.clip(y_hat, 0.5, None)
    out = hr.reconcile_td(struct, y_hat)
    assert np.all(out >= 0.0)
    # El total de L1 se conserva.
    np.testing.assert_allclose(out.sum(axis=0), y_hat[0], rtol=1e-9)
    # Cada estado recibe exactamente la proporción de su base entre los estados.
    states = struct.tags["L2"]
    s_leaf = struct.S[states][:, :].toarray()
    state_tot = s_leaf @ out
    expected = y_hat[states] / y_hat[states].sum(axis=0) * y_hat[0]
    np.testing.assert_allclose(state_tot, expected, rtol=1e-9)


def test_td_on_coherent_base_is_identity(struct):
    leaf, y_hat = _coherent_base(struct)
    np.testing.assert_allclose(hr.reconcile_td(struct, y_hat), leaf, rtol=1e-9)


def test_td_avg_uses_average_proportions(struct):
    rng = np.random.default_rng(3)
    hist = rng.uniform(1.0, 9.0, size=(struct.n_leaf, 365))
    _, y_hat = _coherent_base(struct, noise=0.5)
    out = hr.reconcile_td_avg(struct, y_hat, hist)
    prop = np.mean(hist / hist.sum(axis=0), axis=1)
    np.testing.assert_allclose(out, prop[:, None] * y_hat[0][None, :], rtol=1e-9)
    # Las proporciones de average_proportions suman 1 -> se conserva el total.
    np.testing.assert_allclose(out.sum(axis=0), y_hat[0], rtol=1e-9)


# ─── (e) Recorte a 0 ──────────────────────────────────────────────────────────


def test_clipping_keeps_coherence(struct):
    _, y_hat = _coherent_base(struct, noise=6.0)  # ruido grande: habrá negativos
    model = hr.make_mint(struct, "ols", y_hat)
    raw = struct.S @ np.asarray(model.predict(S=struct.S, y_hat=y_hat)["mean"][-12:])
    assert raw.min() < 0.0
    out = hr.reconcile_mint(struct, model, y_hat)
    assert out.min() >= 0.0
    full = struct.S @ out
    assert full.min() >= 0.0
    np.testing.assert_allclose(full[0], out.sum(axis=0))


# ─── (f) ETS y anti look-ahead ───────────────────────────────────────────────


def _y_df(n_days=120, seed=0):
    rng = np.random.default_rng(seed)
    ds = pd.date_range("2014-01-01", periods=n_days, freq="D")
    frames = []
    for uid in ("L1/total", "L2/CA"):
        y = (
            10
            + 3 * np.sin(np.arange(n_days) * 2 * np.pi / 7)
            + rng.normal(0, 1, n_days)
        )
        frames.append(pd.DataFrame({"unique_id": uid, "ds": ds, "y": y}))
    return pd.concat(frames, ignore_index=True)


def test_forecast_origin_ignores_future_data():
    y = _y_df()
    origin = date(2014, 3, 31)
    start = date(2014, 1, 1)
    clean = base_ets.forecast_origin(y, origin, start=start)
    future = y.copy()
    future.loc[future["ds"] > pd.Timestamp(origin), "y"] = 1e6
    poisoned = base_ets.forecast_origin(future, origin, start=start)
    pd.testing.assert_frame_equal(clean, poisoned)
    assert len(clean) == 2 * H
    assert clean["ds"].min() == pd.Timestamp(origin + timedelta(days=1))
    assert clean["forecast"].min() >= 0.0


def test_forecast_origin_clips_negative_forecasts():
    ds = pd.date_range("2014-01-01", periods=90, freq="D")
    y = np.linspace(20.0, 0.0, 90)  # tendencia a la baja: ETS extrapola < 0
    df = pd.DataFrame({"unique_id": "L1/total", "ds": ds, "y": y})
    fc = base_ets.forecast_origin(df, date(2014, 3, 31), start=date(2014, 1, 1))
    assert (fc["forecast"] >= 0.0).all()


def test_assert_history_up_to_origin():
    y = _y_df()
    base_ets.assert_history_up_to_origin(y, date(2014, 4, 30))
    with pytest.raises(base_ets.EtsError, match="Look-ahead"):
        base_ets.assert_history_up_to_origin(y, date(2014, 3, 1))
    with pytest.raises(base_ets.EtsError, match="vacía"):
        base_ets.assert_history_up_to_origin(y.iloc[:0], date(2014, 3, 1))


def test_ets_paths_and_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(base_ets, "FORECASTS_DIR", tmp_path / "f")
    monkeypatch.setattr(base_ets, "_FORECASTS_DEV_DIR", tmp_path / "fd")
    assert base_ets.ets_levels_path("val") == tmp_path / "f" / "ets_levels_val.parquet"
    assert (
        base_ets.ets_levels_path("test", dev=True, smoke=True)
        == tmp_path / "fd" / "ets_levels_test_smoke.parquet"
    )
    assert len(base_ets._windows_for("val")) == 13
    assert len(base_ets._windows_for("test")) == 5
    with pytest.raises(base_ets.EtsError):
        base_ets._windows_for("otro")


def test_ets_test_split_requires_allow_test(tmp_path, monkeypatch):
    monkeypatch.setattr(base_ets, "FORECASTS_DIR", tmp_path)
    with pytest.raises(base_ets.EtsError, match="--allow-test"):
        base_ets.assert_test_allowed("test", False)
    base_ets.assert_test_allowed("test", True)
    base_ets.assert_test_allowed("val", False)
    with pytest.raises(base_ets.EtsError, match="--allow-test"):
        base_ets.run("test", dev=True)
    with pytest.raises(SystemExit) as exc:
        base_ets.main(["--split", "test"])
    assert exc.value.code == 1


def test_ets_run_is_idempotent_when_file_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(base_ets, "_FORECASTS_DEV_DIR", tmp_path)
    out = base_ets.ets_levels_path("val", dev=True)
    out.write_bytes(b"x")
    assert base_ets.run("val", dev=True) == out  # no recalcula ni lee datos
    assert out.read_bytes() == b"x"


# ─── (g) Centinela de test ────────────────────────────────────────────────────


def test_check_test_guard(tmp_path):
    sentinel = tmp_path / "reconciliation_test.csv"
    hr.check_test_guard("val", False, False, sentinel)  # val: sin restricciones
    with pytest.raises(hr.ReconciliationError, match="--allow-test"):
        hr.check_test_guard("test", False, False, sentinel)
    hr.check_test_guard("test", True, False, sentinel)  # aún no existe
    sentinel.write_text("x")
    with pytest.raises(hr.ReconciliationError, match="UNA sola vez"):
        hr.check_test_guard("test", True, False, sentinel)
    hr.check_test_guard("test", True, True, sentinel)  # --force


def test_run_refuses_test_without_allow_or_with_sentinel(tmp_path, monkeypatch):
    monkeypatch.setattr(hr, "RECONCILIATION_TEST_PATH", tmp_path / "rec_test.csv")
    with pytest.raises(hr.ReconciliationError, match="--allow-test"):
        hr.run("test")
    (tmp_path / "rec_test.csv").write_text("x")
    with pytest.raises(hr.ReconciliationError, match="UNA sola vez"):
        hr.run("test", allow_test=True)
    with pytest.raises(SystemExit) as exc:
        hr.main(["--split", "test"])
    assert exc.value.code == 1
    assert (tmp_path / "rec_test.csv").read_text() == "x"  # intacto


def test_max_windows_only_in_dev():
    with pytest.raises(hr.ReconciliationError, match="solo para humo"):
        hr.run("val", max_windows=1)


# ─── Utilidades de evaluación ─────────────────────────────────────────────────


def test_check_bu_integrity(caplog):
    hr.check_bu_integrity("m", 0.5, 0.5 + 1e-12, 0.5)
    with pytest.raises(hr.ReconciliationError, match="BU="):
        hr.check_bu_integrity("m", 0.5, 0.6)
    with caplog.at_level("WARNING"):
        hr.check_bu_integrity("m", 0.5, 0.5, 0.51)
    assert "difiere del CSV" in caplog.text


def test_csv_wrmsse(tmp_path, monkeypatch):
    base = tmp_path / "baseline_results.csv"
    pd.DataFrame(
        {
            "model": ["lightgbm", "lightgbm"],
            "config": ["A", "B"],
            "objective": ["tweedie", "tweedie"],
            "wrmsse": [0.65, 0.66],
        }
    ).to_csv(base, index=False)
    dl = tmp_path / "dl_results.csv"
    pd.DataFrame(
        {
            "model": ["tft", "tft"],
            "config": ["A", "A"],
            "seed": ["1", "ensemble"],
            "wrmsse": [0.9, 0.7],
        }
    ).to_csv(dl, index=False)
    monkeypatch.setattr(hr, "BASELINE_RESULTS_PATH", base)
    monkeypatch.setattr(hr, "DL_RESULTS_PATH", dl)
    assert hr.csv_wrmsse("lgbm_B_tweedie", "val") == pytest.approx(0.66)
    assert hr.csv_wrmsse("tft_A", "val") == pytest.approx(0.7)
    assert hr.csv_wrmsse("tft_B", "val") is None
    assert hr.csv_wrmsse("lgbm_A_tweedie", "test") is None  # sin CSV de test
    monkeypatch.setattr(hr, "TEST_RESULTS_PATH", tmp_path / "nope.csv")
    assert hr.csv_wrmsse("tft_A", "test") is None


def test_select_models(tmp_path, monkeypatch):
    monkeypatch.setattr(base_ets, "FORECASTS_DIR", tmp_path)
    monkeypatch.setattr(base_ets, "_FORECASTS_DEV_DIR", tmp_path)
    with pytest.raises(hr.ReconciliationError, match="desconocidos"):
        hr._select_models(["xx"], "val", False)
    with pytest.raises(hr.ReconciliationError, match="Falta el pronóstico"):
        hr._select_models(None, "val", False)
    with pytest.raises(hr.ReconciliationError, match="ningún"):
        hr._select_models(None, "val", True)
    (tmp_path / "tft_A_val.parquet").write_bytes(b"")
    assert hr._select_models(None, "val", True) == ["tft_A"]


def test_resolve_ets(tmp_path, monkeypatch):
    monkeypatch.setattr(base_ets, "_FORECASTS_DEV_DIR", tmp_path)
    with pytest.raises(hr.ReconciliationError, match="Falta la base ETS"):
        hr._resolve_ets("val", True, smoke_ok=True)
    smoke = base_ets.ets_levels_path("val", dev=True, smoke=True)
    smoke.write_bytes(b"")
    assert hr._resolve_ets("val", True, smoke_ok=True) == smoke
    with pytest.raises(hr.ReconciliationError):
        hr._resolve_ets("val", True, smoke_ok=False)


def _contrib(offset=0.0, n=(1, 2, 3, 2, 3, 4, 6, 6, 9, 4, 8, 12)):
    rng = np.random.default_rng(5)
    return {
        lv
        + 1: pl.DataFrame(
            {
                "series_id": [f"L{lv + 1}/s{i}" for i in range(k)],
                "weight": np.full(k, 1.0 / k),
                "rmsse": rng.uniform(0.5, 1.5, k) + offset,
            }
        )
        for lv, k in enumerate(n)
    }


def test_compare_and_build_comparisons():
    a, b = _contrib(), _contrib()
    worse = {lv: f.with_columns(pl.col("rmsse") + 0.3) for lv, f in b.items()}
    res = hr.compare_contributions("x/bu", "x/td", a, worse, 50, 42, kind="k")
    assert res["delta_obs"] == pytest.approx(0.3)
    assert res["wrmsse_b"] == pytest.approx(res["wrmsse_a"] + 0.3)
    assert res["kind"] == "k" and not res["significant"]
    same = hr.compare_contributions("x/a", "x/b", a, a, 20, 42)
    assert same["degenerate"] and same["p_value_one_sided"] == 1.0
    assert same["delta_obs"] == 0.0 and not same["significant"]
    assert not res["degenerate"]
    contribs = {
        (m, s): (a if s == "bu" else worse)
        for m in ("tft_A", "tft_B")
        for s in hr.RECONCILIATION_STRATEGIES
    }
    comps = hr.build_comparisons(contribs, ["tft_A", "tft_B"], 20, 42)
    kinds = [c["kind"] for c in comps]
    assert kinds.count("strategy_vs_bu") == 2 * 5
    assert kinds.count("a_vs_b") == 6  # solo la familia tft está completa


def test_plot_heatmap(tmp_path):
    table = pd.DataFrame(
        [
            {"model": m, "strategy": s, "wrmsse": 0.5 + 0.01 * i + 0.02 * j}
            for i, m in enumerate(hr.RECONCILIATION_MODELS)
            for j, s in enumerate(hr.RECONCILIATION_STRATEGIES)
        ]
    )
    path = hr.plot_heatmap(table, tmp_path / "x" / "h.png", "t")
    assert path.exists() and path.stat().st_size > 0


def test_with_forecast_replaces_values():
    frame = pl.DataFrame({"a": [1, 2, 3, 4], "forecast": [0.0] * 4})
    out = hr.with_forecast(frame, np.arange(4.0).reshape(2, 1, 2))
    assert out["forecast"].to_list() == [0.0, 1.0, 2.0, 3.0]


# ─── (h) Flujo completo en miniatura (dev) ────────────────────────────────────


def _write_long(base_dir: Path, struct) -> None:
    """Panel hoja sintético D_START..T2+H en el layout `year=/store_id=`."""
    rng = np.random.default_rng(11)
    days = [
        D_START + timedelta(days=i)
        for i in range((T2 + timedelta(days=H) - D_START).days + 1)
    ]
    for store in _STORES:
        leaf = struct.leaf.filter(pl.col("store_id") == store)
        frames = []
        for d in days:
            frames.append(
                leaf.with_columns(
                    pl.lit(d).alias("date"),
                    pl.Series("sales", rng.poisson(4.0, leaf.height)).cast(pl.Int16),
                    pl.lit(2.0).cast(pl.Float32).alias("sell_price"),
                )
            )
        full = pl.concat(frames)
        for year in sorted({d.year for d in days}):
            part = base_dir / f"year={year}" / f"store_id={store}"
            part.mkdir(parents=True, exist_ok=True)
            full.filter(pl.col("date").dt.year() == year).write_parquet(
                part / "part-0.parquet"
            )


def _official_frame(struct, config, scale, rng) -> pl.DataFrame:
    sales_rng = np.random.default_rng(99)  # mismo observado para todos los modelos
    parts = []
    for origin in (T1, T2):
        for k in range(1, H + 1):
            d = origin + timedelta(days=k)
            parts.append(
                struct.leaf.with_columns(
                    pl.lit(config).alias("config"),
                    pl.lit("tweedie").alias("objective"),
                    pl.lit((origin - D_START).days + 1000)
                    .cast(pl.Int32)
                    .alias("origin_d"),
                    pl.lit(d).alias("date"),
                    pl.Series("sales", sales_rng.poisson(4.0, struct.n_leaf)).cast(
                        pl.Int16
                    ),
                    pl.Series("forecast", rng.uniform(1, 7, struct.n_leaf) * scale),
                )
            )
    return pl.concat(parts)


def _ets_frame(struct, frame) -> pl.DataFrame:
    rng = np.random.default_rng(21)
    rows = []
    origins = frame.select(["origin_d", "date"]).unique().sort(["origin_d", "date"])
    for sid, lv in zip(struct.node_ids, struct.node_level):
        if lv == 12:
            continue
        for origin_d, d in origins.iter_rows():
            rows.append((int(lv), sid, origin_d, d, float(rng.uniform(2, 60)), None))
    return pl.DataFrame(
        rows,
        schema={
            "level": pl.Int8,
            "series_id": pl.String,
            "origin_d": pl.Int32,
            "date": pl.Date,
            "forecast": pl.Float64,
            "sales": pl.Float64,
        },
        orient="row",
    )


@pytest.fixture
def mini_env(tmp_path, monkeypatch, struct):
    forecasts = tmp_path / "forecasts_dev"
    forecasts.mkdir()
    long_dir = tmp_path / "m5_long_dev"
    _write_long(long_dir, struct)
    monkeypatch.setattr(base_ets, "_FORECASTS_DEV_DIR", forecasts)
    monkeypatch.setattr(hr, "M5_LONG_DEV_DIR", long_dir)
    monkeypatch.setattr(hr, "RECONCILIATION_VAL_PATH", tmp_path / "res" / "rec_val.csv")
    monkeypatch.setattr(
        hr,
        "BOOTSTRAP_RECONCILIATION_VAL_PATH",
        tmp_path / "res" / "boot_val.json",
    )
    monkeypatch.setattr(
        hr, "RECONCILIATION_HEATMAP_VAL_FIG", tmp_path / "fig" / "hm_val.png"
    )
    rng = np.random.default_rng(7)
    models = ("lgbm_A_tweedie", "lgbm_B_tweedie")
    for model, scale in zip(models, (1.0, 1.1)):
        frame = _official_frame(struct, model.split("_")[1], scale, rng)
        frame.write_parquet(forecasts / f"{model}_val.parquet")
    _ets_frame(struct, frame).write_parquet(forecasts / "ets_levels_val.parquet")
    return tmp_path, models


def test_run_end_to_end_dev(mini_env):
    tmp_path, models = mini_env
    table = hr.run("val", dev=True, models=models, n_boot=20)
    assert len(table) == 2 * len(hr.RECONCILIATION_STRATEGIES)
    assert set(table["strategy"]) == set(hr.RECONCILIATION_STRATEGIES)
    assert (table["wrmsse"] > 0).all()
    assert list(table.columns)[:3] == ["model", "strategy", "wrmsse"]
    assert "wrmsse_L12" in table.columns and "segundos" in table.columns
    # BU reproduce el oficial y L12 de `base` coincide con el de BU (misma hoja).
    bu = table[(table["model"] == models[0]) & (table["strategy"] == "bu")].iloc[0]
    base = table[(table["model"] == models[0]) & (table["strategy"] == "base")].iloc[0]
    assert base["wrmsse_L12"] == pytest.approx(bu["wrmsse_L12"])
    # td_avg es idéntico entre modelos (solo depende de la base ETS y de las ventas).
    td_avg = table[table["strategy"] == "td_avg"]["wrmsse"].to_numpy()
    assert td_avg[0] == pytest.approx(td_avg[1])
    # Artefactos: parquet reconciliado con el mismo esquema que el oficial.
    official = pl.read_parquet(
        base_ets.forecasts_dir(True) / f"{models[0]}_val.parquet"
    )
    rec = pl.read_parquet(hr.reconciled_path(models[0], "mint_ols", "val", True))
    assert rec.columns == hr._FORECAST_COLUMNS
    assert set(rec.columns) == set(official.columns) and rec.height == official.height
    assert rec["forecast"].min() >= 0.0
    assert not hr.reconciled_path(models[0], "bu", "val", True).exists()
    assert hr.check_artifacts("val", dev=True, models=models)
    assert not hr.check_artifacts("val", dev=True, models=["tft_A"])
    # Idempotencia: sin --force devuelve el CSV ya escrito.
    again = hr.run("val", dev=True, models=models)
    assert len(again) == len(table)
    # CLI --check-only.
    with pytest.raises(SystemExit) as exc:
        hr.main(["--split", "val", "--dev", "--check-only", "--models", *models])
    assert exc.value.code == 0
    import json

    payload = json.loads((tmp_path / "res" / "boot_val_dev.json").read_text("utf-8"))
    assert payload["split"] == "val" and len(payload["comparisons"]) == 2 * 5 + 6


def test_ets_to_arrays_validates_completeness(mini_env, struct):
    _, models = mini_env
    leaf = hr.load_leaf_forecast(hr.official_path(models[0], "val", True))
    ets = pl.read_parquet(base_ets.ets_levels_path("val", dev=True))
    arr, levels = hr.ets_to_arrays(ets, struct, leaf)
    assert arr.shape == (struct.n_agg, 2, H)
    assert set(levels) == set(range(1, 12))
    with pytest.raises(hr.ReconciliationError, match="incompleta"):
        hr.ets_to_arrays(ets.head(ets.height - 1), struct, leaf)
    shifted = ets.with_columns(pl.col("date") + pl.duration(days=1))
    with pytest.raises(hr.ReconciliationError, match="no coinciden"):
        hr.ets_to_arrays(shifted, struct, leaf)


def test_load_leaf_forecast_max_windows(mini_env):
    _, models = mini_env
    leaf = hr.load_leaf_forecast(hr.official_path(models[0], "val", True), 1)
    assert leaf.F.shape == (12, 1, H)
    assert leaf.origins.shape == (1,)


def test_bu_mismatch_aborts_run(mini_env, monkeypatch):
    _, models = mini_env
    monkeypatch.setattr(hr, "reconcile_bu", lambda s, y: y[-s.n_leaf :] + 1.0)
    with pytest.raises(hr.ReconciliationError, match="BU="):
        hr.run("val", dev=True, models=models[:1], n_boot=5, force=True)


# ─── ETS: agregación y orquestación (miniatura) ──────────────────────────────


def _mini_window(origin: date):
    from src.models import splits

    return splits.ForecastWindow(
        origin_d=splits.d_from_date(origin),
        origin_date=origin,
        target_start=origin + timedelta(days=1),
        target_end=origin + timedelta(days=H),
    )


def test_aggregate_sales_levels(mini_env, struct, monkeypatch):
    tmp_path, _ = mini_env
    monkeypatch.setattr(base_ets, "M5_LONG_DEV_DIR", tmp_path / "m5_long_dev")
    frame = base_ets.aggregate_sales_levels(D_START, T1, dev=True)
    assert frame["unique_id"].nunique() == struct.n_agg  # L1–L11
    assert frame["ds"].min() == pd.Timestamp(D_START)
    assert frame["ds"].max() == pd.Timestamp(T1)
    leaf = (
        pl.read_parquet(
            list((tmp_path / "m5_long_dev").glob("year=*/store_id=*/*.parquet"))
        )
        .filter(pl.col("date") == D_START)["sales"]
        .sum()
    )
    total = frame[
        (frame["unique_id"] == "L1/total") & (frame["ds"] == pd.Timestamp(D_START))
    ]
    assert total["y"].item() == pytest.approx(float(leaf))
    with pytest.raises(base_ets.EtsError, match="No hay particiones"):
        monkeypatch.setattr(base_ets, "M5_LONG_DEV_DIR", tmp_path / "vacio")
        base_ets.aggregate_sales_levels(D_START, T1, dev=True)


def test_ets_run_end_to_end_mini(mini_env, struct, monkeypatch):
    tmp_path, _ = mini_env
    monkeypatch.setattr(base_ets, "M5_LONG_DEV_DIR", tmp_path / "m5_long_dev")
    monkeypatch.setattr(base_ets, "MODEL_TRAIN_START_EFFECTIVE", D_START.isoformat())
    monkeypatch.setattr(base_ets, "_windows_for", lambda split: [_mini_window(T1)])
    out = base_ets.ets_levels_path("val", dev=True)
    out.unlink()  # el fixture trae una base sintética; aquí se genera con AutoETS
    base_ets.run("val", dev=True, force=True, max_series=5)
    smoke = base_ets.ets_levels_path("val", dev=True, smoke=True)
    assert smoke.exists() and not out.exists()  # el humo nunca usa el nombre canónico
    assert pl.read_parquet(smoke)["series_id"].n_unique() == 5

    base_ets.main(["--split", "val", "--dev", "--force"])
    assert out.exists()
    ets = pl.read_parquet(out)
    assert tuple(ets.columns) == base_ets.ETS_COLUMNS
    assert ets["series_id"].n_unique() == struct.n_agg
    assert ets["level"].min() == 1 and ets["level"].max() == 11
    assert ets.height == struct.n_agg * H
    assert ets["forecast"].min() >= 0.0
    assert ets["date"].min() == T1 + timedelta(days=1)
    assert not base_ets._parts_dir("val", True).exists()  # parciales borrados
