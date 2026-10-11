"""
Tests de `src/evaluation/macro_shift.py` (diagnóstico H-22).

Todo sintético y pequeño: no dependen de los pronósticos reales.
"""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.evaluation.macro_shift import (
    ALL_WINDOWS,
    MacroShiftError,
    bias_by_level,
    macro_period_stats,
    n_columns_outside,
    rank_shifted,
)

PERIODS = {
    "train": ("2020-01-01", "2020-01-10"),
    "val": ("2020-01-11", "2020-01-15"),
}


def _daily() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", "2020-01-15")
    return pd.DataFrame(
        {
            "date": dates,
            # train: 0..9; val: 5..9 (dentro del rango)
            "inside": list(range(10)) + [5, 6, 7, 8, 9],
            # val: 20..24 (fuera de [0, 9] y muy desplazada)
            "outside": list(range(10)) + [20, 21, 22, 23, 24],
            "const": [1.0] * 15,
        }
    )


def test_period_stats_percentile_and_outside():
    stats = macro_period_stats(_daily(), ["inside", "outside"], PERIODS)
    val_in = stats[(stats.column == "inside") & (stats.period == "val")].iloc[0]
    val_out = stats[(stats.column == "outside") & (stats.period == "val")].iloc[0]
    assert val_in["frac_outside_train"] == 0.0
    assert val_out["frac_outside_train"] == 1.0
    assert val_in["mean"] == 7.0
    # media 7 -> 8 de 10 días de train son <= 7
    assert val_in["mean_pctile_in_train"] == pytest.approx(80.0)
    assert val_out["mean_pctile_in_train"] == pytest.approx(100.0)
    # train 0..9: media 4,5, desv (ddof=0) = sqrt(8,25)
    assert val_out["z_mean_vs_train"] == pytest.approx((22 - 4.5) / np.sqrt(8.25))
    assert n_columns_outside(stats, "val") == 1


def test_period_stats_constant_column_gives_nan_z_and_rank():
    stats = macro_period_stats(_daily(), ["inside", "outside", "const"], PERIODS)
    const = stats[(stats.column == "const") & (stats.period == "val")].iloc[0]
    assert np.isnan(const["z_mean_vs_train"])
    top = rank_shifted(stats, "val", top_n=2)
    assert list(top["column"]) == ["outside", "inside"]


def test_period_stats_empty_period_raises():
    with pytest.raises(MacroShiftError):
        macro_period_stats(
            _daily(),
            ["inside"],
            {"train": PERIODS["train"], "val": ("2030-01-01", "2030-01-02")},
        )


def _stub_evaluator(series: list[str]) -> SimpleNamespace:
    sw = pl.DataFrame({"series_id": series, "scale": [4.0] * len(series), "n_obs": 10})
    w = pl.DataFrame({"series_id": series, "weight": [1.0 / len(series)] * len(series)})
    return SimpleNamespace(scales={1: sw}, weights={1: w})


def _levels(err_a: list[float], err_b: list[float]):
    days = [date(2020, 1, 1) + timedelta(days=i) for i in range(len(err_a))]
    rows = [("a", d, e) for d, e in zip(days, err_a)]
    rows += [("b", d, e) for d, e in zip(days, err_b)]
    err = pl.DataFrame(rows, schema=["series_id", "date", "err"], orient="row")
    true = err.select("series_id", "date", pl.lit(10.0).alias("sales"))
    return err, true


def test_bias_decomposition_constant_error_is_all_bias():
    err, true = _levels([2.0] * 4, [-2.0] * 4)
    table = bias_by_level({1: err}, {1: true}, _stub_evaluator(["a", "b"]))
    row = table.iloc[0]
    assert row["window"] == ALL_WINDOWS
    assert row["bias_mean"] == pytest.approx(0.0)  # +2 y -2 se cancelan en la media
    assert row["bias2_mse_share"] == pytest.approx(1.0)  # pero todo el MSE es sesgo
    assert row["bias2_mse_share_w"] == pytest.approx(1.0)
    assert row["frac_pos_bias"] == pytest.approx(0.5)
    assert row["mean_actual"] == 10.0


def test_bias_decomposition_zero_mean_error_has_no_bias():
    err, true = _levels([1.0, -1.0, 1.0, -1.0], [3.0, 3.0, 3.0, 3.0])
    table = bias_by_level({1: err}, {1: true}, _stub_evaluator(["a", "b"]))
    row = table.iloc[0]
    # a: bias 0, MSE 1; b: bias 3, MSE 9 -> share = 9 / 10
    assert row["bias2_mse_share"] == pytest.approx(0.9)
    assert row["bias_mean"] == pytest.approx(1.5)
    assert row["bias_rel"] == pytest.approx(0.15)
    # escala 4 -> sqrt = 2; pesos 0,5: media de (0 + 1,5) = 0,75
    assert row["bias_scaled_w"] == pytest.approx(0.75)


def test_bias_by_window_rows():
    err, true = _levels([1.0, 1.0, -1.0, -1.0], [1.0, 1.0, -1.0, -1.0])
    days = sorted(err["date"].unique().to_list())
    windows = pl.DataFrame({"date": days, "window": ["w1", "w1", "w2", "w2"]})
    table = bias_by_level({1: err}, {1: true}, _stub_evaluator(["a", "b"]), windows)
    by = table.set_index("window")
    assert set(by.index) == {ALL_WINDOWS, "w1", "w2"}
    assert by.loc[ALL_WINDOWS, "bias_mean"] == pytest.approx(0.0)
    assert by.loc["w1", "bias_mean"] == pytest.approx(1.0)
    assert by.loc["w2", "bias_mean"] == pytest.approx(-1.0)
    assert by.loc["w1", "bias2_mse_share"] == pytest.approx(1.0)


def test_bias_missing_window_raises():
    err, true = _levels([1.0, 1.0], [1.0, 1.0])
    windows = pl.DataFrame({"date": [date(2020, 1, 1)], "window": ["w1"]})
    with pytest.raises(MacroShiftError):
        bias_by_level({1: err}, {1: true}, _stub_evaluator(["a", "b"]), windows)
