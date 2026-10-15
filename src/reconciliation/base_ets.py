"""
Pronósticos base de los niveles agregados L1–L11 con AutoETS (Sprint S5, D-30).

`WrmsseEvaluator.evaluate` agrega la hoja (L12) a los 12 niveles, así que todos
los WRMSSE de S3/S4 son bottom-up por construcción. Para que top-down y MinT
signifiquen algo hacen falta pronósticos base PROPIOS en los nodos agregados.
Este módulo los genera: `AutoETS(season_length=7)` de `statsforecast`, uno por
serie agregada (12.350 series en el M5 completo: 42.840 - 30.490) y por origen
de pronóstico.

Diseño (D-30, punto 1)
----------------------
- Las ventas hoja se agregan a L1–L11 con `hierarchy.aggregate_to_levels`,
  tienda a tienda (la suma es aditiva entre tiendas), para no materializar el
  panel completo con columnas de texto en memoria.
- En cada origen T de las 13 ventanas de validación (o las 5 de test) se
  reajusta AutoETS sobre `[MODEL_TRAIN_START_EFFECTIVE, T]` (D-16), h = 28, y
  los valores negativos se recortan a 0.
- **Sin macro**: las mismas bases sirven a la Config. A y a la B, así que la
  diferencia entre A y B entra solo por la hoja.
- Anti look-ahead: `assert_history_up_to_origin` comprueba sobre el DATO que
  la historia ajustada no pasa de T (la garantía se verifica, no se supone).

Salida
------
`{forecasts}/ets_levels_{split}.parquet` (en `--dev`, `forecasts_dev/`) con
columnas `level` (Int8), `series_id`, `origin_d` (Int32), `date` (Date),
`forecast` (Float64) y `sales` (observado agregado, Float64). Es idempotente:
si existe se omite salvo `--force`. Cada origen se guarda además en un parcial
(`ets_levels_{split}_parts/`) para poder reanudar un run largo; los parciales
se borran al ensamblar el archivo final. Los runs acotados (`--max-series`,
`--max-origins`) escriben en `ets_levels_{split}_smoke.parquet`, que el
reconciliador nunca lee.

Test 2016 (D-21): `--split test` exige `--allow-test`. Este módulo solo
GENERA bases (no evalúa nada contra el observado), pero se mantiene explícito.

Uso:
    python -m src.reconciliation.base_ets --split val [--dev] [--force]
        [--n-jobs 16] [--max-series N] [--max-origins N]
    python -m src.reconciliation.base_ets --split test --allow-test
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import polars as pl

from src.config import (
    FORECASTS_DIR,
    M5_FORECAST_HORIZON,
    M5_LONG_DEV_DIR,
    M5_LONG_DIR,
    M5_N_HIERARCHICAL_LEVELS,
    MODEL_TRAIN_START_EFFECTIVE,
    RECONCILIATION_ETS_SEASON_LENGTH,
)
from src.data.etl_m5 import load_m5_long
from src.evaluation.hierarchy import (
    _IDENTITY_COLUMNS,
    aggregate_to_levels,
)
from src.models import splits

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

_FORECASTS_DEV_DIR: Path = FORECASTS_DIR.parent / "forecasts_dev"
_LEVEL_RE = re.compile(r"^L(\d+)/")
# Niveles que se pronostican con ETS: todos menos la hoja.
ETS_LEVELS: tuple[int, ...] = tuple(range(1, M5_N_HIERARCHICAL_LEVELS))
ETS_COLUMNS: tuple[str, ...] = (
    "level",
    "series_id",
    "origin_d",
    "date",
    "forecast",
    "sales",
)


class EtsError(RuntimeError):
    """Violación del centinela de test, fuga de historia o datos incompletos."""


# ─── Rutas y guardas ───────────────────────────────────────────────────────────


def forecasts_dir(dev: bool = False) -> Path:
    """Directorio de pronósticos: `forecasts/` o `forecasts_dev/` en dev (H-18)."""
    return _FORECASTS_DEV_DIR if dev else FORECASTS_DIR


def ets_levels_path(split: str, dev: bool = False, smoke: bool = False) -> Path:
    """Ruta de `ets_levels_{split}.parquet` (con sufijo `_smoke` en runs acotados)."""
    suffix = "_smoke" if smoke else ""
    return forecasts_dir(dev) / f"ets_levels_{split}{suffix}.parquet"


def _parts_dir(split: str, dev: bool) -> Path:
    return forecasts_dir(dev) / f"ets_levels_{split}_parts"


def _windows_for(split: str) -> list[splits.ForecastWindow]:
    if split == "val":
        return splits.validation_windows()
    if split == "test":
        return splits.test_windows()
    raise EtsError(f"split={split!r} desconocido: usar 'val' o 'test'.")


def assert_test_allowed(split: str, allow_test: bool) -> None:
    """Se niega a tocar el test 2016 sin `--allow-test` (D-21)."""
    if split == "test" and not allow_test:
        raise EtsError(
            "El split 'test' (2016) exige --allow-test explícito (D-21/D-30)."
        )


def assert_history_up_to_origin(history: pd.DataFrame, origin: date) -> None:
    """Verifica que la historia de ajuste no pasa de `origin` (anti look-ahead).

    Args:
        history: frame con columna `ds` (fecha) usado para ajustar AutoETS.
        origin: último día observado permitido (inclusive).

    Raises:
        EtsError: si `ds` alcanza una fecha posterior a `origin` o si la
            historia está vacía.
    """
    if len(history) == 0:
        raise EtsError(f"Historia vacía para el origen {origin}.")
    last = pd.Timestamp(history["ds"].max()).date()
    if last > origin:
        raise EtsError(
            f"Look-ahead: la historia llega a {last}, posterior al origen {origin}."
        )


# ─── Agregación de ventas a L1–L11 ─────────────────────────────────────────────


def _store_ids(base_dir: Path) -> list[str]:
    return sorted({p.name.split("=", 1)[1] for p in base_dir.glob("year=*/store_id=*")})


def aggregate_sales_levels(start: date, end: date, dev: bool = False) -> pd.DataFrame:
    """Ventas agregadas a L1–L11 en `[start, end]`, en formato largo de statsforecast.

    Agrega tienda a tienda con `aggregate_to_levels` y suma entre tiendas (la
    agregación es aditiva), de modo que nunca se materializa el panel
    completo.

    Returns:
        `DataFrame` pandas ordenado por `(unique_id, ds)` con `unique_id`
        (= `series_id` de la jerarquía), `ds` (datetime64) e `y` (float64).

    Raises:
        EtsError: si no hay particiones o el panel resulta irregular.
    """
    base_dir = M5_LONG_DEV_DIR if dev else M5_LONG_DIR
    stores = _store_ids(base_dir)
    if not stores:
        raise EtsError(f"No hay particiones en {base_dir}: ¿se ejecutó `make etl-m5`?")
    years = list(range(start.year, end.year + 1))
    parts: list[pl.DataFrame] = []
    for store in stores:
        bottom = (
            load_m5_long(years=years, stores=[store], base_dir=base_dir)
            .select([*_IDENTITY_COLUMNS, "date", "sales"])
            .filter((pl.col("date") >= start) & (pl.col("date") <= end))
            .collect()
        )
        levels = aggregate_to_levels(bottom, value_col="sales")
        parts.extend(levels[lv] for lv in ETS_LEVELS)
    merged = (
        pl.concat(parts)
        .group_by(["series_id", "date"])
        .agg(pl.col("sales").cast(pl.Float64).sum().alias("y"))
        .sort(["series_id", "date"])
    )
    frame = merged.rename({"series_id": "unique_id", "date": "ds"}).to_pandas()
    frame["ds"] = pd.to_datetime(frame["ds"])
    counts = frame.groupby("unique_id")["ds"].count()
    if counts.nunique() != 1:
        raise EtsError("Las series agregadas no cubren el mismo número de días.")
    logger.info(
        "  Ventas agregadas L1–L11: %d series x %d días (%s..%s).",
        counts.size,
        int(counts.iloc[0]),
        start,
        end,
    )
    return frame


# ─── AutoETS por origen ────────────────────────────────────────────────────────


def forecast_origin(
    y_df: pd.DataFrame,
    origin: date,
    horizon: int = M5_FORECAST_HORIZON,
    n_jobs: int = 1,
    season_length: int = RECONCILIATION_ETS_SEASON_LENGTH,
    start: date | None = None,
) -> pd.DataFrame:
    """Ajusta AutoETS sobre `[start, origin]` y pronostica `horizon` días.

    Args:
        y_df: ventas agregadas (`unique_id`, `ds`, `y`), posiblemente con
            fechas posteriores a `origin`: se recortan aquí.
        origin: origen T (último día observado).
        horizon: horizonte h (28).
        n_jobs: procesos de statsforecast.
        season_length: periodo estacional (7).
        start: primer día de la historia (por defecto
            `MODEL_TRAIN_START_EFFECTIVE`).

    Returns:
        Frame pandas `unique_id`, `ds`, `forecast` con los negativos
        recortados a 0.

    Raises:
        EtsError: look-ahead, fechas de pronóstico inesperadas o NaN.
    """
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS, Naive

    start = start or date.fromisoformat(MODEL_TRAIN_START_EFFECTIVE)
    mask = (y_df["ds"] >= pd.Timestamp(start)) & (y_df["ds"] <= pd.Timestamp(origin))
    history = y_df.loc[mask, ["unique_id", "ds", "y"]]
    assert_history_up_to_origin(history, origin)

    sf = StatsForecast(
        models=[AutoETS(season_length=season_length)],
        freq="D",
        n_jobs=n_jobs,
        fallback_model=Naive(),
    )
    fc = sf.forecast(df=history, h=horizon)
    fc = fc.rename(columns={"AutoETS": "forecast"})[["unique_id", "ds", "forecast"]]

    expected = pd.date_range(origin + timedelta(days=1), periods=horizon, freq="D")
    got = pd.DatetimeIndex(sorted(fc["ds"].unique()))
    if not got.equals(expected):
        raise EtsError(
            f"Fechas de pronóstico inesperadas para el origen {origin}: "
            f"{got.min()}..{got.max()}."
        )
    if fc["forecast"].isna().any():
        raise EtsError(f"AutoETS devolvió NaN para el origen {origin}.")
    fc["forecast"] = fc["forecast"].clip(lower=0.0).astype("float64")
    return fc


def _origin_frame(fc: pd.DataFrame, y_df: pd.DataFrame, origin_d: int) -> pl.DataFrame:
    """Convierte el pronóstico de un origen al esquema de `ets_levels_*.parquet`."""
    observed = y_df.rename(columns={"y": "sales"})
    merged = fc.merge(observed, on=["unique_id", "ds"], how="left")
    frame = pl.from_pandas(merged).rename({"unique_id": "series_id", "ds": "date"})
    return frame.select(
        pl.col("series_id")
        .str.extract(_LEVEL_RE.pattern, 1)
        .cast(pl.Int8)
        .alias("level"),
        pl.col("series_id"),
        pl.lit(origin_d, dtype=pl.Int32).alias("origin_d"),
        pl.col("date").cast(pl.Date),
        pl.col("forecast").cast(pl.Float64),
        pl.col("sales").cast(pl.Float64),
    )


# ─── Orquestación ──────────────────────────────────────────────────────────────


def run(
    split: str,
    dev: bool = False,
    force: bool = False,
    allow_test: bool = False,
    n_jobs: int = 1,
    max_series: int | None = None,
    max_origins: int | None = None,
) -> Path:
    """Genera `ets_levels_{split}.parquet` (idempotente). Devuelve su ruta.

    Raises:
        EtsError: split de test sin `--allow-test`, look-ahead o datos
            inconsistentes.
    """
    assert_test_allowed(split, allow_test)
    smoke = max_series is not None or max_origins is not None
    out = ets_levels_path(split, dev=dev, smoke=smoke)
    if out.exists() and not force:
        logger.info("  %s ya existe. Usar --force para recalcular.", out)
        return out

    windows = _windows_for(split)
    if max_origins is not None:
        windows = windows[:max_origins]
    start = date.fromisoformat(MODEL_TRAIN_START_EFFECTIVE)
    end = max(w.target_end for w in windows)
    t_all = time.time()
    y_df = aggregate_sales_levels(start, end, dev=dev)
    if max_series is not None:
        ids = sorted(y_df["unique_id"].unique())
        step = max(1, len(ids) // max_series)
        keep = set(ids[::step][:max_series])
        y_df = y_df[y_df["unique_id"].isin(keep)].reset_index(drop=True)
        logger.warning(
            "  Run de humo: %d series (no reconciliable, sufijo _smoke).", len(keep)
        )

    parts = _parts_dir(split, dev)
    parts.mkdir(parents=True, exist_ok=True)
    if force:
        for stale in parts.glob("*.parquet"):
            stale.unlink()
    frames: list[pl.DataFrame] = []
    for i, window in enumerate(windows, start=1):
        part = parts / f"o{window.origin_d}{'_smoke' if smoke else ''}.parquet"
        if part.exists():
            logger.info(
                "  [%d/%d] origen %s: parcial existente, se reutiliza.",
                i,
                len(windows),
                window.origin_date,
            )
            frames.append(pl.read_parquet(part))
            continue
        t0 = time.time()
        fc = forecast_origin(y_df, window.origin_date, n_jobs=n_jobs, start=start)
        frame = _origin_frame(fc, y_df, window.origin_d)
        frame.write_parquet(part, compression="snappy")
        frames.append(frame)
        logger.info(
            "  [%d/%d] origen %s (d=%d): %d series en %.1f s.",
            i,
            len(windows),
            window.origin_date,
            window.origin_d,
            frame["series_id"].n_unique(),
            time.time() - t0,
        )

    result = (
        pl.concat(frames)
        .select(list(ETS_COLUMNS))
        .sort(["level", "series_id", "origin_d", "date"])
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(out, compression="snappy")
    shutil.rmtree(parts, ignore_errors=True)
    logger.info(
        "  ✓ %s: %d filas, %d series, %d origen(es) en %.1f s.",
        out,
        result.height,
        result["series_id"].n_unique(),
        result["origin_d"].n_unique(),
        time.time() - t_all,
    )
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Pronósticos base AutoETS de L1–L11 para la reconciliación (D-30)."
    )
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--dev", action="store_true", help="humo sobre FOODS_3")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--allow-test", action="store_true", help="exigido para --split test (D-21)"
    )
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument(
        "--max-series", type=int, default=None, help="humo: nº de series agregadas"
    )
    parser.add_argument(
        "--max-origins", type=int, default=None, help="humo: nº de orígenes"
    )
    args = parser.parse_args(argv)
    try:
        run(
            split=args.split,
            dev=args.dev,
            force=args.force,
            allow_test=args.allow_test,
            n_jobs=args.n_jobs,
            max_series=args.max_series,
            max_origins=args.max_origins,
        )
    except (EtsError, FileNotFoundError) as exc:
        logger.error(str(exc))
        sys.exit(1)


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
