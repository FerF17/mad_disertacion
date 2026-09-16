"""
Modelos baseline estadísticos sobre las series bottom-level del M5 (Sprint S3, Fase 3).

Este módulo entrena, mediante `statsforecast` 2.1.1, el catálogo de modelos
univariados clásicos que ancla la comparativa del Cap. 4 por abajo (`Naive`,
piso absoluto) y por el lado de la demanda intermitente (`CrostonClassic`,
`TSB`, `ADIDA` — el 78,2% de las 30.490 series del M5 tiene más de la mitad
de sus días en cero). `SeasonalNaive(7)` es, además, el sanity check EXTERNO
de `src/evaluation/metrics.py`: si el WRMSSE de un `SeasonalNaive` perfecto
sobre una serie estacional exacta no da un valor razonable, el bug está en la
métrica, no en el modelo. `AutoETS` y `AutoARIMA` son el "ETS" y el
"ARIMA/SARIMA" del plan maestro.

Todos los modelos se entrenan sobre las MISMAS 30.490 series hoja (nivel 12
de `src/evaluation/hierarchy.py`) — nunca sobre niveles agregados — porque el
WRMSSE reconstruye los 12 niveles a partir del pronóstico bottom-level
(`aggregate_to_levels`); pronosticar directamente un nivel agregado
requeriría una reconciliación jerárquica que este sprint no cubre.

Por qué la ventana de entrenamiento arranca en `MODEL_TRAIN_START_EFFECTIVE`
-----------------------------------------------------------------------------
D-14 + H-09 (ver `src/config.py`) fijan `MODEL_TRAIN_START_EFFECTIVE`
("2012-02-01") como el ORIGEN ÚNICO de entrenamiento para TODA la
comparativa de S3: LightGBM (`src/models/baseline_lgbm.py`, en paralelo) y
los modelos de este módulo comparten la misma ventana. La alternativa —
dejar que cada familia de modelos use todo el historial que tolera (los
modelos univariados de `statsforecast` no tienen ningún problema técnico en
partir desde `M5_DAY_ONE`)— confundiría el efecto del modelo con el efecto
del tamaño del training set en la tabla comparativa del Cap. 4, exactamente
lo que D-14 buscaba evitar. Ningún modelo de este catálogo usa las columnas
macro de `features_final`: son univariados por diseño (solo ven su propia
historia de `sales`), así que la única razón para alinear su arranque con
LightGBM es esta comparabilidad, no una necesidad de warm-up propia.

S3 NO toca el test set
--------------------------
Decisión de sprint: todo el [GATE] de S3 se evalúa sobre `validation_windows()`
(13 orígenes de 2015). El módulo SOPORTA `test_windows()` porque S4/S5 lo
necesitarán sobre el mismo catálogo, pero el camino por defecto de la CLI usa
`--split validation` y `resolve_windows` exige `--split test` explícito para
usar el test set, emitiendo un `WARNING` ruidoso — igual que
`WrmsseEvaluator.from_artifact` exige un `scope` explícito para no evaluar
sobre test por accidente.

Anti-fuga: `assert_no_future_in_panel`
------------------------------------------
Análogo directo de `assert_scales_use_only_train` en `src/evaluation/metrics.py`:
el historial que ve cada modelo para la ventana con origen `T` debe terminar
EXACTAMENTE en `T`. `fit_predict` recorta el panel a `ds <= T` y llama a este
guard sobre el recorte ya hecho, como defensa en profundidad — un futuro
refactor que rompiera el filtro (p. ej. un `<=` cambiado por error a `<` o
`<=` con offset) quedaría atrapado aquí en vez de colarse en el forecast.

`unique_id` de Nixtla: separador `"__"` verificado contra los ids reales
-----------------------------------------------------------------------------
El formato Nixtla exige una sola columna `unique_id`; el M5 identifica una
serie hoja por el PAR `(item_id, store_id)` (p. ej. `item_id="FOODS_3_001"`,
que ya contiene guiones bajos simples). Concatenar con un solo `"_"`
sería ambiguo (¿"FOODS_3_001_CA_1" es item="FOODS_3_001"/store="CA_1" o
item="FOODS_3"/store="001_CA_1"?). Se verificó contra el catálogo REAL de
`sell_prices.csv` (3.049 `item_id`, 10 `store_id`) que NINGÚN `item_id` ni
`store_id` contiene la subcadena `"__"` (doble guión bajo): el separador
`"__"` es, por tanto, inequívoco — `split_unique_id` puede partir por la
primera (y única) ocurrencia de `"__"` sin ambigüedad. `make_unique_id`/
`split_unique_id` son funciones inversas exactas (ver
`tests/test_baseline_stats.py::TestUniqueIdRoundTrip`).

Memoria: escritura incremental por modelo
-----------------------------------------------
13 ventanas × 30.490 series × 28 días = 11,1 M filas de pronóstico POR
MODELO; 7 modelos = 77,8 M filas. La máquina de desarrollo tiene 31 GB de
RAM. `fit_predict` acepta un subconjunto arbitrario de `MODEL_CATALOG` (uno
o varios); la CLI (`main`) itera los modelos seleccionados UNO A LA VEZ,
llamando a `write_forecasts` y liberando el frame (`del frame`) antes de
pasar al siguiente modelo, en vez de acumular los 7 catálogos en memoria
simultáneamente y escribir al final.

`AutoARIMA`: la pieza cara del sprint
------------------------------------------
`AutoARIMA` se instancia con `approximation=True, stepwise=True` (ver
`MODEL_CATALOG`) precisamente porque, sin acotar la búsqueda, el costo sobre
30.490 series × 13 ventanas es prohibitivo (ver la estimación medida en
`--dev` reportada al usuario del sprint, nunca lanzada por este módulo sin
supervisión). No se reduce `max_p`/`max_q`/`max_P`/`max_Q` por defecto: la
instrucción del sprint es preferir acotar el modo de búsqueda
(`approximation`/`stepwise`) antes que reducir el conjunto de series o el
orden máximo, y solo tocar los órdenes máximos si la extrapolación medida en
`--dev` con `approximation=True` sigue excediendo el presupuesto.

Uso desde CLI:
    python -m src.models.baseline_stats --dev --models Naive,SeasonalNaive
    python -m src.models.baseline_stats --dev --models AutoARIMA
    python -m src.models.baseline_stats --check-only
    python -m src.models.baseline_stats --force
    python -m src.models.baseline_stats --split test   # SOLO S4/S5 — WARNING
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable, Sequence

import pandas as pd
import polars as pl
from statsforecast import StatsForecast
from statsforecast.models import (
    ADIDA,
    TSB,
    AutoARIMA,
    AutoETS,
    CrostonClassic,
    Naive,
    SeasonalNaive,
)

from src.config import (
    FEATURES_FINAL_DEV_DIR,
    FEATURES_FINAL_DIR,
    FORECASTS_DIR,
    M5_FORECAST_HORIZON,
    M5_N_SERIES,
    M5_TEST_END_EFFECTIVE,
    M5_VAL_END,
    MODEL_SEASONAL_PERIOD,
    MODEL_TRAIN_START_EFFECTIVE,
    N_JOBS,
)
from src.features.build_features import load_features_final
from src.models.splits import ForecastWindow, test_windows, validation_windows

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ───────────────────────────────────────────────────────────────
# Separador de `unique_id` — ver docstring del módulo. Verificado inequívoco
# (ningún `item_id`/`store_id` real del M5 lo contiene).
_UID_SEPARATOR = "__"

_VALID_SPLITS: tuple[str, ...] = ("validation", "test")

# Carpeta de forecasts en modo `--dev`, análoga a `FEATURES_FINAL_DEV_DIR` vs.
# `FEATURES_FINAL_DIR`: no vive en `src/config.py` (este módulo no lo toca)
# porque es un detalle interno de la CLI de este módulo, no un path que otro
# módulo necesite importar.
_DEV_FORECASTS_DIR: Path = FORECASTS_DIR.parent / "forecasts_dev"

# Parámetros de TSB (Teunter, Syntetos & Babai, 2011): 0.1/0.1 es el valor
# convencional de la literatura de demanda intermitente cuando no hay
# búsqueda de hiperparámetros dedicada (fuera de alcance de S3).
_TSB_ALPHA_D = 0.1
_TSB_ALPHA_P = 0.1


class BaselineStatsError(RuntimeError):
    """Errores del entrenamiento/pronóstico de los modelos baseline estadísticos.

    Cubre: un `split`/modelo no reconocido, un `unique_id` que no se puede
    partir de forma inequívoca, fuga temporal detectada por
    `assert_no_future_in_panel`, y un panel vacío para alguna ventana.
    """


# ─── Catálogo de modelos ────────────────────────────────────────────────────────
# Única fuente de verdad: nombre -> constructor sin argumentos. Se construye
# una instancia NUEVA por cada (modelo, ventana) en `fit_predict` — nunca se
# reutiliza un objeto ya ajustado entre ventanas, para no arrastrar estado
# interno de una ventana a la siguiente.
MODEL_CATALOG: dict[str, Callable[[], Any]] = {
    "Naive": lambda: Naive(),
    "SeasonalNaive": lambda: SeasonalNaive(season_length=MODEL_SEASONAL_PERIOD),
    "AutoETS": lambda: AutoETS(season_length=MODEL_SEASONAL_PERIOD),
    # approximation=True + stepwise=True: ver docstring del módulo, sección
    # "AutoARIMA: la pieza cara del sprint".
    "AutoARIMA": lambda: AutoARIMA(
        season_length=MODEL_SEASONAL_PERIOD, approximation=True, stepwise=True
    ),
    "CrostonClassic": lambda: CrostonClassic(),
    "TSB": lambda: TSB(alpha_d=_TSB_ALPHA_D, alpha_p=_TSB_ALPHA_P),
    "ADIDA": lambda: ADIDA(),
}


# ─── unique_id ↔ (item_id, store_id): API reversible ──────────────────────────


def make_unique_id(item_id: str, store_id: str) -> str:
    """Construye el `unique_id` de Nixtla a partir de las claves M5.

    Args:
        item_id: p. ej. `"FOODS_3_001"`.
        store_id: p. ej. `"CA_1"`.

    Returns:
        `f"{item_id}__{store_id}"`.
    """
    return f"{item_id}{_UID_SEPARATOR}{store_id}"


def split_unique_id(unique_id: str) -> tuple[str, str]:
    """Deshace `make_unique_id`: recupera `(item_id, store_id)`.

    Args:
        unique_id: string producido por `make_unique_id` (o equivalente).

    Returns:
        Tupla `(item_id, store_id)`.

    Raises:
        BaselineStatsError: si `unique_id` no contiene exactamente una
            ocurrencia del separador `"__"` — indicaría un `item_id` o
            `store_id` con doble guión bajo, un caso que el M5 real no
            presenta (ver docstring del módulo) pero que este guard detecta
            en vez de partir el string de forma silenciosamente incorrecta.
    """
    parts = unique_id.split(_UID_SEPARATOR)
    if len(parts) != 2:
        raise BaselineStatsError(
            f"unique_id={unique_id!r} no contiene exactamente una ocurrencia "
            f"del separador {_UID_SEPARATOR!r}: no se puede partir en "
            "(item_id, store_id) de forma inequívoca. ¿Un item_id o "
            "store_id real contiene '__'? Revisar el separador elegido en "
            "src/models/baseline_stats.py."
        )
    return parts[0], parts[1]


# ─── Construcción del panel formato Nixtla ────────────────────────────────────


def build_panel(lazy: pl.LazyFrame, split: str = "validation") -> pd.DataFrame:
    """Construye el panel `(unique_id, ds, y)` que consume `statsforecast`.

    El panel cubre `MODEL_TRAIN_START_EFFECTIVE .. split_end`, donde
    `split_end` es `M5_VAL_END` para `split="validation"` (default, S3) o
    `M5_TEST_END_EFFECTIVE` para `split="test"` (S4/S5 — emite un `WARNING`
    ruidoso, igual que `resolve_windows`). El filtro se aplica aquí, sobre
    `lazy` YA MATERIALIZADO, como defensa en profundidad: no importa qué
    rango de años haya cargado el llamador con `load_features_final`, el
    panel resultante nunca se sale de la ventana declarada.

    Args:
        lazy: `features_final` (o un subconjunto), con al menos `item_id`,
            `store_id`, `date`, `sales`.
        split: `"validation"` (default) o `"test"`.

    Returns:
        `pd.DataFrame` con columnas `unique_id` (str), `ds` (datetime64) e
        `y` (float64), ordenado por `(unique_id, ds)`.

    Raises:
        BaselineStatsError: si `split` no es `"validation"`/`"test"`, o si
            faltan columnas requeridas en `lazy`.
    """
    if split not in _VALID_SPLITS:
        raise BaselineStatsError(
            f"split={split!r} inválido; debe ser una de {_VALID_SPLITS}."
        )
    if split == "test":
        logger.warning(
            "  ⚠ build_panel(split='test'): el panel incluye historial hasta "
            "M5_TEST_END_EFFECTIVE. S3 NO evalúa sobre el test set — este "
            "camino es exclusivamente para S4/S5."
        )

    required = {"item_id", "store_id", "date", "sales"}
    available = set(lazy.collect_schema().names())
    missing = required - available
    if missing:
        raise BaselineStatsError(
            f"Faltan columnas requeridas en `lazy`: {sorted(missing)}. "
            "¿Se pasó `load_features_final(...)`?"
        )

    split_end = M5_VAL_END if split == "validation" else M5_TEST_END_EFFECTIVE
    start_date = date.fromisoformat(MODEL_TRAIN_START_EFFECTIVE)
    end_date = date.fromisoformat(split_end)

    df = (
        lazy.select("item_id", "store_id", "date", "sales")
        .filter((pl.col("date") >= start_date) & (pl.col("date") <= end_date))
        .with_columns(
            (pl.col("item_id") + pl.lit(_UID_SEPARATOR) + pl.col("store_id")).alias(
                "unique_id"
            ),
            pl.col("sales").cast(pl.Float64).alias("y"),
        )
        .select("unique_id", pl.col("date").alias("ds"), "y")
        .sort(["unique_id", "ds"])
        .collect()
    )

    panel = df.to_pandas()
    panel["ds"] = pd.to_datetime(panel["ds"])
    return panel


# ─── Guard anti-fuga ────────────────────────────────────────────────────────────


def assert_no_future_in_panel(panel: pd.DataFrame, window: ForecastWindow) -> None:
    """Verifica que `panel` no contiene fechas posteriores al origen de `window`.

    Análogo directo de `assert_scales_use_only_train`
    (`src/evaluation/metrics.py`): el historial que ve un modelo para la
    ventana con origen `T` debe terminar EXACTAMENTE en `T`. `fit_predict`
    llama a este guard sobre el recorte que acaba de hacer, como defensa en
    profundidad — nunca debería fallar en circunstancias normales; que falle
    indicaría un bug en la lógica de recorte.

    Args:
        panel: panel (o recorte de panel) en formato `(unique_id, ds, y)`.
        window: ventana cuyo origen no debe superarse.

    Raises:
        BaselineStatsError: si `panel` contiene alguna fila con
            `ds > window.origin_date`.
    """
    if panel.empty:
        return
    origin_ts = pd.Timestamp(window.origin_date)
    max_ds = panel["ds"].max()
    if pd.Timestamp(max_ds) > origin_ts:
        n_future = int((panel["ds"] > origin_ts).sum())
        raise BaselineStatsError(
            f"Fuga temporal: {n_future} fila(s) del panel superan el origen "
            f"{window.origin_date} de la ventana (fecha máxima observada: "
            f"{max_ds}). El historial de un modelo para esta ventana debe "
            "terminar EXACTAMENTE en su origen."
        )


# ─── Selección de ventanas: guard contra tocar el test set por accidente ──────


def resolve_windows(split: str = "validation") -> list[ForecastWindow]:
    """Resuelve las ventanas de un split, con guard explícito sobre `"test"`.

    Args:
        split: `"validation"` (default, `validation_windows()`) o `"test"`
            (`test_windows()` — emite `WARNING` ruidoso; S3 no debe usar
            este camino, reservado para S4/S5).

    Returns:
        Lista de `ForecastWindow` del split pedido.

    Raises:
        BaselineStatsError: si `split` no es `"validation"`/`"test"`.
    """
    if split == "test":
        logger.warning(
            "  ⚠⚠⚠ split='test': usando test_windows(). S3 NO evalúa sobre "
            "el test set (decisión de sprint) — este camino es EXCLUSIVO "
            "para S4/S5. Si no es intencional, ejecutar sin --split o con "
            "--split validation."
        )
        return test_windows()
    if split != "validation":
        raise BaselineStatsError(
            f"split={split!r} inválido; debe ser una de {_VALID_SPLITS}."
        )
    return validation_windows()


# ─── Entrenamiento + pronóstico ────────────────────────────────────────────────


def fit_predict(
    models: dict[str, Callable[[], Any]],
    panel: pd.DataFrame,
    windows: Sequence[ForecastWindow],
    n_jobs: int = N_JOBS,
) -> pl.DataFrame:
    """Entrena y pronostica cada `(modelo, ventana)` sobre las series de `panel`.

    Por cada ventana, recorta `panel` a `ds <= origin_date` (verificado con
    `assert_no_future_in_panel`) y llama a
    `StatsForecast(models=[modelo_nuevo]).forecast(h=28, df=historial)`. Se
    instancia un modelo NUEVO por cada `(modelo, ventana)` — nunca se
    reutiliza un objeto ya ajustado — para que ninguna ventana arrastre
    estado interno de la anterior.

    Args:
        models: subconjunto de `MODEL_CATALOG` (nombre -> constructor sin
            argumentos) a entrenar. Puede ser un solo modelo — la CLI
            (`main`) itera `MODEL_CATALOG` uno a la vez para acotar memoria
            (ver docstring del módulo).
        panel: salida de `build_panel`.
        windows: ventanas a pronosticar (`validation_windows()` por defecto
            en la CLI; `resolve_windows` decide cuál).
        n_jobs: hilos/procesos de `statsforecast` (default `N_JOBS`).

    Returns:
        `pl.DataFrame` con columnas `(model, origin_d, item_id, store_id,
        date, forecast)`: una fila por `(modelo, ventana, serie, día del
        horizonte)`.

    Raises:
        BaselineStatsError: si `models` está vacío, si algún nombre no está
            en `MODEL_CATALOG`, si el panel recortado para alguna ventana
            queda vacío, o si `assert_no_future_in_panel` detecta fuga.
    """
    if not models:
        raise BaselineStatsError("`models` no puede estar vacío.")
    unknown = [name for name in models if name not in MODEL_CATALOG]
    if unknown:
        raise BaselineStatsError(
            f"modelo(s) desconocido(s): {unknown}. Catálogo disponible: "
            f"{sorted(MODEL_CATALOG)}."
        )

    panel = panel.copy()
    panel["ds"] = pd.to_datetime(panel["ds"])

    frames: list[pd.DataFrame] = []
    for model_name, ctor in models.items():
        model_elapsed = 0.0
        for window in windows:
            origin_ts = pd.Timestamp(window.origin_date)
            history = panel[panel["ds"] <= origin_ts]
            assert_no_future_in_panel(history, window)
            if history.empty:
                raise BaselineStatsError(
                    f"El panel recortado a ds<={window.origin_date} está "
                    "vacío para la ventana con origen "
                    f"{window.origin_date}. ¿`build_panel` cubre "
                    "MODEL_TRAIN_START_EFFECTIVE..split_end?"
                )

            t0 = time.perf_counter()
            sf = StatsForecast(models=[ctor()], freq="D", n_jobs=n_jobs)
            preds = sf.forecast(h=M5_FORECAST_HORIZON, df=history)
            elapsed = time.perf_counter() - t0
            model_elapsed += elapsed

            n_series = history["unique_id"].nunique()
            logger.info(
                "  modelo=%s origen_d=%d (%s): %.2fs (%d series, %.4fs/serie)",
                model_name,
                window.origin_d,
                window.origin_date,
                elapsed,
                n_series,
                elapsed / n_series if n_series else 0.0,
            )

            value_cols = [c for c in preds.columns if c not in ("unique_id", "ds")]
            preds = preds.rename(columns={value_cols[0]: "forecast"})
            preds["model"] = model_name
            preds["origin_d"] = window.origin_d
            frames.append(preds)

        logger.info(
            "  ✓ modelo=%s: %.2fs acumulados sobre %d ventana(s).",
            model_name,
            model_elapsed,
            len(windows),
        )

    combined = pd.concat(frames, ignore_index=True)
    id_pairs = combined["unique_id"].apply(split_unique_id)
    combined["item_id"] = [pair[0] for pair in id_pairs]
    combined["store_id"] = [pair[1] for pair in id_pairs]
    combined = combined.rename(columns={"ds": "date"})

    out = pl.from_pandas(
        combined[["model", "origin_d", "item_id", "store_id", "date", "forecast"]]
    )
    return out.with_columns(pl.col("date").cast(pl.Date))


# ─── Persistencia ──────────────────────────────────────────────────────────────


def write_forecasts(frame: pl.DataFrame, out_dir: Path = FORECASTS_DIR) -> int:
    """Escribe `frame` a disco, particionado por `(model, origin_d)`.

    Sigue el mismo patrón de `features_final/` (`year=YYYY/store_id=XX/`):
    permite a `load_forecasts` leer solo el subconjunto de modelos/orígenes
    que necesite, y a la CLI escribir un modelo a la vez sin tocar las
    particiones de los demás (ver docstring del módulo, "Memoria").

    Args:
        frame: salida de `fit_predict`.
        out_dir: raíz de escritura (`FORECASTS_DIR` en producción,
            `_DEV_FORECASTS_DIR` en `--dev`).

    Returns:
        Número total de filas escritas (0 si `frame` está vacío).
    """
    if frame.height == 0:
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    n_written = 0
    for keys, part in frame.group_by(["model", "origin_d"]):
        model_name, origin_d = keys
        part_dir = out_dir / f"model={model_name}" / f"origin_d={origin_d}"
        part_dir.mkdir(parents=True, exist_ok=True)
        part.write_parquet(part_dir / "part-0.parquet")
        n_written += part.height
    return n_written


def load_forecasts(
    models: Sequence[str] | None = None,
    origins: Sequence[int] | None = None,
    base_dir: Path = FORECASTS_DIR,
) -> pl.LazyFrame:
    """Lee los forecasts persistidos: API de lectura para la Fase 5.

    Firma análoga a `load_features_final` (`src/features/build_features.py`):
    mismo patrón de glob sobre un particionado `clave=valor/`.

    Args:
        models: nombres de modelo a leer. `None` = todos.
        origins: `origin_d` a leer. `None` = todos.
        base_dir: raíz de lectura.

    Returns:
        `LazyFrame` con columnas `(model, origin_d, item_id, store_id, date,
        forecast)`.

    Raises:
        FileNotFoundError: si ninguna partición coincide con lo pedido.
    """
    model_glob = [f"model={m}" for m in models] if models else ["model=*"]
    origin_glob = [f"origin_d={o}" for o in origins] if origins else ["origin_d=*"]

    paths: list[Path] = []
    for mg in model_glob:
        for og in origin_glob:
            paths.extend(base_dir.glob(f"{mg}/{og}/*.parquet"))

    if not paths:
        raise FileNotFoundError(
            f"Ninguna partición coincide en {base_dir} (models={models}, "
            f"origins={origins}). Ejecutar: python -m src.models.baseline_stats"
        )
    return pl.scan_parquet(sorted(paths), hive_partitioning=False)


# ─── Verificación ───────────────────────────────────────────────────────────────


def verify_forecasts(
    out_dir: Path, windows: Sequence[ForecastWindow], expect_full: bool = True
) -> bool:
    """Verifica los forecasts ya escritos en `out_dir`.

    Por cada modelo presente y cada ventana esperada: que exista la
    partición, el conteo exacto de filas (`n_series x 28`, con `n_series ==
    M5_N_SERIES` si `expect_full=True`, o autoconsistente entre ventanas del
    mismo modelo en caso contrario — el caso `--dev`, donde `n_series` es el
    tamaño del subset), ningún `forecast` nulo, ninguno negativo, y que toda
    `date` caiga dentro de `[window.target_start, window.target_end]`.

    No lanza: cualquier fallo se registra como `ERROR` y la función devuelve
    `False`.

    Args:
        out_dir: raíz de lectura de los forecasts.
        windows: ventanas que se esperan cubiertas (típicamente
            `resolve_windows(split)`).
        expect_full: si `True`, exige `n_series == M5_N_SERIES` (run
            completo); si `False` (p. ej. `--dev`), solo exige que
            `n_series` sea el MISMO en todas las ventanas de un modelo.

    Returns:
        `True` si todas las comprobaciones pasan.
    """
    if not out_dir.exists():
        logger.error("  ✗ No existe %s.", out_dir)
        return False

    models_present = sorted(
        p.name.split("=", 1)[1] for p in out_dir.glob("model=*") if p.is_dir()
    )
    if not models_present:
        logger.error("  ✗ No hay ningún modelo escrito en %s.", out_dir)
        return False

    ok = True
    for model_name in models_present:
        model_dir = out_dir / f"model={model_name}"
        n_series_ref: int | None = None

        for window in windows:
            part_dir = model_dir / f"origin_d={window.origin_d}"
            part_files = sorted(part_dir.glob("*.parquet"))
            if not part_files:
                logger.error(
                    "  ✗ modelo=%s origen_d=%d: partición ausente en %s.",
                    model_name,
                    window.origin_d,
                    part_dir,
                )
                ok = False
                continue

            part = pl.read_parquet(part_files)
            n_series = part.select(pl.struct(["item_id", "store_id"]).n_unique()).item()

            if expect_full and n_series != M5_N_SERIES:
                logger.error(
                    "  ✗ modelo=%s origen_d=%d: %d series (se esperaban %d).",
                    model_name,
                    window.origin_d,
                    n_series,
                    M5_N_SERIES,
                )
                ok = False
            if n_series_ref is None:
                n_series_ref = n_series
            elif n_series != n_series_ref:
                logger.error(
                    "  ✗ modelo=%s origen_d=%d: %d series, distinto de %d en "
                    "otra ventana del mismo modelo.",
                    model_name,
                    window.origin_d,
                    n_series,
                    n_series_ref,
                )
                ok = False

            expected_rows = n_series * M5_FORECAST_HORIZON
            if part.height != expected_rows:
                logger.error(
                    "  ✗ modelo=%s origen_d=%d: %d fila(s) (se esperaban %d "
                    "= %d series x %d días).",
                    model_name,
                    window.origin_d,
                    part.height,
                    expected_rows,
                    n_series,
                    M5_FORECAST_HORIZON,
                )
                ok = False

            n_nulls = part.select(pl.col("forecast").is_null().sum()).item()
            if n_nulls:
                logger.error(
                    "  ✗ modelo=%s origen_d=%d: %d valor(es) nulo(s) en " "'forecast'.",
                    model_name,
                    window.origin_d,
                    n_nulls,
                )
                ok = False

            n_negative = part.filter(pl.col("forecast") < 0).height
            if n_negative:
                logger.error(
                    "  ✗ modelo=%s origen_d=%d: %d pronóstico(s) negativo(s).",
                    model_name,
                    window.origin_d,
                    n_negative,
                )
                ok = False

            out_of_window = part.filter(
                (pl.col("date") < window.target_start)
                | (pl.col("date") > window.target_end)
            ).height
            if out_of_window:
                logger.error(
                    "  ✗ modelo=%s origen_d=%d: %d fecha(s) fuera de la "
                    "ventana %s..%s.",
                    model_name,
                    window.origin_d,
                    out_of_window,
                    window.target_start,
                    window.target_end,
                )
                ok = False

    if ok:
        logger.info(
            "  ✓ verify_forecasts: %d modelo(s) íntegro(s) sobre %d ventana(s).",
            len(models_present),
            len(windows),
        )
    return ok


# ─── Resumen legible ────────────────────────────────────────────────────────────


def print_summary(out_dir: Path = FORECASTS_DIR) -> None:
    """Imprime, por modelo: nº de ventanas escritas y filas totales."""
    if not out_dir.exists():
        print(f"  {out_dir} no existe.")
        return

    models_present = sorted(
        p.name.split("=", 1)[1] for p in out_dir.glob("model=*") if p.is_dir()
    )
    if not models_present:
        print(f"  {out_dir} no tiene ningún modelo escrito.")
        return

    for model_name in models_present:
        model_dir = out_dir / f"model={model_name}"
        origins = sorted(
            int(p.name.split("=", 1)[1])
            for p in model_dir.glob("origin_d=*")
            if p.is_dir()
        )
        total_rows = 0
        for origin_d in origins:
            files = list((model_dir / f"origin_d={origin_d}").glob("*.parquet"))
            total_rows += sum(pl.read_parquet(f).height for f in files)
        print(
            f"  modelo={model_name:15s}: {len(origins):2d} ventana(s), "
            f"{total_rows:10d} fila(s) totales"
        )


# ─── CLI ────────────────────────────────────────────────────────────────────────


def _resolve_selected_models(models_arg: str | None) -> list[str]:
    """Resuelve el subconjunto de `MODEL_CATALOG` pedido por `--models`."""
    if models_arg is None:
        return list(MODEL_CATALOG)
    names = [m.strip() for m in models_arg.split(",") if m.strip()]
    unknown = [m for m in names if m not in MODEL_CATALOG]
    if unknown:
        raise BaselineStatsError(
            f"modelo(s) desconocido(s) en --models: {unknown}. Catálogo "
            f"disponible: {sorted(MODEL_CATALOG)}."
        )
    return names


def main() -> None:
    """Entrena (o verifica) el catálogo de modelos baseline estadísticos."""
    parser = argparse.ArgumentParser(
        description=(
            "Entrena los modelos baseline estadísticos (statsforecast) sobre "
            "las series bottom-level del M5 (Sprint S3, Fase 3)."
        )
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="usa el feature store de desarrollo (FOODS_3) en vez del completo",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="solo verifica los forecasts ya escritos",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="recalcula aunque el modelo ya tenga particiones escritas",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="subconjunto de MODEL_CATALOG separado por comas (default: todos)",
    )
    parser.add_argument(
        "--split",
        choices=_VALID_SPLITS,
        default="validation",
        help=(
            "ventanas a usar. 'test' exige confirmación explícita: S3 NO "
            "evalúa sobre el test set (reservado para S4/S5)."
        ),
    )
    args = parser.parse_args()

    try:
        selected = _resolve_selected_models(args.models)
    except BaselineStatsError as exc:
        logger.error(str(exc))
        sys.exit(1)

    windows = resolve_windows(args.split)
    out_dir = _DEV_FORECASTS_DIR if args.dev else FORECASTS_DIR

    if args.check_only:
        ok = verify_forecasts(out_dir, windows, expect_full=not args.dev)
        print_summary(out_dir)
        sys.exit(0 if ok else 1)

    base_dir = FEATURES_FINAL_DEV_DIR if args.dev else FEATURES_FINAL_DIR
    split_end = M5_VAL_END if args.split == "validation" else M5_TEST_END_EFFECTIVE
    years = list(
        range(
            date.fromisoformat(MODEL_TRAIN_START_EFFECTIVE).year,
            date.fromisoformat(split_end).year + 1,
        )
    )

    try:
        lazy = load_features_final(years=years, base_dir=base_dir)
        panel = build_panel(lazy, split=args.split)
    except (FileNotFoundError, BaselineStatsError) as exc:
        logger.error(str(exc))
        sys.exit(1)

    total_start = time.perf_counter()
    for model_name in selected:
        model_dir = out_dir / f"model={model_name}"
        already_written = model_dir.exists() and any(model_dir.glob("origin_d=*"))
        if already_written and not args.force:
            logger.info(
                "  modelo=%s ya tiene particiones en %s. Usar --force para "
                "recalcular.",
                model_name,
                out_dir,
            )
            continue

        t0 = time.perf_counter()
        try:
            frame = fit_predict(
                {model_name: MODEL_CATALOG[model_name]}, panel, windows, n_jobs=N_JOBS
            )
        except BaselineStatsError as exc:
            logger.error("  ✗ modelo=%s: %s", model_name, exc)
            sys.exit(1)
        elapsed = time.perf_counter() - t0
        n_rows = write_forecasts(frame, out_dir)
        logger.info(
            "  ✓ modelo=%s: %d fila(s) escritas en %.1fs.", model_name, n_rows, elapsed
        )
        del frame

    total_elapsed = time.perf_counter() - total_start
    logger.info("  tiempo total de la corrida: %.1fs", total_elapsed)

    ok = verify_forecasts(out_dir, windows, expect_full=not args.dev)
    print_summary(out_dir)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/⚠ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
