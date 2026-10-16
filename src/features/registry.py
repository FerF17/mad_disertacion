"""
Registro de `FeatureSpec` de la capa gold de S2 (features_final).

Genera, por composición sobre las constantes de `src/config.py`, el catálogo
completo de features derivadas del feature store base: 5 lags puros + 12
estadísticos rolling de la familia H1 (offset=1) + 12 de la familia H28
(offset=FEATURE_HORIZON_SAFE_OFFSET) = 29 `FeatureSpec` de `sales`
(`SALES_SPECS`), más 12 de calendario (`CALENDAR_SPECS`), 3 banderas de
régimen (`FLAG_SPECS`) y, dinámicamente, 2 por cada columna macro
(`macro_derived_specs`). No contiene lógica de cálculo de `sales` — eso vive
en `src/features/temporal.py::causal_expr` — ni las expresiones de polars de
calendario/banderas — esas viven en `src/features/calendar.py` y
`src/features/flags.py`. Este módulo solo declara QUÉ features existen, con
qué tipo, con qué familia y por qué.

Es la ÚNICA fuente de verdad de las columnas derivadas de `features_final`:
`src/data/schemas.py::features_final_schema` construye el contrato desde
`full_catalog`, y `docs/feature_catalog.md` (generado en otra fase) se volcará
igual desde aquí. Mantener el catálogo como datos generados (en vez de
escribir cada `FeatureSpec` a mano) es lo que garantiza que cambiar
`FEATURE_LAGS`, `FEATURE_ROLLING_WINDOWS` o el catálogo macro descargado
mantiene sincronizados el registro, el contrato y el catálogo, sin tener que
tocar tres lugares por separado.

Nota de diseño — reutilización de `FeatureSpec` para specs no causales
--------------------------------------------------------------------
Las features de calendario, banderas y macro derivada NO se calculan con
`causal_expr` (no son una ventana sobre `sales`: unas se calculan sobre la
granularidad de fecha del calendario, otras son un `min()` por serie, otras
las produce `src/features/scaling.py` en otra fase). Aun así se declaran como
`FeatureSpec` — con `window=1, offset=1` como convención, tal como ya prevé el
docstring de `FeatureSpec.family` ("known" para calendario, "mask" para
banderas) — en vez de introducir un dataclass hermano, porque:

1. `FeatureSpec` ya modela exactamente los campos que el contrato y el futuro
   catálogo necesitan (`name`, `dtype`, `family`, `rationale`); no le falta
   nada.
2. Un segundo tipo obligaría a `features_final_schema` y a los tests de
   unicidad de nombres a manejar dos formas de iterar el registro en vez de
   una sola lista homogénea.
3. `window`/`offset` quedan como metadato inerte para estas familias —nunca
   se les llama `causal_expr`—, exactamente igual que ya ocurre en los tests
   existentes de `assert_horizon_safe` (`test_assert_horizon_safe_exempts_
   known_and_mask_families`), que ya construyen `FeatureSpec` "known"/"mask"
   con `window=1, offset=1` como placeholder.
"""

from __future__ import annotations

import polars as pl

from src.config import (
    FEATURE_HORIZON_SAFE_OFFSET,
    FEATURE_LAGS,
    FEATURE_ROLLING_STATS,
    FEATURE_ROLLING_WINDOWS,
    M5_FORECAST_HORIZON,
)
from src.features.temporal import FeatureSpec

# ─── Justificación teórica de cada lag ────────────────────────────────────────
_LAG_RATIONALE: dict[int, str] = {
    1: (
        "Persistencia de corto plazo: input autoregresivo canónico de "
        "cualquier modelo de demanda (Salinas et al., 2020)."
    ),
    7: (
        "Estacionalidad semanal: mismo día de la semana que t, un ciclo "
        "semanal dominante en el M5 (fines de semana con demanda "
        "sistemáticamente distinta a los días laborables)."
    ),
    14: (
        "Segunda armónica del ciclo semanal: permite distinguir tendencia "
        "local de ruido semanal, que un único lag_7 no puede separar por sí "
        "solo."
    ),
    28: (
        "Ciclo de 4 semanas, aproximadamente coincidente con el ciclo "
        "mensual de nómina y de beneficios SNAP; además coincide "
        "numéricamente con el horizonte oficial de pronóstico h=28 del M5."
    ),
    365: (
        "Estacionalidad anual, confirmada por descomposición STL en el EDA "
        "del Sprint S0."
    ),
}

# ─── Justificación teórica de cada estadístico rolling ───────────────────────
_STAT_RATIONALE: dict[str, str] = {
    "mean": (
        "Nivel local de la demanda: estimador implícito de los métodos de "
        "suavizado exponencial (media móvil como aproximación al nivel del "
        "modelo de espacio de estados)."
    ),
    "std": (
        "Volatilidad local. Crítica porque el RMSSE del M5 escala el error "
        "por la variabilidad de las primeras diferencias de la serie: una "
        "serie con sigma local alta es intrínsecamente más difícil de "
        "pronosticar, con independencia del modelo."
    ),
    "q25": (
        "Robusto a outliers de promoción, a diferencia de la media. En "
        "series intermitentes (frecuente en FOODS_3) q25 es a menudo 0 e "
        "informa directamente de la tasa de ceros local de la ventana."
    ),
    "q75": (
        "Robusto a outliers de promoción, a diferencia de la media. Junto a "
        "q25 forma un IQR implícito: dispersión local no contaminada por los "
        "picos de una promoción puntual, a diferencia de std."
    ),
}

_H28_SUFFIX_NOTE = (
    " Familia H28: es una de las únicas estadísticas de la serie utilizable "
    "por un modelo de pronóstico directo a h=28 en cada uno de sus 28 pasos, "
    "porque su ventana termina FEATURE_HORIZON_SAFE_OFFSET días antes de t."
)


def _lag_spec(k: int) -> FeatureSpec:
    """Construye el `FeatureSpec` de `sales_lag_{k}`."""
    family = "H28" if k >= M5_FORECAST_HORIZON else "H1"
    return FeatureSpec(
        name=f"sales_lag_{k}",
        source="sales",
        stat="lag",
        window=1,
        offset=k,
        dtype=pl.Int16,
        family=family,
        rationale=_LAG_RATIONALE[k],
    )


def _rolling_spec(stat: str, window: int, *, horizon_safe: bool) -> FeatureSpec:
    """Construye el `FeatureSpec` de un estadístico rolling H1 o H28."""
    offset = FEATURE_HORIZON_SAFE_OFFSET if horizon_safe else 1
    suffix = "_h28" if horizon_safe else ""
    rationale = _STAT_RATIONALE[stat]
    if horizon_safe:
        rationale = rationale + _H28_SUFFIX_NOTE
    return FeatureSpec(
        name=f"sales_roll_{stat}_{window}{suffix}",
        source="sales",
        stat=stat,
        window=window,
        offset=offset,
        dtype=pl.Float32,
        family="H28" if horizon_safe else "H1",
        rationale=rationale,
    )


def all_specs() -> list[FeatureSpec]:
    """Genera el catálogo completo de `FeatureSpec` de `sales` (29 en total).

    Returns:
        Lista de 29 `FeatureSpec`: 5 lags puros, 12 rolling de familia H1
        (offset=1) y 12 rolling de familia H28
        (offset=FEATURE_HORIZON_SAFE_OFFSET).
    """
    specs: list[FeatureSpec] = [_lag_spec(k) for k in FEATURE_LAGS]
    for window in FEATURE_ROLLING_WINDOWS:
        for stat in FEATURE_ROLLING_STATS:
            specs.append(_rolling_spec(stat, window, horizon_safe=False))
    for window in FEATURE_ROLLING_WINDOWS:
        for stat in FEATURE_ROLLING_STATS:
            specs.append(_rolling_spec(stat, window, horizon_safe=True))
    return specs


SALES_SPECS: list[FeatureSpec] = all_specs()


# ─── Calendario — known future covariates (12 columnas) ──────────────────────
# El TFT las consume como `time_varying_known_reals`: se conocen con
# antelación arbitraria porque calendar.csv es un dato conocido de antemano
# (la fecha de Navidad de 2016 se conoce desde 2011), a diferencia de
# `sales`. Las expresiones de polars viven en `src/features/calendar.py`.
_CALENDAR_RATIONALE: dict[str, str] = {
    "day_of_month": (
        "Ciclo de nómina y de emisión de beneficios SNAP, concentrados en "
        "los primeros ~10 días del mes."
    ),
    "week_of_year": ("Posición en el ciclo anual a resolución más fina que `month`."),
    "day_of_year": "Resolución máxima del ciclo anual.",
    "is_weekend": (
        "En el calendario del M5 `wday`=1 es sábado y 2 domingo; el efecto "
        "fin de semana es el más fuerte del dataset."
    ),
    "is_event": (
        "Indicador de evento especial, pedido explícitamente por el §4.3 " "del plan."
    ),
    "n_events": (
        "Distingue el día con doble evento (0,21% de los días, sobre el "
        "rango de ventas d_1..d_1941) de uno con un solo evento, algo que "
        "un booleano (`is_event`) colapsaría a la misma categoría."
    ),
    "days_to_next_event": (
        "Acumulación pre-festiva: la demanda sube ANTES del evento, no el "
        "día del evento. Este feature PARECE look-ahead y NO lo es: el "
        "calendario del M5 (calendar.csv) es una covariable conocida en el "
        "futuro — la fecha de Navidad de 2016 se conoce desde 2011. El "
        "look-ahead se define respecto del CONJUNTO DE INFORMACIÓN "
        "DISPONIBLE EN EL ORIGEN DE PRONÓSTICO, no respecto del reloj. "
        "Caveat técnico: en los últimos días del rango cubierto por "
        "calendar.csv no hay ningún evento futuro dentro de los datos "
        "descargados; en vez de inventar un tope arbitrario (p. ej. 60 "
        "días) se deja NULL, documentado y reflejado como columna nullable "
        "en el contrato — un tope escondería, sin decirlo, que la "
        "información se agotó."
    ),
    "days_since_last_event": (
        "Resaca post-festiva. Mismo argumento anti look-ahead que "
        "`days_to_next_event`: el calendario es una covariable conocida en "
        "el futuro, así que mirar hacia atrás dentro de ese calendario no "
        "es una fuga. Por simetría con el caveat de `days_to_next_event`, "
        "los primeros días del rango (antes del primer evento registrado, "
        "d_1..d_8 en el calendario M5) tampoco tienen un evento previo "
        "dentro de los datos y quedan NULL en vez de un tope arbitrario."
    ),
    "wday_sin": (
        "El TFT trata los reales linealmente; sin codificación cíclica la "
        "frontera wday 7→1 es una discontinuidad artificial de 6 unidades."
    ),
    "wday_cos": (
        "El TFT trata los reales linealmente; sin codificación cíclica la "
        "frontera wday 7→1 es una discontinuidad artificial de 6 unidades."
    ),
    "woy_sin": "Idem que wday_sin/cos para la frontera semana 52→1.",
    "woy_cos": "Idem que wday_sin/cos para la frontera semana 52→1.",
}


def _calendar_spec(name: str, dtype: type[pl.DataType], source: str) -> FeatureSpec:
    """Construye el `FeatureSpec` de una feature de calendario (familia known)."""
    return FeatureSpec(
        name=name,
        source=source,
        stat="calendar",
        window=1,
        offset=1,
        dtype=dtype,
        family="known",
        rationale=_CALENDAR_RATIONALE[name],
    )


CALENDAR_SPECS: list[FeatureSpec] = [
    _calendar_spec("day_of_month", pl.Int8, "date"),
    _calendar_spec("week_of_year", pl.Int8, "date"),
    _calendar_spec("day_of_year", pl.Int16, "date"),
    _calendar_spec("is_weekend", pl.Int8, "wday"),
    _calendar_spec("is_event", pl.Int8, "event_name_1"),
    _calendar_spec("n_events", pl.Int8, "event_name_1"),
    _calendar_spec("days_to_next_event", pl.Int16, "event_name_1"),
    _calendar_spec("days_since_last_event", pl.Int16, "event_name_1"),
    _calendar_spec("wday_sin", pl.Float32, "wday"),
    _calendar_spec("wday_cos", pl.Float32, "wday"),
    _calendar_spec("woy_sin", pl.Float32, "date"),
    _calendar_spec("woy_cos", pl.Float32, "date"),
]

# Nombres de calendario cuyo valor puede ser NULL en los extremos del rango
# cubierto por calendar.csv (ver rationale arriba). El resto de la familia
# "known"/"mask" se declara NO nullable en el contrato.
NULLABLE_CALENDAR_NAMES: frozenset[str] = frozenset(
    {"days_to_next_event", "days_since_last_event"}
)


# ─── Banderas de régimen (3 columnas, family="mask") ─────────────────────────
# Nunca son input del modelo: solo delimitan qué filas se usan para entrenar.
# Las expresiones de polars viven en `src/features/flags.py`.
_FLAG_RATIONALE: dict[str, str] = {
    "has_full_history": (
        "Hace ejecutable la política de warm-up: `lag_365` deja nulos los "
        "primeros 365 días de cada serie. Evita que S3/S4 reimplementen el "
        "criterio."
    ),
    "is_active": (
        "Marca las filas posteriores a la introducción del ítem en esa "
        "tienda. Resuelve el 20,78% de `sell_price` nulo, que NO son datos "
        "faltantes sino filas anteriores a que el ítem existiera en esa "
        "tienda. NO es el denominador oficial del WRMSSE: se activa con el "
        "primer `sell_price` publicado, no con la primera venta no nula, y "
        "solo coincide con ella en el 32,8% de las series (H-11); la escala "
        "del RMSSE se calcula en `src/evaluation/metrics.py` desde la primera "
        "venta. Nota obligatoria: "
        "técnicamente el mínimo se toma sobre toda la serie, lo que ES uso "
        "de información futura desde el punto de vista de una fila "
        "temprana. Como se usa SOLO para excluir filas de entrenamiento y "
        "NUNCA como input del modelo, no sesga el pronóstico."
    ),
    "sell_price_available": (
        "Máscara explícita: permite a S4 imputar con un centinela sin "
        "perder la información de que era nulo."
    ),
}

FLAG_SPECS: list[FeatureSpec] = [
    FeatureSpec(
        name="has_full_history",
        source="d",
        stat="flag",
        window=1,
        offset=1,
        dtype=pl.Int8,
        family="mask",
        rationale=_FLAG_RATIONALE["has_full_history"],
    ),
    FeatureSpec(
        name="is_active",
        source="sell_price",
        stat="flag",
        window=1,
        offset=1,
        dtype=pl.Int8,
        family="mask",
        rationale=_FLAG_RATIONALE["is_active"],
    ),
    FeatureSpec(
        name="sell_price_available",
        source="sell_price",
        stat="flag",
        window=1,
        offset=1,
        dtype=pl.Int8,
        family="mask",
        rationale=_FLAG_RATIONALE["sell_price_available"],
    ),
]


# ─── Macro derivada (2×N columnas dinámicas, family="known") ─────────────────
# El conjunto de columnas macro es dinámico (depende del catálogo FRED
# efectivamente descargado) — igual que `feature_store_schema()` ya trata
# `fred_columns` como parámetro en vez de una lista fija. `{col}_z`/`{col}_yoy`
# los calcula `src/features/scaling.py` en otra fase; aquí solo se declara su
# existencia, tipo y justificación.

# Sufijos que `macro_derived_specs` añade al nombre de la columna macro cruda.
# Se declaran aquí, junto al código que los genera, porque cualquier detección
# de columnas macro por prefijo (`fred_*`) sobre el artefacto YA construido
# tiene que excluirlos: si no, vuelve a derivar sobre las derivadas y pide
# columnas inexistentes como `fred_PCE_z_z`.
MACRO_DERIVED_SUFFIXES: tuple[str, ...] = ("_z", "_yoy")

_MACRO_Z_RATIONALE = (
    "Las escalas macro difieren en varios órdenes de magnitud (UNRATE ~8 "
    "vs M2SL ~11.000); sin normalizar, el gating de selección de variables "
    "del TFT y la inicialización de pesos quedan dominados por la escala. "
    "Z-score con μ y σ calculados EXCLUSIVAMENTE sobre train (lo implementa "
    "src/features/scaling.py). Requerido por el §4.3 del plan."
)
_MACRO_YOY_RATIONALE = (
    "Las macro en nivel son no estacionarias y el TFT aprende peor de "
    "niveles tendenciales que de tasas; cambio logarítmico interanual "
    "log(x_t) − log(x_{t−12 meses}). Es el código de transformación "
    "estándar de FRED-MD (McCracken & Ng, 2020)."
)


def macro_derived_specs(macro_columns: list[str]) -> list[FeatureSpec]:
    """Genera 2 `FeatureSpec` (`_z`, `_yoy`) por cada columna macro dada.

    Los sufijos que se añaden aquí están declarados en
    `MACRO_DERIVED_SUFFIXES`: quien detecte columnas macro por prefijo sobre
    el artefacto ya construido debe excluirlos, o volvería a derivar sobre
    las derivadas (`fred_PCE_z_z`).

    Args:
        macro_columns: nombres de las columnas macro presentes en el
            feature store (`fred_*`), tal como se le pasarían a
            `feature_store_schema`.

    Returns:
        Lista de `2 * len(macro_columns)` `FeatureSpec`, en el orden
        `[{col}_z, {col}_yoy]` por cada `col` de `macro_columns`.
    """
    specs: list[FeatureSpec] = []
    for col in macro_columns:
        specs.append(
            FeatureSpec(
                name=f"{col}_z",
                source=col,
                stat="zscore",
                window=1,
                offset=1,
                dtype=pl.Float32,
                family="known",
                rationale=_MACRO_Z_RATIONALE,
            )
        )
        specs.append(
            FeatureSpec(
                name=f"{col}_yoy",
                source=col,
                stat="yoy",
                window=1,
                offset=1,
                dtype=pl.Float32,
                family="known",
                rationale=_MACRO_YOY_RATIONALE,
            )
        )
    return specs


# ─── Nulabilidad y catálogo combinado ─────────────────────────────────────────


def is_nullable(spec: FeatureSpec) -> bool:
    """Determina si la columna de `spec` debe declararse nullable en el contrato.

    Reglas (ver rationale de cada grupo más arriba para la justificación):
        - Familias "H1"/"H28" (`sales`): nullable, por el warm-up de
          `causal_expr` (`spec.warmup` primeros días de cada serie en NULL).
        - Calendario en `NULLABLE_CALENDAR_NAMES`: nullable, por el extremo
          del rango sin evento futuro/pasado dentro de los datos.
        - Resto de calendario y todas las banderas ("mask"): NO nullable.
        - Macro derivada (`{col}_z`, `{col}_yoy`): nullable, igual que la
          columna macro cruda de la que derivan.
    """
    if spec.family in ("H1", "H28"):
        return True
    if spec.name in NULLABLE_CALENDAR_NAMES:
        return True
    if spec.name.endswith(MACRO_DERIVED_SUFFIXES):
        return True
    return False


def full_catalog(macro_columns: list[str]) -> list[FeatureSpec]:
    """Concatena el catálogo completo de features derivadas de S2.

    Args:
        macro_columns: columnas macro (`fred_*`) presentes en
            el feature store, para generar sus derivadas con
            `macro_derived_specs`.

    Returns:
        `SALES_SPECS + CALENDAR_SPECS + FLAG_SPECS +
        macro_derived_specs(macro_columns)`, en ese orden.
    """
    return [
        *SALES_SPECS,
        *CALENDAR_SPECS,
        *FLAG_SPECS,
        *macro_derived_specs(macro_columns),
    ]
