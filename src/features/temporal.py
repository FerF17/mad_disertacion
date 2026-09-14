"""
Features temporales causales de la serie endógena (`sales`).

Este módulo contiene la única implementación permitida del cálculo de lags y
estadísticos rolling sobre `sales` en todo el proyecto (riesgo equivalente a
R07, pero en la capa de features en vez de en la capa macro): ningún otro
módulo debe llamar `.shift()` o `.rolling_*()` sobre la columna de ventas.
Concentrar la operación aquí es lo que permite auditar en un solo lugar que
ninguna feature vea la observación que el modelo debe predecir.

La regla
--------
Toda feature derivada de `sales` se define como

    f(t) = stat( y(t − offset − window + 1), …, y(t − offset) ),  offset ≥ 1

Dos propiedades distintas — no confundirlas
--------------------------------------------
**Causalidad.** `f(t)` no contiene `y(t)`. Es una propiedad de la TABLA: se
cumple o no se cumple mirando únicamente la fórmula de la feature, sin saber
nada del esquema de pronóstico que la va a consumir después. Se impone aquí,
de forma incondicional, exigiendo `offset >= 1` en `causal_expr` — un offset
de 0 dejaría que la ventana terminara en el propio día t, es decir, que la
feature contuviera la respuesta.

**Disponibilidad a horizonte h.** Un pronóstico DIRECTO a horizonte h emitido
en el origen T solo puede usar observaciones de `y` hasta T; en el paso
j-ésimo (j = 1..h) de ese pronóstico, la fecha objetivo es T+j, y `y(T+j-1)`
todavía no existe cuando el modelo produce su predicción. Esta es una
propiedad del ESQUEMA de pronóstico (quién es T, y con qué paso j se está
prediciendo), no de la tabla de features: la misma columna `sales_lag_1` es
perfectamente causal como tabla y, sin embargo, inutilizable como
`time_varying_known_reals` de un TFT o como feature de un LightGBM directo a
h=28, porque en el paso j=28 requeriría `y(T+27)`, que aún no se observó. Por
eso esta propiedad NO se codifica en una columna — no hay forma de fijar T
sin fijarlo — sino que se declara como metadato en
`FeatureSpec.min_available_lag` y se exige explícitamente con
`assert_horizon_safe`, en el punto de S3/S4 donde se arma el dataset de un
modelo concreto para un horizonte concreto.

Por qué importa: poner `sales_lag_1` en `time_varying_known_reals` de un TFT
es fuga catastrófica (el decoder recibiría el ground truth de un día futuro
del que se supone que no sabe nada); y darle `sales_lag_1` a un LightGBM
entrenado directo a h=28 inflaría el [GATE] de desempeño del Sprint S3
dejándolo sin significado, porque el modelo estaría "prediciendo" con acceso
a información que en producción no tendría en el paso 28.

Precondición de orden
----------------------
`shift` y `rolling_*` de polars operan sobre el ORDEN DE FILAS del frame, no
sobre la fecha ni sobre ninguna columna temporal. Si el frame no viene
ordenado por (item_id, store_id, d) los lags resultantes son incorrectos EN
SILENCIO: no se generan nulos de más, ningún valor queda fuera de rango y el
conteo de filas no cambia — el error es indetectable por inspección superficial
del resultado. Por eso existe `assert_series_ordered`, que se debe llamar
antes de `causal_expr` sobre cualquier frame cuya procedencia no esté
garantizada.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import polars as pl

from src.config import SERIES_KEYS

_SUPPORTED_ROLLING_STATS = ("mean", "std", "q25", "q75")
_QUANTILE_BY_STAT = {"q25": 0.25, "q75": 0.75}

# Familias de features exentas de la verificación de horizonte: "known" son
# variables de calendario conocidas de antemano (día de la semana, festivo) y
# "mask" son banderas (p. ej. evento SNAP), ninguna de las dos deriva de
# `sales` y por tanto no tiene un `min_available_lag` que auditar.
_HORIZON_EXEMPT_FAMILIES = ("known", "mask")


class CausalityError(ValueError):
    """Se lanza cuando una feature o un frame violarían la regla causal.

    Cubre tres situaciones distintas pero relacionadas: un `FeatureSpec` mal
    construido (offset o ventana inválidos, estadístico no soportado), un
    frame que no está ordenado por serie y por día, o un spec de la familia
    H1/H28 cuyo `min_available_lag` es insuficiente para el horizonte que se
    quiere pronosticar.
    """


@dataclass(frozen=True)
class FeatureSpec:
    """Especificación declarativa de una feature causal derivada de `sales`.

    No ejecuta nada por sí misma: `causal_expr` la traduce a una expresión de
    polars. Mantenerla como dato (en vez de como código) es lo que permite
    que `registry.py` genere las 29 features de `sales` por composición sobre
    `src/config.py`, y que `assert_horizon_safe` audite el catálogo entero
    sin tener que parsear expresiones.

    Attributes:
        name: nombre de la columna resultante.
        source: columna de origen (siempre "sales" en este módulo).
        stat: "lag" (ventana de tamaño 1) | "mean" | "std" | "q25" | "q75".
        window: número de observaciones agregadas (1 para un lag puro).
        offset: número de días que retrocede el final de la ventana respecto
            a t. SIEMPRE >= 1 — ver el docstring del módulo.
        dtype: tipo de columna a materializar.
        family: "H1" (offset=1, válida para un modelo autoregresivo de un
            paso), "H28" (offset=FEATURE_HORIZON_SAFE_OFFSET, válida en
            cualquiera de los 28 pasos de un pronóstico directo), "known"
            (calendario) o "mask" (banderas).
        rationale: justificación teórica de la feature, en español, que
            `docs/feature_catalog.md` vuelca tal cual.
    """

    name: str
    source: str
    stat: str
    window: int
    offset: int
    dtype: pl.DataType | type[pl.DataType]
    family: str
    rationale: str

    @property
    def min_available_lag(self) -> int:
        """Días de rezago mínimo garantizado respecto al origen del pronóstico.

        Coincide con `offset` por construcción: la ventana termina en
        `t - offset`, así que el dato más reciente que la feature puede
        contener tiene exactamente ese rezago.
        """
        return self.offset

    @property
    def warmup(self) -> int:
        """Días iniciales de cada serie que quedan nulos por falta de historia.

        La primera observación con ventana completa es la que empieza en la
        posición `offset + window - 1` de la serie (0-indexada); todo lo
        anterior no tiene suficiente historia para completar la ventana.
        """
        return self.offset + self.window - 1


def causal_expr(spec: FeatureSpec) -> pl.Expr:
    """Construye la expresión de polars que materializa un `FeatureSpec`.

    Args:
        spec: especificación de la feature a construir.

    Returns:
        Expresión de polars, ya con `.over(SERIES_KEYS)`, lista para usarse
        en un `.with_columns(...)` sobre el feature store.

    Raises:
        CausalityError: si `spec.offset < 1` (la ventana incluiría `y(t)`, la
            venta que el modelo debe predecir), si `spec.window < 1`, o si
            `spec.stat` no es uno de los estadísticos rolling soportados.
    """
    if spec.offset < 1:
        raise CausalityError(
            f"'{spec.name}': offset={spec.offset} haría que la ventana "
            "incluyera y(t), la venta que el modelo debe predecir. offset "
            "debe ser >= 1."
        )
    if spec.window < 1:
        raise CausalityError(
            f"'{spec.name}': window={spec.window} no tiene interpretación "
            "estadística. window debe ser >= 1."
        )

    base = pl.col(spec.source).shift(spec.offset)

    if spec.window == 1:
        # Ventana de tamaño 1: es un lag puro, no hace falta agregar nada.
        expr = base
    elif spec.stat == "mean":
        expr = base.rolling_mean(window_size=spec.window, min_samples=spec.window)
    elif spec.stat == "std":
        # ddof=1 (muestral): coherente con MACRO_ZSCORE_DDOF=0 de sklearn, que
        # es una convención DISTINTA y deliberadamente distinta — ver
        # src/config.py.
        expr = base.rolling_std(
            window_size=spec.window, min_samples=spec.window, ddof=1
        )
    elif spec.stat in _QUANTILE_BY_STAT:
        expr = base.rolling_quantile(
            quantile=_QUANTILE_BY_STAT[spec.stat],
            interpolation="linear",
            window_size=spec.window,
            min_samples=spec.window,
        )
    else:
        raise CausalityError(
            f"'{spec.name}': stat={spec.stat!r} no soportado. Los "
            f"estadísticos rolling válidos son {_SUPPORTED_ROLLING_STATS}."
        )

    # min_samples=spec.window (NO 1): la ventana debe estar completa o ser
    # nula. Con min_samples=1 los primeros `window - 1` valores de cada serie
    # serían estadísticos "a medias" (una media de 2 observaciones donde se
    # esperaban 7) indistinguibles de uno válido, y el conteo de nulos dejaría
    # de ser exactamente `n_series * warmup` — ver test_null_count_equals_
    # warmup_per_series.
    return expr.over(SERIES_KEYS).cast(spec.dtype).alias(spec.name)


def assert_series_ordered(frame: pl.DataFrame, day_col: str = "d") -> None:
    """Verifica que cada serie está ordenada por día, sin huecos, por fila.

    `shift`/`rolling_*` operan sobre el ORDEN DE FILAS, no sobre `day_col`.
    Si una serie no viene ordenada ascendentemente y sin huecos en ese orden,
    los lags calculados sobre ella son incorrectos en silencio: no aparecen
    nulos de más, ningún valor cae fuera de rango y el conteo de filas no se
    altera. Llamar a esta función antes de `causal_expr` es lo que convierte
    esa precondición, de otro modo implícita, en algo que falla de forma
    ruidosa.

    Args:
        frame: frame a verificar, ya en el orden de filas que se usará para
            calcular las features.
        day_col: columna que numera los días dentro de cada serie.

    Raises:
        CausalityError: si alguna serie no es estrictamente ascendente y
            consecutiva (paso 1) en `day_col`, en el orden de filas del
            frame. El mensaje identifica la primera serie infractora.
    """
    steps = frame.select(
        *SERIES_KEYS,
        _step=pl.col(day_col).diff().over(SERIES_KEYS),
    )
    offending = steps.filter(pl.col("_step").is_not_null() & (pl.col("_step") != 1))
    if offending.height > 0:
        first = offending.row(0, named=True)
        series_id = tuple(first[key] for key in SERIES_KEYS)
        raise CausalityError(
            f"La serie {series_id} no está ordenada de forma ascendente y "
            f"consecutiva por '{day_col}' en el orden de filas del frame "
            f"(salto detectado: {first['_step']}). shift/rolling calculan "
            "sobre el orden de filas, no sobre la fecha: sobre un frame "
            "desordenado los lags quedarían mal calculados sin producir "
            "ningún síntoma visible (ni nulos de más, ni valores fuera de "
            "rango, ni cambios en el conteo de filas). Ordenar por "
            f"{(*SERIES_KEYS, day_col)} antes de calcular features."
        )


def assert_horizon_safe(specs: Sequence[FeatureSpec], horizon: int) -> None:
    """Verifica que ninguna feature H1/H28 es insuficiente para el horizonte.

    La disponibilidad a horizonte h es una propiedad del esquema de
    pronóstico (ver docstring del módulo), no de la tabla: por eso no se
    puede exigir dentro de `causal_expr`, sino solo aquí, en el punto donde
    S3/S4 fijan qué horizonte va a predecir un modelo concreto.

    Args:
        specs: catálogo de `FeatureSpec` a auditar (típicamente
            `registry.SALES_SPECS` o un subconjunto).
        horizon: horizonte h del esquema de pronóstico bajo el que se van a
            usar estas features (h=28 para el M5).

    Raises:
        CausalityError: si algún spec de familia "H1" o "H28" tiene
            `min_available_lag < horizon`. Los specs de familia "known"
            (calendario) y "mask" (banderas) están exentos porque no derivan
            de `sales`.
    """
    offending = [
        spec
        for spec in specs
        if spec.family not in _HORIZON_EXEMPT_FAMILIES
        and spec.min_available_lag < horizon
    ]
    if offending:
        names = ", ".join(spec.name for spec in offending)
        raise CausalityError(
            f"{len(offending)} feature(s) no son seguras para un pronóstico "
            f"directo a horizonte h={horizon}: su min_available_lag es menor "
            f"que h, así que en algún paso j<=h requerirían y(T+j-1), que "
            f"todavía no existe en el origen T. Features afectadas: {names}."
        )
