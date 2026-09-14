"""
Pipeline de ingesta del US Census Bureau — Monthly Retail Trade Survey (MARTS).

La serie RSXFS que el proyecto obtiene de FRED es un espejo de la categoría
MARTS "44000" (Retail Trade total): la Reserva Federal redistribuye la
estadística que produce el Census Bureau, y ambas series son numéricamente
idénticas. Por eso este módulo NO descarga "44000" — sería colinealidad
perfecta con `fred_RSXFS` — sino tres categorías distintas alineadas a la
jerarquía de categorías del M5 (FOODS, HOUSEHOLD, HOBBIES; ver
`CENSUS_MARTS_CATEGORIES` en src/config.py). Descargar del origen, en lugar de
depender solo de FRED, permite además auditar la cadena de procedencia en el
manuscrito y no depender de un único proveedor para la señal exógena más
directamente relacionada con la variable objetivo (§4.2 del plan).

Estrategia de degradación
-------------------------
La API del Census es pública y no requiere clave para volúmenes bajos, pero es
una dependencia externa que puede fallar. Si la descarga no es posible —red,
cambio de esquema del endpoint, inspección TLS corporativa— el módulo cae al
espejo de FRED en lugar de abortar el pipeline. La fuente efectivamente usada
queda registrada en `data/raw/census/provenance.json`, de modo que el origen
del dato nunca sea ambiguo al momento de redactar los resultados.

Uso desde CLI:
    python src/data/etl_census.py              # descarga + alineación diaria
    python src/data/etl_census.py --check-only # verifica sin descargar
    python src/data/etl_census.py --force      # fuerza re-descarga
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone

import certifi
import pandas as pd
import requests

from src.config import (
    CENSUS_API_BASE,
    CENSUS_API_KEY,
    CENSUS_COLUMN_PREFIX,
    CENSUS_DAILY_PATH,
    CENSUS_MARTS_CATEGORIES,
    CENSUS_MARTS_DATA_TYPE,
    CENSUS_MARTS_SEASONALLY_ADJ,
    FRED_ALIGN_LAG_MONTHS,
    M5_CALENDAR_END,
    M5_DAY_ONE,
    RAW_CENSUS_DIR,
    RAW_FRED_DIR,
)
from src.data.align import monthly_to_daily, to_monthly
from src.data.schemas import CENSUS_DAILY_SCHEMA, validate

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ──────────────────────────────────────────────────────────────
CENSUS_START = "2010-01"
CENSUS_END = "2016-12"
CENSUS_RAW_CSV = RAW_CENSUS_DIR / "marts_retail_monthly.csv"
CENSUS_PROVENANCE = RAW_CENSUS_DIR / "provenance.json"
REQUEST_TIMEOUT_SECONDS = 30

# Serie de FRED que replica la categoría "44000" (Retail Trade total) de la
# MARTS — no "4400A", código que no existe en el endpoint. Es el puente que
# hace posible la degradación sin cambiar el significado del indicador. El
# fallback devuelve por tanto una única columna con un esquema DISTINTO al de
# las 3 categorías del catálogo principal (ver `_fallback_from_fred` y
# `_write_provenance`, que deja constancia explícita de este desajuste).
FRED_MIRROR_SERIES = "RSXFS"
FRED_MIRROR_CATEGORY = "44000"


# ─── Descarga desde el origen ─────────────────────────────────────────────────


def fetch_marts(
    categories: dict[str, str] | None = None,
    start: str = CENSUS_START,
    end: str = CENSUS_END,
) -> pd.DataFrame:
    """Descarga ventas minoristas mensuales desde la API MARTS del Census.

    Nota de implementación: `time` es un predicado del endpoint, no una
    columna a proyectar — incluirlo dentro de `get` produce
    HTTP 400 "unknown variable 'time'". Tampoco se incluye `category_code`
    en `get`: pedirlo explícitamente hace que el servidor devuelva HTTP 204
    (vacío); el filtrado por categoría se hace del lado del cliente más abajo.

    Args:
        categories: categorías MARTS a solicitar {código: descripción}.
        start: primer mes en formato "YYYY-MM".
        end: último mes en formato "YYYY-MM".

    Returns:
        DataFrame mensual indexado por fecha, una columna por categoría.

    Raises:
        requests.RequestException: si la API no responde o devuelve error.
        ValueError: si la respuesta no tiene la forma esperada.
    """
    catalog = categories if categories is not None else CENSUS_MARTS_CATEGORIES

    params = {
        "get": "cell_value,category_code,data_type_code,seasonally_adj",
        "time": f"from {start} to {end}",
        "data_type_code": CENSUS_MARTS_DATA_TYPE,
        "seasonally_adj": CENSUS_MARTS_SEASONALLY_ADJ,
        "for": "us:*",
    }
    if CENSUS_API_KEY:
        params["key"] = CENSUS_API_KEY

    logger.info("Consultando MARTS del Census Bureau (%s → %s)", start, end)
    response = requests.get(
        CENSUS_API_BASE,
        params=params,
        timeout=REQUEST_TIMEOUT_SECONDS,
        verify=certifi.where(),
    )
    response.raise_for_status()

    # La API responde HTTP 200 con una página HTML cuando falta la clave o los
    # parámetros son inválidos, en vez de un código de error. Detectarlo aquí
    # convierte un críptico "Expecting value: line 1 column 1" en un mensaje
    # accionable.
    body = response.text.lstrip()
    if not body.startswith("["):
        detail = (
            "falta CENSUS_API_KEY"
            if "Missing Key" in body[:2000]
            else f"respuesta no-JSON de {len(body)} bytes"
        )
        raise ValueError(
            f"La API del Census no devolvió datos ({detail}). Solicitar una "
            "clave gratuita en https://api.census.gov/data/key_signup.html y "
            "definir CENSUS_API_KEY en el archivo .env."
        )

    payload = response.json()
    if not payload or len(payload) < 2:
        raise ValueError("La API del Census devolvió una respuesta vacía.")

    header, *rows = payload
    raw = pd.DataFrame(rows, columns=header)

    # La API repite columnas en el header de la respuesta (p. ej.
    # "data_type_code" y "seasonally_adj" aparecen una vez por haberlas
    # pedido y otra vez como parte del predicado geográfico/temporal que el
    # servidor añade). pivot_table no tolera columnas duplicadas, así que se
    # deduplican quedándose con la primera ocurrencia de cada nombre.
    raw = raw.loc[:, ~raw.columns.duplicated()]

    missing = {"cell_value", "category_code", "time"} - set(raw.columns)
    if missing:
        raise ValueError(f"La respuesta MARTS no trae las columnas {missing}.")

    raw = raw[raw["category_code"].isin(catalog)]
    if raw.empty:
        raise ValueError(
            f"MARTS no devolvió datos para las categorías {list(catalog)}."
        )

    raw["cell_value"] = pd.to_numeric(raw["cell_value"], errors="coerce")
    raw["date"] = pd.to_datetime(raw["time"], format="%Y-%m")

    wide = raw.pivot_table(
        index="date", columns="category_code", values="cell_value", aggfunc="mean"
    )
    wide.columns = [f"marts_{code}" for code in wide.columns]
    wide.index.name = "date"
    return wide.sort_index()


def _fallback_from_fred() -> pd.DataFrame:
    """Reconstruye la serie desde el espejo de FRED cuando el Census falla.

    IMPORTANTE: el esquema resultante NO coincide con el del camino principal.
    `fetch_marts` devuelve 3 columnas (una por cada categoría de
    `CENSUS_MARTS_CATEGORIES`: 4451, 452, 722); este fallback solo puede
    reconstruir la categoría "44000" (Retail Trade total), que es la que FRED
    redistribuye como `RSXFS`. `_write_provenance` deja registrado sin
    ambigüedad qué columnas trae cada corrida, para que nunca se asuma que el
    fallback cubre las mismas categorías que el catálogo pedido.

    Returns:
        DataFrame mensual con una sola columna, `marts_44000`, equivalente a
        la categoría "44000" de la MARTS (idéntica a `fred_RSXFS`).

    Raises:
        FileNotFoundError: si tampoco existen las series FRED descargadas.
    """
    mirror = RAW_FRED_DIR / "fred_all_series.csv"
    if not mirror.exists():
        raise FileNotFoundError(
            "La API del Census no está disponible y no hay espejo de FRED en "
            f"{mirror}. Ejecutar antes: make data-fred"
        )

    frame = pd.read_csv(mirror, index_col=0, parse_dates=True)
    if FRED_MIRROR_SERIES not in frame.columns:
        raise FileNotFoundError(f"El espejo de FRED no contiene {FRED_MIRROR_SERIES}.")

    logger.warning(
        "Usando el espejo de FRED (%s) en lugar de la API del Census.",
        FRED_MIRROR_SERIES,
    )
    series = frame[[FRED_MIRROR_SERIES]].rename(
        columns={FRED_MIRROR_SERIES: f"marts_{FRED_MIRROR_CATEGORY}"}
    )
    series.index.name = "date"
    return series


def _write_provenance(source: str, columns: list[str], reason: str | None) -> None:
    """Registra de qué fuente salió el dato, para poder citarlo con precisión.

    Cuando `source` es "fred_mirror", `columns` NO coincide con el catálogo
    pedido en `CENSUS_MARTS_CATEGORIES` (ver `_fallback_from_fred`): el
    fallback solo puede reconstruir la categoría "44000", equivalente a
    `fred_RSXFS`, mientras que el catálogo pedido tiene 3 categorías
    distintas. Se registra explícitamente `columns_match_requested_catalog`
    para que esa diferencia de esquema nunca quede implícita ni se descubra
    tarde, en una etapa posterior del pipeline.
    """
    requested = list(CENSUS_MARTS_CATEGORIES)
    RAW_CENSUS_DIR.mkdir(parents=True, exist_ok=True)
    CENSUS_PROVENANCE.write_text(
        json.dumps(
            {
                "source": source,
                "endpoint": CENSUS_API_BASE if source == "census_api" else None,
                "fallback_reason": reason,
                "requested_categories": requested,
                "columns": columns,
                "columns_match_requested_catalog": source == "census_api",
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "range": {"start": CENSUS_START, "end": CENSUS_END},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def download_census_retail(force: bool = False) -> pd.DataFrame:
    """Obtiene la serie mensual del Census, con degradación a FRED.

    Args:
        force: vuelve a consultar la API aunque el CSV crudo ya exista.

    Returns:
        DataFrame mensual de ventas minoristas.
    """
    if CENSUS_RAW_CSV.exists() and not force:
        logger.info("Census ya descargado — cargando desde %s", CENSUS_RAW_CSV)
        return pd.read_csv(CENSUS_RAW_CSV, index_col=0, parse_dates=True)

    source, reason = "census_api", None
    try:
        monthly = fetch_marts()
    except (requests.RequestException, ValueError) as exc:
        source, reason = "fred_mirror", str(exc)
        monthly = _fallback_from_fred()

    RAW_CENSUS_DIR.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(CENSUS_RAW_CSV)
    _write_provenance(source, list(monthly.columns), reason)
    logger.info(
        "Census guardado en %s (%d meses, %d columnas, fuente: %s)",
        CENSUS_RAW_CSV,
        len(monthly),
        len(monthly.columns),
        source,
    )
    return monthly


# ─── Capa diaria ──────────────────────────────────────────────────────────────


def build_census_daily(
    force: bool = False,
    lag_months: int = FRED_ALIGN_LAG_MONTHS,
) -> pd.DataFrame:
    """Expandir la serie del Census a frecuencia diaria sin look-ahead bias.

    Usa exactamente la misma función de alineación que las series FRED, de
    modo que ambas fuentes comparten el rezago y no puede ocurrir que una sea
    más permisiva que la otra.

    Args:
        force: reconstruye aunque el Parquet ya exista.
        lag_months: rezago en meses de la alineación temporal.

    Returns:
        DataFrame diario con columnas `census_*` y `census_source_month`.
    """
    if CENSUS_DAILY_PATH.exists() and not force:
        logger.info("census_daily ya existe — cargando desde %s", CENSUS_DAILY_PATH)
        return pd.read_parquet(CENSUS_DAILY_PATH)

    monthly = to_monthly(download_census_retail(force=force))
    daily = monthly_to_daily(
        monthly,
        start=M5_DAY_ONE,
        end=M5_CALENDAR_END,
        lag_months=lag_months,
        prefix=CENSUS_COLUMN_PREFIX,
        provenance_col=f"{CENSUS_COLUMN_PREFIX}source_month",
    )

    validate(daily, CENSUS_DAILY_SCHEMA, "census_daily")
    CENSUS_DAILY_PATH.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(CENSUS_DAILY_PATH, compression="snappy")
    logger.info("census_daily guardado en %s (%d filas)", CENSUS_DAILY_PATH, len(daily))
    return daily


def verify_census_integrity() -> bool:
    """Verifica la capa diaria del Census sobre el artefacto ya escrito.

    Returns:
        True si el Parquet existe, cumple el contrato y no filtra futuro.
    """
    if not CENSUS_DAILY_PATH.exists():
        logger.warning("FALLO | %s no encontrado", CENSUS_DAILY_PATH)
        return False

    daily = pd.read_parquet(CENSUS_DAILY_PATH)
    provenance = f"{CENSUS_COLUMN_PREFIX}source_month"

    try:
        validate(daily, CENSUS_DAILY_SCHEMA, "census_daily")
    except Exception as exc:
        logger.warning("FALLO | contrato incumplido: %s", exc)
        return False

    own_month = daily.index.to_period("M").to_timestamp()
    leaks = int((daily[provenance] >= own_month).sum())
    if leaks:
        logger.error("FALLO | %d filas con look-ahead bias detectado", leaks)
        return False

    source = "desconocida"
    if CENSUS_PROVENANCE.exists():
        source = json.loads(CENSUS_PROVENANCE.read_text(encoding="utf-8"))["source"]

    logger.info(
        "OK    | census_daily — %d días, %d columnas, fuente: %s, sin look-ahead",
        len(daily),
        len(daily.columns) - 1,
        source,
    )
    return True


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """Punto de entrada CLI del pipeline de ingesta del Census Bureau."""
    parser = argparse.ArgumentParser(
        description="Descarga ventas minoristas del US Census Bureau (MARTS)."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Solo verifica la integridad del artefacto sin descargar.",
    )
    parser.add_argument(
        "--force", action="store_true", help="Fuerza la re-descarga y reconstrucción."
    )
    args = parser.parse_args()

    if args.check_only:
        sys.exit(0 if verify_census_integrity() else 1)

    build_census_daily(force=args.force)
    sys.exit(0 if verify_census_integrity() else 1)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/→/─ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
