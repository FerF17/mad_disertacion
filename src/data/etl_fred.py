"""
Pipeline de ingesta de indicadores macroeconómicos desde FRED.

Este módulo descarga series temporales del Federal Reserve Economic Data
(FRED) para enriquecer los modelos de forecasting jerárquico del M5 dataset
con covariables macroeconómicas externas.

Referencia metodológica:
    McCracken, M. W., & Ng, S. (2020). FRED-MD: A monthly database for
    macroeconomic research. *Journal of Business & Economic Statistics*,
    38(3), 1–11. https://doi.org/10.1080/07350015.2019.1615866

Uso:
    python src/data/etl_fred.py              # descarga FRED_CORE_INDICATORS
    python src/data/etl_fred.py --check-only # verifica integridad
    python src/data/etl_fred.py --force      # fuerza re-descarga
    python src/data/etl_fred.py --extended   # descarga indicadores extendidos
"""

import argparse
import logging
import ssl
import sys
import urllib.request

import certifi
import pandas as pd
from fredapi import Fred

from src.config import (
    FRED_ALIGN_LAG_MONTHS,
    FRED_API_KEY,
    FRED_COLUMN_PREFIX,
    FRED_CORE_INDICATORS,
    FRED_DAILY_PATH,
    FRED_EXTENDED_INDICATORS,
    M5_CALENDAR_END,
    M5_DAY_ONE,
    RAW_FRED_DIR,
)
from src.data.align import monthly_to_daily, to_monthly
from src.data.schemas import FRED_DAILY_SCHEMA, validate

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── Constantes ──────────────────────────────────────────────────────────────
# RAW_FRED_DIR se importa de src.config para que exista una sola definición
# de la ruta en todo el codebase.
FRED_START_DATE = "2010-01-01"
FRED_END_DATE = "2016-12-31"


# ─── Funciones privadas ───────────────────────────────────────────────────────


def _get_fred_client() -> Fred:
    """Crea y retorna una instancia autenticada del cliente FRED.

    Lee la clave API desde la configuración centralizada del proyecto
    (src.config), que a su vez la obtiene desde el archivo .env.

    Returns:
        Instancia de fredapi.Fred autenticada y lista para usar.

    Raises:
        EnvironmentError: si FRED_API_KEY no está definida en .env.
    """
    if not FRED_API_KEY:
        raise EnvironmentError(
            "FRED_API_KEY no está configurada. "
            "Registrarse en https://fred.stlouisfed.org/docs/api/api_key.html"
        )
    return Fred(api_key=FRED_API_KEY)


# ─── Funciones públicas ───────────────────────────────────────────────────────


def download_series(
    fred: Fred,
    series_id: str,
    start: str,
    end: str,
) -> "pd.Series | None":
    """Descarga una serie individual de FRED dentro del rango de fechas dado.

    Diseñado para ser tolerante a fallos: si la descarga falla por cualquier
    motivo (series_id inválido, error de red, API rate limit) registra un
    warning y retorna None sin interrumpir el pipeline.

    Args:
        fred: Instancia autenticada del cliente FRED.
        series_id: Identificador de la serie en FRED (ej. "CPIAUCSL").
        start: Fecha de inicio en formato "YYYY-MM-DD".
        end: Fecha de fin en formato "YYYY-MM-DD".

    Returns:
        pd.Series con DatetimeIndex y nombre=series_id, o None si falla.
    """
    try:
        series = fred.get_series(
            series_id, observation_start=start, observation_end=end
        )
        series.name = series_id
        return series
    except Exception as exc:
        logger.warning("No se pudo descargar %s: %s", series_id, exc)
        return None


def download_all_series(
    indicators: dict[str, str],
    force: bool = False,
) -> pd.DataFrame:
    """Descarga todas las series FRED especificadas de forma idempotente.

    Si el archivo fred_all_series.csv ya existe y force=False, carga el CSV
    existente y lo retorna sin realizar ninguna petición a la API.

    El proceso de descarga:
        1. Autentica contra la API de FRED.
        2. Descarga cada serie en el rango FRED_START_DATE–FRED_END_DATE.
        3. Combina las series en un DataFrame (columna por serie, índice=fecha).
        4. Guarda cada serie individualmente en RAW_FRED_DIR/<SERIES_ID>.csv.
        5. Guarda el DataFrame combinado en RAW_FRED_DIR/fred_all_series.csv.
        6. Genera y guarda un reporte en RAW_FRED_DIR/download_report.txt.

    Args:
        indicators: Diccionario {series_id: descripción} de series a descargar.
        force: Si True, re-descarga aunque fred_all_series.csv ya exista.

    Returns:
        DataFrame con todas las series descargadas (puede tener NaN donde la
        serie no tiene datos para una fecha determinada).
    """
    combined_csv = RAW_FRED_DIR / "fred_all_series.csv"

    if not force and combined_csv.exists():
        df = pd.read_csv(combined_csv, index_col=0, parse_dates=True)
        # El caché solo sirve si contiene TODAS las series pedidas. Sin esta
        # comprobación, solicitar el catálogo extendido sobre un caché con
        # solo las 8 core devolvía 8 columnas en silencio, y la configuración
        # B del experimento se habría entrenado con un vector macro truncado.
        missing = set(indicators) - set(df.columns)
        if not missing:
            logger.info("FRED dataset ya descargado — cargando desde %s", combined_csv)
            return df
        logger.info(
            "Caché incompleto (faltan %d series: %s) — descargando el catálogo.",
            len(missing),
            ", ".join(sorted(missing)),
        )

    RAW_FRED_DIR.mkdir(parents=True, exist_ok=True)
    fred = _get_fred_client()

    series_list: list[pd.Series] = []
    for series_id, description in indicators.items():
        logger.info("Descargando %s — %s", series_id, description)
        series = download_series(fred, series_id, FRED_START_DATE, FRED_END_DATE)
        if series is None:
            continue

        n_obs = series.notna().sum()
        date_range = f"{series.index.min().date()} → {series.index.max().date()}"
        logger.info(
            "OK    | %s | %d obs | %s",
            series_id,
            n_obs,
            date_range,
        )

        individual_csv = RAW_FRED_DIR / f"{series_id}.csv"
        series.to_csv(individual_csv, header=True)
        series_list.append(series)

    if not series_list:
        raise RuntimeError(
            "No se pudo descargar ninguna serie de FRED. "
            "Verificar FRED_API_KEY y conectividad."
        )

    df = pd.concat(series_list, axis=1)
    df.index.name = "date"
    df.to_csv(combined_csv)
    logger.info("DataFrame combinado guardado en %s", combined_csv)

    report = generate_download_report(df)
    report_path = RAW_FRED_DIR / "download_report.txt"
    report_path.write_text(report, encoding="utf-8")
    logger.info("Reporte guardado en %s", report_path)

    return df


def generate_download_report(df: pd.DataFrame) -> str:
    """Genera un reporte legible con estadísticas de las series descargadas.

    Incluye por cada columna del DataFrame: identificador de la serie,
    descripción (de FRED_CORE_INDICATORS si está disponible), número de
    observaciones, primera y última fecha, y porcentaje de valores nulos.
    Emite una advertencia al final si alguna serie supera el 5% de nulos.

    Args:
        df: DataFrame con series FRED (columnas = series_id, índice = fecha).

    Returns:
        String con la tabla formateada lista para imprimir o guardar.
    """
    all_indicators = {**FRED_CORE_INDICATORS, **FRED_EXTENDED_INDICATORS}
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append("  FRED INDICATORS — DOWNLOAD REPORT")
    lines.append("=" * 80)
    lines.append(
        f"  {'Serie':<14} {'Descripción':<38} {'Obs':>5} "
        f"{'Inicio':<12} {'Fin':<12} {'%Nulos':>7}"
    )
    lines.append("-" * 80)

    high_null_series: list[str] = []
    for col in df.columns:
        s = df[col].dropna()
        n_obs = len(s)
        null_pct = df[col].isna().mean() * 100
        first_date = s.index.min().date() if n_obs > 0 else "—"
        last_date = s.index.max().date() if n_obs > 0 else "—"
        description = all_indicators.get(col, "—")[:37]

        lines.append(
            f"  {col:<14} {description:<38} {n_obs:>5} "
            f"{str(first_date):<12} {str(last_date):<12} {null_pct:>6.1f}%"
        )

        if null_pct > 5.0:
            high_null_series.append(col)

    lines.append("-" * 80)
    lines.append(
        f"  Total series: {len(df.columns)} | "
        f"Rango solicitado: {FRED_START_DATE} → {FRED_END_DATE}"
    )

    if high_null_series:
        lines.append("")
        lines.append(
            f"  ⚠ ADVERTENCIA: las siguientes series tienen > 5% de nulos: "
            f"{', '.join(high_null_series)}"
        )

    lines.append("=" * 80)
    return "\n".join(lines)


def verify_fred_integrity() -> bool:
    """Verifica la integridad del dataset FRED descargado.

    Realiza tres verificaciones en orden:
        1. Existencia de fred_all_series.csv.
        2. Que el CSV contiene exactamente las columnas de FRED_CORE_INDICATORS.
        3. Que el rango de fechas cubre desde FRED_START_DATE hasta FRED_END_DATE.

    Returns:
        True si los tres checks pasan; False en cualquier otro caso.
    """
    combined_csv = RAW_FRED_DIR / "fred_all_series.csv"

    if not combined_csv.exists():
        logger.warning("FALLO | fred_all_series.csv no encontrado en %s", RAW_FRED_DIR)
        return False

    df = pd.read_csv(combined_csv, index_col=0, parse_dates=True)

    expected_cols = set(FRED_CORE_INDICATORS.keys())
    actual_cols = set(df.columns)
    missing = expected_cols - actual_cols
    if missing:
        logger.warning("FALLO | Columnas faltantes en fred_all_series.csv: %s", missing)
        return False

    # La cobertura se compara a granularidad MENSUAL, no diaria. Una serie
    # mensual se sella el día 1 del mes, así que su índice máximo es
    # 2016-12-01 y nunca alcanzaría el 2016-12-31 de FRED_END_DATE: exigir la
    # fecha exacta hacía la comprobación insatisfacible para un catálogo
    # puramente mensual, y solo pasaba de rebote cuando el catálogo extendido
    # aportaba series de frecuencia diaria.
    first_month = df.index.min().to_period("M")
    last_month = df.index.max().to_period("M")
    expected_first = pd.Timestamp(FRED_START_DATE).to_period("M")
    expected_last = pd.Timestamp(FRED_END_DATE).to_period("M")

    if first_month > expected_first:
        logger.warning(
            "FALLO | Primer mes %s posterior al esperado %s",
            first_month,
            expected_first,
        )
        return False
    if last_month < expected_last:
        logger.warning(
            "FALLO | Último mes %s anterior al esperado %s",
            last_month,
            expected_last,
        )
        return False

    logger.info(
        "OK    | fred_all_series.csv — %d series, %d filas, %s → %s",
        len(df.columns),
        len(df),
        df.index.min().date(),
        df.index.max().date(),
    )
    return True


def build_fred_daily(
    indicators: dict[str, str] | None = None,
    force: bool = False,
    lag_months: int = FRED_ALIGN_LAG_MONTHS,
) -> pd.DataFrame:
    """Construye la capa diaria de series macro FRED lista para el feature store.

    Encadena tres pasos: cargar las series crudas (descargándolas si faltan),
    unificarlas a frecuencia mensual y expandirlas a diaria con el rezago
    anti look-ahead. El resultado se valida contra FRED_DAILY_SCHEMA y se
    guarda en `data/processed/fred_daily.parquet`.

    Args:
        indicators: catálogo a usar. Por defecto el extendido, que es el que
            alimenta la configuración B del diseño experimental.
        force: reconstruye aunque el Parquet ya exista.
        lag_months: rezago en meses de la alineación temporal.

    Returns:
        DataFrame diario indexado por fecha, con columnas `fred_*` y la
        columna de procedencia `fred_source_month`.
    """
    catalog = indicators if indicators is not None else FRED_EXTENDED_INDICATORS

    if FRED_DAILY_PATH.exists() and not force:
        cached = pd.read_parquet(FRED_DAILY_PATH)
        # Misma cautela que en download_all_series: un artefacto en caché solo
        # es reutilizable si contiene todas las series del catálogo pedido.
        missing = {f"{FRED_COLUMN_PREFIX}{s}" for s in catalog} - set(cached.columns)
        if not missing:
            logger.info("fred_daily ya existe — cargando desde %s", FRED_DAILY_PATH)
            return cached
        logger.info(
            "fred_daily en caché no cubre %d serie(s) del catálogo — reconstruyendo.",
            len(missing),
        )

    raw = download_all_series(catalog, force=False)
    logger.info(
        "Alineando %d series a frecuencia diaria (rezago: %d mes)",
        len(raw.columns),
        lag_months,
    )

    monthly = to_monthly(raw)
    daily = monthly_to_daily(
        monthly,
        start=M5_DAY_ONE,
        end=M5_CALENDAR_END,
        lag_months=lag_months,
        prefix=FRED_COLUMN_PREFIX,
        provenance_col=f"{FRED_COLUMN_PREFIX}source_month",
    )

    validate(daily, FRED_DAILY_SCHEMA, "fred_daily")
    FRED_DAILY_PATH.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(FRED_DAILY_PATH, compression="snappy")
    logger.info("fred_daily guardado en %s (%d filas)", FRED_DAILY_PATH, len(daily))
    return daily


def verify_fred_daily_integrity() -> bool:
    """Verifica la capa diaria: cobertura, contrato y ausencia de look-ahead.

    La comprobación de look-ahead se rehace aquí sobre el artefacto ya escrito
    en disco, no sobre el frame en memoria que produjo el ETL. Así la garantía
    no depende de que el código que lo generó fuese correcto.

    Returns:
        True si el Parquet existe, cumple el contrato y no filtra futuro.
    """
    if not FRED_DAILY_PATH.exists():
        logger.warning("FALLO | %s no encontrado", FRED_DAILY_PATH)
        return False

    daily = pd.read_parquet(FRED_DAILY_PATH)
    provenance = f"{FRED_COLUMN_PREFIX}source_month"

    try:
        validate(daily, FRED_DAILY_SCHEMA, "fred_daily")
    except Exception as exc:
        logger.warning("FALLO | contrato incumplido: %s", exc)
        return False

    own_month = daily.index.to_period("M").to_timestamp()
    leaks = int((daily[provenance] >= own_month).sum())
    if leaks:
        logger.error("FALLO | %d filas con look-ahead bias detectado", leaks)
        return False

    indicator_cols = [c for c in daily.columns if c != provenance]
    logger.info(
        "OK    | fred_daily — %d días, %d indicadores, %s → %s, sin look-ahead",
        len(daily),
        len(indicator_cols),
        daily.index.min().date(),
        daily.index.max().date(),
    )
    return True


def print_summary(df: pd.DataFrame) -> None:
    """Imprime una tabla con estadísticas de cada serie descargada.

    Muestra identificador de la serie, número de observaciones válidas,
    valor mínimo, máximo y media redondeados a dos decimales.

    Args:
        df: DataFrame con series FRED descargadas.
    """
    all_indicators = {**FRED_CORE_INDICATORS, **FRED_EXTENDED_INDICATORS}

    print("\n" + "═" * 75)
    print("  FRED INDICATORS — RESUMEN")
    print("═" * 75)
    print(f"  {'Serie':<14} {'Obs':>5}   {'Mín':>12} {'Máx':>12} {'Media':>12}")
    print("─" * 75)

    for col in df.columns:
        s = df[col].dropna()
        desc = all_indicators.get(col, "")
        print(
            f"  {col:<14} {len(s):>5}   "
            f"{s.min():>12.2f} {s.max():>12.2f} {s.mean():>12.2f}"
            f"  {desc[:25]}"
        )

    print("─" * 75)
    print(f"  Rango: {FRED_START_DATE} → {FRED_END_DATE}")
    print(f"  Directorio: {RAW_FRED_DIR.resolve()}")
    print("═" * 75 + "\n")


def _setup_ssl() -> None:
    """Configura urllib con bundle de certificados de certifi.

    Evita ASN1: NOT_ENOUGH_DATA en Windows con inspección TLS corporativa/antivirus,
    ya que fredapi usa urllib directamente en lugar de requests.
    """
    _ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    urllib.request.install_opener(
        urllib.request.build_opener(urllib.request.HTTPSHandler(context=_ssl_ctx))
    )


def main() -> None:
    """Punto de entrada CLI del pipeline de ingesta de datos FRED."""
    _setup_ssl()
    parser = argparse.ArgumentParser(
        description="Descarga indicadores macroeconómicos desde FRED API.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Solo verifica la integridad del dataset sin descargar.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Fuerza la re-descarga aunque los archivos ya existan.",
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Descarga FRED_EXTENDED_INDICATORS en lugar de FRED_CORE_INDICATORS.",
    )
    parser.add_argument(
        "--daily",
        action="store_true",
        help="Construye la capa diaria alineada (anti look-ahead) en processed/.",
    )
    args = parser.parse_args()

    try:
        if args.check_only:
            logger.info("Modo verificación — no se realizará descarga.")
            ok = verify_fred_integrity()
            if FRED_DAILY_PATH.exists() or args.daily:
                ok = verify_fred_daily_integrity() and ok
            if not ok:
                logger.error("Verificación de integridad FRED fallida.")
                sys.exit(1)
            logger.info("Verificación completada exitosamente.")
            return

        indicators = FRED_EXTENDED_INDICATORS if args.extended else FRED_CORE_INDICATORS
        label = "extendidos" if args.extended else "core"
        logger.info("Descargando %d indicadores FRED (%s)...", len(indicators), label)

        df = download_all_series(indicators, force=args.force)
        print_summary(df)

        if args.daily:
            build_fred_daily(indicators, force=args.force)

    except EnvironmentError as exc:
        logger.error("Error de configuración: %s", exc)
        sys.exit(1)
    except RuntimeError as exc:
        logger.error("Error en la descarga: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    if sys.platform == "win32":
        # La consola de Windows suele usar cp1252, que no cubre los símbolos
        # ✓/✗/→/─ que este módulo escribe en logs y en print_summary.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
